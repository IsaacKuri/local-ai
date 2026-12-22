"""Screens and modals shared by the UI: log viewer, idle picker, confirm, pick."""
from __future__ import annotations

import re
from pathlib import Path

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Header, Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from . import enginelog
from .guard import RAM_CHOICES, VRAM_CHOICES, Safeguards
from .idle import DEFAULT_IDLE_MINUTES, IDLE_CHOICES, fmt_minutes, parse_minutes

ERROR_RE = re.compile(r"error|fatal|abort|fail|segfault|exception|traceback|out of memory|oom", re.I)
WARN_RE = re.compile(r"warn", re.I)


# =============================================================== log view ==
class LogScreen(Screen):
    """Full-screen live log viewer (a separate view, opened from the menu)."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("left", "source(-1)", "◀ Source", priority=True),
        Binding("right", "source(1)", "Source ▶", priority=True),
        Binding("f", "toggle_follow", "Follow"),
        Binding("e", "toggle_errors", "Errors only"),
        Binding("c", "clear", "Clear view"),
        Binding("end", "scroll_end", "End", show=False),
    ]

    def __init__(self, sources: list[tuple[str, Path]], start: int = 0) -> None:
        super().__init__()
        self.sources = sources
        self.idx = start
        self.follow = True
        self.errors_only = False
        self.pos = 0
        self.inode = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="log-bar")
        yield RichLog(id="log", max_lines=10000, wrap=True, highlight=False, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#log", RichLog).focus()
        self._open_source()
        self.set_interval(0.3, self._tail)

    def _bar(self) -> None:
        name, path = self.sources[self.idx] if self.sources else ("—", Path("-"))
        state = "following" if self.follow else "paused"
        filt = "errors/warnings only" if self.errors_only else "all lines"
        self.query_one("#log-bar", Static).update(
            Text.assemble((" ◀ ▶ ", "bold reverse"), f" {name}  ", (str(path), "dim"),
                          f"   [{state}] [{filt}]   ←/→ switch log · ↑/↓ PgUp/PgDn scroll"))

    def _open_source(self) -> None:
        log = self.query_one("#log", RichLog)
        log.clear()
        self.pos, self.inode = 0, None
        if self.sources:
            path = self.sources[self.idx][1]
            try:
                size = path.stat().st_size
                self.pos = max(0, size - 256 * 1024)   # start with the last 256 KiB
            except OSError:
                log.write(Text(f"(no log yet: {path})", style="dim"))
        self._bar()
        self._tail()

    def _tail(self) -> None:
        if not self.sources:
            return
        path = self.sources[self.idx][1]
        try:
            st = path.stat()
        except OSError:
            return
        if self.inode != st.st_ino or st.st_size < self.pos:   # rotated / truncated (server restarted)
            if self.inode is not None:
                self.query_one("#log", RichLog).write(Text("──── log restarted ────", style="bold magenta"))
                self.pos = 0
            self.inode = st.st_ino
        if st.st_size == self.pos:
            return
        with open(path, "r", errors="replace") as fh:
            fh.seek(self.pos)
            chunk = fh.read(4 * 1024 * 1024)
            self.pos = fh.tell()
        log = self.query_one("#log", RichLog)
        log.auto_scroll = self.follow
        for raw in chunk.splitlines():
            line = Text.from_ansi(raw)          # scripts colour their ==> / ERROR prefixes
            plain = line.plain
            m = enginelog.LINE_RE.match(plain)    # engine.log lines carry their level (I/W/E)
            lvl = m[2] if m else ("E" if ERROR_RE.search(plain) else "W" if WARN_RE.search(plain) else "I")
            if lvl == "E":
                line.stylize("bold red")
            elif lvl == "W":
                line.stylize("yellow")
            elif self.errors_only:
                continue
            log.write(line)

    def action_source(self, step: int) -> None:
        if self.sources:
            self.idx = (self.idx + step) % len(self.sources)
            self._open_source()

    def action_toggle_follow(self) -> None:
        self.follow = not self.follow
        self.query_one("#log", RichLog).auto_scroll = self.follow
        if self.follow:
            self.query_one("#log", RichLog).scroll_end(animate=False)
        self._bar()

    def action_toggle_errors(self) -> None:
        self.errors_only = not self.errors_only
        self._open_source()

    def action_clear(self) -> None:
        self.query_one("#log", RichLog).clear()

    def action_scroll_end(self) -> None:
        self.query_one("#log", RichLog).scroll_end(animate=False)


# ======================================================= idle unload picker ==
class IdleScreen(ModalScreen[int | None]):
    """Pick the auto-unload timeout: preset values or a custom duration."""

    BINDINGS = [Binding("escape", "back", "Cancel")]

    def __init__(self, current: int) -> None:
        super().__init__()
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical(id="idle-box"):
            yield Static(Text.assemble(
                ("Unload the model when idle\n", "bold"),
                ("Frees VRAM after no requests for this long. The port stays open: the next\n"
                 "request loads the model again and waits for it (only while this UI runs).", "dim")))
            opts = []
            for m, label in IDLE_CHOICES:
                mark = "●" if m == self.current else "○"
                default = "  (default)" if m == DEFAULT_IDLE_MINUTES else ""
                opts.append(Option(f" {mark} {label}{default}", id=f"idle:{m}"))
            custom = self.current not in [m for m, _ in IDLE_CHOICES]
            opts.append(Option(f" {'●' if custom else '○'} Custom…" + (f"  ({fmt_minutes(self.current)})" if custom else ""),
                               id="idle:custom"))
            yield OptionList(*opts, id="idle-list")
            yield Input(placeholder="minutes (45) or hours+minutes (1h30m); Enter to apply, Esc to go back",
                        id="idle-input")
            yield Static(id="idle-msg")

    def on_mount(self) -> None:
        lst = self.query_one("#idle-list", OptionList)
        ids = [f"idle:{m}" for m, _ in IDLE_CHOICES]
        cur = f"idle:{self.current}"
        lst.highlighted = ids.index(cur) if cur in ids else len(ids)
        self.query_one("#idle-input", Input).display = False
        lst.focus()

    @on(OptionList.OptionSelected, "#idle-list")
    def _picked(self, ev: OptionList.OptionSelected) -> None:
        val = (ev.option.id or "").removeprefix("idle:")
        if val == "custom":
            inp = self.query_one("#idle-input", Input)
            inp.display = True
            if self.current not in [m for m, _ in IDLE_CHOICES]:
                inp.value = str(self.current)
            inp.focus()
        else:
            self.dismiss(int(val))

    @on(Input.Submitted, "#idle-input")
    def _custom(self, ev: Input.Submitted) -> None:
        val = parse_minutes(ev.value)
        if val is None:
            self.query_one("#idle-msg", Static).update(
                Text("Enter 1 to 10080 minutes, e.g. 45, 90m, 2h, 1h30m (or 'off')", style="red"))
            return
        self.dismiss(val)

    def action_back(self) -> None:
        inp = self.query_one("#idle-input", Input)
        if inp.display:
            inp.display = False
            self.query_one("#idle-msg", Static).update("")
            self.query_one("#idle-list", OptionList).focus()
        else:
            self.dismiss(None)


# ============================================================ confirm modal ==
class ConfirmScreen(ModalScreen[str | None]):
    """Scrollable text + a list of choices (arrows + Enter). Esc = None.

    choices: [(id, label, style)]. Used for warnings, changelogs, deletes.
    """

    BINDINGS = [Binding("escape", "dismiss_none", "Cancel"),
                Binding("pageup", "scroll(-1)", "Scroll up", show=False),
                Binding("pagedown", "scroll(1)", "Scroll down", show=False)]

    def __init__(self, title: str, body: Text | str, choices: list[tuple[str, str, str]],
                 default: int = 0, wide: bool = False) -> None:
        super().__init__()
        self.title_text, self.body, self.choices, self.default, self.wide = title, body, choices, default, wide

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box", classes="wide" if self.wide else ""):
            yield Static(Text(self.title_text, style="bold"), id="modal-title")
            with VerticalScroll(id="modal-body"):
                yield Static(self.body if isinstance(self.body, Text) else Text(self.body))
            yield OptionList(*[Option(Text(label, style=style), id=cid) for cid, label, style in self.choices],
                             id="modal-choices")
            yield Static(Text("↑/↓ choose · Enter confirm · PgUp/PgDn scroll text · Esc cancel", style="dim"))

    def on_mount(self) -> None:
        lst = self.query_one("#modal-choices", OptionList)
        lst.highlighted = self.default
        lst.focus()

    @on(OptionList.OptionSelected, "#modal-choices")
    def _chosen(self, ev: OptionList.OptionSelected) -> None:
        self.dismiss(ev.option.id)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)

    def action_scroll(self, step: int) -> None:
        body = self.query_one("#modal-body", VerticalScroll)
        body.scroll_relative(y=step * max(3, body.size.height - 2), animate=False)


# =============================================================== pick modal ==
class PickScreen(ModalScreen[str | None]):
    """A list to pick from, with a detail panel for the highlighted entry.

    items: [(id | None, Text, disabled)]; detail(id) -> Text.
    """

    BINDINGS = [Binding("escape", "dismiss_none", "Back")]

    def __init__(self, title: str, items: list[tuple[str | None, Text, bool]], detail=None,
                 hint: str = "↑/↓ move · Enter select · Esc back", start: str | None = None) -> None:
        super().__init__()
        self.title_text, self.items, self.detail, self.hint, self.start = title, items, detail, hint, start

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box", classes="wide"):
            yield Static(Text(self.title_text, style="bold"), id="modal-title")
            yield OptionList(*[Option(t, id=i, disabled=d) if i or d else None for i, t, d in self.items],
                             id="pick-list")
            with VerticalScroll(id="pick-detail-wrap"):
                yield Static(id="pick-detail")
            yield Static(Text(self.hint, style="dim"))

    def on_mount(self) -> None:
        lst = self.query_one("#pick-list", OptionList)
        ids = [o.id for o in lst.options]
        if self.start in ids:
            lst.highlighted = ids.index(self.start)
        else:                                   # first selectable row, not a group header
            lst.highlighted = next((i for i, o in enumerate(lst.options) if o.id and not o.disabled), 0)
        lst.focus()
        self._show()

    @on(OptionList.OptionHighlighted, "#pick-list")
    def _hl(self, ev) -> None:
        self._show()

    def _show(self) -> None:
        lst = self.query_one("#pick-list", OptionList)
        opt = lst.highlighted_option if lst.highlighted is not None else None
        if self.detail and opt and opt.id:
            self.query_one("#pick-detail", Static).update(self.detail(opt.id))

    @on(OptionList.OptionSelected, "#pick-list")
    def _chosen(self, ev: OptionList.OptionSelected) -> None:
        self.dismiss(ev.option.id)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class SafeguardScreen(ModalScreen[Safeguards | None]):
    """Turn safeguards on/off and pick the limits. Enter toggles or cycles; Done saves."""

    BINDINGS = [Binding("escape", "back", "Cancel")]

    def __init__(self, current: Safeguards) -> None:
        super().__init__()
        self.sg = Safeguards.from_dict(current.to_dict())

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(Text.assemble(
                ("Hardware safeguards\n", "bold"),
                ("Off by default. When on, a load is refused if the preset's VRAM need is over the VRAM "
                 "limit, if it wouldn't leave the headroom free, or if host RAM is already over the RAM limit; and if RAM or VRAM stays over its limit "
                 "while a model loads or runs, the load is stopped or the model is unloaded.", "dim")),
                id="modal-title")
            yield OptionList(id="modal-choices")
            yield Static(Text("Enter: change · Esc: cancel", style="dim"))

    def on_mount(self) -> None:
        self._fill()
        self.query_one("#modal-choices", OptionList).focus()

    def _fill(self, keep: int = 0) -> None:
        lst = self.query_one("#modal-choices", OptionList)
        sg = self.sg
        lst.clear_options()
        lst.add_options([
            Option(Text.assemble(("Safeguards: ", "bold"), ("On", "green") if sg.enabled else ("Off", "grey62")), id="sg:toggle"),
            Option(Text.assemble(("VRAM limit: ", "bold"), f"{sg.vram_max_pct}% of the GPU"), id="sg:vram"),
            Option(Text.assemble(("RAM limit:  ", "bold"), f"{sg.ram_max_pct}% of host RAM"), id="sg:ram"),
            Option(Text.assemble(("Act after:  ", "bold"), f"{sg.sustain_s} s over a limit"), id="sg:sustain"),
            None,
            Option(Text("✓ Done (save)", style="bold green"), id="sg:done"),
        ])
        lst.highlighted = keep

    @on(OptionList.OptionSelected, "#modal-choices")
    def _picked(self, ev: OptionList.OptionSelected) -> None:
        sg, oid = self.sg, ev.option.id
        nxt = lambda seq, cur: seq[(seq.index(cur) + 1) % len(seq)] if cur in seq else seq[0]
        if oid == "sg:toggle":
            sg.enabled = not sg.enabled
        elif oid == "sg:vram":
            sg.vram_max_pct = nxt(VRAM_CHOICES, sg.vram_max_pct)
        elif oid == "sg:ram":
            sg.ram_max_pct = nxt(RAM_CHOICES, sg.ram_max_pct)
        elif oid == "sg:sustain":
            sg.sustain_s = nxt([3, 5, 10, 30], sg.sustain_s)
        elif oid == "sg:done":
            self.dismiss(sg)
            return
        self._fill(ev.option_index)

    def action_back(self) -> None:
        self.dismiss(None)


class CycleScreen(ModalScreen[bool]):
    """A list of settings; Enter steps a setting to its next value. Rows are (id, label, values, text of a
    value, get, set); id None is a heading. Dismisses with True on Done, False on Esc."""

    BINDINGS = [Binding("escape", "back", "Cancel")]

    def __init__(self, title: str, help_: str, rows: list[tuple]) -> None:
        super().__init__()
        self.title_text, self.help_, self.rows = title, help_, rows

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(Text.assemble((self.title_text + "\n", "bold"), (self.help_, "dim")), id="modal-title")
            yield OptionList(id="modal-choices")
            yield Static(Text("Enter: next value · Esc: cancel", style="dim"))

    def on_mount(self) -> None:
        self._fill()
        lst = self.query_one("#modal-choices", OptionList)
        lst.highlighted = next(i for i, r in enumerate(self.rows) if r[0])
        lst.focus()

    def _fill(self, keep: int | None = None) -> None:
        lst = self.query_one("#modal-choices", OptionList)
        lst.clear_options()
        for rid, label, _, show, get, _ in self.rows:
            lst.add_option(Option(Text.assemble((f"{label:<34}", "bold"), show(get())), id=rid) if rid
                           else Option(Text(label, style="dim"), disabled=True))
        lst.add_options([None, Option(Text("✓ Done (save)", style="bold green"), id="done")])
        if keep is not None:
            lst.highlighted = keep

    @on(OptionList.OptionSelected, "#modal-choices")
    def _picked(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id == "done":
            self.dismiss(True)
            return
        _, _, values, _, get, set_ = next(r for r in self.rows if r[0] == ev.option.id)
        cur = get()
        set_(values[(values.index(cur) + 1) % len(values)] if cur in values else values[0])
        self._fill(ev.option_index)

    def action_back(self) -> None:
        self.dismiss(False)


class InputScreen(ModalScreen[str | None]):
    """One line of text (a search, a path, a name). validate(text) returns an error or None."""

    BINDINGS = [Binding("escape", "dismiss_none", "Cancel")]

    def __init__(self, title: str, prompt: str = "", value: str = "", placeholder: str = "", validate=None) -> None:
        super().__init__()
        self.title_text, self.prompt, self.value, self.placeholder, self.validate = title, prompt, value, placeholder, validate

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(Text(self.title_text, style="bold"), id="modal-title")
            if self.prompt:
                yield Static(Text(self.prompt, style="dim"))
            yield Input(value=self.value, placeholder=self.placeholder, id="input-line")
            yield Static(id="input-msg")
            yield Static(Text("Enter: OK · Esc: cancel", style="dim"))

    def on_mount(self) -> None:
        self.query_one("#input-line", Input).focus()

    @on(Input.Submitted, "#input-line")
    def _submit(self, ev: Input.Submitted) -> None:
        text = ev.value.strip()
        err = self.validate(text) if self.validate else (None if text else "Type something, or Esc to cancel")
        if err:
            self.query_one("#input-msg", Static).update(Text(err, style="red"))
            return
        self.dismiss(text)

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


def parse_tokens(text: str) -> int | None:
    """'65536', '64k', '64K', '1m' -> tokens."""
    t = text.strip().lower().replace("_", "").replace(",", "")
    mult = 1024 if t.endswith("k") else 1024 * 1024 if t.endswith("m") else 1
    t = t.rstrip("km")
    return int(float(t) * mult) if t.replace(".", "", 1).isdigit() else None


class ParamScreen(ModalScreen[dict | None]):
    """Settings of a model before it becomes a preset: Enter changes (toggle, cycle or type),
    ←/→ step down/up, with a live memory estimate. Returns the env values, or None."""

    BINDINGS = [Binding("escape", "back", "Cancel"),
                Binding("left", "step(-1)", "Less", priority=True),
                Binding("right", "step(1)", "More", priority=True)]

    def __init__(self, title: str, params: list, values: dict[str, str], estimate, why: list[str],
                 defaults: dict[str, str]) -> None:
        super().__init__()
        self.title_text, self.params, self.values, self.estimate = title, params, dict(values), estimate
        self.why, self.defaults = why, dict(defaults)
        self.editing = None

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box", classes="wide"):
            yield Static(Text(self.title_text, style="bold"), id="modal-title")
            yield Static(id="param-est")
            yield OptionList(id="modal-choices")
            yield Input(id="param-input")
            yield Static(id="param-help")
            yield Static(Text("↑/↓ choose · Enter change · ←/→ less/more · Esc cancel", style="dim"))

    def on_mount(self) -> None:
        self.query_one("#param-input", Input).display = False
        self._fill(0)
        self.query_one("#modal-choices", OptionList).focus()

    def _label(self, p) -> Text:
        v = self.values.get(p.env, "")
        if p.kind == "bool":
            shown = ("on", "green") if v == "1" else ("off", "grey62")
        elif p.kind == "context" and v.isdigit():
            shown = (f"{int(v) // 1024}K tokens", "")
        else:
            shown = (v or "engine default", "" if v else "grey62")
        changed = " •" if v != self.defaults.get(p.env, "") else ""
        return Text.assemble((f"{p.label}: ", "bold"), shown, (changed, "yellow"))

    def _fill(self, keep: int | None = None) -> None:
        lst = self.query_one("#modal-choices", OptionList)
        keep = lst.highlighted if keep is None else keep
        lst.clear_options()
        lst.add_options([Option(self._label(p), id=f"p:{p.env}") for p in self.params] + [
            None,
            Option(Text("✓ Save as a preset for this card…", style="bold green"), id="act:save"),
            Option(Text("↺ Back to the safe defaults"), id="act:reset"),
            Option(Text("Cancel"), id="act:cancel")])
        lst.highlighted = min(keep or 0, lst.option_count - 1)
        self._show()

    def _show(self) -> None:
        f = self.estimate(self.values)
        t = Text()
        if f.vram_gib:
            ok = f.comfortable
            t.append(f"~{f.vram_gib:.1f} GiB VRAM", style="bold " + ("green" if ok else "red" if ok is False else ""))
            if f.plan_gib:
                t.append(f" of {f.plan_gib:.1f} GiB planned for this GPU")
            if f.host_gib:
                t.append(f" · {f.host_gib:.1f} GiB host RAM")
            t.append(" (estimate)" if not f.vram_measured else "", style="dim")
            if ok is False:
                t.append("\n⚠ over the plan: lower the context or the slots, or use a smaller KV type", style="red")
        else:
            t.append("memory: no estimate for this model", style="dim")
        for w in self.why:
            t.append(f"\n· {w}", style="dim")
        self.query_one("#param-est", Static).update(t)
        lst = self.query_one("#modal-choices", OptionList)
        opt = lst.highlighted_option if lst.highlighted is not None else None
        p = self._param(opt.id if opt else "")
        help_ = ""
        if p:
            help_ = p.help or ""
            if p.choices:
                help_ += ("  " if help_ else "") + "Choices: " + ", ".join(c or "engine default" for c in p.choices)
            elif p.max:
                help_ += ("  " if help_ else "") + f"Range {p.min}..{p.max}"
            help_ += f"   (env {p.env})"
        self.query_one("#param-help", Static).update(Text(help_, style="dim"))

    def _param(self, oid: str | None):
        env = (oid or "").removeprefix("p:")
        return next((p for p in self.params if oid and oid.startswith("p:") and p.env == env), None)

    @on(OptionList.OptionHighlighted, "#modal-choices")
    def _hl(self, ev) -> None:
        self._show()

    def _set(self, p, v: str) -> None:
        self.values[p.env] = v
        self._fill()

    def _cycle(self, p, step: int) -> None:
        v = self.values.get(p.env, "")
        if p.kind == "bool":
            self._set(p, "0" if v == "1" else "1")
        elif p.choices:
            i = p.choices.index(v) if v in p.choices else -1
            self._set(p, p.choices[(i + step) % len(p.choices)])
        elif p.kind == "context":
            n = int(v) if v.isdigit() else 32768
            n = n * 2 if step > 0 else max(4096, n // 2)
            self._set(p, str(n))
        else:
            n = (int(v) if v.lstrip("-").isdigit() else (p.min or 0)) + step
            if p.max:
                n = max(p.min, min(p.max, n))
            self._set(p, str(n))

    @on(OptionList.OptionSelected, "#modal-choices")
    def _picked(self, ev: OptionList.OptionSelected) -> None:
        oid = ev.option.id or ""
        if oid == "act:save":
            self.dismiss(self.values)
            return
        if oid == "act:reset":
            self.values = dict(self.defaults)
            self._fill()
            return
        if oid == "act:cancel":
            self.dismiss(None)
            return
        p = self._param(oid)
        if not p:
            return
        if p.kind in ("bool",) or p.choices:
            self._cycle(p, 1)
            return
        self.editing = p
        inp = self.query_one("#param-input", Input)
        inp.value = self.values.get(p.env, "")
        inp.placeholder = "tokens: 65536 or 64k" if p.kind == "context" else (f"{p.min}..{p.max}" if p.max else "")
        inp.display = True
        inp.focus()

    @on(Input.Submitted, "#param-input")
    def _typed(self, ev: Input.Submitted) -> None:
        p = self.editing
        if not p:
            return
        raw = ev.value.strip()
        if p.kind == "context":
            n = parse_tokens(raw)
            ok = n is not None and n >= 1024
        elif p.kind == "text":
            n, ok = raw, True
        else:
            n = int(raw) if raw.lstrip("-").isdigit() else None
            ok = n is not None and (not p.max or p.min <= n <= p.max)
        if not ok:
            self.query_one("#param-help", Static).update(Text(f"Not a valid value for {p.label}", style="red"))
            return
        self._close_input()
        self._set(p, str(n))

    def _close_input(self) -> None:
        self.editing = None
        inp = self.query_one("#param-input", Input)
        inp.display = False
        self.query_one("#modal-choices", OptionList).focus()

    def action_step(self, step: int) -> None:
        if self.editing:
            return
        lst = self.query_one("#modal-choices", OptionList)
        opt = lst.highlighted_option if lst.highlighted is not None else None
        p = self._param(opt.id if opt else "")
        if p and p.kind != "text":
            self._cycle(p, step)

    def action_back(self) -> None:
        if self.editing:
            self._close_input()
        else:
            self.dismiss(None)


MODAL_CSS = """
ConfirmScreen, PickScreen, IdleScreen, SafeguardScreen, CycleScreen, InputScreen, ParamScreen { align: center middle; }
#param-est { height: auto; margin-bottom: 1; }
#param-help { height: auto; margin: 1 0; }
#input-msg { height: auto; }
#modal-box { width: 90; max-width: 95%; height: auto; max-height: 90%; padding: 1 2;
             border: thick $primary; background: $surface; }
#modal-box.wide { width: 120; }
#modal-title { margin-bottom: 1; }
#modal-body { height: auto; max-height: 45vh; margin-bottom: 1; }   /* the choices below stay on screen */
#modal-choices { height: auto; border: none; margin-bottom: 1; }
#pick-list { height: auto; max-height: 16; border: none; }
#pick-detail-wrap { height: auto; max-height: 30vh; border-top: solid $primary-darken-3; padding-top: 1; margin: 1 0; }
#idle-box { width: 84; height: auto; padding: 1 2; border: thick $primary; background: $surface; }
#idle-list { height: auto; margin: 1 0; border: none; }
#idle-msg { height: auto; }
#log-bar { height: 1; background: $boost; }
"""
