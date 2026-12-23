"""Safeguards view: memory to keep free, broken replies, and exceptions for one engine or model."""
from __future__ import annotations

from rich.text import Text
from textual.widgets.option_list import Option

from . import headroom as hr
from . import safeguards as sg
from .config import Preset
from .screens import CycleScreen, InputScreen, PickScreen


class SafeguardsMixin:
    """Part of LocalAIApp: #sg-menu and #sg-detail."""

    # ------------------------------------------------------------ applying --
    def _limits(self, preset: Preset | None) -> sg.Limits:
        return sg.limits(self.settings, self.ctx, preset)

    def _guard_check(self, preset: Preset) -> str | None:
        """ServerManager.guard: the reason to refuse a load, with Enforce the limits on."""
        lim = self._limits(preset)
        if lim.enforce and preset.id in self._sg_blocked:
            return (f"safeguard: {preset.name} ran short of memory when it last ran ({self._sg_blocked[preset.id]}). "
                    "Change a safeguard to allow it again.")
        return sg.refusal(lim, self.manager.advise(preset) if lim.enforce else None)

    def _check_safeguards(self) -> None:
        snap, st = self.stats.snap, self.manager.state
        msg = self.watchdog.feed(self._limits(st.preset), snap.ram_used_gib, snap.ram_total_gib,
                                 snap.vram_used_gib, snap.vram_total_gib)
        if not msg:
            return
        if st.owned and st.preset and st.phase in ("starting", "ready"):
            self._sg_blocked[st.preset.id] = msg      # its next load would run short again
        if st.owned and st.phase == "starting":
            self.notify(f"Safeguard: {msg}. Stopped loading {st.preset.name if st.preset else 'the model'}.",
                        severity="error", timeout=20)
            self._stop_then()
        elif st.owned and st.phase == "ready":
            self.notify(f"Safeguard: {msg}. Unloading the model.", severity="error", timeout=20)
            self.unload_model(f"safeguard: {msg}")
        else:
            self.notify(f"Safeguard: {msg} (no model started by this UI to unload)", severity="warning", timeout=15)

    # ---------------------------------------------------------------- menu --
    def _scope_name(self, scope: str) -> str:
        eid, _, mid = scope.partition("/")
        eng = self.ctx.engines.get(eid)
        if not mid:
            return eng.name if eng else eid
        return eng.models[mid].name if eng and mid in eng.models else f"{mid} (removed)"

    def safeguards_menu_key(self) -> tuple:
        return repr(self.settings.guards), len(self.ctx.engines)

    def build_safeguards_menu(self) -> list:
        now = sg.effective(self.settings, self.ctx, "")
        opts: list = []
        for group, title in sg.GROUPS.items():
            opts += [None] if opts else []
            opts.append(Option(Text(f"{title} · all models", style="bold"), disabled=True))
            for s in sg.SETTINGS:
                if s.group == group:
                    v = now[s.key][0]
                    idle = s.key == "sustain_s" and not now["enforce"][0]
                    style = "dim" if idle or v is False or v == 0 else "green" if v != s.default else ""
                    opts.append(Option(Text.assemble(f"  {s.label:<26}", (s.show(v), style)), id=f"sg:{s.key}"))
        opts += [None, Option(Text("Exceptions · one engine or model", style="bold"), disabled=True)]
        for scope in sg.exceptions(self.settings):
            n = len(sg.own(self.settings, scope))
            opts.append(Option(Text.assemble(f"  {self._scope_name(scope)[:34]}  ", (f"{n} own value{'s' if n > 1 else ''}", "green")),
                               id=f"sgx:{scope}"))
        opts.append(Option(Text("  ✚ Add an exception…"), id="sg:add"))
        return opts

    def safeguards_detail(self, oid: str | None) -> Text:
        t = Text()
        if oid and oid.startswith("sgx:"):
            scope = oid[4:]
            t.append(f"{self._scope_name(scope)}\n\n", style="bold")
            self._scope_table(t, scope)
            t.append("\nEnter: change or remove the exception.", style="dim")
        elif oid == "sg:add":
            t.append("Exceptions\n\n", style="bold")
            t.append("Values for one engine or one model. They win over the values for all models, setting by setting; "
                     "what you don't set keeps following them.\n\nOrder: all models, then the engine, then the model.")
        elif oid and oid.startswith("sg:"):
            s = sg.BY_KEY[oid[3:]]
            v, where = sg.effective(self.settings, self.ctx, "")[s.key]
            t.append(f"{s.label}  ", style="bold")
            t.append(s.show(v) + ("  (default)" if where == "default" else "") + "\n\n", style="green")
            t.append(s.help + "\n")
            others = [x for x in sg.exceptions(self.settings) if s.key in sg.own(self.settings, x)]
            for x in others:
                t.append(f"\n{self._scope_name(x)}: {s.show(sg.own(self.settings, x)[s.key])}", style="green")
            if s.key == "sustain_s":
                self._low_marks(t)
            if s.group == sg.MEMORY:
                self._memory_now(t)
            t.append("\n\nEnter " + ("switches it." if s.kind == "onoff" else "changes it.") + " Saved at once.", style="dim")
        return t

    def _low_marks(self, t: Text) -> None:
        lim = self._limits(None)
        t.append("\n\nToo low is\n", style="bold")
        if not lim.enforce:
            t.append("  not used: Enforce the limits is off\n", style="yellow")
        for label, low in sg.low_marks(lim).items():
            t.append(f"  {label:<5} " + (f"less than {low:.3g} GiB free" if low else "never: Keep " + label + " free is off") + "\n",
                     style="" if lim.enforce else "dim")

    def _memory_now(self, t: Text) -> None:
        snap = self.stats.snap
        t.append("\n\nNow\n", style="bold")
        if snap.vram_used_gib is not None and snap.vram_total_gib:
            t.append(f"  VRAM  {max(0, snap.vram_total_gib - snap.vram_used_gib):5.1f} of {snap.vram_total_gib:.0f} GiB free\n")
        else:
            t.append("  VRAM  in use: not readable here, so only loads are checked\n", style="yellow")
        avail, total = hr.mem_gib()
        t.append(f"  RAM   {avail:5.1f} of {total:.0f} GiB available")

    def _scope_table(self, t: Text, scope: str) -> None:
        mine = sg.own(self.settings, scope)
        for k, (v, where) in sg.effective(self.settings, self.ctx, scope).items():
            s = sg.BY_KEY[k]
            t.append(f"{s.label:<26}")
            t.append(s.show(v) + "\n" if k in mine else f"{s.show(v)}\n" if where == "default" else f"{s.show(v)}  (from {where})\n", style="bold green" if k in mine else "dim")

    # ------------------------------------------------------------- actions --
    def safeguards_action(self, oid: str) -> None:
        if oid == "sg:add":
            self.add_exception()
        elif oid.startswith("sgx:"):
            self.edit_exception(oid[4:])
        else:
            self._change_safeguard(sg.BY_KEY[oid[3:]])

    def _set_safeguards(self, scope: str, values: dict, said: str) -> None:
        sg.save(self.settings, scope, values)
        self._sg_blocked.clear()
        self._save_setting(said)

    def _change_safeguard(self, s: sg.Setting) -> None:
        cur = sg.effective(self.settings, self.ctx, "")[s.key][0]

        def put(v) -> None:
            mine = sg.own(self.settings, "") | {s.key: v}
            self._set_safeguards("", {k: x for k, x in mine.items() if x != sg.DEFAULTS[k]}, f"{s.label}: {s.show(v)}")
        if s.kind == "onoff":
            put(not cur)
            return

        def typed() -> None:
            def check(text: str) -> str | None:
                try:
                    s.parse(text)
                except ValueError as exc:
                    return str(exc)
                return None
            self.push_screen(InputScreen(s.label, "GiB, auto or off" if s.kind == "gib" else {"min": "Minutes, or off", "s": "Seconds"}[s.kind],
                                         value="" if cur == sg.AUTO else str(cur), validate=check),
                             lambda x: x and put(s.parse(x)))
        values = list(s.choices) + ([cur] if cur not in s.choices else [])
        items = [(str(i), Text.assemble("● " if v == cur else "○ ", s.show(v), ("  (default)" if v == s.default else "", "dim")), False)
                 for i, v in enumerate(values)] + [("other", Text("✎ Another value…"), False)]
        self.push_screen(PickScreen(s.label, items, lambda _: Text(s.help), start=str(values.index(cur))),
                         lambda r: r and (typed() if r == "other" else put(values[int(r)])))

    def add_exception(self) -> None:
        items: list = [(None, Text("Engines", style="bold"), True)]
        items += [(e.id, Text(f"  {e.name}"), False) for e in self.ctx.engines.values() if not e.scaffold]
        items += [(None, Text("Models with a profile for this GPU", style="bold"), True)]
        for scope in dict.fromkeys(sg.scope_of(p) for _, _, p in self.ctx.presets()):
            items.append((scope, Text(f"  {self._scope_name(scope)}"), False))

        def detail(scope: str) -> Text:
            t = Text()
            self._scope_table(t, scope)
            return t
        self.push_screen(PickScreen("Exception for…", items, detail), lambda s: s and self.edit_exception(s))

    def edit_exception(self, scope: str) -> None:
        base = sg.effective(self.settings, self.ctx, scope, without_own=True)
        mine = sg.own(self.settings, scope)

        def put(k: str, v) -> None:
            mine.pop(k, None)
            if v is not None:
                mine[k] = v

        def row(s: sg.Setting) -> tuple:
            values = [None, *s.choices, *([mine[s.key]] if s.key in mine and mine[s.key] not in s.choices else [])]
            return (s.key, "  " + s.label, values,
                    lambda v: Text(s.show(base[s.key][0]) + ("" if base[s.key][1] == "default" else f"  (from {base[s.key][1]})"), style="dim") if v is None
                    else Text(s.show(v), style="bold green"),
                    lambda: mine.get(s.key), lambda v: put(s.key, v))
        rows = []
        for group, title in sg.GROUPS.items():
            rows += [(None, title, None, None, None, None), *(row(s) for s in sg.SETTINGS if s.group == group)]
        self.push_screen(CycleScreen(f"Safeguards for {self._scope_name(scope)}",
                                     "Grey values follow the more general setting, also when it changes later. Set every value "
                                     "back to grey to remove the exception.", rows),
                         lambda ok: ok and self._set_safeguards(
                             scope, mine, f"{self._scope_name(scope)}: {sg.summary(mine) or 'no exception'}"))
