"""Model profiles view: start and stop, and every profile for this GPU with its own menu.

Curated profiles you changed are tagged "customized"; ones you made are "yours". The logic is in profiles.py.
"""
from __future__ import annotations

import os
import shlex
import shutil
import tomllib

from rich.text import Text
from textual.widgets.option_list import Option

from . import describe, memmap, profiles
from . import models as mdl
from . import modelsetup as ms
from . import safeguards as sg
from .background import background
from .config import DATA_DIR, Engine, Preset, quant_label
from .engines_ui import SUPPORT_STYLE, EngineInfo
from .screens import ConfirmScreen, InputScreen, ParamScreen, PickScreen, SideScreen
from .views import MenuPane

WIDTH = 50                  # characters of a menu row


def fit(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def tag(p: Preset) -> tuple[str, str]:
    """(text, style) saying where a profile comes from; curated ones have no tag."""
    if p.base:
        return "customized", "bold yellow"
    if p.ai_tuned:
        return "AI-tuned", "bold magenta"
    return ("yours", "cyan") if p.origin == "custom" else ("", "")


class ProfilesMixin:
    """Part of LocalAIApp: #server-menu and #server-detail."""

    def _purpose(self, p: Preset) -> str:
        """The profile's name without its model, which the list already shows as the heading."""
        eng = self.ctx.engines[p.engine]
        m = eng.models.get(p.model)
        name = p.variant or p.id
        return name.removeprefix(m.base_model).lstrip(" ·") or name if m else name

    def short_name(self, p: Preset) -> str:
        m = self.ctx.engines[p.engine].models.get(p.model) if p.engine in self.ctx.engines else None
        return f"{m.base_model if m else p.model} · {self._purpose(p)}"

    def _downloaded(self, eng: Engine, mid: str) -> bool:
        info = self.engine_info.get(eng.id, EngineInfo())
        m = eng.models.get(mid)
        return bool(m and (info.models.get(mid) or mdl.status(m, self.ctx.cfg.models_dir)).present)

    # ---------------------------------------------------------------- menu --
    def profiles_view(self) -> MenuPane:
        return MenuPane("server", "server", 56, key=self.profiles_key, build=self.build_profiles_menu, detail=self.profile_detail,
                        act=self.profiles_action, start=lambda: f"preset:{self.selected.id}" if self.selected else "")

    def _ready_models(self) -> dict:
        return {(e.id, p.model): self._downloaded(e, p.model) for e, _, p in self.ctx.presets()} if self.engine_info else {}

    def profiles_key(self) -> tuple:
        st, sel = self.manager.state, self.selected
        return (self.ctx.gpu.id if self.ctx.gpu else None, sel.id if sel else None, st.phase, st.owned,
                st.preset.id if st.preset else None, tuple((p.id, p.name, p.origin) for _, _, p in self.ctx.presets()),
                tuple((e, bool(i.version)) for e, i in self.engine_info.items()), tuple(self._ready_models().items()))

    def build_profiles_menu(self) -> list:
        st = self.manager.state
        return self._run_options(st) + self._profile_options(self.ctx.presets(), st, self._ready_models())

    def profiles_action(self, oid: str) -> None:
        if oid.startswith("preset:"):
            self.profile_menu(oid.split(":", 1)[1])
        elif oid == "act:start" and self.manager.state.phase == "unloaded":
            self.load_now()
        elif oid == "act:unload":
            self.unload_model("unloaded from the menu")
        else:
            {"act:start": self.start_selected, "act:stop": self.stop_server, "act:restart": self.restart_server}[oid]()

    def _run_options(self, st) -> list:
        """Only the actions that apply now."""
        sel, opts = self.selected, []
        running = st.phase in ("starting", "ready", "external", "stopping")
        row = lambda icon, label, p, style: Text.assemble((f"{icon}  {label}  ", style), fit(self.short_name(p), WIDTH - len(label) - 6) if p else "")
        if st.phase == "unloaded":
            opts.append(Option(row("▶", "Load now", st.preset, "bold green"), id="act:start"))
        elif not running:
            opts.append(Option(row("▶", "Start", sel, "bold green"), id="act:start", disabled=not sel))
        if running and st.preset and sel and st.preset.id != sel.id:
            opts.append(Option(row("↻", "Switch to", sel, "bold"), id="act:restart"))
        if running or st.phase == "unloaded":
            opts.append(Option(row("■", "Stop", st.preset, "bold red"), id="act:stop"))
        if st.phase == "ready" and st.owned:
            opts.append(Option(Text.assemble(("⏏  Unload  ", "bold"), ("the next request loads it again", "dim")), id="act:unload"))
        return opts

    def _profile_options(self, presets, st, ready: dict) -> list:
        """Profiles under their model, downloaded models first."""
        groups: dict[tuple, list[Preset]] = {}
        for eng, _, p in presets:
            groups.setdefault((eng.id, p.model), []).append(p)
        opts: list = []
        for have in (True, False):
            some = [(k, ps) for k, ps in groups.items() if ready.get(k, True) is have]
            if some and not have:
                opts += [None, Option(Text("Not downloaded", style="bold yellow"), disabled=True)]
            for (eid, mid), ps in some:
                eng = self.ctx.engines[eid]
                m = eng.models.get(mid)
                head = Text(fit(f"{m.base_model} · {quant_label(m)}" if m else mid, WIDTH - len(eng.name) - 2),
                            style="bold" if have else "dim")
                head.append(f"  {eng.name}", style="dim")
                info = self.engine_info.get(eid, EngineInfo())
                if info.checked and not info.version:
                    head.append("  not installed", style="red")
                sup = eng.support_for(self.ctx.gpu).status
                if sup != "supported":
                    head.append(f"  {sup}", style="yellow")
                opts += [None] if have else []
                opts.append(Option(head, disabled=True))
                opts += [self._profile_row(p, st, have) for p in ps]
        if not presets:
            opts.append(Option(Text("No profiles for this GPU yet: make one in Model setup", style="yellow"), disabled=True))
        return opts

    def _profile_row(self, p: Preset, st, have: bool) -> Option:
        live = st.preset and st.preset.id == p.id and st.phase in ("starting", "ready", "unloaded")
        mark = "▶" if live else "●" if self.selected and p.id == self.selected.id else "○"
        ctx = f"{p.context // 1024}K" if p.context else ""
        row = Text(f" {mark} {fit(self._purpose(p), 22):<22} {ctx:>5} {p.slots:>2} slot{'s' if p.slots > 1 else ' '}",
                   style="bold green" if live else "" if have else "dim")
        text, style = tag(p)
        row.append(f"  {text}", style=style)
        return Option(row, id=f"preset:{p.id}")

    # -------------------------------------------------------------- detail --
    def profile_detail(self, oid: str | None) -> Text:
        st, p = self.manager.state, self.selected
        if oid and oid.startswith("preset:"):
            found = self.ctx.find_preset(oid.split(":", 1)[1])
            p = found[2] if found else p
        elif oid in ("act:stop", "act:unload") and st.preset or st.phase == "unloaded" and oid == "act:start":
            p = st.preset
        t = Text()
        if p:
            self._preset_detail(t, p)
        else:
            t.append("Pick a profile.", style="dim")
        return t

    def _preset_detail(self, t: Text, p: Preset) -> None:
        eng, gpu = self.ctx.engines[p.engine], self.ctx.gpu
        f = describe.facts(eng, p, gpu, self.ctx.cfg.models_dir)
        pad = "\n" + " " * 13
        t.append(f"{p.name}\n", style="bold")
        t.append(f"{p.variant}", style="bold cyan")
        text, style = tag(p)
        t.append(f"  {text}", style=style)
        if self.selected and p.id == self.selected.id:
            t.append("  ● selected", style="green")
        t.append("\nEnter: start, customize, copy…\n", style="dim")
        if f.notes:
            t.append(f"\n{f.notes}\n")

        def row(label: str) -> None:
            t.append(f"\n{label:<13}", style="bold")
        if p.base:
            row("Customized")
            t.append(pad.join(profiles.changes(p)) or "same settings as the curated profile", style="yellow")
        if p.ai_tuned:
            tu = p.tuning
            row("AI-tuned")
            t.append(f"by {tu.get('agent', '?')} on {tu.get('at', '?')}", style="magenta")
            t.append(f"{pad}trial {tu.get('trial', '?')}; from {tu.get('base_preset', '?')}: {tu.get('changes', '')}", style="dim")
            if tu.get("edited"):
                t.append(f"{pad}settings changed by hand on {tu['edited']}: no longer as measured", style="yellow")
        row("Capabilities")
        t.append_text(Text(pad).join(Text(("✓ " if ok else "✗ ") + cap, style="green" if ok else "dim")
                                     for cap, ok in describe.capability_list(f)))
        row("Context")
        t.append(describe.context_text(f))
        row("Memory")
        if f.adaptive:
            t.append(f"adapts to the card: at least ~{f.vram_gib:.0f} GiB VRAM")
        elif f.vram_gib:
            t.append(f"~{f.vram_gib:.1f} GiB VRAM ({'measured' if f.vram_measured else 'estimated'})"
                     + (f" of {f.plan_gib:.1f} planned" if f.plan_gib else ""))
        else:
            t.append("VRAM not measured", style="dim")
        if f.host_gib:
            t.append(f"{pad}{f.host_gib:.1f} GiB host RAM")
        if f.offload_note:
            t.append(f"{pad}{f.offload_note}", style="yellow")
        if f.comfortable is True:
            t.append(f"{pad}✓ fits comfortably", style="green")
        elif f.comfortable is False:
            t.append(f"{pad}⚠ above the comfortable plan: little VRAM to spare", style="yellow")
        if f.decode_tps or f.prefill_tps:
            row("Speed")
            t.append(" · ".join(x for x in (f"~{f.decode_tps:.0f} tok/s decode" if f.decode_tps else "",
                                             f"~{f.prefill_tps:,.0f} tok/s prefill" if f.prefill_tps else "") if x) + " (measured)")
        row("Weights")
        t.append(pad.join(o.removeprefix("https://") for o in f.origins) if f.origins else "—")
        if f.model:
            s = mdl.status(f.model, self.ctx.cfg.models_dir)
            t.append(pad + (f"✓ {s.note}" if s.present else "✖ not downloaded: Enter → Download"), style="green" if s.present else "red")
        row("Engine")
        sup = eng.support_for(gpu)
        slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
        t.append(f"{eng.name} ")
        t.append(slabel, style=sstyle)
        info = self.manager.engine_paths(eng, p)
        t.append(f" on {gpu.name if gpu else 'no GPU'}" + (f" · port {info['PORT']}" if info.get("PORT") else ""), style="dim")
        if err := self.preflight(eng, p):
            t.append(f"{pad}✖ {err}", style="red")
        own = {**sg.own(self.settings, p.engine), **sg.own(self.settings, sg.scope_of(p))}
        if own:
            row("Safeguards")
            t.append(pad.join(sg.summary(own).split(" · ")), style="green")
        row("Provider")
        if url := self._bench_provider_url():
            t.append(url, style="bold")
            t.append(f"{pad}model \"{self._provider_id(p)}\"")
        else:
            t.append("off: clients use the engine port directly", style="dim")
        t.append(f"\n\nEngine settings  {' '.join(f'{k}={v}' for k, v in p.env.items())}\n", style="dim")
        t.append(f"Headless  ik-local-ai-cli --headless --preset {p.id}\n", style="dim")

    # ----------------------------------------------------- a profile's menu --
    def select_profile(self, p: Preset, say: bool = True) -> None:
        self._remember(p)
        if say:
            self.notify(f"Selected: {p.name}")
        self.tick()

    def profile_menu(self, pid: str) -> None:
        found = self.ctx.find_preset(pid)
        if not found:
            return
        eng, prof, p = found
        st = self.manager.state
        live = bool(st.preset and st.preset.id == pid)
        busy = st.phase in ("starting", "ready", "external", "stopping")
        have = self._downloaded(eng, p.model)
        items: list = []
        if not have:
            items.append(("download", Text("⇣  Download the model", style="bold green"), False))
        elif live and busy:
            items.append(("start", Text("↻  Restart", style="bold green"), False))
        else:
            items.append(("start", Text("▶  Stop the running model and start this" if busy else "▶  Start", style="bold green"), False))
        if not (self.selected and self.selected.id == pid):
            items.append(("select", Text("●  Select, without starting"), False))
        items.append(("memory", Text("▤  Memory map"), False))
        items += [(None, Text(""), True), ("fields", Text("✎  Customize…"), False), ("text", Text("≡  Edit as text…"), False),
                  ("copy", Text("⧉  Copy to a new profile…"), False), ("limits", Text("◈  Safeguards for this model…"), False)]
        if p.base:
            items.append(("reset", Text("↺  Back to the curated profile…", style="yellow"), False))
        elif p.origin == "custom":
            items.append(("reset", Text("✖  Delete this profile…", style="red"), False))
        if prof.custom_file.exists():
            items.append(("file", Text(f"≡  Open the whole file with your {eng.name} profiles…", style="dim"), False))
        help_ = {
            "download": "Downloads the model's files. Follow it in Downloads.",
            "start": "Loads the model with this profile. It stops when you quit.",
            "select": "Makes it the profile that Start uses, and that answers requests without a model name.",
            "memory": "Which layers and parts are in VRAM, in host RAM or only on disk, and how much other context lengths need.",
            "fields": "Change the common settings from a list, with a live memory estimate. A curated profile isn't changed "
                      "itself: your version replaces it in the list, tagged customized, and you can go back at any time.",
            "text": f"Opens this profile's text in {self._editor()[0]}, ready to edit, with the settings it doesn't use as comments. "
                    "Checked before it is saved.",
            "copy": "A new profile with the same settings under another name. This one stays as it is.",
            "limits": "Memory to keep free and reply checks for this model only (all its profiles). Also in Safeguards → Exceptions.",
            "reset": "Removes your changes; the curated profile takes its place again." if p.base else "Removes this profile. The model's files stay.",
            "file": f"{prof.custom_file}\nAll your profiles for this engine and card in one text file.",
        }

        def picked(r: str | None) -> None:
            if r == "download":
                self._model_action(eng, eng.models[p.model], "download")
            elif r == "start":
                self.select_profile(p, say=False)
                self.restart_server() if busy else self.start_selected()
            elif r == "select":
                self.select_profile(p)
            elif r == "memory":
                self.memory_map(eng, p)
            elif r == "fields":
                self.customize_profile(eng, p)
            elif r == "text":
                self.edit_profile_text(pid)
            elif r == "copy":
                self.push_screen(InputScreen("Copy to a new profile", "What it is for, e.g. Long context", value=f"{self._purpose(p)} 2"),
                                 lambda name: name and self._profile_try(lambda: profiles.copy(self.ctx, pid, name)))
            elif r == "limits":
                self.edit_exception(sg.scope_of(p))
            elif r == "reset":
                self._reset_profile(p)
            elif r == "file":
                self.run_in_terminal(f"Editing {prof.custom_file.name}", [[*self._editor(), str(prof.custom_file)]], pause=False,
                                     after=lambda: self._profiles_file_saved(prof.custom_file))
        self.push_screen(PickScreen(p.name, items, lambda r: Text(help_[r])), picked)

    @background
    def memory_map(self, eng: Engine, p: Preset) -> None:
        """Reads the headers of the model's files, so not on the UI thread."""
        maps = {p.context: memmap.build(self.ctx, eng, p)}
        maps |= {c.context: memmap.build(self.ctx, eng, p, c.context) for c in maps[p.context].contexts if c.context != p.context}

        def row(c: int) -> Text:
            t = Text(f"{memmap.ctx_label(c):>5}", style="bold" if c == p.context else "")
            return t.append(f"  {maps[c].vram_gib:5.1f} GiB" if maps[c].vram_gib else "", style="dim")
        items = [(str(c), row(c), False) for c in sorted(maps)]
        self._on_ui(self.push_screen, SideScreen(f"Memory map · {self._purpose(p)}", items, lambda c: memmap.render(maps[int(c)], 64),
                                                 hint="↑/↓ context length · PgUp/PgDn scroll · Esc back", start=str(p.context)))

    # ------------------------------------------------------------- editing --
    def customize_profile(self, eng: Engine, p: Preset) -> None:
        if p.model not in eng.models:
            self.notify(f"The model '{p.model}' isn't available: edit the profile as text", severity="warning")
            return
        ps, values = profiles.fields(self.ctx, eng, p)
        base = profiles.fields(self.ctx, eng, p.base)[1] if p.base else values
        base = {x.env: base.get(x.env, "") for x in ps}
        m = eng.models[p.model]
        why = ["• = different from the curated profile"] if p.base or p.origin == "default" else []
        self.push_screen(ParamScreen(
            f"Customize {p.name}", ps, values,
            lambda v: ms.estimate(self.ctx, eng, m, profiles.env_of(self.ctx, eng, p, v)), why, base,
            save="✓ Save", reset="↺ Back to the curated values" if p.base or p.origin == "default" else "↺ Undo my changes here"),
            lambda v: v is not None and self._profile_try(lambda: self._save_fields(eng, p, v, values)))

    def _save_fields(self, eng: Engine, p: Preset, v: dict, before: dict) -> str | None:
        if v == before:
            return None
        env = profiles.env_of(self.ctx, eng, p, v)
        if p.base and env == p.base.env and v[profiles.NAME] == p.base.variant and p.description == p.base.description:
            profiles.reset(self.ctx, p.id)               # everything is back as curated: no copy to keep
            return p.id
        return profiles.save_fields(self.ctx, p.id, env, v[profiles.NAME])

    def _editor(self) -> list[str]:
        return shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("nano" if shutil.which("nano") else "vi"))

    def edit_profile_text(self, pid: str, text: str = "") -> None:
        f = DATA_DIR / "edit" / f"{pid}.toml"
        f.parent.mkdir(parents=True, exist_ok=True)
        start = text or (f"# {pid}: change it, save and close the editor. Leave it as it is to cancel.\n"
                         "# Lines with # are off. Another id saves it as a new profile.\n\n" + profiles.snippet(self.ctx, pid))
        f.write_text(start)

        def after() -> None:
            now = f.read_text()
            f.unlink(missing_ok=True)
            if now == start and not text:
                self.notify("Nothing changed")
                return
            self._profile_try(lambda: profiles.save_text(self.ctx, pid, now), retry=lambda: self.edit_profile_text(pid, now))
        self.run_in_terminal(f"Editing {pid}", [[*self._editor(), str(f)]], pause=False, after=after, quiet=True)

    def _profile_try(self, fn, retry=None) -> None:
        """Run an edit and show its result; `retry` reopens the editor with the rejected text."""
        try:
            pid = fn()
        except (profiles.ProfileError, OSError) as exc:
            if retry:
                self.push_screen(ConfirmScreen("Not saved", f"{exc}\n", [("again", "Edit again", "bold green"),
                                                                         ("drop", "Discard my changes", "red")]),
                                 lambda r: r == "again" and retry())
            else:
                self.notify(f"Not saved: {exc}", severity="error", timeout=12)
            return
        if pid:
            self._profile_saved(pid)

    def _profile_saved(self, pid: str) -> None:
        self.reload_context()
        found = self.ctx.find_preset(pid)
        p = found[2] if found else None
        self.notify(f"Saved: {p.name}" + (f" ({tag(p)[0]})" if tag(p)[0] else "") if p else "Profile deleted")
        st = self.manager.state
        if p and st.preset and st.preset.id == pid and st.owned:
            if st.phase == "unloaded":
                st.preset = p
            elif st.phase in ("starting", "ready") and st.preset.env != p.env:
                st.edited = p                            # an automatic reload takes the new settings

                def picked(r: str | None) -> None:
                    if r == "now":
                        self.select_profile(p, say=False)
                        self.restart_server()
                self.push_screen(ConfirmScreen("Restart with the new settings?", "The model is running with the old ones.",
                                               [("now", "Restart now", "bold green"), ("later", "Later", "")]), picked)
        self.tick()

    def _reset_profile(self, p: Preset) -> None:
        st = self.manager.state
        if not p.base and st.preset and st.preset.id == p.id and st.phase in ("starting", "ready", "unloaded"):
            self.notify("That profile is in use; stop the model first", severity="error")
            return
        body = ("Your changes go away:\n  " + "\n  ".join(profiles.changes(p) or ["none"]) if p.base else
                f"{p.name}\n\nThe model's files stay.")
        self.push_screen(ConfirmScreen("Back to the curated profile?" if p.base else "Delete this profile?", body + "\n",
                                       [("cancel", "Cancel", "bold"), ("go", "Discard my changes" if p.base else "Delete", "red")]),
                         lambda r: r == "go" and self._profile_try(lambda: (profiles.reset(self.ctx, p.id), p.id)[1]))

    def _profiles_file_saved(self, f) -> None:
        try:
            tomllib.loads(f.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            self.notify(f"{f.name} has an error, its profiles are ignored: {exc}", severity="error", timeout=15)
        self.reload_context()
