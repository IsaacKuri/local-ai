"""Engine settings view: idle unload, GPU, versions of the app; per engine install, update, rollback, dependencies.

Mixed into the App (needs self.ctx, self.manager, self.jobs, self.notify, ...).
Every action that installs, builds or starts something on a GPU the engine
does not list as "supported" asks for confirmation first.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from dataclasses import dataclass, field

from rich.text import Text
from textual import work

from . import models as mdl
from . import selfupdate as su
from . import updates
from . import builds, patches
from . import safeguards as sg
from .background import background
from .updates import EngineState
from .config import EXPERIMENTAL, SUPPORTED, DepSpec, Engine, PatchSpec, platform_label
from .idle import fmt_minutes
from .storage import human
from .views import MenuPane
from .screens import ConfirmScreen, PickScreen

SUPPORT_STYLE = {SUPPORTED: ("✓ supported", "green"), EXPERIMENTAL: ("⚠ experimental", "yellow"),
                 "unsupported": ("✖ unsupported", "red")}


@dataclass
class EngineInfo:
    version: str | None = None
    deps: list[tuple[DepSpec, bool, str]] = field(default_factory=list)
    models: dict[str, mdl.ModelStatus] = field(default_factory=dict)
    releases: list[updates.Release] | None = None
    rel_error: str = ""
    updates: list[updates.Release] = field(default_factory=list)
    state: EngineState = field(default_factory=EngineState)
    other_gpu: str | None = None
    checked: float = 0.0
    unpatched: list[PatchSpec] = field(default_factory=list)   # optimizations the active build lacks

    @property
    def deps_ok(self) -> int:
        return sum(1 for _, ok, _ in self.deps if ok)


class EnginesMixin:
    _engines_run = _engines_shown = 0          # the last check started, the newest one shown

    # ------------------------------------------------------------ refresh --
    def refresh_engines(self, releases: bool = True, force: bool = False) -> None:
        self._engines_run += 1
        self._engines_worker(self._engines_run, releases, force)

    @background
    def _engines_worker(self, run: int, releases: bool, force: bool) -> None:
        out: dict[str, EngineInfo] = {}
        for eng in self.ctx.engines.values():
            info = EngineInfo(state=updates.load_state(eng), checked=time.time())
            if not eng.scaffold:
                info.version = updates.installed_version(self.ctx, eng)
                info.other_gpu = updates.built_for_other_gpu(self.ctx, eng)
                info.unpatched = patches.missing(self.ctx, eng) if info.version else []
                for d in eng.deps_for(self.ctx.gpu):
                    try:
                        r = eng.run(["check", d.id], self.ctx.env_for(eng), timeout=30, helper=eng.deps_helper)
                        info.deps.append((d, r.returncode == 0, (r.stdout or r.stderr).strip().splitlines()[-1:][0]
                                          if (r.stdout or r.stderr).strip() else ""))
                    except Exception as exc:
                        info.deps.append((d, False, f"check failed: {exc}"))
                for m in eng.models.values():
                    info.models[m.id] = mdl.status(m, self.ctx.cfg.models_dir)
            if releases and eng.github:
                try:
                    info.releases = updates.fetch_releases(eng, force=force)
                except RuntimeError as exc:
                    info.rel_error = str(exc)
            out[eng.id] = info
        self._on_ui(self._engines_refreshed, run, out)

    def _engines_refreshed(self, run: int, out: dict[str, EngineInfo]) -> None:
        # Checks overlap: a slow one started before an install must not bring back the old version, but the
        # releases it fetched still count.
        late = run < self._engines_shown
        self._engines_shown = max(run, self._engines_shown)
        for eid, new in out.items():
            old = self.engine_info.get(eid)
            if late and old:
                if new.releases:
                    old.releases, old.rel_error = new.releases, new.rel_error
                new = old
            elif old and not new.releases:
                new.releases, new.rel_error = old.releases, new.rel_error or old.rel_error
            new.updates = updates.updates_available(new.releases, new.version) if new.releases else []
            self.engine_info[eid] = new
        self.rebuild_menus()
        ups = [f"{e} {i.updates[0].tag}" for e, i in out.items() if i.updates and i.version]
        if ups and not self._told_updates:
            self._told_updates = True
            self.notify("Engine updates available: " + ", ".join(ups) + " (Engine settings)", timeout=10)
        self.tick()

    # ---------------------------------------------------------- the menu --
    def engines_view(self) -> MenuPane:
        return MenuPane("engines", "engines", 54, key=self.engines_key, build=self.build_engines_menu, detail=self.engine_detail,
                        act=self.engine_action, rescan=lambda: self.refresh_engines(releases=False))

    def engines_key(self) -> tuple:
        return (tuple((e, i.version, len(i.updates), i.deps_ok, i.checked, sum(1 for s in i.models.values() if s.present))
                      for e, i in self.engine_info.items()),
                tuple((j.id, j.status, int((j.progress or 0) * 100)) for j in self.jobs.jobs[-5:]),
                self.ctx.gpu.id if self.ctx.gpu else None, self.settings.idle_unload_minutes)

    def build_engines_menu(self) -> list:
        """What concerns the whole app, then one row per engine; Enter on an engine lists its actions."""
        from textual.widgets.option_list import Option
        restart = getattr(self, "cli_restart_needed", "")
        row = lambda label, value, style="": Text.assemble(f"  {label:<20}", (value, style))
        opts: list = [
            Option(Text("App", style="bold"), disabled=True),
            Option(row("Unload when idle", fmt_minutes(self.settings.idle_unload_minutes)), id="eng-act:idle"),
            Option(row("GPU", self.ctx.gpu.name if self.ctx.gpu else "none"), id="eng-act:gpus"),
            Option(row("Version", f"restart to run {restart}" if restart else su.code_version(), "bold yellow" if restart else ""), id="eng-act:self"),
            Option(Text("  Check for updates now"), id="eng-act:check"),
            Option(Text("  Export settings…"), id="setup:export"), Option(Text("  Import settings…"), id="setup:import"),
            None, Option(Text("Engines", style="bold"), disabled=True)]
        for eng in self.ctx.engines.values():
            info = self.engine_info.get(eng.id, EngineInfo())
            t = Text.assemble(f"  {eng.name:<14}")
            sup = eng.support_for(self.ctx.gpu).status
            busy = self.jobs.active(eng.id)
            if eng.scaffold:
                t.append("planned", style="dim")
            elif busy:
                pct = f" {busy[0].progress * 100:.0f}%" if busy[0].progress is not None else ""
                t.append(f"{busy[0].title[:18]}{pct}", style="yellow")
            elif not info.checked:
                t.append("checking…", style="dim")
            elif not info.version:
                t.append("not installed", style="dim")
            else:
                t.append(info.version[:14])
                if info.updates:
                    t.append(f"  ↑ {info.updates[0].tag[:12]}", style="bold green")
            if info.checked and info.deps_ok < len(info.deps) and info.version or info.unpatched:
                t.append("  ⚠", style="yellow")
            if sup != SUPPORTED:
                t.append(f"  {sup}", style=SUPPORT_STYLE.get(sup, ("", "yellow"))[1])
            opts.append(Option(t, id=f"eng:{eng.id}:menu"))
        return opts

    def act_menu(self, eng: Engine) -> None:
        """An engine's actions; the text below the list says what each one does."""
        info = self.engine_info.get(eng.id, EngineInfo())
        items: list = []
        add = lambda act, label, value="", style="", bold="": items.append(
            (act, Text.assemble((label, bold), (f"  {value}" if value else "", style)), False))
        if not info.version:
            add("install", f"⇣  Install {info.releases[0].tag if info.releases else 'the latest version'}…", bold="bold green")
        elif info.updates:
            add("install", f"↑  Update to {info.updates[0].tag}…", bold="bold green")
        ok = info.deps_ok == len(info.deps)
        add("deps", "◫  Dependencies", (f"{info.deps_ok}/{len(info.deps)} ready" if info.deps else "none") if info.checked else "checking…",
            "green" if ok else "yellow")
        if info.unpatched:
            add("optimize", f"⚠  Rebuild with {platform_label()} optimizations…", bold="yellow")
        add("versions", "↺  Versions & rollback…", info.version or "", "dim")
        add("limits", "◈  Memory to keep free, reply checks…", "own values" if sg.own(self.settings, eng.id) else "as for all models", "dim")
        add("models", "▤  Models", f"{sum(1 for s in info.models.values() if s.present)}/{len(eng.models)} downloaded", "dim")
        if info.version or eng.src_dir(self.ctx.cfg).exists():
            add("uninstall", "✖  Uninstall…", bold="red")
        self.push_screen(PickScreen(eng.name, items, lambda act: self.engine_detail(f"eng:{eng.id}:{act}")),
                         lambda act: act and self.engine_action(f"eng:{eng.id}:{act}"))

    def pick_gpu(self) -> None:
        items = [(f"g:{g.id}", Text.assemble("● " if self.ctx.gpu and g.id == self.ctx.gpu.id else "○ ", (g.name, "bold"),
                                             (f"  {g.vendor}/{g.arch} · {g.vram_gib:.0f} GiB", "dim")), False) for g in self.ctx.gpus]
        items.append(("detect", Text("⟳ Detect the GPUs again…"), False))

        def picked(r: str | None) -> None:
            if r == "detect":
                self.run_in_terminal("Detect GPUs", [[str(self.repo_root / "install.sh"), "gpus"]], after=self.reload_context)
            elif r and not (self.ctx.gpu and r == f"g:{self.ctx.gpu.id}"):
                if self.manager.state.phase in ("starting", "ready", "unloaded"):
                    self.notify("Stop the model before switching GPU", severity="warning")
                    return
                self.ctx.select_gpu(r[2:])
                self.notify(f"GPU: {self.ctx.gpu.label}")
                self.reload_context()
        self.push_screen(PickScreen("GPU", items, lambda r: Text(
            "Runs ./install.sh gpus in this terminal." if r == "detect" else "Models run on this GPU, with the profiles made for it."),
            start=f"g:{self.ctx.gpu.id}" if self.ctx.gpu else None), picked)

    def engine_detail(self, oid: str | None) -> Text:
        t = Text()
        if oid == "eng-act:check":
            t.append("Check every engine's GitHub releases now (otherwise cached for an hour).\n", style="")
            return t
        if oid == "eng-act:idle":
            t.append("Unload when idle  ", style="bold")
            t.append(f"{fmt_minutes(self.settings.idle_unload_minutes)}\n\n", style="green")
            t.append("After this long without requests the engine stops and frees its VRAM and RAM. The next request loads "
                     "the model again and waits for it. Health and metrics polls don't count as use.\n")
            t.append(f"\nNow: {self.idle_text(self.manager.state)}", style="dim")
            return t
        if oid and oid.startswith("setup:"):
            return self.setup_detail(oid)
        if oid == "eng-act:self":
            t.append(f"ik-local-ai-cli {su.code_version()}\n", style="bold")
            t.append(f"  channel {su.channel()} · {self.repo_root}\n\n", style="dim")
            if getattr(self, "cli_restart_needed", ""):
                t.append(f"Switched to {self.cli_restart_needed}: quit and start the UI again to run it.\n\n",
                         style="bold yellow")
            t.append("Enter lists the releases of the CLI itself (git tags of this clone, fetched from origin): "
                     "update to the newest one in your channel, or switch to any version, newer or older. Each "
                     "switch shows the changelog first (what you gain, or what a rollback loses) and needs Accept.\n\n")
            t.append("Channels: stable · rc (release candidates + stable) · beta (everything).\n"
                     "Headless: ik-local-ai-cli --versions | --update [V] | --rollback [V] | --channel C\n",
                     style="dim")
            return t
        if oid == "eng-act:gpus":
            t.append("Registered GPUs (~/.config/ik-local-ai/gpus.toml)\n", style="bold")
            for g in self.ctx.gpus:
                mark = "●" if self.ctx.gpu and g.id == self.ctx.gpu.id else "○"
                t.append(f"  {mark} {g.id}  {g.name}  {g.vendor}/{g.arch}  {g.pci}  {g.vram_gib:.0f} GiB\n")
            t.append("\nEnter: use another one, or detect them again.", style="dim")
            return t
        if not oid or not oid.startswith("eng:"):
            return t
        _, eid, act = oid.split(":", 2)
        eng = self.ctx.engines[eid]
        info = self.engine_info.get(eid, EngineInfo())
        sup = eng.support_for(self.ctx.gpu)
        slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
        t.append(f"{eng.name}", style="bold")
        t.append(f"  — {eng.summary}\n", style="dim")
        t.append(f"  {eng.homepage}\n", style="dim underline")
        t.append("GPU  ", style="bold")
        t.append(f"{self.ctx.gpu.label if self.ctx.gpu else 'none'}  ")
        t.append(slabel, style=sstyle)
        t.append(f"\n  {sup.notes}\n\n" if sup.notes else "\n\n", style="dim")
        if eng.scaffold:
            t.append("This module only declares metadata and the GPU support matrix so far.\n"
                     "See engines/README.md for the contract a full module implements.", style="yellow")
            return t
        if act == "menu":
            self._engine_overview(t, eng, info)
            self._last_job(t, eng)
        elif act == "limits":
            t.append("Safeguards for this engine\n", style="bold")
            t.append("Values that win over the ones for all models. The same as in Safeguards → Exceptions.\n\n", style="dim")
            self._scope_table(t, eng.id)
        elif act == "deps":
            t.append("Dependencies for this GPU and platform\n", style="bold")
            for d, ok, line in info.deps:
                t.append(f"  {'✓' if ok else '✖'} ", style="green" if ok else "red")
                t.append(f"{d.name}", style="bold" if not ok else "")
                t.append(f"\n      {line}\n", style="dim")
                if d.notes:
                    t.append(f"      {d.notes}\n", style="dim")
            if not info.deps:
                t.append("  none for this GPU\n", style="dim")
            t.append("\nEnter: install what is missing. Installs that need sudo run in this terminal "
                     "(the UI steps aside so sudo can ask for your password).", style="dim")
        elif act in ("install", "versions", "optimize"):
            t.append("Installed  ", style="bold")
            t.append(f"{info.version or 'no'}\n")
            st = info.state
            if st.installed_at:
                t.append(f"  last build {time.strftime('%F %H:%M', time.localtime(st.installed_at))} · ref {st.ref} · "
                         f"for {st.gpu_vendor}/{st.gpu_arch} · {st.status}"
                         f"{' · previous ' + st.previous if st.previous else ''}\n", style="dim")
            if info.other_gpu:
                t.append(f"  ⚠ {info.other_gpu}\n", style="yellow")
            if st.failed_ref:
                t.append(f"  ✖ {st.failed_ref} failed {time.strftime('%F %H:%M', time.localtime(st.failed_at))}: "
                         f"{st.failed_why}\n", style="red")
            t.append(f"  source + build: {eng.src_dir(self.ctx.cfg)}\n", style="dim")
            if options := patches.available(self.ctx, eng):
                off = patches.turned_off(eng)
                t.append(f"\nOptimizations for {platform_label()}\n", style="bold")
                for p in options:
                    lacks = p in info.unpatched
                    t.append(f"  {'○ ' + p.name + ' (off)' if p.id in off else ('⚠ ' if lacks else '✓ ') + p.name}"
                             f"{': not in the installed build, rebuild to add it' if lacks else ''}\n",
                             style="yellow" if lacks else "dim" if p.id in off else "green")
                    t.append(f"      {p.notes}\n", style="dim")
            t.append("\nReleases  ", style="bold")
            t.append(f"github.com/{eng.github}" + (" (incl. prereleases)" if eng.prereleases else "") + "\n", style="dim")
            if info.rel_error:
                t.append(f"  {info.rel_error}\n", style="red")
            for r in (info.releases or [])[:8]:
                cur = updates.base_tag(info.version)[0] == r.tag
                t.append(f"  {'●' if cur else '○'} {r.tag:<16} {r.date}{'  pre' if r.prerelease else ''}"
                         f"{'  ← installed' if cur else ''}\n", style="bold" if cur else "")
            if info.releases and info.version and updates.position(info.releases, info.version) is None:
                rel = updates.feed_relation(info.releases, info.version)
                tag, ahead = updates.base_tag(info.version)
                built = f"  {info.version} = release {tag}" + (f" plus {ahead} newer commit{'s' if ahead != 1 else ''} on the "
                                                               "main line (a build between releases, not a branch)" if ahead else "")
                t.append(built + ".\n", style="yellow")
                t.append({"older": f"  It is older than all {len(info.releases)} releases listed here (the feed shows only the "
                                   "newest); every one of them is an upgrade.\n",
                          "newer": "  It is newer than every listed release; installing one of them is a rollback.\n"}.get(
                    rel, "  It isn't a listed release (a branch or local build); a listed release is a switch.\n"),
                         style="yellow")
            t.append(("\nA new version is built in its own folder, in a sandbox, and has to load a model before it "
                      "becomes active; if anything fails, the installed one stays. The previous build is kept, so "
                      "switching back is instant. " if eng.isolated else
                      "\nUpgrades and rollbacks install the chosen release in place. ") +
                     f"Build time: {eng.build_time or 'a few minutes'}. You'll see the release notes and must accept "
                     "before anything changes.", style="dim")
        elif act == "models":
            t.append(f"Models  (folder: {self.ctx.cfg.models_dir})\n", style="bold")
            t.append("Enter opens Models & storage, where they are downloaded, verified and deleted.\n", style="dim")
            for m in eng.models.values():
                s = info.models.get(m.id)
                ok = s and s.present
                t.append(f"  {'✓' if ok else '○'} {m.name}\n", style="green" if ok else "")
                t.append(f"      {m.id} · ~{m.size_gib:.0f} GiB · {s.note if s else '…'} · {mdl.fmt_size(s.size if s else 0)} on disk\n",
                         style="dim")
        elif act == "uninstall":
            t.append("Deletes the engine's source and build and its logs.\n"
                     f"  {eng.src_dir(self.ctx.cfg)}\n"
                     "Models and system packages stay.", style="")
        return t

    def _last_job(self, t: Text, eng: Engine) -> None:
        for j in [j for j in self.jobs.jobs if j.engine == eng.id][-1:]:
            t.append(f"\n\nLast job: {j.title} — {j.status}", style="bold")
            if j.progress is not None:
                t.append(f"  {human(j.done_bytes)} / {human(j.total_bytes)} ({j.progress * 100:.0f}%)")
            if j.message:
                t.append(f"\n  {j.message}", style="red" if j.status == "failed" else "")
            t.append("\n" + "\n".join("  " + x for x in list(j.lines)[-8:]), style="dim")

    def _engine_overview(self, t: Text, eng: Engine, info: EngineInfo) -> None:
        def row(label: str, value: str, style: str = "") -> None:
            t.append(f"{label:<14}", style="bold")
            t.append(value + "\n", style=style)
        row("Version", info.version or "not installed")
        if info.updates and info.version:
            row("Update", f"{info.updates[0].tag} ({info.updates[0].date})", "green")
        missing = [d.name for d, ok, _ in info.deps if not ok]
        row("Dependencies", f"missing: {', '.join(missing)}" if missing else "ready" if info.checked else "checking…", "yellow" if missing else "green")
        for p in patches.available(self.ctx, eng) if info.version else []:
            off, lacks = p.id in patches.turned_off(eng), p in info.unpatched
            row("Optimization", p.name + (" (off)" if off else " (not in this build)" if lacks else ""), "dim" if off else "yellow" if lacks else "")
        row("Models", f"{sum(1 for s in info.models.values() if s.present)} of {len(eng.models)} downloaded")
        now = sg.effective(self.settings, self.ctx, eng.id)
        row("Keeps free", " · ".join(f"{n} {sg.BY_KEY[k].show(now[k][0])}" for k, n in (("vram_free_gib", "VRAM"), ("ram_free_gib", "RAM")))
            + ("; it keeps the VRAM free itself" if eng.headroom_vram == "engine" else ""))
        row("Folder", str(eng.src_dir(self.ctx.cfg)), "dim")
        if info.other_gpu:
            t.append(f"⚠ {info.other_gpu}\n", style="yellow")
        t.append("\nEnter: update, versions, dependencies, memory, models, uninstall.", style="dim")

    def engine_action(self, oid: str) -> None:
        if oid.startswith("setup:"):
            self.setup_action(oid)
            return
        if oid == "eng-act:idle":
            self.choose_idle()
            return
        if oid == "eng-act:check":
            self.notify("Checking engine releases on GitHub…")
            self.refresh_engines(releases=True, force=True)
            return
        if oid == "eng-act:self":
            self.act_self_versions()
            return
        if oid == "eng-act:gpus":
            self.pick_gpu()
            return
        _, eid, act = oid.split(":", 2)
        eng = self.ctx.engines[eid]
        if eng.scaffold:
            self.notify(f"{eng.name} is a scaffold module: nothing to do yet", severity="warning")
            return
        if self.jobs.active(eid) and act not in ("menu", "models", "limits"):
            self.notify(f"{eng.name} is busy: {self.jobs.active(eid)[0].title}", severity="warning")
            return
        if act == "models":
            self.storage_show_all = True
            self.storage = None
            self.screen.show_view("storage")
            return
        if act == "limits":
            self.edit_exception(eng.id)
            return
        {"menu": self.act_menu, "deps": self.act_deps, "install": self.act_install_latest, "versions": self.act_versions, "optimize": self.act_optimize,
         "uninstall": self.act_uninstall}[act](eng)

    # --------------------------------------------------- the CLI itself --
    def act_self_versions(self) -> None:
        self.notify("Fetching ik-local-ai-cli releases…")
        self._fetch_self_versions()

    @background
    def _fetch_self_versions(self) -> None:
        err = su.fetch()
        rels = su.releases()
        self._on_ui(self._pick_self_version, rels, err)

    def _pick_self_version(self, rels, fetch_err: str | None) -> None:
        cur, chan = su.code_version(), su.channel()
        if fetch_err:
            self.notify(f"{fetch_err} (showing releases already known here)", severity="warning", timeout=10)
        shown = [r for r in rels if r.version.in_channel(chan)]
        items = [("chan", Text.assemble(("Channel: ", "bold"), (chan, "cyan"), ("  (Enter to change)", "dim")), False),
                 (None, Text(""), True)]
        for r in shown:
            v = r.version
            tag = "  ● installed" if str(v) == cur else ""
            style = "bold green" if (su.Version.parse(cur) or v) < v else ""
            items.append((f"v:{v}", Text.assemble((f"{str(v):<18}", style), (f"{v.stage:<7} {r.date}", "dim"),
                                                  (tag, "cyan")), False))
        if not shown:
            items.append((None, Text(f"No {chan} releases yet (the first ones are tags v0.1.0-beta.N).",
                                     style="yellow"), True))
        prev = su.previous()
        if prev:
            items.append((None, Text(""), True))
            items.append((f"back:{prev}", Text.assemble(("↶  Roll back to the previous version ", "bold"), str(prev)),
                          False))

        def detail(oid: str) -> Text:
            if oid == "chan":
                return Text("stable: releases only · rc: release candidates and releases · "
                            "beta: everything, including betas.", style="dim")
            v = su.Version.parse(oid.split(":", 1)[1])
            kind, text = su.notes(cur, v)
            head = {"upgrade": "You gain", "rollback": "You LOSE", "reinstall": "Installed version"}[kind]
            return Text.assemble((f"{head} ({cur} → {v})\n\n", "bold"), text)

        def picked(oid: str | None) -> None:
            if oid == "chan":
                order = list(su.CHANNELS)
                su.save_state(channel=order[(order.index(chan) + 1) % len(order)])
                self._pick_self_version(rels, None)
            elif oid and oid.startswith(("v:", "back:")):
                self._confirm_self_switch(cur, su.Version.parse(oid.split(":", 1)[1]))
        self.push_screen(PickScreen(f"ik-local-ai-cli {cur} — versions", items, detail,
                                    start=f"v:{shown[0].version}" if shown else "chan"), picked)

    def _confirm_self_switch(self, cur: str, target) -> None:
        if err := su.can_switch():
            self.notify(err, severity="error", timeout=15)
            return
        kind, text = su.notes(cur, target)
        verb = {"upgrade": "Update", "rollback": "Roll back", "reinstall": "Reinstall"}[kind]
        body = Text.assemble((f"{cur} → {target}\n\n", "bold"),
                             ("Changes you would LOSE:\n\n" if kind == "rollback" else "Changes:\n\n",
                              "bold red" if kind == "rollback" else "bold"),
                             text, ("\n\nThe UI must be restarted afterwards to run the new version. Running "
                                     "models keep running until then.", "yellow"))
        cmd = [str(self.repo_root / "cli" / "ik-local-ai-cli"), "--update", str(target), "--yes"]

        def after() -> None:
            if su.code_version() == str(target):
                self.cli_restart_needed = str(target)
                self.rebuild_menus()
                self.notify(f"ik-local-ai-cli {target} installed: quit (q) and start it again to use it.",
                            severity="warning", timeout=30)
        self.push_screen(ConfirmScreen(f"{verb} ik-local-ai-cli", body,
                                       [("cancel", "Cancel", "bold"),
                                        ("accept", f"Accept and {verb.lower()} ({target})", "bold green")], wide=True),
                         lambda r: r == "accept" and self.run_in_terminal(f"{verb} ik-local-ai-cli → {target}", [cmd],
                                                                           after=after))

    # -------------------------------------------------------- GPU warning --
    def with_support_check(self, eng: Engine, what: str, then) -> None:
        sup = eng.support_for(self.ctx.gpu)
        if sup.status == SUPPORTED:
            then()
            return
        slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
        body = Text.assemble((f"{eng.name} is ", ""), (slabel, sstyle), " on ",
                             (self.ctx.gpu.label if self.ctx.gpu else "this machine (no GPU registered)", "bold"),
                             f".\n\n{sup.notes}\n\n",
                             ("It may fail to build, crash, or run much slower. Continue only if you\n"
                              "know this combination works.", "yellow"))
        self.push_screen(ConfirmScreen(f"⚠  {what}: {eng.name} is {sup.status} on this GPU", body,
                                       [("cancel", "Cancel", "bold"), ("go", f"Continue anyway ({what})", "yellow")]),
                         lambda r: then() if r == "go" else None)

    # -------------------------------------------------------------- deps --
    def act_deps(self, eng: Engine) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        missing = [d for d, ok, _ in info.deps if not ok]
        items = []
        if missing:
            items.append(("all", Text(f"Install all missing ({len(missing)})", style="bold green"), False))
            items.append((None, Text(""), False))
        for d, ok, line in info.deps:
            items.append((d.id, Text.assemble(("✓ " if ok else "✖ ", "green" if ok else "red"), d.name), False))
        if not items:
            self.notify("No dependencies for this GPU")
            return

        def detail(did: str) -> Text:
            if did == "all":
                return Text("Runs, in this terminal:\n" + "\n".join(
                    f"  {eng.deps_helper.relative_to(self.repo_root)} install {d.id}" for d in missing), style="dim")
            d, ok, line = next(x for x in info.deps if x[0].id == did)
            return Text.assemble((d.name + "\n", "bold"), (line + "\n", "dim"), (d.notes + "\n" if d.notes else "", "dim"),
                                 (f"vendors {', '.join(d.vendors)} · archs {', '.join(d.archs)} · platforms {', '.join(d.platforms)}"
                                  f"{' · needs sudo' if d.sudo else ''}\n", "dim"),
                                 ("\nEnter: " + ("reinstall or remove" if ok else "install"), ""))

        def picked(did: str | None) -> None:
            if not did:
                return
            if did == "all":
                cmds = [[str(eng.deps_helper), "install", d.id] for d in missing]
                self.with_support_check(eng, "install dependencies",
                                        lambda: self.run_in_terminal(f"{eng.name}: install dependencies", cmds,
                                                                     after=lambda: self.refresh_engines(releases=False)))
                return
            d, ok, _ = next(x for x in info.deps if x[0].id == did)
            if not ok:
                self.with_support_check(eng, "install dependencies", lambda: self.run_in_terminal(
                    f"{eng.name}: install {d.name}", [[str(eng.deps_helper), "install", d.id]],
                    after=lambda: self.refresh_engines(releases=False)))
                return
            self.push_screen(ConfirmScreen(f"{d.name}", f"{d.name} is installed.",
                                           [("cancel", "Cancel", "bold"), ("install", "Reinstall", ""),
                                            ("remove", "Remove (other engines may need it)", "red")]),
                             lambda r: r in ("install", "remove") and self.run_in_terminal(
                                 f"{eng.name}: {r} {d.name}", [[str(eng.deps_helper), r, d.id]],
                                 after=lambda: self.refresh_engines(releases=False)))
        self.push_screen(PickScreen(f"{eng.name} — dependencies for {self.ctx.gpu.label if self.ctx.gpu else 'no GPU'}",
                                    items, detail), picked)

    # --------------------------------------------------- install / versions --
    def act_install_latest(self, eng: Engine) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        if not info.releases:
            self.notify(info.rel_error or "No release list yet; try 'Check for updates now'", severity="warning")
            return
        target = info.updates[0] if (info.version and info.updates) else info.releases[0]
        if info.version and not info.updates:
            self.act_versions(eng)
            return
        self.confirm_install(eng, target)

    def act_optimize(self, eng: Engine) -> None:
        """Rebuild the installed release with the optimizations it lacks."""
        info = self.engine_info.get(eng.id, EngineInfo())
        tag = updates.base_tag(info.version)[0]
        rel = next((r for r in info.releases or [] if r.tag == tag), None)
        self.confirm_install(eng, rel) if rel else self.act_versions(eng)

    def act_versions(self, eng: Engine) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        if not info.releases:
            self.notify(info.rel_error or "No release list yet; try 'Check for updates now'", severity="warning")
            return
        cur_tag, ahead = updates.base_tag(info.version)
        cur_pos = updates.position(info.releases, info.version)
        items = []
        kept = builds.previous(eng) if eng.isolated else None
        if kept:
            items += [("kept:", Text.assemble(("↶  Switch back to ", "bold"), (info.state.previous or kept.name, "bold cyan"),
                                              ("  kept build, instant", "dim")), False), (None, Text(""), True)]
        for i, r in enumerate(info.releases):
            if r.tag == cur_tag:
                mark, style, note = "●", "bold cyan", f"installed{f' (+{ahead} commits)' if ahead else ''}"
            elif cur_pos is not None and i < cur_pos:
                mark, style, note = "↑", "green", "newer"
            elif cur_pos is not None:
                mark, style, note = "↓", "", "older (rollback)"
            else:
                mark, style, note = "○", "", ""
            items.append((r.tag, Text.assemble((f"{mark} {r.tag:<18}", style), f"{r.date}  ",
                                               ("prerelease  " if r.prerelease else "", "yellow"), (note, "dim")), False))

        def detail(tag: str) -> Text:
            if tag == "kept:":
                return Text(f"Makes the kept build active again; nothing is rebuilt.\n\n{kept}\n\n{info.version} is "
                            "kept in its place, so you can switch forward the same way.", style="dim")
            r = next(x for x in info.releases if x.tag == tag)
            t = Text.assemble((f"{r.name}\n", "bold"), (f"{r.date} · {r.url}\n\n", "dim"))
            t.append(updates.trim_notes(r.body, 30) or "(no release notes)")
            return t
        self.push_screen(PickScreen(f"{eng.name} — versions (installed: {info.version or 'none'})", items, detail,
                                    start=cur_tag or None),
                         lambda tag: tag and (self._switch_back(eng) if tag == "kept:" else self.confirm_install(
                             eng, next(x for x in info.releases if x.tag == tag))))

    def _switch_back(self, eng: Engine) -> None:
        st = self.manager.state
        if self.manager.serves(eng) and st.phase in ("starting", "ready", "unloaded", "external"):
            self._stop_then(lambda: self._switch_back(eng))
            return
        res = self.jobs.start(eng.id, "rollback to the kept build", eng.log_dir / "rollback.log",
                              lambda job: builds.rollback(self.ctx, eng, job.log))
        self.notify(res if isinstance(res, str) else f"Switching {eng.name} to the kept build",
                    severity="error" if isinstance(res, str) else "information")

    def confirm_install(self, eng: Engine, rel: updates.Release) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        kind, rels = updates.changelog(info.releases or [rel], info.version, rel)
        verb = {"upgrade": "Upgrade", "rollback": "Roll back", "reinstall": "Rebuild", "switch": "Install"}[kind]
        title = f"{verb} {eng.name}: {info.version or 'not installed'} → {rel.tag}"
        body = Text()
        options, off = patches.available(self.ctx, eng), patches.turned_off(eng)
        if eng.patches:
            body.append(f"Running on {platform_label()}. ", style="bold")
            body.append("Optimizations for it are listed below; Enter turns one on or off for this and later builds.\n"
                        if options else "No extra optimizations are needed here.\n")
            for p in options:
                body.append(f"  {p.name}: {p.notes}\n", style="dim")
                if users := [m.name for m in eng.models.values() if p.id in m.needs_patches]:
                    body.append(f"  Without it these models can't run: {', '.join(users)}\n", style="yellow")
            body.append("\n")
        if kind == "upgrade":
            body.append(f"Changes you get ({len(rels)} release{'s' if len(rels) > 1 else ''}):\n\n", style="bold green")
        elif kind == "rollback":
            body.append(f"Changes you LOSE by rolling back ({len(rels)} release{'s' if len(rels) > 1 else ''}):\n\n",
                        style="bold yellow")
        elif kind == "reinstall":
            body.append("Rebuilds the installed release (e.g. after switching GPU).\n\n", style="bold")
        for r in rels[:10]:
            body.append(f"── {r.tag}  {r.date}{'  (prerelease)' if r.prerelease else ''}\n", style="bold")
            body.append((updates.trim_notes(r.body, 40) or "(no release notes)") + "\n\n")
        if len(rels) > 10:
            body.append(f"… {len(rels) - 10} more releases: https://github.com/{eng.github}/releases\n\n", style="dim")
        body.append(f"Build: {eng.build_time or 'a few minutes'}\n", style="dim")
        body.append("It is built apart and has to load a model before it replaces the installed version, which is kept "
                    "for an instant rollback.\n" if eng.isolated else
                    "Installed in place: going back later means installing the older version again.\n", style="dim")
        st = self.manager.state
        if self.manager.serves(eng) and st.phase in ("starting", "ready", "unloaded", "external"):
            body.append("The running server of this engine will be stopped first.\n", style="yellow")

        def go(at: int = 0) -> None:
            rows = [("cancel", "Cancel", "bold"), ("accept", f"Accept and {verb.lower()} ({rel.tag})", "bold green")]
            rows += [(f"patch:{p.id}", f"{'☐' if p.id in off else '☑'} {p.name}", "dim" if p.id in off else "") for p in options]
            self.push_screen(ConfirmScreen(title, body, rows, default=at, wide=True), lambda r: chosen(r, rows))

        def chosen(r: str | None, rows: list) -> None:
            if r and r.startswith("patch:"):
                off.symmetric_difference_update({r[6:]})
                go(next(i for i, row in enumerate(rows) if row[0] == r))
            elif r == "accept":
                patches.set_off(eng, off)
                self._start_install(eng, rel.tag)
        self.with_support_check(eng, "install", go)

    def _start_install(self, eng: Engine, ref: str) -> None:
        st = self.manager.state
        if self.manager.serves(eng) and st.phase in ("starting", "ready", "unloaded", "external"):
            self._stop_then(lambda: self._start_install(eng, ref))
            return
        log = eng.log_dir / "install.log"
        if log.exists():
            log.rename(log.with_suffix(".log.1"))
        res = self.jobs.start(eng.id, f"build {ref}", log, lambda job: builds.install(self.ctx, eng, ref, job))
        if isinstance(res, str):
            self.notify(res, severity="error")
        else:
            self.notify(f"Building {eng.name} {ref} — follow it in Logs (l) → {eng.name} install", timeout=10)

    # ------------------------------------------------------------ models --
    def _model_action(self, eng: Engine, m, action: str | None) -> None:
        if action in ("download", "verify"):
            fn = mdl.download if action == "download" else mdl.verify
            res = self.jobs.start(eng.id, f"{action} {m.id}", eng.log_dir / "models.log",
                                  lambda job: fn(self.ctx, eng, m, job))
            if isinstance(res, str):
                self.notify(res, severity="error")
            else:
                self.notify(f"{action.title()} started: {m.name} — follow it in Downloads (stop / retry there)")
        elif action == "delete":
            if self.in_use(eng, m):
                return
            self.push_screen(ConfirmScreen(f"Delete {m.name}?",
                                           f"Deletes its files from {self.ctx.cfg.models_dir}. Files shared with "
                                           "another downloaded model are kept.",
                                           [("cancel", "Cancel", "bold"), ("delete", "Delete", "red")]),
                             lambda r: r == "delete" and not self.in_use(eng, m) and self._delete_model(eng, m))

    def in_use(self, eng: Engine, m) -> bool:
        """Tell the user when the model's files can't go now. Asked again after the dialog: a request may have
        loaded the model meanwhile."""
        st = self.manager.state
        if st.preset and st.preset.model == m.id and st.phase in ("starting", "ready", "unloaded", "external", "stopping"):
            why = "is in use by the running server; stop it first"
        elif any(j.target == m.id for j in self.jobs.active(eng.id)):
            why = "is being downloaded or checked; stop that first (Downloads)"
        else:
            return False
        self.notify(f"{m.name} {why}", severity="error")
        return True

    @work(thread=True, group="models")
    def _delete_model(self, eng: Engine, m) -> None:
        try:
            if m.origin == "user":            # added with Model setup: it leaves the lists too
                from . import modelsetup as ms
                gone = ms.remove(self.ctx, eng, m, files=True)
                self._on_ui(self.notify, f"Deleted {m.name}" + (f" and its presets: {', '.join(gone)}" if gone else ""))
                self._on_ui(self.reload_context)
            else:
                removed = mdl.delete(self.ctx, eng, m)
                self._on_ui(self.notify, f"Deleted {len(removed)} files of {m.name}")
        except Exception as exc:
            self._on_ui(self.notify, f"Delete failed: {exc}", severity="error")
        self._on_ui(self.disk_changed)

    # --------------------------------------------------------- uninstall --
    def act_uninstall(self, eng: Engine) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        if not info.version and not eng.src_dir(self.ctx.cfg).exists():
            self.notify(f"{eng.name} is not installed")
            return
        self.push_screen(ConfirmScreen(f"Uninstall {eng.name}?", self.engine_detail(f"eng:{eng.id}:uninstall"),
                                       [("cancel", "Cancel", "bold"), ("go", "Uninstall", "red")]),
                         lambda r: r == "go" and self._uninstall(eng))

    def _uninstall(self, eng: Engine) -> None:
        st = self.manager.state
        if self.manager.serves(eng) and st.phase in ("starting", "ready", "unloaded", "external"):
            self._stop_then(lambda: self._uninstall(eng))
            return

        def job_fn(job) -> str | None:
            rc = builds.uninstall(self.ctx, eng, job)
            updates.forget(eng)
            return None if rc == 0 else f"uninstall exited with {rc}"
        # the helper deletes engines/<id>/logs, so this log lives in the data dir
        res = self.jobs.start(eng.id, "uninstall", updates.state_file(eng).parent / "uninstall.log", job_fn)
        if isinstance(res, str):
            self.notify(res, severity="error")

    # ------------------------------------------------- terminal handover --
    def run_in_terminal(self, title: str, cmds: list[list[str]], after=None, pause: bool = True,
                        quiet: bool = False) -> None:
        """Suspend the UI and run commands in the real terminal (sudo prompts, editors)."""
        first = next(iter(self.ctx.engines.values()), None)
        env = self.ctx.env_for(first) if first else dict(os.environ)
        rc = 0
        with self.suspend():
            print(f"\n\033[1;35m━━ {title} ━━\033[0m  (the UI is paused; it comes back when this finishes)\n", flush=True)
            for c in cmds:
                print("\033[2m$ " + " ".join(shlex.quote(x) for x in c) + "\033[0m", flush=True)
                try:
                    rc = subprocess.run(c, env=env).returncode
                except (OSError, KeyboardInterrupt) as exc:
                    rc = 1
                    print(f"failed: {exc}")
                if rc:
                    print(f"\033[1;31mexit code {rc}: stopping here\033[0m")
                    break
            if pause:
                try:
                    input("\nPress Enter to return to ik-local-ai-cli… ")
                except (EOFError, KeyboardInterrupt):
                    pass
        if after:
            after()
        if quiet and rc == 0:              # `after` tells the result
            return
        self.notify(f"{title}: {'done' if rc == 0 else f'failed (exit {rc})'}", severity="information" if rc == 0 else "error")
