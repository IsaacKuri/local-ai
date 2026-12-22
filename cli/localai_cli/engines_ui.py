"""Engines view: dependencies, install / update / rollback, models, custom presets.

Mixed into the App (needs self.ctx, self.manager, self.jobs, self.notify, ...).
Every action that installs, builds or starts something on a GPU the engine
does not list as "supported" asks for confirmation first.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
import tomllib
from dataclasses import dataclass, field

from rich.text import Text
from textual import work

from . import models as mdl
from . import selfupdate as su
from . import updates
from . import builds, patches
from .updates import EngineState
from .config import EXPERIMENTAL, SUPPORTED, DepSpec, Engine, PatchSpec, platform_label
from .idle import Settings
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
    # ------------------------------------------------------------ refresh --
    def refresh_engines(self, releases: bool = True, force: bool = False) -> None:
        self._engines_worker(releases, force)

    @work(thread=True, exclusive=True, group="engines")
    def _engines_worker(self, releases: bool, force: bool) -> None:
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
                    info.updates = updates.updates_available(info.releases, info.version)
                except RuntimeError as exc:
                    info.rel_error = str(exc)
                    old = self.engine_info.get(eng.id)
                    if old and old.releases:
                        info.releases = old.releases
            elif eng.id in self.engine_info:
                old = self.engine_info[eng.id]
                info.releases, info.rel_error = old.releases, old.rel_error
            if info.releases and not info.updates:      # against the version installed now (after an upgrade)
                info.updates = updates.updates_available(info.releases, info.version)
            out[eng.id] = info
        self._on_ui(self._engines_refreshed, out)

    def _engines_refreshed(self, out: dict[str, EngineInfo]) -> None:
        self.engine_info = out
        self._engines_built_for = None
        ups = [f"{e} {i.updates[0].tag}" for e, i in out.items() if i.updates and i.version]
        if ups and not self._told_updates:
            self._told_updates = True
            self.notify("Engine updates available: " + ", ".join(ups) + " (Engines view)", timeout=10)
        self.tick()

    # ---------------------------------------------------------- the menu --
    def build_engines_menu(self) -> list:
        from textual.widgets.option_list import Option
        cur = su.code_version()
        self_label = Text.assemble(("⬆  ik-local-ai-cli ", "bold"), (cur, "cyan"), ("  versions…", "dim"))
        if getattr(self, "cli_restart_needed", ""):
            self_label.append(f"  restart to run {self.cli_restart_needed}", style="bold yellow")
        opts: list = [Option(self_label, id="eng-act:self"),
                      Option(Text("⟳  Check for updates now", style="bold"), id="eng-act:check"),
                      Option(Text.assemble(("⌖  GPU: ", "bold"), self.ctx.gpu.name if self.ctx.gpu else "none",
                                           ("  (detect)", "dim")), id="eng-act:gpus"),
                      None]
        for eng in self.ctx.engines.values():
            info = self.engine_info.get(eng.id, EngineInfo())
            sup = eng.support_for(self.ctx.gpu)
            slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
            ver = "scaffold" if eng.scaffold else (info.version or "not installed")
            head = Text.assemble((eng.name, "bold underline"), "  ", (slabel, sstyle), "\n    ", (ver, "cyan" if info.version else "dim"))
            if info.updates and info.version:
                head.append(f"  ↑ {info.updates[0].tag}", style="bold green")
            busy = self.jobs.active(eng.id)
            if busy:
                pct = f" {busy[0].progress * 100:.0f}%" if busy[0].progress is not None else ""
                head.append(f"  ⚙ {busy[0].title}{pct}", style="yellow")
            opts.append(Option(head, disabled=True))
            if eng.scaffold:
                opts.append(Option(Text("    scaffold: not installable yet", style="dim"),
                                   id=f"eng:{eng.id}:about"))
                opts.append(None)
                continue
            n_deps = len(info.deps)
            dep_txt = (f"{info.deps_ok}/{n_deps} ready" if n_deps else "none") if info.checked else "checking…"
            opts.append(Option(Text.assemble("    ⚙  Dependencies  ", (dep_txt, "green" if info.deps_ok == n_deps else "yellow")),
                               id=f"eng:{eng.id}:deps"))
            if not info.version:
                latest = info.releases[0].tag if info.releases else "latest"
                opts.append(Option(Text(f"    ⬇  Install engine ({latest})…", style="bold"), id=f"eng:{eng.id}:install"))
            elif info.updates:
                opts.append(Option(Text(f"    ↑  Update to {info.updates[0].tag}…", style="bold green"), id=f"eng:{eng.id}:install"))
            elif info.releases and updates.position(info.releases, info.version) is None:
                opts.append(Option(Text("    ✓  Installed (" + {"newer": "newer than the listed releases"}.get(
                    updates.feed_relation(info.releases, info.version), "not a listed release") + ")", style="dim"),
                                   id=f"eng:{eng.id}:install"))
            elif info.releases:
                opts.append(Option(Text("    ✓  Up to date", style="dim"), id=f"eng:{eng.id}:install"))
            else:
                opts.append(Option(Text("    ✓  Installed", style="dim"), id=f"eng:{eng.id}:install"))
            if info.unpatched:
                opts.append(Option(Text(f"    ⚠  Rebuild with {platform_label()} optimizations…", style="yellow"),
                                   id=f"eng:{eng.id}:optimize"))
            opts.append(Option(Text("    ↺  Versions & rollback…"), id=f"eng:{eng.id}:versions"))
            n_present = sum(1 for s in info.models.values() if s.present)
            opts.append(Option(Text(f"    ▤  Models  {n_present}/{len(eng.models)} downloaded"), id=f"eng:{eng.id}:models"))
            prof = eng.profile_for(self.ctx.gpu)
            custom = " (edit)" if prof and prof.custom_file.exists() else ""
            opts.append(Option(Text(f"    ✎  Customize presets{custom}" if prof else "    ✎  Customize presets (no profile)",
                                    style="" if prof else "dim"), id=f"eng:{eng.id}:custom"))
            opts.append(Option(Text("    ✖  Uninstall engine", style="" if info.version else "dim"), id=f"eng:{eng.id}:uninstall"))
            opts.append(None)
        return opts

    def engine_detail(self, oid: str | None) -> Text:
        t = Text()
        if oid == "eng-act:check":
            t.append("Check every engine's GitHub releases now (otherwise cached for an hour).\n", style="")
            return t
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
            t.append("\nEnter runs './install.sh gpus' in this terminal to detect again.\n"
                     "Switch between registered GPUs in Server & presets.", style="dim")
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
        if act == "deps":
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
            for m in eng.models.values():
                s = info.models.get(m.id)
                ok = s and s.present
                t.append(f"  {'✓' if ok else '○'} {m.name}\n", style="green" if ok else "")
                t.append(f"      {m.id} · ~{m.size_gib:.0f} GiB · {s.note if s else '…'} · {mdl.fmt_size(s.size if s else 0)} on disk\n",
                         style="dim")
        elif act == "custom":
            prof = eng.profile_for(self.ctx.gpu)
            if not prof:
                t.append("No GPU profile matches the selected GPU. Add the card header\n"
                         "gpu-db/cards/<card>.toml (from _template.toml), then copy\n"
                         "engines/_template.gpu-profile.toml to\n"
                         f"engines/{eng.id}/gpu-profiles/<card>/_default.toml to add one.", style="yellow")
            else:
                t.append(f"Profile  {prof.name}\n", style="bold")
                if prof.dir.is_relative_to(eng.dir):
                    t.append(f"  curated:  {prof.dir.relative_to(eng.dir.parent.parent)}/_default.toml (replaced on updates)\n")
                t.append(f"  yours:    {prof.custom_file}  {'' if prof.custom_file.exists() else '(not created yet)'}\n")
                if prof.legacy_custom_file.exists():
                    t.append(f"  older:    {prof.legacy_custom_file.name} next to the curated file (still read)\n", style="dim")
                t.append("\nYour presets survive updates and go into Model setup → Export. A preset with the same\n"
                         "id as a curated one replaces it; a new id adds one. Enter opens your file in $EDITOR "
                         f"({os.environ.get('EDITOR') or 'nano'}); Model setup makes presets without editing.\n", style="dim")
                for p in prof.presets:
                    t.append(f"  {'🤖' if p.ai_tuned else '✎' if p.origin == 'custom' else '·'} {p.id:<16} {p.name}\n",
                             style="magenta" if p.ai_tuned else "cyan" if p.origin == "custom" else "")
        elif act == "uninstall":
            t.append("Deletes the engine's source and build and its logs.\n"
                     f"  {eng.src_dir(self.ctx.cfg)}\n"
                     "Models and system packages stay.", style="")
        return t

    def engine_action(self, oid: str) -> None:
        if oid == "eng-act:check":
            self.notify("Checking engine releases on GitHub…")
            self.refresh_engines(releases=True, force=True)
            return
        if oid == "eng-act:self":
            self.act_self_versions()
            return
        if oid == "eng-act:gpus":
            self.run_in_terminal("Detect GPUs", [[str(self.repo_root / "install.sh"), "gpus"]], after=self.reload_context)
            return
        _, eid, act = oid.split(":", 2)
        eng = self.ctx.engines[eid]
        if eng.scaffold:
            self.notify(f"{eng.name} is a scaffold module: nothing to do yet", severity="warning")
            return
        if self.jobs.active(eid) and act not in ("models", "custom"):
            self.notify(f"{eng.name} is busy: {self.jobs.active(eid)[0].title}", severity="warning")
            return
        {"deps": self.act_deps, "install": self.act_install_latest, "versions": self.act_versions, "optimize": self.act_optimize,
         "models": self.act_models, "custom": self.act_custom, "uninstall": self.act_uninstall}[act](eng)

    # --------------------------------------------------- the CLI itself --
    def act_self_versions(self) -> None:
        self.notify("Fetching ik-local-ai-cli releases…")
        self._fetch_self_versions()

    @work(thread=True, exclusive=True, group="selfupdate")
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
                self._engines_built_for = None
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
        if st.engine is eng and st.phase in ("starting", "ready", "unloaded", "external"):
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
        if st.engine is eng and st.phase in ("starting", "ready", "unloaded", "external"):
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
                self.settings.patches_off = Settings.load().patches_off      # the app saves its own copy
                self._start_install(eng, rel.tag)
        self.with_support_check(eng, "install", go)

    def _start_install(self, eng: Engine, ref: str) -> None:
        st = self.manager.state
        if st.engine is eng and st.phase in ("starting", "ready", "unloaded", "external"):
            self._stop_then(lambda: self._start_install(eng, ref))
            return
        log = eng.log_dir / "install.log"
        if log.exists():
            log.rename(log.with_suffix(".log.1"))
        res = self.jobs.start(eng.id, f"build {ref}", log, lambda job: updates.install(self.ctx, eng, ref, job))
        if isinstance(res, str):
            self.notify(res, severity="error")
        else:
            self.notify(f"Building {eng.name} {ref} — follow it in Logs (l) → {eng.name} install", timeout=10)

    # ------------------------------------------------------------ models --
    def act_models(self, eng: Engine) -> None:
        info = self.engine_info.get(eng.id, EngineInfo())
        items = []
        for m in eng.models.values():
            s = info.models.get(m.id) or mdl.status(m, self.ctx.cfg.models_dir)
            items.append((m.id, Text.assemble(("✓ " if s.present else "○ ", "green" if s.present else ""), m.name,
                                              (f"   {s.note}", "dim")), False))
        if not items:
            self.notify(f"{eng.name} has no model manifests")
            return

        def detail(mid: str) -> Text:
            m = eng.models[mid]
            s = mdl.status(m, self.ctx.cfg.models_dir)
            t = Text.assemble((m.name + "\n", "bold"), (m.description + "\n\n", ""))
            t.append(f"~{m.size_gib:.1f} GiB · needs ≥ {m.min_vram_gib:.0f} GiB VRAM, ≥ {m.min_ram_gib:.0f} GiB RAM\n", style="dim")
            if self.ctx.gpu and self.ctx.gpu.vram_gib and m.min_vram_gib > self.ctx.gpu.vram_gib:
                t.append(f"⚠ more VRAM than the selected GPU has ({self.ctx.gpu.vram_gib:.0f} GiB)\n", style="yellow")
            for s_ in m.sources:
                t.append(f"  hf.co/{s_.repo}  [{', '.join(s_.include)}] → {self.ctx.cfg.models_dir / s_.dest}\n", style="dim")
            for d in m.dirs(self.ctx.cfg.models_dir) if m.method == "helper" else []:
                t.append(f"  {d}  (via {eng.helper.name} download)\n", style="dim")
            t.append(f"\nOn disk: {mdl.fmt_size(s.size)} · {s.note}\n")
            users = [p.id for prof in eng.profiles for p in prof.presets if p.model == mid]
            if users:
                t.append(f"Used by presets: {', '.join(users)}\n", style="dim")
            return t

        def picked(mid: str | None) -> None:
            if not mid:
                return
            m = eng.models[mid]
            s = mdl.status(m, self.ctx.cfg.models_dir)
            choices = [("download", "Resume download" if s.size and not s.present else
                        ("Download again / repair" if s.present else "Download"), "bold green"),
                       ("verify", "Verify (size + sha256)", ""), ("delete", "Delete files", "red"), ("cancel", "Cancel", "")]
            self.push_screen(ConfirmScreen(m.name, detail(mid), choices, default=0 if not s.present else 1),
                             lambda r: self._model_action(eng, m, r))
        self.push_screen(PickScreen(f"{eng.name} — models", items, detail), picked)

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
            st = self.manager.state
            if st.preset and st.preset.model == m.id and st.phase in ("starting", "ready", "unloaded"):
                self.notify("That model is in use by the running server; stop it first", severity="error")
                return
            self.push_screen(ConfirmScreen(f"Delete {m.name}?",
                                           f"Deletes its files from {self.ctx.cfg.models_dir}. Files shared with "
                                           "another downloaded model are kept.",
                                           [("cancel", "Cancel", "bold"), ("delete", "Delete", "red")]),
                             lambda r: r == "delete" and self._delete_model(eng, m))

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

    # ---------------------------------------------------- custom presets --
    def act_custom(self, eng: Engine) -> None:
        prof = eng.profile_for(self.ctx.gpu)
        if not prof:
            self.notify("No GPU profile for the selected GPU (see engines/_template.gpu-profile.toml)", severity="warning")
            return
        f = prof.custom_file
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            base = prof.preset(prof.default_preset) or (prof.presets[0] if prof.presets else None)
            lines = [f"# YOUR presets for {prof.name} ({eng.name}).",
                     "# Kept by updates; saved by Model setup → Export. Same format as _default.toml:",
                     "# a preset with the same id as a default one replaces it, a new id adds one.",
                     "# Preset ids must be unique across engines (used by --preset).", ""]
            if base:
                lines += ["[[preset]]", f'id          = "{base.id}-custom"', f'name        = "{base.variant} (custom)"',
                          f'model       = "{base.model}"', f'description = "Copy of {base.id}; edit freely."',
                          "env = { " + ", ".join(f'{k} = "{v}"' for k, v in base.env.items()) + " }", ""]
            f.write_text("\n".join(lines))
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("nano" if shutil.which("nano") else "vi")
        self.run_in_terminal(f"Editing {f.name}", [shlex.split(editor) + [str(f)]], pause=False,
                             after=lambda: self._custom_saved(f))

    def _custom_saved(self, f) -> None:
        try:
            tomllib.loads(f.read_text())
        except tomllib.TOMLDecodeError as exc:
            self.notify(f"{f.name} has a TOML error, its presets are ignored: {exc}", severity="error", timeout=15)
        self.reload_context()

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
        if st.engine is eng and st.phase in ("starting", "ready", "unloaded", "external"):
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
    def run_in_terminal(self, title: str, cmds: list[list[str]], after=None, pause: bool = True) -> None:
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
        self.notify(f"{title}: {'done' if rc == 0 else f'failed (exit {rc})'}", severity="information" if rc == 0 else "error")
