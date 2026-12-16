"""ik-local-ai-cli — terminal UI for the engine modules in engines/.

Navigation: ↑/↓ move, Enter selects, → / Enter enters a view, Esc goes back
to the menu. Shortcuts are listed in the footer.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (ContentSwitcher, DataTable, Footer, Header, Label, ListItem,
                             ListView, OptionList, Static)
from textual.widgets.option_list import Option
from textual_plotext import PlotextPlot

from . import models as mdl
from . import updates
from .config import REPO_ROOT, SUPPORTED, Context, Engine, GpuProfile, Preset
from .engines_ui import SUPPORT_STYLE, EngineInfo, EnginesMixin
from .idle import Settings, fmt_minutes
from .jobs import JobRunner
from .screens import MODAL_CSS, ConfirmScreen, IdleScreen, LogScreen
from .provider import Controller, make_router
from .server import ServerManager, port_pid
from .stats import HISTORY, StatsCollector
from .storage import collect, human

PHASE_STYLE = {
    "stopped": ("○ stopped", "grey62"), "starting": ("◐ loading model…", "yellow"),
    "ready": ("● running", "green"), "stopping": ("◑ stopping…", "yellow"),
    "external": ("● running (outside GUI)", "cyan"), "crashed": ("✖ exited with error", "red"),
    "unloaded": ("◌ unloaded (idle)", "cyan"),
}


def fmt_uptime(t0: float) -> str:
    if not t0:
        return "—"
    s = int(time.time() - t0)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ============================================================== main view ==
class MainScreen(Screen):
    BINDINGS = [
        Binding("escape", "focus_nav", "Menu"),
        Binding("right", "focus_content", "Enter view", show=False),
        Binding("left", "focus_nav", "Menu", show=False),
        Binding("l", "app.open_logs", "Logs"),
        Binding("r", "refresh_view", "Refresh", show=False),
        Binding("q", "app.quit_app", "Quit"),
    ]

    NAV = [("dashboard", "◉  Dashboard"), ("server", "▶  Server & presets"), ("engines", "⚙  Engines"),
           ("storage", "▤  Models & storage"), ("logs", "≡  Logs (live) ↗"), ("quit", "⏻  Quit")]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="sidebar"):
                yield ListView(*[ListItem(Label(t), id=f"nav-{i}") for i, t in self.NAV], id="nav")
                yield Static(id="side-status")
            with ContentSwitcher(id="content", initial="dashboard"):
                with Vertical(id="dashboard"):
                    yield Static(id="dash-status")
                    with Grid(id="plots"):
                        yield PlotextPlot(id="plot-gen")
                        yield PlotextPlot(id="plot-prefill")
                        yield PlotextPlot(id="plot-mem")
                        yield PlotextPlot(id="plot-gpu")
                    yield Static(id="dash-counters")
                with Horizontal(id="server"):
                    yield OptionList(id="server-menu")
                    with VerticalScroll(id="server-detail-wrap"):
                        yield Static(id="server-detail")
                with Horizontal(id="engines"):
                    yield OptionList(id="engines-menu")
                    with VerticalScroll(id="engines-detail-wrap"):
                        yield Static(id="engines-detail")
                with Vertical(id="storage"):
                    yield Static(id="storage-summary")
                    yield DataTable(id="storage-table", cursor_type="row", zebra_stripes=True)
                    with VerticalScroll(id="storage-files-wrap"):
                        yield Static(id="storage-files")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#nav", ListView).focus()
        t = self.query_one("#storage-table", DataTable)
        t.add_columns("Engine", "Type", "Name", "Path", "Size", "Note")

    # ---------------------------------------------------------- navigation --
    @on(ListView.Highlighted, "#nav")
    def _nav_highlight(self, ev: ListView.Highlighted) -> None:
        key = (ev.item.id or "").removeprefix("nav-") if ev.item else ""
        if key in ("dashboard", "server", "engines", "storage"):
            self.query_one("#content", ContentSwitcher).current = key
            if key == "storage":
                self.app.refresh_storage(force=False)
            self.app.tick()

    @on(ListView.Selected, "#nav")
    def _nav_select(self, ev: ListView.Selected) -> None:
        key = (ev.item.id or "").removeprefix("nav-")
        if key == "logs":
            self.app.action_open_logs()
        elif key == "quit":
            self.app.action_quit_app()
        else:
            self.action_focus_content()

    def action_focus_nav(self) -> None:
        self.query_one("#nav", ListView).focus()

    def action_focus_content(self) -> None:
        if self.focused is not self.query_one("#nav"):
            return
        cur = self.query_one("#content", ContentSwitcher).current
        target = {"server": "#server-menu", "engines": "#engines-menu", "storage": "#storage-table"}.get(cur)
        if target:
            self.query_one(target).focus()

    def action_refresh_view(self) -> None:
        cur = self.query_one("#content", ContentSwitcher).current
        if cur == "storage":
            self.app.refresh_storage(force=True)
        elif cur == "engines":
            self.app.refresh_engines(releases=False)


class LocalAIApp(EnginesMixin, App):
    TITLE = "ik-local-ai-cli"
    CSS = """
    #sidebar { width: 30; border-right: tall $primary-darken-2; }
    #nav { height: auto; }
    #nav > ListItem { padding: 0 1; }
    #side-status { padding: 1 1; color: $text-muted; }
    #dash-status { height: auto; padding: 0 1; border-bottom: solid $primary-darken-3; }
    #plots { grid-size: 2 2; grid-gutter: 0 1; height: 1fr; }
    #dash-counters { height: auto; padding: 0 1; border-top: solid $primary-darken-3; }
    #server-menu { width: 52; border: none; }
    #engines-menu { width: 44; border: none; }
    #server-detail-wrap, #engines-detail-wrap { padding: 0 2; border-left: solid $primary-darken-3; }
    #storage-summary { height: auto; padding: 0 1 1 1; }
    #storage-table { height: auto; max-height: 50%; }
    #storage-files-wrap { padding: 1 1; border-top: solid $primary-darken-3; }
    """ + MODAL_CSS
    BINDINGS = [Binding("ctrl+c", "quit_app", "Quit", show=False, priority=True)]

    def __init__(self, args=None) -> None:
        super().__init__()
        self.args = args
        self.repo_root = REPO_ROOT
        self.ctx = Context()
        self.manager = ServerManager(self.ctx)
        self.manager.wake_cb = self._wake_blocking
        self._ui_thread = threading.get_ident()   # the app runs on the thread that built it
        self.jobs = JobRunner()
        # job callbacks come from the UI thread (job start) and from the job's own thread (job end)
        self.jobs.on_change = lambda job: self._on_ui(self._job_changed, job)
        self.settings = Settings.load()
        self._unloading = False
        self.stats = StatsCollector(self.manager, self.ctx.vram_gib)
        self.selected: Preset | None = None
        self.storage = None
        self._storage_busy = False
        self._quitting = False
        self._menu_built_for: tuple | None = None
        self._engines_built_for: tuple | None = None
        self.engine_info: dict[str, EngineInfo] = {}
        self._told_updates = False
        # model provider (provider.py): one endpoint, loads the requested preset
        self.router = None
        self.provider_note = ""
        self.provider_models: list = []
        self._provider_scan_at = 0.0
        self._invalidate_catalog = lambda: None
        self.ctl = Controller(self.ctx, self.manager,
                              start_on_main=lambda p: self._on_ui(self._provider_start, p),
                              say=lambda m: self._on_ui(self.notify, m, timeout=8),
                              quitting=lambda: self._quitting)

    # ------------------------------------------------------------ lifecycle --
    def on_mount(self) -> None:
        self.push_screen(MainScreen())
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, self._on_signal)
        self._pick_default_preset(getattr(self.args, "preset", None))
        self.stats.start()
        self._start_provider()
        self.set_interval(1.0, self.tick)
        self.refresh_engines(releases=True)
        for w in self.ctx.warnings:
            self.notify(w, severity="warning", timeout=10)
        if not self.ctx.cfg.exists:
            self.notify("No ~/.config/ik-local-ai/config.toml: run ./install.sh first", severity="warning", timeout=15)

    def _start_provider(self) -> None:
        port = self.ctx.cfg.provider_port
        if not port:
            self.provider_note = "off ([provider] port = 0 in config.toml)"
            return
        other = port_pid(port)
        if other:
            self.provider_note = (f"port {port} is served by another ik-local-ai-cli (pid {other}), e.g. the "
                                  "background service: systemctl --user stop ik-local-ai")
            self.notify(f"Model provider: {self.provider_note}", severity="warning", timeout=12)
            return
        self.router, self._invalidate_catalog = make_router(
            self.ctx, self.manager, self.ctl.ensure, default_id=lambda: self.selected.id if self.selected else None,
            on_activity=self.manager.touch, unload=self.ctl.unload,
            idle_minutes=lambda: self.settings.idle_unload_minutes)
        if err := self.router.start():
            self.provider_note = err
            self.router = None
            self.notify(f"Model provider not available: {err}", severity="error", timeout=12)

    def _provider_start(self, p: Preset) -> str | None:
        """Main thread: load a preset because a provider request asked for it."""
        err = self.manager.start(p)
        if err:
            self.notify(f"Provider could not load {p.name}: {err}", severity="error", timeout=10)
            return err
        self.selected = p
        self.settings.last_preset = p.id
        try:
            self.settings.save()
        except OSError:
            pass
        self.stats.reset_rates()
        self._menu_built_for = None
        self.notify(f"Provider request: loading {p.name}…", timeout=8)
        self.tick()
        return None

    @work(thread=True, exclusive=True, group="provider")
    def _scan_provider(self) -> None:
        if self.router:
            models = self.router.entries()
            self.call_from_thread(setattr, self, "provider_models", models)

    def _on_signal(self, signum, frame) -> None:   # terminal closed / killed: stop our server
        if self.router:
            self.router.stop()
        self.jobs.cancel_all()
        self.manager.shutdown()
        self.stats.stop()
        os._exit(0)

    def on_unmount(self) -> None:
        if self.router:
            self.router.stop()
        self.jobs.cancel_all()
        self.manager.shutdown()
        self.stats.stop()

    def _pick_default_preset(self, wanted: str | None = None) -> None:
        presets = self.ctx.presets()
        if wanted:
            hit = next((p for _, _, p in presets if p.id == wanted), None)
            if hit:
                self.selected = hit
                return
            self.notify(f"Preset '{wanted}' is not available for this GPU", severity="warning")
        for keep in (self.selected.id if self.selected else "", self.settings.last_preset):
            hit = next((p for _, _, p in presets if p.id == keep), None)
            if hit:
                self.selected = hit
                return
        # default preset of the preferred supported engine (engine.toml priority); else the first preset
        ranked = sorted(presets, key=lambda x: (x[0].support_for(self.ctx.gpu).status != SUPPORTED, -x[0].priority))
        for eng, prof, p in ranked:
            if p.id == prof.default_preset:
                self.selected = p
                return
        self.selected = ranked[0][2] if ranked else None

    def reload_context(self) -> None:
        """Re-read config, GPU registry and engine modules (after edits / installer)."""
        self.ctx.reload()
        self.manager.clear_cache()
        self._invalidate_catalog()
        self._provider_scan_at = 0.0
        self.stats.vram_total_gib = self.ctx.vram_gib
        self._pick_default_preset()
        self._menu_built_for = self._engines_built_for = None
        self.storage = None
        for w in self.ctx.warnings:
            self.notify(w, severity="warning", timeout=10)
        self.refresh_engines(releases=False)

    def _on_ui(self, fn, *args, **kwargs):
        """Run fn on the UI thread from any thread. call_from_thread raises when already on it."""
        if threading.get_ident() == self._ui_thread:
            return fn(*args, **kwargs)
        return self.call_from_thread(fn, *args, **kwargs)

    def _job_changed(self, job) -> None:
        self._engines_built_for = None
        if job.status == "ok":
            self.notify(f"{job.engine}: {job.title} finished", timeout=8)
        elif job.status in ("failed", "cancelled"):
            self.notify(f"{job.engine}: {job.title} {job.status}: {job.message}", severity="error", timeout=15)
        if job.status != "running":
            self._invalidate_catalog()
            self._provider_scan_at = 0.0
            self.storage = None
            self.manager.clear_cache()
            self.refresh_engines(releases=False)
        self.tick()

    # ------------------------------------------------------------- actions --
    def action_open_logs(self) -> None:
        sources: list[tuple[str, Path]] = []
        start = 0
        for eng in self.ctx.engines.values():
            if eng.scaffold:
                continue
            lf = self.manager.engine_paths(eng).get("LOG_FILE") or str(eng.log_dir / "server.log")
            if self.manager.state.engine is eng:
                start = len(sources)
            sources.append((f"{eng.name} server", Path(lf)))
            sources.append((f"{eng.name} install", eng.log_dir / "install.log"))
            sources.append((f"{eng.name} models", eng.log_dir / "models.log"))
        busy = self.jobs.active()
        if busy:
            start = next((i for i, (_, p) in enumerate(sources) if p == busy[0].log_file), start)
        self.push_screen(LogScreen(sources, start))

    def action_quit_app(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.jobs.cancel_all()
        if self.manager.state.owned and self.manager.state.phase in ("starting", "ready", "unloaded"):
            self.notify("Stopping the server started by this GUI…", timeout=20)
            self._stop_then(self.exit)
        else:
            self.exit()

    def _model_name(self, p: Preset) -> str:
        eng = self.ctx.engines.get(p.engine)
        m = eng.models.get(p.model) if eng else None
        return m.name if m else (p.model or "—")

    def preflight(self, eng: Engine, p: Preset) -> str | None:
        """Hard blockers before starting a preset (warnings are asked separately)."""
        info = self.engine_info.get(eng.id, EngineInfo())
        if eng.scaffold:
            return f"{eng.name} is a scaffold module"
        if self.jobs.active(eng.id):
            return f"{eng.name} is busy: {self.jobs.active(eng.id)[0].title}"
        if info.checked and not info.version:
            return f"{eng.name} is not installed: Engines → {eng.name} → Install"
        m = eng.models.get(p.model)
        if p.model and not m:
            return f"preset '{p.id}' uses unknown model '{p.model}'"
        if m and not mdl.status(m, self.ctx.cfg.models_dir).present:
            return f"model not downloaded: Engines → {eng.name} → Models → {m.name}"
        return None

    def start_selected(self) -> None:
        p = self.selected
        if not p:
            self.notify("Select a preset first", severity="warning")
            return
        eng = self.ctx.engines[p.engine]
        if err := self.preflight(eng, p):
            self.notify(err, severity="error", timeout=10)
            return
        info = self.engine_info.get(eng.id, EngineInfo())

        def go() -> None:
            if info.other_gpu:
                self.notify(f"{eng.name}: {info.other_gpu}", severity="warning", timeout=12)
            err = self.manager.start(p)   # main thread on purpose (PDEATHSIG)
            if err:
                self.notify(err, severity="error", timeout=8)
            else:
                self.settings.last_preset = p.id
                try:
                    self.settings.save()
                except OSError:
                    pass
                self.stats.reset_rates()
                self.notify(f"Starting {p.name} — bound to this window; quitting stops it.")
            self.tick()
        self.with_support_check(eng, "start", go)

    @work(thread=True, group="server")
    def _stop_then(self, after=None) -> None:
        msg = self.manager.stop()
        self.call_from_thread(self.notify, msg)
        if after:
            self.call_from_thread(after)
        self.call_from_thread(self.tick)

    def stop_server(self) -> None:
        if self.manager.state.phase in ("stopped", "crashed"):
            self.notify("Server is not running")
            return
        self._stop_then()

    def restart_server(self) -> None:
        if self.manager.state.phase in ("stopped", "crashed"):
            self.start_selected()
        else:
            self._stop_then(self.start_selected)

    def switch_gpu(self) -> None:
        if len(self.ctx.gpus) < 2:
            self.notify("Only one GPU registered (Engines → GPU to detect again)")
            return
        if self.manager.state.phase in ("starting", "ready", "unloaded"):
            self.notify("Stop the server before switching GPU", severity="warning")
            return
        i = next((n for n, g in enumerate(self.ctx.gpus) if self.ctx.gpu and g.id == self.ctx.gpu.id), 0)
        self.ctx.select_gpu(self.ctx.gpus[(i + 1) % len(self.ctx.gpus)].id)
        self.notify(f"GPU: {self.ctx.gpu.label}")
        self.reload_context()

    # --------------------------------------------------------- idle unload --
    def _wake_blocking(self) -> str | None:
        """Called by the wake proxy (worker thread) when a request arrives while
        the model is not loaded. Blocks until it is ready; returns an error or None."""
        deadline = time.time() + 900
        while time.time() < deadline:
            if self._quitting:
                return "local-ai is shutting down"
            st = self.manager.state
            if st.phase == "ready":
                return None
            if st.phase == "unloaded":
                err = self.call_from_thread(self._reload_from_idle)   # Popen on the main thread (PDEATHSIG)
                if err:
                    return err
            elif st.phase == "crashed":
                return f"the engine exited with code {st.exit_code} while loading (see the log view)"
            elif st.phase in ("stopped", "external"):
                return "the server was stopped"
            time.sleep(0.25)
        return "timed out waiting for the model to load"

    def _reload_from_idle(self) -> str | None:
        st = self.manager.state
        if st.phase != "unloaded" or not st.preset:
            return None
        err = self.manager.start(st.preset)
        if err:
            self.notify(f"Could not reload the model: {err}", severity="error", timeout=10)
            return err
        self.stats.reset_rates()
        self.notify(f"Request received — loading {st.preset.name} again…", timeout=8)
        self.tick()
        return None

    def _check_idle(self) -> None:
        st = self.manager.state
        if not st.owned:
            return
        snap, proxy, router = self.stats.snap, self.manager.proxy, self.router
        if st.phase in ("starting", "ready") and (snap.running > 0 or snap.waiting > 0 or snap.activity != "idle"
                                                 or (proxy and proxy.waiting)
                                                 or (router and (router.inflight or router.waiting))):
            self.manager.touch()
        m = self.settings.idle_unload_minutes
        if m and st.phase == "ready" and not self._unloading and self.manager.idle_seconds() >= m * 60:
            self.unload_model(f"no requests for {fmt_minutes(m)}")

    def unload_model(self, reason: str) -> None:
        if self._unloading:
            return
        self._unloading = True
        self._unload_worker(reason)

    @work(thread=True, group="server")
    def _unload_worker(self, reason: str) -> None:
        try:
            ok = self.manager.unload()
        finally:
            self._unloading = False
        if ok:
            self.call_from_thread(self.notify, f"Model unloaded ({reason}); VRAM freed. "
                                  "The next request loads it again.", timeout=12)
        self.call_from_thread(self.tick)

    def choose_idle(self) -> None:
        def apply(val: int | None) -> None:
            if val is None:
                return
            self.settings.idle_unload_minutes = val
            try:
                self.settings.save()
            except OSError as exc:
                self.notify(f"Could not save the setting: {exc}", severity="error")
            self.notify("Auto-unload: off" if not val else f"Auto-unload after {fmt_minutes(val)} without requests")
            self._menu_built_for = None
            self.tick()
        self.push_screen(IdleScreen(self.settings.idle_unload_minutes), apply)

    def idle_text(self, st) -> str:
        m = self.settings.idle_unload_minutes
        if st.phase == "unloaded":
            return f"unloaded {fmt_uptime(st.unloaded_at)} ago · next request reloads it"
        if not m:
            return "off"
        if st.owned and st.phase == "ready":
            left = max(0, m * 60 - self.manager.idle_seconds())
            return f"after {fmt_minutes(m)} idle · in {fmt_uptime(time.time() - left)}"
        if st.phase == "external":
            return f"{fmt_minutes(m)} (only for servers started here)"
        return f"after {fmt_minutes(m)} idle"

    # ---------------------------------------------------------------- tick --
    def tick(self) -> None:
        self._check_idle()
        if self.router and time.time() - self._provider_scan_at > 15:
            self._provider_scan_at = time.time()
            self._scan_provider()
        if not isinstance(self.screen, MainScreen):
            return
        scr = self.screen
        st = self.manager.state
        snap = self.stats.snap
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        gpu = self.ctx.gpu
        self.sub_title = gpu.label if gpu else "no GPU registered"
        side = Text.assemble(
            ("Server\n", "bold"), (label + "\n", color),
            (f"{st.engine.name}\n" if st.engine else ""),
            (f"{st.url}\n" if st.url else "", "underline"),
            ("\nGPU\n", "bold"), f"{gpu.name if gpu else 'none'}\n", (f"{gpu.vendor}/{gpu.arch}\n" if gpu else "", "dim"),
            ("\nPreset\n", "bold"), (f"{self.selected.name}" if self.selected else "—", "dim"),
            ("\n\nModel provider\n", "bold"),
            (f"{self.router.url}\n" if self.router else "", "underline"),
            (f"{len(self.provider_models)} models" if self.router else "not served here", "dim"))
        r = self.router
        if r and (r.waiting or r.swapping):
            side.append(f"\n{r.waiting} request(s) waiting for a model" + (" · switching" if r.swapping else ""),
                        style="yellow")
        for j in self.jobs.active():
            pct = f" {j.progress * 100:.0f}%" if j.progress is not None else ""
            side.append(f"\n\n⚙ {j.engine}: {j.title}{pct}", style="yellow")
        ups = [e for e, i in self.engine_info.items() if i.updates and i.version]
        if ups:
            side.append(f"\n\n↑ updates: {', '.join(ups)}", style="green")
        scr.query_one("#side-status", Static).update(side)
        cur = scr.query_one("#content", ContentSwitcher).current
        if cur == "dashboard":
            self._update_dashboard(scr, st, snap, label, color)
        elif cur == "server":
            self._update_server_menu(scr, st)
        elif cur == "engines":
            self._update_engines_menu(scr)

    def _update_dashboard(self, scr, st, snap, label, color) -> None:
        alive = st.phase in ("starting", "ready", "stopping", "external")
        bound = ("yes — quitting the GUI stops it" if st.owned and (alive or st.phase == "unloaded") else
                 "no (started outside the GUI)" if st.phase == "external" else "—")
        preset = st.preset.name if st.preset else ("unknown (external)" if st.phase == "external" else "—")
        status = Text.assemble(
            ("State ", "bold"), (label, color), "    ", ("Engine ", "bold"), (st.engine.name if st.engine else "—"),
            "    ", ("Model ", "bold"), (self._model_name(st.preset) if st.preset else "—"),
            "\n", ("Preset ", "bold"), preset, "    ", ("PID ", "bold"), str(st.pid or "—"),
            "    ", ("Uptime ", "bold"), fmt_uptime(st.started_at) if alive else "—",
            "    ", ("Endpoint ", "bold"), (st.url or "—", "underline"),
            "\n", ("Bound to GUI ", "bold"), bound,
            "    ", ("Auto-unload ", "bold"), self.idle_text(st),
            (f"   (reloaded {st.reloads}×)" if st.reloads else "", "dim"))
        if st.phase == "crashed":
            status.append(f"\nExited with code {st.exit_code} — open Logs (l) to see why", style="red")
        scr.query_one("#dash-status", Static).update(status)

        se = self.stats.series
        now = snap.t or time.time()
        events = [e for e in list(se.events) if now - e.t <= HISTORY]
        ev_x = [e.t - now for e in events]

        self._title(scr, "plot-gen", "Generation tok/s  (line: live · ●: per request)", "Generation tok/s")
        self._title(scr, "plot-prefill", "Prompt processing tok/s  (drawn when a request finishes)", "Prefill tok/s")
        # 1) generation: live aggregate line + per-request decode speed markers
        dec = [(x, e.decode_tps) for x, e in zip(ev_x, events) if e.decode_tps]
        self._plot(scr, "plot-gen",
                   lines=[(list(se.gen_tps), "live, all requests", "green")],
                   points=[([x for x, _ in dec], [y for _, y in dec], "decode per request", "yellow", "left")])
        # 2) prompt processing per request (left axis) + TTFT (right axis)
        # TTFT is shown in the text area only
        self._plot(scr, "plot-prefill", lines=[(list(se.prefill_tps), "prefill tok/s", "cyan")])
        # 3) memory, 4) GPU
        # Drawn in order, last on top: server RSS is often ~equal to host RAM used
        # (the server is most of it), so RSS goes first and host RAM over it.
        # Current values are in the labels so overlapping lines stay readable.
        # values (used / total) live in the text area; the plot shows the trend
        mem_lines = [(list(se.rss), "server RSS", "yellow"), (list(se.ram), "host RAM", "cyan")]
        if snap.vram_used_gib is not None:
            mem_lines.append((list(se.vram), "VRAM", "red"))
        peak = max([v for ys, _, _ in mem_lines for v in ys] + [1.0])
        self._title(scr, "plot-mem", "Memory  GiB", "Memory GiB")
        self._plot(scr, "plot-mem", lines=mem_lines, ymax=peak * 1.25)   # scale to the data, not to 51 GiB
        gpu_plot = scr.query_one("#plot-gpu", PlotextPlot)
        if self.stats.gpu.available:
            gpu_plot.plt.title("GPU utilisation  %" + ("" if snap.gpu_util is not None else "  (waiting for counters…)"))
            self._plot(scr, "plot-gpu", lines=[(list(se.gpu), "busiest engine %", "yellow")], ymax=100)
        else:
            gpu_plot.plt.title("GPU utilisation  % — n/a (needs WSL + powershell.exe)")
            self._plot(scr, "plot-gpu", lines=[], ymax=100)

        # ---- counters
        def f(v, fmt, unit=""):
            return (format(v, fmt) + unit) if v is not None else "—"
        vram = (f"{snap.vram_used_gib:.1f} / {snap.vram_total_gib or 0:.0f} GiB"
                if snap.vram_used_gib is not None else "n/a")
        acc = f"{snap.accept_ratio * 100:.0f}%" if snap.accept_ratio is not None else "—"
        act_style = {"generating": "green", "prefilling": "cyan", "idle": "grey62"}[snap.activity]
        now_txt = (f"generating {snap.gen_tps:,.0f} tok/s" if snap.activity == "generating" else
                   "prefilling prompt…" if snap.activity == "prefilling" else "idle")
        metrics_note = "" if snap.metrics_ok or st.phase in ("stopped", "crashed") else "  (metrics unavailable)"
        last = snap.last
        last_txt = "—"
        if last:
            ago = int(now - last.t)
            cached = f", {last.cached_tokens:,} cached" if last.cached_tokens else ""
            last_txt = (f"TTFT {f(last.ttft, '.2f', ' s')} · prefill {f(last.prefill_tps, ',.0f', ' tok/s')}"
                        f" · decode {f(last.decode_tps, ',.1f', ' tok/s')} · {last.prompt_tokens:,} prompt tok{cached}"
                        f"{' · ' + str(last.n) + ' requests' if last.n > 1 else ''} · {ago}s ago")
        scr.query_one("#dash-counters", Static).update(Text.assemble(
            ("Now ", "bold"), (now_txt, act_style),
            "   ", ("Requests ", "bold"), f"{snap.running} running / {snap.waiting} queued", metrics_note,
            "   ", ("GPU ", "bold"), (f"{snap.gpu_util:.0f}%" if snap.gpu_util is not None else "n/a"),
            " · ", ("VRAM ", "bold"), vram,
            " · ", ("RAM ", "bold"), f"{snap.ram_used_gib:.1f} / {snap.ram_total_gib:.0f} GiB",
            " · ", ("Server ", "bold"), f"{snap.server_rss_gib:.1f} GiB · CPU {snap.server_cpu:.0f}%",
            "\n", ("Last request ", "bold"), last_txt,
            "\n", ("3 min ", "bold"), f"{snap.window_requests} req · TTFT {f(snap.avg_ttft, '.2f', ' s')}"
            f" · prefill {f(snap.avg_prefill_tps, ',.0f', ' tok/s')} · decode {f(snap.avg_decode_tps, ',.1f', ' tok/s')}",
            "   ", ("Totals ", "bold"), f"{snap.total_requests:,} req · {snap.total_generated:,} gen · "
            f"{snap.total_prompt:,} prompt tok · cache {snap.cached_ratio * 100:.0f}% · MTP {acc} · failed {snap.failed}"))

    @staticmethod
    def _title(scr, pid: str, long: str, short: str) -> None:
        """plotext drops a title wider than the plot, so pick one that fits."""
        w = scr.query_one(f"#{pid}", PlotextPlot)
        w.plt.title(long if len(long) <= w.size.width - 6 else short)

    def _plot(self, scr, pid, lines=(), points=(), ymax=None) -> None:
        """lines: [(ys, label, colour)] one value per second, newest last.
        points: [(xs, ys, label, colour, yside)] events at x = seconds ago."""
        w = scr.query_one(f"#{pid}", PlotextPlot)
        plt = w.plt
        plt.clear_data()
        has_data = False
        for ys, lab, col in lines:
            if ys:
                plt.plot(list(range(-len(ys) + 1, 1)), list(ys), label=lab, color=col, marker="braille")
                has_data = True
        right_top = 0.0
        for xs, ys, lab, col, side in points:
            if xs:
                plt.scatter(xs, ys, label=lab, color=col, marker="●", yside=side)
                has_data = True
                if side == "right":
                    right_top = max(right_top, max(ys))
        if not has_data:
            plt.plot([0], [0], color="gray")
        if ymax is None:
            left = [v for ys, _, _ in lines for v in ys] + \
                   [v for xs, ys, _, _, side in points if side == "left" for v in ys]
            ymax = max(10.0, max(left, default=0) * 1.15)
        plt.ylim(0, ymax)
        if any(side == "right" for *_, side in points):
            plt.ylim(0, max(1.0, right_top * 1.25), yside="right")
        plt.xlim(-HISTORY + 1, 0)
        plt.xlabel("seconds ago")
        w.refresh()

    # ------------------------------------------------------------ server --
    def _update_server_menu(self, scr, st) -> None:
        menu = scr.query_one("#server-menu", OptionList)
        running = st.phase in ("starting", "ready", "external", "stopping")
        unloaded = st.phase == "unloaded"
        presets = self.ctx.presets()
        key = (self.ctx.gpu.id if self.ctx.gpu else None, self.selected.id if self.selected else None,
               running, unloaded, st.phase == "ready" and st.owned, len(presets), self.settings.idle_unload_minutes,
               tuple((e, bool(i.version)) for e, i in self.engine_info.items()), len(self.ctx.gpus),
               len(self.provider_models), bool(self.router))
        if key != self._menu_built_for:
            self._menu_built_for = key
            hl = menu.highlighted
            start_label = (Text.assemble(("▶  Load now   ", "bold green"), st.preset.name if st.preset else "")
                           if unloaded else
                           Text.assemble(("▶  Start   ", "bold green"),
                                         self.selected.name if self.selected else "(select a preset)"))
            opts: list = [
                Option(start_label, id="act:start", disabled=running),
                Option(Text("■  Stop server", style="bold red" if running or unloaded else "dim"), id="act:stop",
                       disabled=not (running or unloaded)),
                Option(Text("↻  Restart with selected preset", style="bold"), id="act:restart"),
                Option(Text("⏏  Unload model now (next request reloads it)",
                            style="bold" if st.phase == "ready" and st.owned else "dim"),
                       id="act:unload", disabled=not (st.phase == "ready" and st.owned)),
                Option(Text.assemble(("⏲  Auto-unload when idle: ", "bold"),
                                     fmt_minutes(self.settings.idle_unload_minutes)), id="act:idle"),
                Option(Text.assemble(("⇄  Model provider: ", "bold"),
                                     f"{len(self.provider_models)} models" if self.router else "not served here"),
                       id="act:provider"),
            ]
            if len(self.ctx.gpus) > 1:
                opts.append(Option(Text(f"⌖  GPU: {self.ctx.gpu.label}  (Enter to switch)"), id="act:gpu"))
            opts.append(None)
            last = None
            for eng, prof, p in presets:
                if eng.id != last:
                    last = eng.id
                    info = self.engine_info.get(eng.id, EngineInfo())
                    sup = eng.support_for(self.ctx.gpu)
                    slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
                    head = Text.assemble((eng.name, "bold underline"), "  ", (slabel, sstyle))
                    if info.checked and not info.version:
                        head.append("  not installed", style="red")
                    opts.append(Option(head, disabled=True))
                mark = "●" if self.selected and p.id == self.selected.id else "○"
                tag = "  ✎" if p.origin == "custom" else ""
                opts.append(Option(Text(f" {mark} {p.name}{tag}"), id=f"preset:{p.id}"))
            if not presets:
                opts.append(Option(Text("No presets for this GPU: add a profile (engines/_template.gpu-profile.toml)",
                                        style="yellow"), disabled=True))
            menu.clear_options()
            menu.add_options(opts)
            if hl is not None and hl < menu.option_count:
                menu.highlighted = hl
            elif menu.option_count:
                menu.highlighted = 0
        self._show_detail(scr)

    def _show_detail(self, scr) -> None:
        menu = scr.query_one("#server-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        oid = opt.id if opt else None
        p = self.selected
        if oid and oid.startswith("preset:"):
            found = self.ctx.find_preset(oid.split(":", 1)[1])
            p = found[2] if found else p
        st = self.manager.state
        t = Text()
        if oid == "act:provider":
            self._provider_detail(t, st)
            scr.query_one("#server-detail", Static).update(t)
            return
        if oid in ("act:idle", "act:unload"):
            m = self.settings.idle_unload_minutes
            t.append("Auto-unload when idle\n", style="bold")
            t.append(f"  setting: {fmt_minutes(m)}" + ("  (Enter to change)\n" if oid == "act:idle" else "\n"))
            t.append(f"  state:   {self.idle_text(st)}\n\n")
            t.append("After this long without requests the engine is stopped and its VRAM\n"
                     "and RAM are freed. Clients keep using the same endpoint: the next\n"
                     "request loads the model again (~load time) and is then answered.\n"
                     "Health/metrics polls don't count as use and don't wake it.\n\n")
            t.append("Applies to servers started from this UI (or --headless), while it runs.\n"
                     "Saved in ~/.config/ik-local-ai/settings.json", style="dim")
            scr.query_one("#server-detail", Static).update(t)
            return
        gpu = self.ctx.gpu
        t.append("GPU  ", style="bold")
        t.append(f"{gpu.label if gpu else 'none registered (./install.sh gpus)'}\n")
        if gpu:
            t.append(f"  {gpu.pci} · {gpu.vram_gib:.0f} GiB · {gpu.family} · {gpu.kind}\n\n", style="dim")
        if p:
            eng = self.ctx.engines[p.engine]
            found = self.ctx.find_preset(p.id)
            prof: GpuProfile | None = found[1] if found else None
            sel = " (selected)" if self.selected and p.id == self.selected.id else "  — Enter to select"
            t.append(f"{p.name}{sel}\n", style="bold")
            t.append(f"  id {p.id} · {p.origin} preset · profile {prof.name if prof else '—'}\n", style="dim")
            sup = eng.support_for(gpu)
            slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
            t.append(f"  engine: {eng.name}  ")
            t.append(slabel + "\n", style=sstyle)
            m = eng.models.get(p.model)
            if m:
                ms = mdl.status(m, self.ctx.cfg.models_dir)
                t.append(f"  model:  {m.name}  ")
                t.append(("✓ " + ms.note) if ms.present else "✖ not downloaded (Engines → Models)",
                         style="green" if ms.present else "red")
                t.append("\n")
            if err := self.preflight(eng, p):
                t.append(f"  ✖ {err}\n", style="red")
            t.append("\n" + p.description + "\n\n")
            t.append("Settings (environment for the engine helper)\n", style="bold")
            for k, v in p.env.items():
                t.append(f"  {k:<16} {v}\n")
            info = self.manager.engine_paths(eng, p)
            if info.get("PORT"):
                t.append(f"\nEndpoint  http://{info.get('HOST', '127.0.0.1')}:{info['PORT']}/v1\n", style="bold")
            t.append(f"Headless  ik-local-ai-cli --headless --preset {p.id}\n", style="dim")
        t.append("\nServer: ", style="bold")
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        t.append(label, style=color)
        if st.preset and st.phase in ("starting", "ready") and self.selected and st.preset.id != self.selected.id:
            t.append("\n  running a different preset — choose Restart to apply the selection", style="yellow")
        scr.query_one("#server-detail", Static).update(t)

    def _provider_detail(self, t: Text, st) -> None:
        r = self.router
        t.append("Model provider\n", style="bold")
        if not r:
            t.append(f"  not served by this window: {self.provider_note}\n", style="yellow")
            return
        t.append(f"{r.url}\n", style="bold underline")
        t.append(f"requests {r.requests} · switches {r.switches} · running {r.inflight} · waiting {r.waiting}\n",
                 style="dim")
        if r.last_error:
            t.append(f"  last error: {r.last_error}\n", style="red")
        t.append("\nModels (ready presets)\n", style="bold")
        loaded = st.preset.id if st.owned and st.preset else None
        for e in self.provider_models:
            mark, style = ("●", "green") if e.preset.id == loaded and st.phase == "ready" else \
                          ("◐", "yellow") if e.preset.id == loaded else ("○", "")
            t.append(f"{mark} {e.id}\n", style=style or "bold")
            t.append(f"  {e.preset.name}\n", style="dim")
            t.append(f"  {e.base_model or e.model_name} · {e.engine.name}")
            t.append(" · text+image" if e.vision else " · text only", style="" if e.vision else "yellow")
            if e.support != "supported":
                t.append(f"  ({e.support})", style="yellow")
            t.append("\n")
        if not self.provider_models:
            t.append("  none yet: Engines → install an engine and download a model\n", style="yellow")
        t.append("\nClients send \"model\": \"<id>\" to the endpoint. A request for a model that isn't "
                 "loaded waits for running requests to finish, then the loaded model is swapped (one model "
                 "fits the GPU at a time). Only installed engines with downloaded models are listed. "
                 "Enter: rescan.", style="dim")

    @on(OptionList.OptionHighlighted, "#server-menu")
    def _menu_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_detail(self.screen)

    @on(OptionList.OptionSelected, "#server-menu")
    def _menu_select(self, ev: OptionList.OptionSelected) -> None:
        oid = ev.option.id or ""
        if oid == "act:start":
            if self.manager.state.phase == "unloaded":
                self._reload_from_idle()
            else:
                self.start_selected()
        elif oid == "act:unload":
            self.unload_model("unloaded from the menu")
        elif oid == "act:idle":
            self.choose_idle()
        elif oid == "act:stop":
            self.stop_server()
        elif oid == "act:restart":
            self.restart_server()
        elif oid == "act:gpu":
            self.switch_gpu()
        elif oid == "act:provider":
            self._invalidate_catalog()
            self._provider_scan_at = 0.0
            self.notify("Rescanning the models the provider offers…")
        elif oid.startswith("preset:"):
            found = self.ctx.find_preset(oid.split(":", 1)[1])
            if found:
                self.selected = found[2]
                self.settings.last_preset = self.selected.id
                try:
                    self.settings.save()
                except OSError:
                    pass
                self.notify(f"Preset: {self.selected.name}")
        self.tick()

    # ----------------------------------------------------------- engines --
    def _update_engines_menu(self, scr) -> None:
        menu = scr.query_one("#engines-menu", OptionList)
        key = (tuple((e, i.version, len(i.updates), i.deps_ok, i.checked,
                      sum(1 for s in i.models.values() if s.present)) for e, i in self.engine_info.items()),
               tuple((j.id, j.status, int((j.progress or 0) * 100)) for j in self.jobs.jobs[-5:]),
               self.ctx.gpu.id if self.ctx.gpu else None)
        if key != self._engines_built_for:
            self._engines_built_for = key
            hl = menu.highlighted
            menu.clear_options()
            menu.add_options(self.build_engines_menu())
            if hl is not None and hl < menu.option_count:
                menu.highlighted = hl
            elif menu.option_count:
                menu.highlighted = 0
        self._show_engine_detail(scr)

    def _show_engine_detail(self, scr) -> None:
        menu = scr.query_one("#engines-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        t = self.engine_detail(opt.id if opt else None)
        if opt and opt.id and opt.id.startswith("eng:"):
            eid = opt.id.split(":")[1]
            for j in [j for j in self.jobs.jobs if j.engine == eid][-1:]:
                t.append(f"\n\nLast job: {j.title} — {j.status}", style="bold")
                if j.progress is not None:
                    t.append(f"  {human(j.done_bytes)} / {human(j.total_bytes)} ({j.progress * 100:.0f}%)")
                if j.message:
                    t.append(f"\n  {j.message}", style="red" if j.status == "failed" else "")
                t.append("\n" + "\n".join("  " + l for l in list(j.lines)[-8:]), style="dim")
        scr.query_one("#engines-detail", Static).update(t)

    @on(OptionList.OptionHighlighted, "#engines-menu")
    def _engines_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_engine_detail(self.screen)

    @on(OptionList.OptionSelected, "#engines-menu")
    def _engines_select(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.engine_action(ev.option.id)

    # ------------------------------------------------------------- storage --
    def refresh_storage(self, force: bool = False) -> None:
        if self._storage_busy or (self.storage is not None and not force):
            return
        self._storage_busy = True
        if isinstance(self.screen, MainScreen):
            self.screen.query_one("#storage-summary", Static).update(Text("Scanning model folders…", style="yellow"))
        self._scan_storage()

    @work(thread=True, exclusive=True, group="storage")
    def _scan_storage(self) -> None:
        try:
            rep = collect(self.ctx)
        finally:
            self._storage_busy = False
        self.call_from_thread(self._show_storage, rep)

    def _show_storage(self, rep) -> None:
        self.storage = rep
        if not isinstance(self.screen, MainScreen):
            return
        scr = self.screen
        engines = sum(i.size or 0 for i in rep.items if i.kind == "engine")
        s = Text()
        s.append("Models folder: ", style="bold")
        s.append(f"{rep.root}")
        s.append(f"   (change: models_dir in ~/.config/ik-local-ai/config.toml)\n", style="dim")
        s.append(f"Models use {human(rep.unique_model_bytes)} (shared files counted once)   ·   "
                 f"engine sources/builds {human(engines)}\n")
        for m, (tot, used, free) in rep.disks.items():
            s.append(f"Disk {m}: {human(free)} free of {human(tot)} ({used / tot * 100:.0f}% used)\n", style="dim")
        s.append("Download / verify / delete models in Engines → <engine> → Models   ·   r = rescan", style="dim")
        scr.query_one("#storage-summary", Static).update(s)
        t = scr.query_one("#storage-table", DataTable)
        t.clear()
        for i, it in enumerate(rep.items):
            t.add_row(it.engine, it.kind, it.label, str(it.path).replace(str(Path.home()), "~"), human(it.size),
                      it.note, key=str(i))
        self._show_files(0)

    @on(DataTable.RowHighlighted, "#storage-table")
    def _storage_row(self, ev: DataTable.RowHighlighted) -> None:
        self._show_files(ev.cursor_row)

    def _show_files(self, row: int) -> None:
        if not self.storage or not isinstance(self.screen, MainScreen) or row >= len(self.storage.items):
            return
        it = self.storage.items[row]
        t = Text(f"{it.path}\n", style="bold")
        if it.kind == "engine":
            t.append("Engine source + build. Removed by Engines → Uninstall engine.", style="dim")
        elif not it.files:
            t.append("(no files)", style="dim")
        for name, size in it.files:
            t.append(f"  {human(size):>10}  {name}\n")
        self.screen.query_one("#storage-files", Static).update(t)


def main(args=None) -> None:
    LocalAIApp(args).run()
