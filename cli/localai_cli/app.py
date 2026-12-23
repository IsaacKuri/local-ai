"""ik-local-ai-cli — terminal UI for the engine modules in engines/.

Navigation: ↑/↓ move, Enter selects, → / Enter enters a view, Esc goes back
to the menu. Shortcuts are listed in the footer.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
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

from . import activity, enginelog
from . import models as mdl
from . import recommend as rec
from .config import DATA_DIR, REPO_ROOT, SUPPORTED, Context, Engine, Preset, is_wsl
from .engines_ui import SUPPORT_STYLE, EngineInfo, EnginesMixin
from .guard import Safeguards, Watchdog, check_load, vram_need
from .idle import Settings, fmt_minutes
from .jobs import JobRunner
from . import headroom as hr
from . import membench
from . import health, overrides
from .output_ui import OutputMixin
from .screens import MODAL_CSS, ConfirmScreen, CycleScreen, IdleScreen, LogScreen, PickScreen, SafeguardScreen
from .provider import Controller, make_router
from .server import ServerManager, port_pid
from .stats import HISTORY, StatsCollector
from .storage import human
from .downloads_ui import DownloadsMixin
from .network_ui import NetworkMixin
from .setup_ui import SetupMixin
from .storage_ui import StorageMixin, StorageTable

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

    NAV = [("dashboard", "◉  Dashboard"), ("output", "¶  Live output"), ("server", "▶  Server & presets"), ("network", "⇄  Network & keys"),
           ("engines", "⚙  Engines"),
           ("setup", "✚  Model setup"), ("downloads", "⇣  Downloads"), ("storage", "▤  Models & storage"),
           ("recommend", "★  Recommended"), ("bench", "⏱  Benchmarks"), ("logs", "≡  Logs (live) ↗"), ("quit", "⏻  Quit")]
    VIEWS = ("dashboard", "output", "server", "network", "engines", "setup", "downloads", "storage", "recommend", "bench")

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
                with Horizontal(id="output"):
                    yield OptionList(id="out-menu")
                    with Vertical(id="out-pane"):
                        yield Static(id="out-head")
                        with VerticalScroll(id="out-text-wrap"):
                            yield Static(id="out-text")
                with Horizontal(id="server"):
                    yield OptionList(id="server-menu")
                    with VerticalScroll(id="server-detail-wrap"):
                        yield Static(id="server-detail")
                with Horizontal(id="network"):
                    yield OptionList(id="net-menu")
                    with VerticalScroll(id="net-detail-wrap"):
                        yield Static(id="net-detail")
                with Horizontal(id="engines"):
                    yield OptionList(id="engines-menu")
                    with VerticalScroll(id="engines-detail-wrap"):
                        yield Static(id="engines-detail")
                with Horizontal(id="setup"):
                    yield OptionList(id="setup-menu")
                    with VerticalScroll(id="setup-detail-wrap"):
                        yield Static(id="setup-detail")
                with Horizontal(id="downloads"):
                    yield OptionList(id="dl-menu")
                    with VerticalScroll(id="dl-detail-wrap"):
                        yield Static(id="dl-detail")
                with Vertical(id="storage"):
                    yield Static(id="storage-summary")
                    yield StorageTable(id="storage-table", cursor_type="row", zebra_stripes=True)
                    with VerticalScroll(id="storage-files-wrap"):
                        yield Static(id="storage-files")
                with Horizontal(id="recommend"):
                    yield OptionList(id="rec-menu")
                    with VerticalScroll(id="rec-detail-wrap"):
                        yield Static(id="rec-detail")
                with Horizontal(id="bench"):
                    yield OptionList(id="bench-menu")
                    with VerticalScroll(id="bench-detail-wrap"):
                        yield Static(id="bench-detail")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#nav", ListView).focus()
        t = self.query_one("#storage-table", DataTable)
        t.add_columns(" ", "Size", "Status", "Name", "Kind", "Path")

    # ---------------------------------------------------------- navigation --
    @on(ListView.Highlighted, "#nav")
    def _nav_highlight(self, ev: ListView.Highlighted) -> None:
        key = (ev.item.id or "").removeprefix("nav-") if ev.item else ""
        if key in self.VIEWS:
            self.query_one("#content", ContentSwitcher).current = key
            if key == "storage":
                self.app.refresh_storage(force=False)
            if key == "recommend":
                self.app.refresh_recommendations()
            if key == "downloads":
                self.app._dl_built_for = None       # rescan half-downloaded models when the view opens
            if key == "network":
                self.app.net_refresh_windows()      # ask Windows about the forwarding (background)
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
        target = {"output": "#out-menu", "server": "#server-menu", "network": "#net-menu", "engines": "#engines-menu", "setup": "#setup-menu", "downloads": "#dl-menu", "storage": "#storage-table",
                  "recommend": "#rec-menu", "bench": "#bench-menu"}.get(cur)
        if target:
            self.query_one(target).focus()

    def action_refresh_view(self) -> None:
        cur = self.query_one("#content", ContentSwitcher).current
        if cur == "storage":
            self.app.refresh_storage(force=True)
        elif cur == "engines":
            self.app.refresh_engines(releases=False)
        elif cur == "recommend":
            self.app.refresh_recommendations()


class LocalAIApp(OutputMixin, NetworkMixin, DownloadsMixin, SetupMixin, StorageMixin, EnginesMixin, App):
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
    #out-menu { width: 40; border: none; }
    #out-pane { border-left: solid $primary-darken-3; }
    #out-head { height: auto; padding: 0 1; border-bottom: solid $primary-darken-3; }
    #out-text-wrap { padding: 0 1; }
    #rec-menu { width: 46; border: none; }
    #bench-menu { width: 44; border: none; }
    #setup-menu { width: 46; border: none; }
    #dl-menu { width: 46; border: none; }
    #net-menu { width: 46; border: none; }
    #server-detail-wrap, #engines-detail-wrap, #rec-detail-wrap, #bench-detail-wrap, #setup-detail-wrap, #dl-detail-wrap, #net-detail-wrap {
        padding: 0 2; border-left: solid $primary-darken-3; }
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
        self.stats = StatsCollector(self.manager, self.ctx.vram_gib, self.ctx.gpu)
        self.manager.sampler = self.stats.gpu
        self.selected: Preset | None = None
        self.storage = None
        self._storage_busy = False
        self._storage_init()
        self._output_init()
        self._quitting = False
        self._menu_built_for: tuple | None = None
        self._engines_built_for: tuple | None = None
        self._setup_menu_built: tuple | None = None
        self._dl_built_for: tuple | None = None
        self.engine_info: dict[str, EngineInfo] = {}
        self._told_updates = False
        # model provider (provider.py): one endpoint, loads the requested preset
        self.router = None
        self.provider_note = ""
        self.provider_models: list = []
        self._provider_scan_at = 0.0
        self._invalidate_catalog = lambda: None
        # hardware safeguards (guard.py): off unless the user turns them on
        self.sg = Safeguards.from_dict(self.settings.safeguards)
        self.watchdog = Watchdog()
        self._sg_blocked: dict[str, str] = {}     # preset id -> what it crossed (until the limits change)
        self.manager.guard = self._guard_check
        # recommendations (recommend.py) and the benchmark web page (bench/)
        self.recs: tuple | None = None
        self._recs_busy = False
        self._recs_failed = False
        self._recs_sig: tuple = ()
        self._rec_built_for: tuple | None = None
        self.bench = None
        self._bench_built_for: tuple | None = None
        self._mem_stage = ""                         # what the memory speed test measures right now ("" = not running)
        self._mem_table: tuple | None = None         # (recommendations it was built from, speeds, text)
        self.cli_restart_needed = ""              # version switched to while this UI runs (selfupdate.py)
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
        self.set_interval(0.25, self._output_tick)
        self.refresh_engines(releases=True)
        self.check_wsl_disk()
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
            return
        from . import lanwin
        if problem := lanwin.apply(self.router, self.settings):
            self.notify(f"LAN access is not open: {problem}", severity="warning", timeout=12)

    def _provider_start(self, p: Preset) -> str | None:
        """Main thread: load a preset because a provider request asked for it."""
        if self._mem_stage:
            return "the memory speed test is running; try again in a few seconds"
        advice = self.manager.advise(p)
        err = self.manager.start(p)
        if advice and not err:
            self.notify(f"Headroom: {advice.text}", severity="warning", timeout=12)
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
            self._on_ui(setattr, self, "provider_models", models)

    def _on_signal(self, signum, frame) -> None:   # terminal closed / killed: stop our server
        if self.bench:
            self.bench.on_event = lambda msg: None      # no UI left to notify
            self.bench.runner.on_event = lambda msg: None
            self.bench.stop("the UI is closing")
        if self.router:
            self.router.stop()
        self.jobs.cancel_all()
        self.manager.shutdown()
        self.stats.stop()
        os._exit(0)

    def on_unmount(self) -> None:
        if self.bench:
            self.bench.on_event = lambda msg: None      # no UI left to notify
            self.bench.runner.on_event = lambda msg: None
            self.bench.stop("the UI is closing")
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
        self._menu_built_for = self._engines_built_for = self._setup_menu_built = None
        self.storage = None
        self.recs = None
        for w in self.ctx.warnings:
            self.notify(w, severity="warning", timeout=10)
        self.refresh_engines(releases=False)

    def _on_ui(self, fn, *args, **kwargs):
        """Run fn on the UI thread from any thread. call_from_thread raises when already on it."""
        if threading.get_ident() == self._ui_thread:
            return fn(*args, **kwargs)
        return self.call_from_thread(fn, *args, **kwargs)

    def _job_changed(self, job) -> None:
        self._engines_built_for = self._dl_built_for = None
        name = self._dl_name(job.engine, job.target) if job.kind in ("download", "verify") else job.title
        if job.status == "ok" and job.kind == "download":
            self.bell()
            self.notify(f"{name} is downloaded ({mdl.fmt_size(job.total_bytes)}). Make a preset in Model setup, "
                        "or start one that uses it.", title="Download finished", timeout=30)
        elif job.status == "ok":
            self.notify(f"{job.engine}: {name} — {job.kind} finished", timeout=8)
        elif job.status == "cancelled" and job.kind == "download":
            self.notify(f"{name}: download stopped. The files stay; Downloads → Retry resumes it.", timeout=12)
        elif job.status in ("failed", "cancelled"):
            self.bell()
            self.notify(f"{job.engine}: {name} — {job.kind} {job.status}: {job.message}"
                        + (" (Downloads → Retry)" if job.kind == "download" else ""),
                        title=f"{job.kind.title()} {job.status}", severity="error", timeout=30)
        if job.status != "running":
            self.disk_changed()
        self.tick()

    def disk_changed(self) -> None:
        """Something was installed, downloaded or deleted: every view that shows it rebuilds
        (Engines, Models & storage, Recommended, the server menu and the provider's model list)."""
        self._engines_built_for = self._setup_menu_built = None
        self.recs = None
        self._invalidate_catalog()
        self._provider_scan_at = 0.0
        self.manager.clear_cache()
        self.refresh_engines(releases=False)
        self.check_wsl_disk()
        self.storage = None
        scr = self.screen if isinstance(self.screen, MainScreen) else None
        view = scr.query_one("#content", ContentSwitcher).current if scr else ""
        if view == "storage":
            self.refresh_storage(force=True)
        elif view == "recommend":
            self.refresh_recommendations()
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
                start = len(sources) + 1                # its server log (the live view)
            sources.append((f"{eng.name} engine log (history: server, builds, downloads)", eng.log_dir / enginelog.NAME))
            sources.append((f"{eng.name} server", Path(lf)))
            sources.append((f"{eng.name} install", eng.log_dir / "install.log"))
            sources.append((f"{eng.name} models", eng.log_dir / "models.log"))
        sources.append(("Activity: installs, updates, deletes", activity.LOG))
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
        if self._mem_stage:
            self.notify("The memory speed test is running; start the model in a few seconds", severity="warning")
            return
        eng = self.ctx.engines[p.engine]
        if err := self.preflight(eng, p):
            self.notify(err, severity="error", timeout=10)
            return
        info = self.engine_info.get(eng.id, EngineInfo())

        def go() -> None:
            advice = self.manager.advise(p)
            if not advice or self.manager.state.phase in ("starting", "ready", "stopping", "external"):
                start(p)
                return
            choices = [("cancel", "Cancel", "bold")]
            if advice.context:
                choices.append(("ctx", f"Start with {advice.context // 1024}K context (this run only)", "bold green"))
            if not self._limits(p).enabled:    # with safeguards on the load would be refused
                choices.append(("go", "Start as it is", "yellow"))

            def picked(r: str | None) -> None:
                if r == "go":
                    start(p)
                elif r == "ctx":
                    from .tune import apply_overrides
                    start(apply_overrides(self.ctx, eng, p, {eng.context_env: str(advice.context)})[0])
            self.push_screen(ConfirmScreen("Little memory headroom", advice.text + ".\n\nThe headroom is set in "
                                           "Server settings → Headroom.", choices), picked)

        def start(p: Preset) -> None:
            if info.other_gpu:
                self.notify(f"{eng.name}: {info.other_gpu}", severity="warning", timeout=12)
            self.manager.limiter.clear(p.id)     # started by hand: automatic reloads are allowed again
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
        self._on_ui(self.notify, msg)
        if after:
            self._on_ui(after)
        self._on_ui(self.tick)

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
                err = self._on_ui(self._reload_from_idle)   # Popen on the main thread (PDEATHSIG)
                if err:
                    return err
            elif st.phase == "crashed":
                return f"the engine {st.crash_text}"
            elif st.phase in ("stopped", "external"):
                return "the server was stopped"
            time.sleep(0.25)
        return "timed out waiting for the model to load"

    def _reload_from_idle(self) -> str | None:
        st = self.manager.state
        if st.phase != "unloaded" or not st.preset:
            return None
        if blocked := self.manager.limiter.blocked(st.preset.id):
            return blocked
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
            after = ("It stays unloaded until the safeguard limits change." if reason.startswith("safeguard")
                     else "The next request loads it again.")
            self._on_ui(self.notify, f"Model unloaded ({reason}); VRAM freed. {after}", timeout=12)
        self._on_ui(self.tick)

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
        for j in self.jobs.active():
            j.sample()                               # download speed / time left
        self._check_idle()
        self._check_safeguards()
        if self.router:
            self.router.memory_moved()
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
        elif cur == "output":
            self._update_output(scr)
        elif cur == "server":
            self._update_server_menu(scr, st)
        elif cur == "engines":
            self._update_engines_menu(scr)
        elif cur == "setup":
            self._update_setup_menu(scr)
        elif cur == "downloads":
            self._update_dl_menu(scr)
        elif cur == "network":
            self._update_net_menu(scr)
        elif cur == "recommend":
            self._update_rec_menu(scr)
        elif cur == "bench":
            self._update_bench_menu(scr)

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
            status.append(f"\nExited with code {st.exit_code}" + (f": {st.error}" if st.error else "")
                          + " — open Logs (l) → engine log for the history", style="red")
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
        self._plot(scr, "plot-mem", lines=mem_lines, ymax=peak * 1.25)   # scale to the data, not to total RAM
        gpu_plot = scr.query_one("#plot-gpu", PlotextPlot)
        if self.stats.gpu.available:
            gpu_plot.plt.title("GPU utilisation  %" + ("" if snap.gpu_util is not None else "  (waiting for counters…)"))
            self._plot(scr, "plot-gpu", lines=[(list(se.gpu), "busiest engine %", "yellow")], ymax=100)
        else:
            gpu_plot.plt.title("GPU utilisation  % — n/a (needs nvidia-smi, amdgpu sysfs or WSL counters)")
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
        sel = self.selected
        other = bool(running and st.preset and sel and st.preset.id != sel.id)
        key = (self.ctx.gpu.id if self.ctx.gpu else None, sel.id if sel else None, st.phase, st.owned,
               st.preset.id if st.preset else None, len(presets), self.settings.idle_unload_minutes,
               tuple((e, bool(i.version)) for e, i in self.engine_info.items()), len(self.ctx.gpus),
               len(self.provider_models), bool(self.router), self.sg.summary())
        if key != self._menu_built_for:
            self._menu_built_for = key
            hl_id = menu.highlighted_option.id if menu.highlighted is not None and menu.highlighted_option else None
            opts: list = []
            # only the actions that apply now
            if unloaded:
                opts.append(Option(Text.assemble(("▶  Load now  ", "bold green"), st.preset.name if st.preset else ""),
                                   id="act:start"))
            elif not running:
                opts.append(Option(Text.assemble(("▶  Start  ", "bold green"),
                                                 sel.name if sel else ("(select a preset below)", "dim")),
                                   id="act:start", disabled=not sel))
            if other:
                opts.append(Option(Text.assemble(("↻  Switch to  ", "bold"), sel.name), id="act:restart"))
            if running or unloaded:
                opts.append(Option(Text("■  Stop server", style="bold red"), id="act:stop"))
            if st.phase == "ready" and st.owned:
                opts.append(Option(Text("⏏  Unload model now  (the next request reloads it)", style="bold"),
                                   id="act:unload"))
            opts.append(Option(Text.assemble(("⚙  Settings  ", "bold"),
                                             (f"auto-unload {fmt_minutes(self.settings.idle_unload_minutes)} · "
                                              f"safeguards {'on' if self.sg.enabled else 'off'}", "dim")),
                               id="act:settings"))
            opts.append(Option(Text.assemble(("⇄  Model provider  ", "bold"),
                                             (f"{len(self.provider_models)} models" if self.router
                                              else "not served here", "dim")), id="act:provider"))
            if len(self.ctx.gpus) > 1:
                opts.append(Option(Text.assemble(("⌖  GPU  ", "bold"), (self.ctx.gpu.label, "dim")), id="act:gpu"))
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
                    opts += [None, Option(head, disabled=True)]
                live = st.preset and st.preset.id == p.id and st.phase in ("starting", "ready", "unloaded")
                mark = "▶" if live else "●" if sel and p.id == sel.id else "○"
                row = Text(f" {mark} {p.name}", style="bold green" if live else "")
                if p.ai_tuned:
                    row = Text(f" {mark} {p.name.replace(' · AI-tuned', '')}", style="bold green" if live else "")
                    row.append("  AI-tuned", style="bold magenta")
                elif p.origin == "custom":
                    row.append("  ✎", style="dim")
                opts.append(Option(row, id=f"preset:{p.id}"))
            if not presets:
                opts.append(Option(Text("No presets for this GPU: add a profile (engines/_template.gpu-profile.toml)",
                                        style="yellow"), disabled=True))
            menu.clear_options()
            menu.add_options(opts)
            ids = [o.id for o in opts if o is not None]
            want = hl_id if hl_id in ids else (f"preset:{sel.id}" if sel and f"preset:{sel.id}" in ids else None)
            if want:
                menu.highlighted = menu.get_option_index(want)
            elif menu.option_count:
                menu.highlighted = 0
        self._show_detail(scr)

    def _show_detail(self, scr) -> None:
        menu = scr.query_one("#server-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        oid = opt.id if opt else None
        st = self.manager.state
        t = Text()
        if oid == "act:provider":
            self._provider_detail(t, st)
        elif oid == "act:settings":
            self._settings_detail(t, st)
        else:
            p = self.selected
            if oid and oid.startswith("preset:"):
                found = self.ctx.find_preset(oid.split(":", 1)[1])
                p = found[2] if found else p
            elif oid in ("act:stop", "act:unload") and st.preset:
                p = st.preset
            if p:
                self._preset_detail(t, p, st)
            else:
                t.append("Select a preset below.", style="dim")
            t.append("\nServer  ", style="bold")
            label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
            t.append(label, style=color)
            if st.preset and st.phase in ("starting", "ready", "unloaded"):
                t.append(f"  {st.preset.name}", style="dim")
        scr.query_one("#server-detail", Static).update(t)

    def _preset_detail(self, t: Text, p: Preset, st) -> None:
        from . import describe
        eng = self.ctx.engines[p.engine]
        gpu = self.ctx.gpu
        f = describe.facts(eng, p, gpu, self.ctx.cfg.models_dir)
        t.append(f"{p.name}\n", style="bold")
        t.append(f"  {p.variant}", style="bold cyan")
        t.append(f" · {eng.name} preset {p.id}" + (" · yours" if p.origin == "custom" else ""), style="dim")
        if self.selected and p.id == self.selected.id:
            t.append("  ● selected\n", style="green")
        else:
            t.append("  Enter to select\n", style="dim")
        if p.ai_tuned:
            tu = p.tuning
            t.append(f"  AI-tuned by {tu.get('agent', '?')} on {tu.get('at', '?')}", style="bold magenta")
            t.append(f"  (trial {tu.get('trial', '?')}; from {tu.get('base_preset', '?')}: {tu.get('changes', '')})\n",
                     style="dim")
        if f.notes:
            t.append(f"  {f.notes}\n")

        def row(label: str) -> None:
            t.append(f"\n{label:<13}", style="bold")
        row("Capabilities")
        for i, (cap, ok) in enumerate(describe.capability_list(f)):
            t.append(("\n" + " " * 13 if i else "") + ("✓ " if ok else "✗ ") + cap, style="green" if ok else "dim")
        row("Context")
        t.append(describe.context_text(f))
        row("Memory")
        if f.adaptive:
            t.append(f"adapts to the card: at least ~{f.vram_gib:.0f} GiB VRAM")
        elif f.vram_gib:
            t.append(f"~{f.vram_gib:.1f} GiB VRAM ({'measured' if f.vram_measured else 'estimated'})")
            if f.plan_gib:
                t.append(f" of {f.plan_gib:.1f} planned")
        else:
            t.append("VRAM not measured", style="dim")
        if f.host_gib:
            t.append(f"\n{' ' * 13}{f.host_gib:.1f} GiB host RAM")
        if f.offload_note:
            t.append(f"\n{' ' * 13}{f.offload_note}", style="yellow")
        if f.comfortable is True:
            t.append(f"\n{' ' * 13}✓ fits comfortably", style="green")
        elif f.comfortable is False:
            t.append(f"\n{' ' * 13}⚠ above the comfortable plan: little VRAM headroom", style="yellow")
        if f.decode_tps or f.prefill_tps:
            row("Speed")
            t.append(" · ".join(x for x in (f"~{f.decode_tps:.0f} tok/s decode" if f.decode_tps else "",
                                             f"~{f.prefill_tps:,.0f} tok/s prefill" if f.prefill_tps else "") if x)
                     + " (measured)")
        row("Weights")
        m = f.model
        t.append(("\n" + " " * 13).join(o.removeprefix("https://") for o in f.origins) if f.origins else "—")
        if m:
            ms = mdl.status(m, self.ctx.cfg.models_dir)
            t.append("\n" + " " * 13)
            t.append(("✓ " + ms.note) if ms.present else "✖ not downloaded: Engines → Models",
                     style="green" if ms.present else "red")
        row("Engine")
        sup = eng.support_for(gpu)
        slabel, sstyle = SUPPORT_STYLE.get(sup.status, (sup.status, "white"))
        t.append(f"{eng.name} ")
        t.append(slabel, style=sstyle)
        info = self.manager.engine_paths(eng, p)
        t.append(f" on {gpu.name if gpu else 'no GPU'}" + (f" · port {info['PORT']}" if info.get("PORT") else ""),
                 style="dim")
        if err := self.preflight(eng, p):
            t.append(f"\n{' ' * 13}✖ {err}", style="red")
        prov = self._bench_provider_url()
        if own := overrides.summary(overrides.own(self.settings, p.engine, p.model)):
            row("Safeguards")
            t.append(f"own: {own}", style="green")
        row("Provider")
        if prov:
            t.append(prov, style="bold")
            t.append(f"\n{' ' * 13}model \"{self._provider_id(p)}\"", style="")
        else:
            t.append("off: clients use the engine port directly", style="dim")
        t.append(f"\n\nEngine settings  {' '.join(f'{k}={v}' for k, v in p.env.items())}\n", style="dim")
        t.append(f"Headless  ik-local-ai-cli --headless --preset {p.id}\n", style="dim")

    def _provider_id(self, p: Preset) -> str:
        e = next((e for e in self.provider_models if e.preset.id == p.id), None)
        return e.id if e else (p.model_key or p.id)

    def _settings_detail(self, t: Text, st) -> None:
        t.append("Server settings  ", style="bold")
        t.append("Enter to change\n\n", style="dim")
        t.append("Auto-unload when idle  ", style="bold")
        t.append(f"{fmt_minutes(self.settings.idle_unload_minutes)}\n")
        t.append(f"  {self.idle_text(st)}\n", style="dim")
        t.append("  After this long without requests the engine stops and frees its VRAM and RAM; the next "
                 "request loads it again. Health and metrics polls don't count.\n\n", style="dim")
        t.append("Headroom  ", style="bold")
        t.append(self._headroom_text() + "\n\n")
        t.append("Reply checks  ", style="bold")
        t.append(health.Watch.from_dict(self.settings.reply_checks).summary() + "\n\n")
        self._safeguard_detail(t)

    def _headroom_text(self) -> str:
        h = hr.Headroom.from_dict(self.settings.headroom)
        own = [self.ctx.engines[e].name for e, v in h.engines.items() if v.to_dict() and e in self.ctx.engines]
        return (f"{h.default.vram:g} GiB VRAM · {hr.ram_reserve(h.default.ram_gib):.1f} GiB RAM"
                + (f" · own values: {', '.join(own)}" if own else ""))

    def choose_headroom(self) -> None:
        h = hr.Headroom.from_dict(self.settings.headroom)

        def rows(v: hr.Values, rid: str, auto_v: str, auto_r: str) -> list[tuple]:
            show = lambda auto: lambda x: auto if x is None else "off" if not x else f"{x:g} GiB"
            return [(f"{rid}:vram", "  VRAM to keep free", hr.VRAM_CHOICES, show(auto_v),
                     lambda: v.vram_gib, lambda x: setattr(v, "vram_gib", x)),
                    (f"{rid}:ram", "  Host RAM to keep free", hr.RAM_CHOICES, show(auto_r),
                     lambda: v.ram_gib, lambda x: setattr(v, "ram_gib", x))]
        head = lambda s: (None, s, None, None, None, None)
        items = [head("All engines"), *rows(h.default, "all", f"automatic ({hr.VRAM_AUTO_GIB:g} GiB)",
                                            f"automatic ({hr.ram_reserve(None):.1f} GiB)")]
        for eng in self.ctx.engines.values():
            if eng.scaffold:
                continue
            how = "it keeps the VRAM free itself" if eng.headroom_vram == "engine" else "VRAM is checked before a load"
            items += [head(f"{eng.name} ({how})"),
                      *rows(h.engines.setdefault(eng.id, hr.Values()), eng.id, "as above", "as above")]

        def done(ok: bool) -> None:
            if ok:
                self.settings.headroom = h.to_dict()
                self._save_setting(f"Headroom: {self._headroom_text()} (from the next load)")
        self.push_screen(CycleScreen(
            "Headroom", "Memory an engine leaves free for everything else. If a preset would leave less VRAM, you are "
            "asked before it starts. The engine is stopped if it uses more host RAM than was available minus this.",
            items), done)

    def choose_reply_checks(self) -> None:
        w = health.Watch.from_dict(self.settings.reply_checks)
        mins = lambda x: f"{x} min" if x else "off"

        def row(k: str, label: str, values: list, show) -> tuple:
            return k, label, values, show, lambda: getattr(w, k), lambda x: setattr(w, k, x)

        def done(ok: bool) -> None:
            if ok:
                self.settings.reply_checks = w.to_dict()
                self._save_setting(f"Reply checks: {w.summary()}")
        self.push_screen(CycleScreen(
            "Reply checks", "For requests through the model provider. When a check trips, the reply ends with an error "
            "and the engine is unloaded, so the next request starts it fresh.",
            [row("selftest", "Damaged model (self-test)", [True, False], lambda x: "on" if x else "off"),
             row("noise", "Unreadable or empty output", [True, False], lambda x: "on" if x else "off"),
             row("first_min", "Longest wait for the first text", health.FIRST_CHOICES, mins),
             row("stall_min", "Longest pause inside a reply", health.STALL_CHOICES, mins)]), done)

    def _save_setting(self, said: str) -> None:
        try:
            self.settings.save()
        except OSError as exc:
            self.notify(f"Could not save the setting: {exc}", severity="error")
        else:
            self.notify(said)
        self._menu_built_for = None
        self.tick()

    def choose_server_settings(self) -> None:
        items = [("idle", Text.assemble(("⏲  Auto-unload when idle  ", "bold"),
                                        fmt_minutes(self.settings.idle_unload_minutes)), False),
                 ("hr", Text.assemble(("▥  Headroom  ", "bold"), self._headroom_text()), False),
                 ("rc", Text.assemble(("✓  Reply checks  ", "bold"),
                                      health.Watch.from_dict(self.settings.reply_checks).summary()), False),
                 ("sg", Text.assemble(("🛡  Safeguards  ", "bold"), self.sg.summary()), False),
                 ("pm", Text.assemble(("◈  Per-model safeguards  ", "bold"), self._own_text()), False)]

        def detail(oid: str) -> Text:
            t = Text()
            if oid == "idle":
                t.append("After this long without requests the engine stops and frees its VRAM and RAM; the next "
                         "request loads it again.")
            elif oid == "hr":
                t.append("VRAM and host RAM an engine leaves free for everything else: one value for all engines, "
                         "and your own per engine if you like.\n\n"
                         "VRAM: if a preset would leave less, you are asked before it starts and offered a context "
                         "that fits. A context is never reduced silently.\n"
                         "Host RAM: the engine is stopped when it uses more than was available minus this, "
                         "instead of the whole machine swapping.")
            elif oid == "rc":
                t.append("An engine can break without crashing. For requests through the model provider, a reply that "
                         "turns into unreadable characters or stops moving ends with an error, and the next request "
                         "starts the engine fresh.\n\nSeparately, a preset that fails 3 times in 10 minutes isn't "
                         "loaded automatically for a while; starting it by hand always works.\n\n"
                         "Self-test: another program filling the card can damage the loaded model, which then writes "
                         "readable nonsense. The model answers three easy questions after loading, and again when GPU "
                         "memory was moved to RAM or a reply looks like garbage. If it fails, it is reloaded before "
                         "your request is sent.")
            elif oid == "pm":
                t.append("Memory limits and reply checks for one model. What you set here wins over the global values; "
                         "everything else follows them.")
            else:
                self._safeguard_detail(t)
            return t

        def picked(oid: str | None) -> None:
            if oid == "idle":
                self.choose_idle()
            elif oid == "hr":
                self.choose_headroom()
            elif oid == "rc":
                self.choose_reply_checks()
            elif oid == "sg":
                self.choose_safeguards()
            elif oid == "pm":
                self.choose_model()
        self.push_screen(PickScreen("Server settings", items, detail, start="idle"), picked)

    def _own_text(self) -> str:
        n = sum(1 for v in self.settings.model_safeguards.values() if overrides.clean(v))
        return f"{n} model{'s' if n > 1 else ''} with own values" if n else "all follow the global values"

    def choose_model(self) -> None:
        """Pick a model of this card, then set its own safeguards."""
        models = {}
        for eng, _, p in self.ctx.presets():
            if m := eng.models.get(p.model):
                models.setdefault(overrides.key(eng.id, m.id), (eng, m))
        items = []
        for k, (eng, m) in models.items():
            own = overrides.summary(overrides.own(self.settings, eng.id, m.id))
            items.append((k, Text.assemble((m.name, "bold"), (f"  {eng.name}", "dim"), (f"  {own}" if own else "", "green")), False))
        if not items:
            self.notify("No presets for this GPU yet", severity="warning")
            return

        def detail(k: str) -> Text:
            eng, m = models[k]
            base = overrides.inherited(self.settings, self.ctx, eng.id, m.id)
            own = overrides.own(self.settings, eng.id, m.id)
            t = Text()
            for s in overrides.SETTINGS:
                t.append(f"{s.label:<33}")
                t.append(s.show(own.get(s.key, base[s.key])), style="bold green" if s.key in own else "dim")
                t.append("\n" if s.key in own else "  (global)\n", style="dim")
            return t
        sel = self.selected
        self.push_screen(PickScreen("Per-model safeguards", items, detail,
                                    start=overrides.key(sel.engine, sel.model) if sel else None),
                         lambda k: self.edit_model_safeguards(*models[k]) if k else None)

    def edit_model_safeguards(self, eng: Engine, m) -> None:
        base = overrides.inherited(self.settings, self.ctx, eng.id, m.id)
        own = overrides.own(self.settings, eng.id, m.id)

        def put(k: str, v) -> None:
            own.pop(k, None)
            if v is not None:
                own[k] = v

        def row(s: overrides.Setting) -> tuple:
            return (s.key, "  " + s.label, [None, *s.choices],
                    lambda v: Text(f"global ({s.show(base[s.key])})", style="dim") if v is None else Text(s.show(v), style="bold green"),
                    lambda: own.get(s.key), lambda v: put(s.key, v))
        rows = []
        for group, title in (("safeguards", "Memory limits"), ("reply_checks", "Reply checks")):
            rows += [(None, title, None, None, None, None), *(row(s) for s in overrides.SETTINGS if s.group == group)]

        def done(ok: bool) -> None:
            if ok:
                overrides.save(self.settings, eng.id, m.id, own)
                self._sg_blocked.clear()
                self._save_setting(f"{m.name}: {overrides.summary(own) or 'follows the global values'}")
        self.push_screen(CycleScreen(f"Safeguards for {m.name}", "Enter steps through the values. \"global\" follows the "
                                     "global setting, also when it changes later.", rows), done)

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
        elif oid == "act:settings":
            self.choose_server_settings()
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

    # --------------------------------------------------------- downloads --
    def _update_dl_menu(self, scr) -> None:
        menu = scr.query_one("#dl-menu", OptionList)
        key = tuple((j.id, j.status, int((j.progress or 0) * 100)) for j in self.download_jobs())
        if key != self._dl_built_for:
            self._dl_built_for = key
            oid = menu.highlighted_option.id if menu.highlighted is not None and menu.highlighted_option else None
            menu.clear_options()
            menu.add_options(self.build_downloads_menu())
            ids = [menu.get_option_at_index(i).id for i in range(menu.option_count)]
            sel = [i for i, x in enumerate(ids) if x and not menu.get_option_at_index(i).disabled]
            menu.highlighted = ids.index(oid) if oid in ids else (sel[0] if sel else None)
        self._show_dl_detail(scr)

    def _show_dl_detail(self, scr) -> None:
        menu = scr.query_one("#dl-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        scr.query_one("#dl-detail", Static).update(self.downloads_detail(opt.id if opt else None))

    @on(OptionList.OptionHighlighted, "#dl-menu")
    def _dl_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_dl_detail(self.screen)

    @on(OptionList.OptionSelected, "#dl-menu")
    def _dl_select(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.downloads_action(ev.option.id)

    # ----------------------------------------------------- network & keys --
    def _update_net_menu(self, scr) -> None:
        menu = scr.query_one("#net-menu", OptionList)
        key = self.net_menu_key()
        if key != getattr(self, "_net_built_for", None):
            self._net_built_for = key
            oid = menu.highlighted_option.id if menu.highlighted is not None and menu.highlighted_option else None
            menu.clear_options()
            menu.add_options(self.build_network_menu())
            ids = [menu.get_option_at_index(i).id for i in range(menu.option_count)]
            sel = [i for i, x in enumerate(ids) if x and not menu.get_option_at_index(i).disabled]
            menu.highlighted = ids.index(oid) if oid in ids else (sel[0] if sel else None)
        self._show_net_detail(scr)

    def _show_net_detail(self, scr) -> None:
        menu = scr.query_one("#net-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        scr.query_one("#net-detail", Static).update(self.network_detail(opt.id if opt else None))

    @on(OptionList.OptionHighlighted, "#net-menu")
    def _net_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_net_detail(self.screen)

    @on(OptionList.OptionSelected, "#net-menu")
    def _net_select(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.network_action(ev.option.id)

    # ------------------------------------------------------- model setup --
    def _update_setup_menu(self, scr) -> None:
        menu = scr.query_one("#setup-menu", OptionList)
        key = (tuple(sorted(f"{e.id}/{m.id}" for e in self.ctx.engines.values() for m in e.models.values()
                            if m.origin == "user")),
               tuple((j.id, j.status) for j in self.jobs.jobs[-5:]))
        if key != self._setup_menu_built:
            self._setup_menu_built = key
            hl = menu.highlighted
            menu.clear_options()
            menu.add_options(self.build_setup_menu())
            menu.highlighted = hl if hl is not None and hl < menu.option_count else 0
        self._show_setup_detail(scr)

    def _show_setup_detail(self, scr) -> None:
        menu = scr.query_one("#setup-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        scr.query_one("#setup-detail", Static).update(self.setup_detail(opt.id if opt else None))

    @on(OptionList.OptionHighlighted, "#setup-menu")
    def _setup_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_setup_detail(self.screen)

    @on(OptionList.OptionSelected, "#setup-menu")
    def _setup_select(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.setup_action(ev.option.id)

    @on(OptionList.OptionSelected, "#out-menu")
    def _output_select(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self._output_action(ev.option.id)

    # ---------------------------------------------------------- safeguards --
    def _limits(self, preset: Preset | None) -> Safeguards:
        """The memory limits for this preset's model: its own values over the global ones."""
        return overrides.safeguards(self.settings, self.ctx, preset)

    def _guard_check(self, preset: Preset) -> str | None:
        """ServerManager.guard: refuse loads over the limits (only when safeguards are on)."""
        sg = self._limits(preset)
        if sg.enabled and preset.id in self._sg_blocked:
            return (f"safeguard: {preset.name} went over the limits when it last ran ({self._sg_blocked[preset.id]}). "
                    "Change the safeguard limits to allow it again.")
        snap = self.stats.snap
        return check_load(sg, self.ctx, preset, snap.ram_used_gib, snap.ram_total_gib,
                          self.manager.advise(preset) if sg.enabled else None)

    def _check_safeguards(self) -> None:
        snap = self.stats.snap
        msg = self.watchdog.feed(self._limits(self.manager.state.preset), snap.ram_used_gib, snap.ram_total_gib,
                                 snap.vram_used_gib, snap.vram_total_gib)
        if not msg:
            return
        st = self.manager.state
        if st.owned and st.preset and st.phase in ("starting", "ready"):
            self._sg_blocked[st.preset.id] = msg      # its next load would cross the limit again
        if st.owned and st.phase == "starting":
            self.notify(f"Safeguard: {msg}. Stopped loading {st.preset.name if st.preset else 'the model'}.",
                        severity="error", timeout=20)
            self._stop_then()
        elif st.owned and st.phase == "ready":
            self.notify(f"Safeguard: {msg}. Unloading the model.", severity="error", timeout=20)
            self.unload_model(f"safeguard: {msg}")
        else:
            self.notify(f"Safeguard: {msg} (no model started by this UI to unload)", severity="warning", timeout=15)

    def choose_safeguards(self) -> None:
        def apply(sg: Safeguards | None) -> None:
            if sg is None:
                return
            self.sg = sg
            self._sg_blocked.clear()
            self.settings.safeguards = sg.to_dict()
            try:
                self.settings.save()
            except OSError as exc:
                self.notify(f"Could not save the setting: {exc}", severity="error")
            self.notify(f"Safeguards: {sg.summary()}")
            self._menu_built_for = None
            self.tick()
        self.push_screen(SafeguardScreen(self.sg), apply)

    def _safeguard_detail(self, t: Text) -> None:
        sg, snap, gpu = self.sg, self.stats.snap, self.ctx.gpu
        t.append("Hardware safeguards  ", style="bold")
        t.append(sg.summary() + "\n", style="green" if sg.enabled else "grey62")
        t.append("Enter to change.\n\n", style="dim")
        t.append("When on:\n", style="bold")
        t.append(f"  • A load is refused when the preset needs more than {sg.vram_max_pct}% of the GPU's VRAM "
                 f"(its measured VRAM, else the model's minimum), would leave less than the headroom, or host RAM is "
                 f"already over {sg.ram_max_pct}%.\n"
                 f"  • If RAM or VRAM stays over its limit for {sg.sustain_s} s, a load in progress is stopped and a "
                 "running model is unloaded (the next request loads it again).\n\n")
        t.append("Now\n", style="bold")
        if snap.ram_total_gib:
            t.append(f"  host RAM {snap.ram_used_gib:.1f} / {snap.ram_total_gib:.0f} GiB "
                     f"({snap.ram_used_gib / snap.ram_total_gib * 100:.0f}%)\n")
        if snap.vram_used_gib is not None and snap.vram_total_gib:
            t.append(f"  VRAM {snap.vram_used_gib:.1f} / {snap.vram_total_gib:.0f} GiB "
                     f"({snap.vram_used_gib / snap.vram_total_gib * 100:.0f}%)\n")
        else:
            t.append("  VRAM in use: not readable here, so only the pre-load VRAM check applies\n", style="yellow")
        if self.selected and gpu:
            need, src = vram_need(self.ctx, self.selected)
            if need:
                t.append(f"  selected preset needs ~{need:.1f} GiB ({src}) = {need / gpu.vram_gib * 100:.0f}% "
                         f"of {gpu.vram_gib:.0f} GiB\n")
        t.append("\nApplies to loads from this UI and from the model provider while the UI runs. "
                 "Saved in ~/.config/ik-local-ai/settings.json", style="dim")

    # ----------------------------------------------------- recommendations --
    def refresh_recommendations(self) -> None:
        if not self._recs_busy:
            self._recs_busy = True
            self._recs_failed = False
            self._compute_recs()

    @work(thread=True, exclusive=True, group="recommend")
    def _compute_recs(self) -> None:
        try:
            installed = {e: bool(i.version) for e, i in self.engine_info.items()}
            self._recs_sig = tuple(sorted(installed.items()))
            si = rec.system_info(self.ctx)
            result = (si, rec.entries(self.ctx, si, installed), installed)
        except Exception as exc:
            result = None
            self._recs_failed = True       # don't retry on every tick; r retries
            self._on_ui(self.notify, f"Recommendations failed: {exc}", severity="error")
        finally:
            self._recs_busy = False
        self._on_ui(self._set_recs, result)

    def _set_recs(self, result) -> None:
        self.recs = result
        self._rec_built_for = None
        self.tick()

    def _update_rec_menu(self, scr) -> None:
        menu = scr.query_one("#rec-menu", OptionList)
        if self.recs is None:
            if not self._recs_busy and not self._recs_failed:
                self.refresh_recommendations()
            scr.query_one("#rec-detail", Static).update(
                Text("Recommendations failed: r to retry" if self._recs_failed else "Looking at this machine…",
                     style="yellow"))
            return
        if self._recs_sig != tuple(sorted((e, bool(i.version)) for e, i in self.engine_info.items())) \
                and not self._recs_busy:
            self.refresh_recommendations()    # engine checks finished or changed since the last pass
        si, ents, _ = self.recs
        key = id(self.recs)
        if key != self._rec_built_for:
            self._rec_built_for = key
            hl = menu.highlighted
            opts: list = [Option(Text("⌂  This machine", style="bold"), id="rec:sys")]
            for eng_id in dict.fromkeys(e.engine.id for e in ents):
                group = [e for e in ents if e.engine.id == eng_id]
                opts += [None, Option(Text(group[0].engine.name, style="bold underline"), disabled=True)]
                for fit in (rec.GPU, rec.PARTIAL, rec.NONE):
                    rows = [e for e in group if e.fit == fit]
                    if not rows:
                        continue
                    opts.append(Option(Text(f" {rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]}", style=f"bold {rec.FIT_STYLE[fit]}"),
                                       disabled=True))
                    for e in rows:
                        b = e.best()
                        line = Text(f"    {e.family}")
                        if b:
                            tail = f" · {b.context // 1024}K" if b.context else ""
                            room = max(4, 36 - len(e.family) - len(tail))
                            q = b.quant.name if len(b.quant.name) <= room else b.quant.name[:room - 1] + "…"
                            line.append(f"  {q}{tail}", style="dim")
                        opts.append(Option(line, id=f"rec:m:{e.key}"))
            menu.clear_options()
            menu.add_options(opts)
            menu.highlighted = hl if hl is not None and hl < menu.option_count else 0
        self._show_rec_detail(scr)

    def _find_entry(self, oid: str):
        if not self.recs or not oid.startswith("rec:m:"):
            return None
        return next((e for e in self.recs[1] if e.key == oid[6:]), None)

    def _show_rec_detail(self, scr) -> None:
        menu = scr.query_one("#rec-menu", OptionList)
        opt = menu.highlighted_option if menu.highlighted is not None else None
        oid = (opt.id if opt else None) or "rec:sys"
        si, ents, installed = self.recs
        t = Text()
        e = self._find_entry(oid)
        if e is None:
            t.append("This machine\n", style="bold")
            t.append(f"  platform  {si.platform} · {si.arch}\n  CPU       {si.cpu} · {si.cores} threads\n"
                     f"            features: {si.cpu_features()}\n  RAM       {si.ram_gib:.0f} GiB visible"
                     + (" to WSL (.wslconfig sets it)" if si.platform == "wsl" else "") + "\n")
            for g in si.gpus:
                t.append(f"  GPU {g.id}  {g.name} · {g.vendor}/{g.arch} · {g.vram_gib:.0f} GiB\n")
            if not si.gpus:
                t.append("  no GPUs registered: Engines → Detect GPUs\n", style="yellow")
            t.append("\nHow fit is decided\n", style="bold")
            t.append(f"Each quantization of each model is checked on every GPU with the memory data in its "
                     f"manifest: VRAM before any context, plus the KV cache per token, plus host-RAM tables. "
                     f"Models may plan {rec.COMFORT:.0%} of a GPU's VRAM (the rest is for the driver, display and "
                     f"other apps) and the host RAM minus {rec.RAM_RESERVE_GIB:.0f} GiB.\n\n", style="dim")
            for fit, what in ((rec.GPU, f"weights and at least {rec.MIN_CONTEXT // 1024}K tokens of context fit in VRAM"),
                              (rec.PARTIAL, "only with part of the weights in host RAM (slower), or only a short context"),
                              (rec.NONE, "not even that, with any quantization")):
                t.append(f"  {rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]:<15}", style=rec.FIT_STYLE[fit])
                t.append(f" {what}\n")
            t.append("\nThe list is grouped by engine. Highlight a model for its uses and the largest recommended "
                     "context per quantization; Enter selects its best preset. r = refresh.", style="dim")
        else:
            self._rec_entry_detail(t, e, si, installed)
        scr.query_one("#rec-detail", Static).update(t)

    def _rec_entry_detail(self, t: Text, e, si, installed) -> None:
        fit = e.fit
        t.append(f"{e.family}\n", style="bold")
        t.append(f"  {e.engine.name} · ", style="dim")
        t.append(f"{rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]}\n", style=f"bold {rec.FIT_STYLE[fit]}")
        b = e.best()
        m0 = e.engine.models.get(b.manifest) if b and b.manifest else None
        m0 = m0 or e.manifests[0]
        if m0.params or m0.arch:
            t.append(f"  {m0.params} parameters · {m0.arch}\n", style="dim")
        t.append("\nGood for\n", style="bold")
        for u in e.uses:
            t.append(f"  • {rec.USES[u]}", style="")
            t.append(f" — {rec.use_reason(u, e)}\n", style="dim")
        for b in dict.fromkeys(e.blockers):
            t.append(f"  {b}\n", style="red")
        multi = len({r.gpu.id for r in e.results}) > 1
        cur_gpu = None
        if e.results:
            t.append("\nQuantizations\n", style="bold")
            t.append(f"    {'quantization':<22} {'max ctx':>7} {'GPU GiB':>8} {'RAM GiB':>8}\n", style="dim")
        for r in e.results:
            if multi and r.gpu.id != cur_gpu:
                cur_gpu = r.gpu.id
                t.append(f"  on {r.gpu.name} ({r.gpu.id})\n", style="bold dim")
            t.append(f"  {rec.FIT_ICON[r.fit]} ", style=rec.FIT_STYLE[r.fit])
            name = r.quant.name if len(r.quant.name) <= 22 else r.quant.name[:21] + "…"
            t.append(f"{name:<22}", style="bold" if r.manifest else "")
            t.append(f" {(str(r.context // 1024) + 'K') if r.context else '—':>7}", style="bold" if r.context else "dim")
            t.append(f" {r.vram_gib:8.1f} {r.host_gib:8.1f}", style="dim")
            t.append(("  est." if r.estimated else "") + ("" if r.manifest else " · not packaged") + "\n", style="dim")
            if r.note:
                t.append(f"      {r.note}\n", style="yellow" if r.fit == rec.PARTIAL else "dim")
        if e.results:
            t.append("  max ctx: the largest context that keeps the model within the plan (GPU and RAM are the "
                     "memory at that context). est. = estimated from file sizes; the rest is measured on this "
                     "engine. Not packaged = published, but no manifest here yet.\n", style="dim")
        b = e.best()
        if b and b.fit != rec.NONE:
            s = membench.load(b.gpu)
            lim = rec.speed_limit(b, s)
            t.append("\nSpeed  ", style="bold")
            if lim:
                t.append(f"{b.quant.name}: memory speed allows about {lim:,.0f} tok/s for one chat without drafting"
                         f"{' (MoE: expect well below it)' if b.read_share < 0.5 else ''}\n")
            else:
                t.append("no estimate for this model\n" if s else
                         "not known yet: Benchmarks → Measure memory speed (10 s)\n", style="dim")
        if b:
            t.append("\nNext  ", style="bold")
            step = rec.next_step(e, b, installed, self.ctx.cfg.models_dir)
            t.append(f"{b.quant.name}: {step}\n", style="green" if step.startswith("ready") else "yellow")
        if e.presets:
            t.append("\nPresets\n", style="bold")
            for gpu, p in e.presets:
                mark = "●" if self.selected and p.id == self.selected.id else " "
                ctxp = p.env.get(e.engine.context_env, "") if e.engine.context_env else ""
                t.append(f"  {mark} {p.name}", style="bold" if mark == "●" else "")
                t.append(f"  ({p.id}" + (f", {int(ctxp) // 1024}K" if ctxp.isdigit() else "") +
                         (f", {gpu.id}" if multi else "") + ")", style="dim")
                lim = max((r.context for r in e.results if r.gpu.id == gpu.id and r.manifest == p.model), default=0)
                if ctxp.isdigit() and lim and int(ctxp) > lim:
                    if p.vram_gib and p.vram_gib <= gpu.vram_gib * rec.COMFORT:
                        pass          # its own settings (e.g. a smaller KV type) keep it within the plan: measured
                    elif p.vram_gib:
                        t.append(f"  measured {p.vram_gib:.1f} GiB: little VRAM headroom", style="yellow")
                    else:
                        t.append("  longer than the comfortable context at the default KV type (not measured)",
                                 style="yellow")
                t.append("\n")
        if m0.description:
            t.append("\n" + m0.description + "\n", style="dim")

    @on(OptionList.OptionHighlighted, "#rec-menu")
    def _rec_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen) and self.recs:
            self._show_rec_detail(self.screen)

    @on(OptionList.OptionSelected, "#rec-menu")
    def _rec_select(self, ev: OptionList.OptionSelected) -> None:
        e = self._find_entry(ev.option.id or "")
        if not e:
            return
        b = e.best()
        gpu_id = self.ctx.gpu.id if self.ctx.gpu else None
        # the preset of the best packaged quant on the active GPU, else any preset of the model there
        cands = [p for g, p in e.presets if g.id == gpu_id] if gpu_id else [p for _, p in e.presets]
        pick = next((p for p in cands if b and p.model == b.manifest), None) or (cands[0] if cands else None)
        if not pick:
            self.notify(f"No preset for {e.family} on this GPU yet" +
                        (f". {rec.next_step(e, b, self.recs[2], self.ctx.cfg.models_dir)}" if b else ""),
                        severity="warning", timeout=10)
            return
        self.selected = pick
        self.settings.last_preset = pick.id
        try:
            self.settings.save()
        except OSError:
            pass
        self._menu_built_for = self._rec_built_for = None
        self.notify(f"Selected {pick.name}. Start it in Server & presets, or request it through the provider.",
                    timeout=10)
        self.tick()

    # ---------------------------------------------------------- benchmarks --
    def _bench_provider_url(self) -> str:
        return f"http://127.0.0.1:{self.ctx.cfg.provider_port}/v1" if self.ctx.cfg.provider_port else ""

    def bench_open(self) -> None:
        if self.bench and self.bench.running:
            self.notify(f"Benchmark page: {self.bench.url}")
            return
        url = self._bench_provider_url()
        if not url:
            self.notify("The model provider is off ([provider] port = 0): benchmarks need it", severity="error")
            return
        from .bench import BenchServer       # imported on demand: the core UI never depends on it
        self.bench = BenchServer(url, DATA_DIR / "bench",
                                 on_event=lambda m: self._on_ui(self._bench_event, m))
        if err := self.bench.start():
            self.bench = None
            self.notify(err, severity="error", timeout=12)
            return
        self.notify(f"Benchmark page open at {self.bench.url} — it closes with this UI", timeout=12)
        self._bench_built_for = None
        self.tick()

    def _bench_event(self, msg: str) -> None:
        self.notify(msg, timeout=10)
        self._bench_built_for = None
        self.tick()

    def bench_close(self) -> None:
        if self.bench:
            self.bench.stop("closed from the UI")
        self._bench_built_for = None
        self.tick()

    def bench_browser(self) -> None:
        if not (self.bench and self.bench.running):
            return
        url = self.bench.url
        cmds = ([["wslview", url], ["explorer.exe", url]] if is_wsl() else [["xdg-open", url]])
        for cmd in cmds:
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
                    self.notify(f"Opening {url}")
                    return
                except OSError:
                    continue
        self.notify(f"No browser opener found: open {url} yourself", severity="warning", timeout=12)

    # memory speed (membench.py): measured in its own process; the UI only starts it and shows the result
    def memory_bench(self) -> None:
        if self._mem_stage:
            return
        if self.manager.state.phase in ("starting", "ready", "stopping", "external"):
            self.notify("Stop the running model first: it uses the memory this measures", severity="warning")
            return
        if self.jobs.active():
            self.notify("A build or download is running: it would slow the result down. Try again when it is done",
                        severity="warning")
            return
        self._mem_stage = "starting"
        self._bench_built_for = None
        self._run_memory_bench()
        self.tick()

    @work(thread=True, exclusive=True, group="membench")
    def _run_memory_bench(self) -> None:
        def stage(name: str) -> None:
            self._mem_stage = name
            self._on_ui(self.tick)
        try:
            if why := membench.busy(self.ctx):
                raise RuntimeError(why)
            s = membench.run(self.ctx, stage)
            msg, sev = f"VRAM {s.vram_gbs:,.0f} · RAM {s.ram_gbs:,.0f} · disk {s.disk_gbs:,.1f} GB/s", "information"
        except (RuntimeError, OSError) as exc:
            msg, sev = str(exc), "error"
        self._mem_stage = ""
        self._bench_built_for = None
        self._on_ui(self.notify, msg, title="Memory speed", severity=sev, timeout=12)
        self._on_ui(self.tick)

    def _memory_text(self) -> Text:
        t = Text("Memory speed  ", style="bold")
        if self._mem_stage:
            t.append(f"measuring {self._mem_stage}…\n", style="yellow")
            return t
        s = membench.load(self.ctx.gpu)
        if not s:
            t.append("not measured yet\n", style="grey62")
            t.append("\nReads VRAM, host RAM and the models disk at full speed for about 10 seconds. The result says how "
                     "fast each model can write on this machine, here and in Recommended. Nothing is kept on the disk.\n",
                     style="dim")
            return t
        if self.recs is None and not self._recs_busy and not self._recs_failed:
            self.refresh_recommendations()
        if not self._mem_table or self._mem_table[:2] != (id(self.recs), s.when):
            rows = rec.speed_rows(self.ctx, self.recs[1], s) if self.recs else []
            self._mem_table = (id(self.recs), s.when, rec.speed_table(rows) if self.recs else ["Looking at the models…"])
        t.append("\n" + "\n".join(rec.speed_lines(s)) + "\n\n")
        t.append("\n".join(self._mem_table[2]) + "\n")
        return t

    def _update_bench_menu(self, scr) -> None:
        menu = scr.query_one("#bench-menu", OptionList)
        up = bool(self.bench and self.bench.running)
        key = (up, self.bench.status_text() if self.bench else "", bool(self._mem_stage))
        if key != self._bench_built_for:
            self._bench_built_for = key
            hl = menu.highlighted
            menu.clear_options()
            menu.add_options([
                Option(Text("▶  Open benchmark server", style="dim" if up else "bold green"), id="bench:open", disabled=up),
                Option(Text("⧉  Open the page in a browser", style="bold" if up else "dim"), id="bench:browser",
                       disabled=not up),
                Option(Text("■  Close benchmark server", style="bold red" if up else "dim"), id="bench:close",
                       disabled=not up),
                None,
                Option(Text("⚡  Measure memory speed (10 s)", style="dim" if self._mem_stage else "bold green"),
                       id="bench:memory", disabled=bool(self._mem_stage)),
            ])
            menu.highlighted = hl if hl is not None and hl < menu.option_count else 0
        opt = menu.highlighted_option if menu.highlighted is not None else None
        if self._mem_stage or (opt and opt.id == "bench:memory"):
            scr.query_one("#bench-detail", Static).update(self._memory_text())
            return
        t = Text()
        t.append("Benchmark server  ", style="bold")
        t.append(self.bench.status_text() if self.bench else "closed", style="green" if up else "grey62")
        if up:
            t.append(f"\n{self.bench.url}\n", style="bold underline")
        t.append("\n\nA local web page to test raw model performance through the model provider "
                 f"({self._bench_provider_url() or 'off'}):\n")
        t.append("  • Math and time/date problems, graded automatically from a final ANSWER line\n"
                 "  • Proofs, judged by you (correct / flawed, or A/B between two models)\n"
                 "  • Visual tasks (SVG and HTML canvas), compared side by side A/B by you\n"
                 "  • Speed: time to first token, prefill and decode tok/s, measured from the stream\n")
        t.append("No tools or agent harness: this is not an agent benchmark.\n\n", style="dim")
        t.append("The server is bound to this UI: it stops when the UI quits, from the page's Close button, "
                 "from Close here, or after 30 min without page activity while no run is active. "
                 "It listens on 127.0.0.1 only. Results are saved in ~/.local/share/ik-local-ai/bench/.\n",
                 style="dim")
        r = self.bench.runner.run if self.bench else None
        if r:
            done = sum(1 for i in r["items"] if i["status"] not in ("pending", "running"))
            auto = [i for i in r["items"] if i.get("correct") is not None]
            t.append(f"\nLast run {r['id']}: {r['state']} · {done}/{len(r['items'])} items", style="bold")
            if auto:
                t.append(f" · auto-graded {sum(1 for i in auto if i['correct'])}/{len(auto)} correct")
        scr.query_one("#bench-detail", Static).update(t)

    @on(OptionList.OptionHighlighted, "#bench-menu")
    def _bench_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._update_bench_menu(self.screen)

    @on(OptionList.OptionSelected, "#bench-menu")
    def _bench_select(self, ev: OptionList.OptionSelected) -> None:
        {"bench:open": self.bench_open, "bench:browser": self.bench_browser,
         "bench:close": self.bench_close, "bench:memory": self.memory_bench}.get(ev.option.id or "", lambda: None)()



def main(args=None) -> None:
    LocalAIApp(args).run()
