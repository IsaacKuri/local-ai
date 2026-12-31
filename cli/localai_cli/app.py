"""ik-local-ai-cli — terminal UI for the engine modules in engines/.

Navigation: ↑/↓ move, Enter selects, → / Enter enters a view, Esc goes back
to the menu. Shortcuts are listed in the footer.
"""
from __future__ import annotations

import contextlib
import os
import signal
import threading
import time
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import ContentSwitcher, Footer, Header, Label, ListItem, ListView, Static

from . import activity, enginelog
from . import models as mdl
from .background import UIClosed
from .bench_ui import BenchMixin
from .config import CONFIG_FILE, REPO_ROOT, SUPPORTED, Context, Engine, Preset
from .dashboard_ui import PHASE_STYLE, DashboardView, fmt_uptime
from .engines_ui import EngineInfo, EnginesMixin
from .idle import DEFAULT_IDLE_MINUTES, IDLE_CHOICES, Settings, fmt_minutes, parse_minutes
from .jobs import JobRunner
from .output_ui import OutputView
from .profiles_ui import ProfilesMixin
from .safeguards_ui import SafeguardsMixin
from .screens import MODAL_CSS, ConfirmScreen, LogScreen
from .controller import Controller
from .provider import make_router
from .platforms import HOST
from .server import ServerManager
from .recommend_ui import RecommendMixin
from .stats import StatsCollector
from .downloads_ui import DownloadsMixin
from .memory_ui import MemoryMixin
from .network_ui import NetworkMixin
from .setup_ui import SetupMixin
from .storage_ui import StorageMixin, StorageView
from .colors import HIGHLIGHT, ReadableColors
from .views import CSS as VIEW_CSS
from .views import View

# ============================================================== main view ==
class MainScreen(Screen):
    BINDINGS = [
        Binding("escape", "focus_nav", "Menu"),
        Binding("right", "focus_content", "Enter view", show=False),
        Binding("left", "focus_nav", "Menu", show=False),
        Binding("l", "app.open_logs", "Logs"),
        Binding("g", "graphs", "Other graphs"),
        Binding("r", "refresh_view", "Refresh", show=False),
        Binding("q", "app.quit_app", "Quit"),
    ]

    # (id, label, what makes the view); without an id it is a heading, without a view an action
    NAV = [("", "RUN", None), ("dashboard", "Dashboard", lambda app: DashboardView(id="dashboard")),
           ("output", "Live output", lambda app: OutputView()), ("server", "Model profiles", ProfilesMixin.profiles_view),
           ("", "MODELS", None), ("recommend", "Recommended", RecommendMixin.recommend_view),
           ("memory", "Memory map", MemoryMixin.memory_view),
           ("setup", "Model setup", SetupMixin.setup_view), ("downloads", "Downloads", DownloadsMixin.downloads_view),
           ("storage", "Models & storage", lambda app: StorageView(id="storage")),
           ("", "SETTINGS", None), ("engines", "Engine settings", EnginesMixin.engines_view),
           ("safeguards", "Safeguards", SafeguardsMixin.safeguards_view), ("network", "Network & keys", NetworkMixin.network_view),
           ("", "TOOLS", None), ("bench", "Benchmarks", BenchMixin.bench_view), ("logs", "Logs (live) ↗", None), ("quit", "Quit", None)]
    VIEWS = tuple(key for key, _, make in NAV if make)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="sidebar"):
                yield ListView(*[ListItem(Label(t), id=f"nav-{i}") if i else ListItem(Label(t), disabled=True, classes="head")
                                 for i, t, _ in self.NAV], id="nav")
                yield Static(id="side-status")
            yield ContentSwitcher(*[make(self.app) for _, _, make in self.NAV if make], id="content", initial="dashboard")
        yield Footer()

    @property
    def view(self) -> View | None:
        """The view that is shown; None until it is mounted."""
        v = self.query_one("#content", ContentSwitcher).visible_content
        return v if v and v.is_mounted else None

    def on_mount(self) -> None:
        self.query_one("#nav", ListView).focus()

    # ---------------------------------------------------------- navigation --
    @on(ListView.Highlighted, "#nav")
    def _nav_highlight(self, ev: ListView.Highlighted) -> None:
        key = (ev.item.id or "").removeprefix("nav-") if ev.item else ""
        if key in self.VIEWS:
            self.query_one("#content", ContentSwitcher).current = key
            if self.view:
                self.view.opened()
            self.refresh_bindings()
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
        if first := next(iter(self.view.query("OptionList, DataTable")), None):
            first.focus()

    def show_view(self, key: str) -> None:
        """Open a view from another one."""
        nav = self.query_one("#nav", ListView)
        nav.focus()
        nav.index = [c.id for c in nav.children].index(f"nav-{key}")
        self.query_one("#content", ContentSwitcher).current = key
        self.call_after_refresh(self.action_focus_content)

    def action_graphs(self) -> None:
        self.view.next_page()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "graphs":                  # only where the dashboard can't show all graphs at once
            v = self.view if self.is_mounted else None
            return isinstance(v, DashboardView) and not v.fits_all
        return True

    def action_refresh_view(self) -> None:
        self.view.rescan()


class LocalAIApp(ProfilesMixin, MemoryMixin, RecommendMixin, SetupMixin, DownloadsMixin, StorageMixin, EnginesMixin, SafeguardsMixin,
                 NetworkMixin, BenchMixin, App):
    TITLE = "ik-local-ai-cli"
    CSS = """
    #sidebar { width: 30; border-right: tall $primary-darken-2; }
    #nav { height: auto; }
    #nav > ListItem { padding: 0 2; }
    #nav > ListItem.head { padding: 0 1; color: $text-muted; text-style: bold; }
    #side-status { padding: 1 1; color: $text-muted; }
    #out-menu { width: 40; border: none; }
    """ + VIEW_CSS + MODAL_CSS
    BINDINGS = [Binding("ctrl+c", "quit_app", "Quit", show=False, priority=True)]

    def __init__(self, args=None) -> None:
        self._readable = ReadableColors()
        super().__init__()
        self.args = args
        self.repo_root = REPO_ROOT
        self.ctx = Context()
        self.manager = ServerManager(self.ctx)
        self._ui_thread = threading.get_ident()   # the app runs on the thread that built it
        self.jobs = JobRunner()
        # job callbacks come from the UI thread (job start) and from the job's own thread (job end)
        self.jobs.on_change = lambda job: self._on_ui(self._job_changed, job)
        self.settings = Settings.load()
        self._unloading = False
        self.stats = StatsCollector(self.manager, self.ctx.vram_gib, self.ctx.gpu)
        self.manager.sampler = self.stats.gpu
        self.selected: Preset | None = None
        self._storage_init()
        self._quitting = False
        self.menus_changed = 0                    # counts up when every menu must be built again
        self.engine_info: dict[str, EngineInfo] = {}
        self._told_updates = False
        # model provider (provider.py): one endpoint, loads the requested preset
        self.router = None
        self.provider_note = ""
        self.provider_models: list = []
        self._provider_scan_at = 0.0
        self._invalidate_catalog = lambda: None
        self.cli_restart_needed = ""              # version switched to while this UI runs (selfupdate.py)
        self.ctl = Controller(self.ctx, self.manager,
                              start_on_main=lambda p: self._on_ui(self._provider_start, p),
                              say=lambda m: self._on_ui(self.notify, m, timeout=8),
                              quitting=lambda: self._quitting)

    # ------------------------------------------------------------ lifecycle --
    def on_mount(self) -> None:
        self.push_screen(MainScreen())
        for sig in HOST.exit_signals:
            signal.signal(sig, self._on_signal)
        self._pick_default_preset(getattr(self.args, "preset", None))
        self.stats.start()
        self._start_provider()
        self.set_interval(1.0, self.tick)
        self.refresh_engines(releases=True)
        self.check_wsl_disk()
        for w in self.ctx.warnings:
            self.notify(w, severity="warning", timeout=10)
        if not self.ctx.cfg.exists:
            self.notify(f"No {CONFIG_FILE}: run {HOST.installer} first", severity="warning", timeout=15)

    def _start_provider(self) -> None:
        port = self.ctx.cfg.provider_port
        if not port:
            self.provider_note = "off ([provider] port = 0 in config.toml)"
            return
        other = HOST.port_pid(port)
        if other:
            self.provider_note = f"port {port} is used by pid {other}: {HOST.port_users}"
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
        if self._official is not None:
            return "the official benchmark is running; try again when it is done"
        advice = self.manager.advise(p)
        err = self.manager.start(p)
        if advice and not err:
            self.notify(f"Memory: {advice.text}", severity="warning", timeout=12)
        if err:
            self.notify(f"Provider could not load {p.name}: {err}", severity="error", timeout=10)
            return err
        saved = self.ctx.find_preset(p.id)
        self._remember(saved[2] if saved else p)       # p may carry settings of this run only
        self.stats.reset_rates()
        self.notify(f"Request received: loading {p.name}…", timeout=8)
        self.tick()
        return None

    @work(thread=True, exclusive=True, group="provider")
    def _scan_provider(self) -> None:
        if self.router:
            models = self.router.entries()
            self._on_ui(setattr, self, "provider_models", models)

    def _on_signal(self, signum, frame) -> None:   # terminal closed / killed: stop our server
        self.on_unmount()
        os._exit(0)

    def on_unmount(self) -> None:
        if self.bench:
            self.bench.on_event = lambda msg: None      # no UI left to notify
            self.bench.runner.on_event = lambda msg: None
            self.bench.stop("the UI is closing")
        if self.router:
            self.router.stop()
        self.jobs.cancel_all()
        if self._official_proc:
            self._official_proc.terminate()
        self.manager.shutdown()
        self.stats.stop()

    @property
    def main_screen(self) -> MainScreen | None:
        """The main screen, also while a dialog covers it."""
        return next((s for s in self.screen_stack if isinstance(s, MainScreen)), None)

    def rebuild_menus(self) -> None:
        """Something the menus show changed that their keys don't cover: build them again when shown."""
        self.menus_changed += 1

    def _remember(self, p: Preset) -> None:
        """The profile Start uses, also after a restart of the UI."""
        self.selected = p
        self.settings.last_preset = p.id
        with contextlib.suppress(OSError):
            self.settings.save()
        self.rebuild_menus()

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
        self.rebuild_menus()
        self.storage = None
        self.recs = None
        for w in self.ctx.warnings:
            self.notify(w, severity="warning", timeout=10)
        self.refresh_engines(releases=False)

    def _on_ui(self, fn, *args, **kwargs):
        """Run fn on the UI thread from any thread. call_from_thread raises when already on it."""
        if threading.get_ident() == self._ui_thread:
            return fn(*args, **kwargs)
        if self._loop is None or self._loop.is_closed():
            raise UIClosed("the UI is closed")
        return self.call_from_thread(fn, *args, **kwargs)

    def notify(self, message: str, *, markup: bool = False, **kwargs) -> None:
        """Plain text: names and error messages may hold [brackets], which Textual would read as markup."""
        super().notify(message, markup=markup, **kwargs)

    def _job_changed(self, job) -> None:
        self.rebuild_menus()
        name = self._dl_name(job.engine, job.target) if job.kind in ("download", "verify") else job.title
        e = self.ctx.engines.get(job.engine)
        m = e.models.get(job.target) if e else None
        if job.status == "ok" and job.kind == "download" and m and m.made:
            self.bell()
            self.notify(f"{name} is converted and ready. Start it in Model profiles.", title="Conversion finished", timeout=30)
            self.ask_originals(e, m)
        elif job.status == "ok" and job.kind == "download":
            self.bell()
            self.notify(f"{name} is downloaded ({mdl.fmt_size(job.total_bytes)}). Start it in Model profiles, "
                        "or make a profile for it in Model setup.", title="Download finished", timeout=30)
        elif job.status == "ok":
            self.notify(f"{job.engine}: {name} — {job.kind} finished", timeout=8)
        elif job.status == "cancelled" and job.queue and not job.log_started:
            self.notify(f"{name}: taken out of the queue")
        elif job.status == "cancelled" and job.kind == "download":
            self.notify(f"{name}: download stopped. The files stay; Downloads → Retry resumes it.", timeout=12)
        elif job.status in ("failed", "cancelled"):
            self.bell()
            self.notify(f"{job.engine}: {name} — {job.kind} {job.status}: {job.message}"
                        + (" (Downloads → Retry)" if job.kind == "download" else ""),
                        title=f"{job.kind.title()} {job.status}", severity="error", timeout=30)
        if job.status not in ("queued", "running"):
            self.disk_changed()
        self.tick()

    def disk_changed(self) -> None:
        """Something was installed, downloaded or deleted: every view that shows it rebuilds
        (Engine settings, Models & storage, Recommended, Model profiles and the provider's model list)."""
        self.rebuild_menus()
        self.recs = None
        self._invalidate_catalog()
        self._provider_scan_at = 0.0
        self.manager.clear_cache()
        self.refresh_engines(releases=False)
        self.check_wsl_disk()
        self.storage = None
        if (scr := self.main_screen) and scr.view and scr.view.id in ("storage", "recommend"):
            scr.view.rescan()
        self.tick()

    # -------------------------------------------------------------- colours --
    def get_line_filters(self) -> list:
        return [*super().get_line_filters(), self._readable]

    def get_css_variables(self) -> dict[str, str]:
        dark = {"block-cursor-background": HIGHLIGHT, "block-cursor-foreground": "#ffffff"} if self.current_theme.dark else {}
        return {**super().get_css_variables(), **dark}

    # ------------------------------------------------------------- actions --
    def action_open_logs(self) -> None:
        sources: list[tuple[str, Path]] = []
        start = 0
        for eng in self.ctx.engines.values():
            if eng.scaffold:
                continue
            lf = self.manager.engine_paths(eng).get("LOG_FILE") or str(eng.log_dir / "server.log")
            if self.manager.serves(eng):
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
            self._stop_then(self.exit, always=True)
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
            return f"{eng.name} is not installed: Engine settings → {eng.name} → Install"
        m = eng.models.get(p.model)
        if p.model and not m:
            return f"preset '{p.id}' uses unknown model '{p.model}'"
        if m and not mdl.status(m, self.ctx.cfg.models_dir).present:
            return f"model not downloaded: {m.name} (Enter on the profile → Download)"
        return None

    def start_selected(self, preset: Preset | None = None) -> None:
        """Start the selected profile, or `preset` without selecting it."""
        p = preset or self.selected
        if not p:
            self.notify("Select a preset first", severity="warning")
            return
        if self._mem_stage:
            self.notify("The memory speed test is running; start the model in a few seconds", severity="warning")
            return
        if self._official is not None:
            self.notify("The official benchmark is running (Benchmarks)", severity="warning")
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
            if not self.manager.limits(p).enforce:    # else the load would be refused
                choices.append(("go", "Start as it is", "yellow"))

            def picked(r: str | None) -> None:
                if r == "go":
                    start(p)
                elif r == "ctx":
                    from .modelsetup import apply_overrides
                    start(apply_overrides(self.ctx, eng, p, {eng.context_env: str(advice.context)})[0])
            self.push_screen(ConfirmScreen("Not much memory left", advice.text + ".\n\nHow much stays free is set in "
                                           "Safeguards.", choices), picked)

        def start(p: Preset) -> None:
            if info.other_gpu:
                self.notify(f"{eng.name}: {info.other_gpu}", severity="warning", timeout=12)
            self.manager.limiter.clear(p.id)     # started by hand: automatic reloads are allowed again
            err = self.manager.start(p)   # main thread on purpose (PDEATHSIG)
            if err:
                self.notify(err, severity="error", timeout=8)
            else:
                if preset is None:
                    self._remember(self.selected)
                self.stats.reset_rates()
                self.notify(f"Starting {p.name} — bound to this window; quitting stops it.")
            self.tick()

        def check() -> None:
            if self.manager.vram_pending(p):
                self.notify("Checking how much VRAM is free…")
                self._when_vram_known(p, go)
            else:
                go()
        self.with_support_check(eng, "start", check)

    @work(thread=True, group="server")
    def _when_vram_known(self, p: Preset, then) -> None:
        self.manager.await_vram(p)
        self._on_ui(then)

    @work(thread=True, group="server")
    def _stop_then(self, after=None, always: bool = False) -> None:
        """`after` runs when the server has stopped, or `always`: quitting must work even if the engine doesn't end."""
        msg = self.manager.stop()
        self._on_ui(self.notify, msg)
        if after and (always or self.manager.state.phase in ("stopped", "crashed")):      # else it would only try to stop it again
            self._on_ui(after)
        self._on_ui(self.tick)

    def stop_then_start(self, p: Preset | None) -> None:
        """Load a model again: the running one, which may not be the selected one."""
        self._stop_then(lambda: self.start_selected(p))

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

    # --------------------------------------------------------- idle unload --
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

    def load_now(self) -> None:
        """Load an unloaded model without waiting for a request."""
        if p := self.manager.state.reload_preset:
            self.manager.limiter.clear(p.id)           # by hand: allowed again
            self._provider_start(p)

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
            after = ("It stays unloaded until one of its memory limits changes." if reason.startswith("safeguard")
                     else "The next request loads it again.")
            self._on_ui(self.notify, f"Model unloaded ({reason}); VRAM freed. {after}", timeout=12)
        self._on_ui(self.tick)

    def choose_idle(self) -> None:
        def put(minutes: int) -> None:
            self.settings.idle_unload_minutes = minutes
            self._save_setting("Auto-unload: off" if not minutes else f"Auto-unload after {fmt_minutes(minutes)} without requests")

        def parse(text: str) -> int:
            if (minutes := parse_minutes(text)) is None:
                raise ValueError("Enter 1 to 10080 minutes, e.g. 45, 90m, 2h, 1h30m (or 'off')")
            return minutes
        self.choose_value("Unload the model when idle",
                          "Frees VRAM after no requests for this long. The port stays open: the next request loads the model "
                          "again and waits for it (only while this UI runs).", IDLE_CHOICES, self.settings.idle_unload_minutes,
                          DEFAULT_IDLE_MINUTES, fmt_minutes, "Minutes (45) or hours and minutes (1h30m), or off", parse, put)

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
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        gpu = self.ctx.gpu
        self.sub_title = gpu.label if gpu else "no GPU registered"
        side = Text.assemble(
            ("Server\n", "bold"), (label + "\n", color),
            (f"{self.short_name(st.preset)}\n" if st.preset and st.phase not in ("stopped", "crashed") else ""),
            ("\nModel provider\n", "bold"),
            (f"{self.router.url}\n" if self.router else "", "underline"),
            (f"{len(self.provider_models)} models" if self.router else "not served here", "dim"))
        r = self.router
        if r and (r.waiting or r.swapping):
            side.append(f"\n{r.waiting} request(s) waiting for a model" + (" · switching" if r.swapping else ""),
                        style="yellow")
        for j in self.jobs.active():
            pct = f" {j.progress * 100:.0f}%" if j.progress is not None else ""
            side.append(f"\n\n⚙ {j.engine}: {j.title}{pct}", style="yellow")
        if waiting := len(self.jobs.active(queued=True)) - len(self.jobs.active()):
            side.append(f"\n{waiting} more waiting", style="dim")
        ups = [e for e, i in self.engine_info.items() if i.updates and i.version]
        if ups:
            side.append(f"\n\n↑ updates: {', '.join(ups)}", style="green")
        scr.query_one("#side-status", Static).update(side)
        if scr.view:
            scr.view.sync()

    # ------------------------------------------------------------ server --
    def _provider_id(self, p: Preset) -> str:
        e = next((e for e in self.provider_models if e.preset.id == p.id), None)
        return e.id if e else (p.model_key or p.id)

    def _save_setting(self, said: str = "") -> None:
        try:
            self.settings.save()
        except OSError as exc:
            self.notify(f"Could not save the setting: {exc}", severity="error")
        else:
            if said:
                self.notify(said)
        self.rebuild_menus()
        self.tick()

    # ---------------------------------------------------------- benchmarks --
    # memory speed (membench.py): measured in its own process; the UI only starts it and shows the result
def main(args=None) -> None:
    LocalAIApp(args).run()
