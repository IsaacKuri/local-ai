"""local-ai CLI — terminal UI for the engines in this repo.

Navigation: ↑/↓ move, Enter selects, → / Enter enters a view, Esc goes back
to the menu. Shortcuts are listed in the footer.
"""
from __future__ import annotations

import os
import re
import signal
import time
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (ContentSwitcher, DataTable, Footer, Header, Label, ListItem,
                             ListView, OptionList, RichLog, Static)
from textual.widgets.option_list import Option
from textual_plotext import PlotextPlot

from .config import (REPO_ROOT, CardProfile, Preset, detect_gpus, load_engines, load_profiles,
                     match_profile)
from .server import ServerManager
from .stats import HISTORY, StatsCollector
from .storage import collect, human

PHASE_STYLE = {
    "stopped": ("○ stopped", "grey62"), "starting": ("◐ loading model…", "yellow"),
    "ready": ("● running", "green"), "stopping": ("◑ stopping…", "yellow"),
    "external": ("● running (outside GUI)", "cyan"), "crashed": ("✖ exited with error", "red"),
}
ERROR_RE = re.compile(r"error|fatal|abort|fail|segfault|exception|traceback|out of memory|oom", re.I)
WARN_RE = re.compile(r"warn", re.I)


def fmt_uptime(t0: float) -> str:
    if not t0:
        return "—"
    s = int(time.time() - t0)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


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
            if ERROR_RE.search(plain):
                line.stylize("bold red")
            elif WARN_RE.search(plain):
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


# ============================================================== main view ==
class MainScreen(Screen):
    BINDINGS = [
        Binding("escape", "focus_nav", "Menu"),
        Binding("right", "focus_content", "Enter view", show=False),
        Binding("left", "focus_nav", "Menu", show=False),
        Binding("l", "app.open_logs", "Logs"),
        Binding("r", "refresh_storage", "Rescan storage", show=False),
        Binding("q", "app.quit_app", "Quit"),
    ]

    NAV = [("dashboard", "◉  Dashboard"), ("server", "▶  Server & presets"),
           ("storage", "▤  Model storage"), ("logs", "≡  Logs (live) ↗"), ("quit", "⏻  Quit")]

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
                with Vertical(id="storage"):
                    yield Static(id="storage-summary")
                    yield DataTable(id="storage-table", cursor_type="row", zebra_stripes=True)
                    with VerticalScroll(id="storage-files-wrap"):
                        yield Static(id="storage-files")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#nav", ListView).focus()
        t = self.query_one("#storage-table", DataTable)
        t.add_columns("Engine", "Type", "Path", "Size", "Note")
        for pid, title in (("plot-gen", "Generation  tok/s  (line: live · ●: per request)"),
                           ("plot-prefill", "Per request: prefill tok/s · TTFT s (right) — TTFT = server prefill time"),
                           ("plot-mem", "Memory  GiB  (used / total)"),
                           ("plot-gpu", "GPU utilisation  %")):
            self.query_one(f"#{pid}", PlotextPlot).plt.title(title)

    # ---------------------------------------------------------- navigation --
    @on(ListView.Highlighted, "#nav")
    def _nav_highlight(self, ev: ListView.Highlighted) -> None:
        key = (ev.item.id or "").removeprefix("nav-") if ev.item else ""
        if key in ("dashboard", "server", "storage"):
            self.query_one("#content", ContentSwitcher).current = key
            if key == "storage":
                self.app.refresh_storage(force=False)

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
        target = {"server": "#server-menu", "storage": "#storage-table"}.get(cur)
        if target:
            self.query_one(target).focus()

    def action_refresh_storage(self) -> None:
        self.app.refresh_storage(force=True)


class LocalAIApp(App):
    TITLE = "local-ai"
    CSS = """
    #sidebar { width: 30; border-right: tall $primary-darken-2; }
    #nav { height: auto; }
    #nav > ListItem { padding: 0 1; }
    #side-status { padding: 1 1; color: $text-muted; }
    #dash-status { height: auto; padding: 0 1; border-bottom: solid $primary-darken-3; }
    #plots { grid-size: 2 2; grid-gutter: 0 1; height: 1fr; }
    #dash-counters { height: auto; padding: 0 1; border-top: solid $primary-darken-3; }
    #server-menu { width: 52; border: none; }
    #server-detail-wrap { padding: 0 2; border-left: solid $primary-darken-3; }
    #storage-summary { height: auto; padding: 0 1 1 1; }
    #storage-table { height: auto; max-height: 50%; }
    #storage-files-wrap { padding: 1 1; border-top: solid $primary-darken-3; }
    #log-bar { height: 1; background: $boost; }
    """
    BINDINGS = [Binding("ctrl+c", "quit_app", "Quit", show=False, priority=True)]

    def __init__(self) -> None:
        super().__init__()
        self.engines = load_engines()
        self.profiles, self.warnings = load_profiles(self.engines)
        self.profile: CardProfile | None = self.profiles[0] if self.profiles else None
        self.detected: list[tuple[str, str]] = []
        self.detected_match = False
        self.selected: Preset | None = None
        self.manager = ServerManager(self.engines)
        self.stats = StatsCollector(self.manager, self.profile.vram_gib if self.profile else 0)
        self.storage = None
        self._storage_busy = False
        self._quitting = False
        self._menu_built_for: tuple | None = None

    # ------------------------------------------------------------ lifecycle --
    def on_mount(self) -> None:
        self.push_screen(MainScreen())
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, self._on_signal)
        if self.profile:
            self.selected = self.profile.preset(self.profile.default_preset) or (
                self.profile.presets[0] if self.profile.presets else None)
        self.stats.start()
        self.set_interval(1.0, self.tick)
        self.detect_card()
        for w in self.warnings:
            self.notify(w, severity="warning", timeout=10)

    def _on_signal(self, signum, frame) -> None:   # terminal closed / killed: stop our server
        self.manager.shutdown()
        self.stats.stop()
        os._exit(0)

    def on_unmount(self) -> None:
        self.manager.shutdown()
        self.stats.stop()

    @work(thread=True, exclusive=True, group="detect")
    def detect_card(self) -> None:
        gpus = detect_gpus()
        prof = match_profile(self.profiles, gpus)
        self.call_from_thread(self._apply_detection, gpus, prof)

    def _apply_detection(self, gpus, prof) -> None:
        self.detected = gpus
        if prof:
            self.detected_match = True
            if prof is not self.profile:
                self.set_profile(prof)
        elif gpus:
            self.notify(f"No profile matches the detected GPU(s) {', '.join(p for p, _ in gpus)}; "
                        "using the first profile. Add one in cli/profiles/.", severity="warning", timeout=12)
        self.tick()

    def set_profile(self, prof: CardProfile) -> None:
        self.profile = prof
        self.stats.vram_total_gib = prof.vram_gib
        self.selected = prof.preset(prof.default_preset) or (prof.presets[0] if prof.presets else None)
        self._menu_built_for = None

    # ------------------------------------------------------------- actions --
    def action_open_logs(self) -> None:
        sources: list[tuple[str, Path]] = []
        start = 0
        for eng in self.engines.values():
            lf = self.manager.engine_paths(eng).get("LOG_FILE")
            if lf:
                if self.manager.state.engine is eng:
                    start = len(sources)
                sources.append((eng.name, Path(lf)))
        self.push_screen(LogScreen(sources, start))

    def action_quit_app(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        if self.manager.state.owned and self.manager.state.phase in ("starting", "ready"):
            self.notify("Stopping the server started by this GUI…", timeout=20)
            self._stop_then(self.exit)
        else:
            self.exit()

    def start_selected(self) -> None:
        if not self.selected:
            self.notify("Select a preset first", severity="warning")
            return
        err = self.manager.start(self.selected)   # main thread on purpose (PDEATHSIG)
        if err:
            self.notify(err, severity="error", timeout=8)
        else:
            self.stats.reset_rates()
            self.notify(f"Starting {self.selected.name} — bound to this window; quitting stops it.")
        self.tick()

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

    # ---------------------------------------------------------------- tick --
    def tick(self) -> None:
        if not isinstance(self.screen, MainScreen):
            return
        scr = self.screen
        st = self.manager.state
        snap = self.stats.snap
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        card = self.profile.name if self.profile else "no profile"
        det = " (detected)" if self.detected_match else ""
        self.sub_title = f"{card}{det}"
        scr.query_one("#side-status", Static).update(Text.assemble(
            ("Server\n", "bold"), (label + "\n", color),
            (f"{st.engine.name.split('·')[-1].strip()}\n" if st.engine else ""),
            (f"{st.url}\n" if st.url else "", "underline"),
            ("\nCard\n", "bold"), f"{card}{det}\n",
            (f"{self.selected.name}" if self.selected else "", "dim")))
        self._update_dashboard(scr, st, snap, label, color)
        self._update_server_menu(scr, st)

    def _update_dashboard(self, scr, st, snap, label, color) -> None:
        alive = st.phase in ("starting", "ready", "stopping", "external")
        bound = ("yes — quitting the GUI stops it" if st.owned and alive else
                 "no (started outside the GUI)" if st.phase == "external" else "—")
        preset = st.preset.name if st.preset else ("unknown (external)" if st.phase == "external" else "—")
        status = Text.assemble(
            ("State ", "bold"), (label, color), "    ", ("Engine ", "bold"), (st.engine.name if st.engine else "—"),
            "\n", ("Preset ", "bold"), preset, "    ", ("PID ", "bold"), str(st.pid or "—"),
            "    ", ("Uptime ", "bold"), fmt_uptime(st.started_at) if alive else "—",
            "    ", ("Endpoint ", "bold"), (st.url or "—", "underline"),
            "\n", ("Bound to GUI ", "bold"), bound)
        if st.phase == "crashed":
            status.append(f"\nExited with code {st.exit_code} — open Logs (l) to see why", style="red")
        scr.query_one("#dash-status", Static).update(status)

        se = self.stats.series
        now = snap.t or time.time()
        events = [e for e in list(se.events) if now - e.t <= HISTORY]
        ev_x = [e.t - now for e in events]

        self._title(scr, "plot-gen", "Generation tok/s  (line: live · ●: per request)", "Generation tok/s")
        self._title(scr, "plot-prefill", "Per request: prefill tok/s · TTFT s (right) — TTFT = server prefill time",
                    "Prefill tok/s · TTFT s (right)")
        # 1) generation: live aggregate line + per-request decode speed markers
        dec = [(x, e.decode_tps) for x, e in zip(ev_x, events) if e.decode_tps]
        self._plot(scr, "plot-gen",
                   lines=[(list(se.gen_tps), "live, all requests", "green")],
                   points=[([x for x, _ in dec], [y for _, y in dec], "decode per request", "yellow", "left")])
        # 2) prompt processing per request (left axis) + TTFT (right axis)
        pre = [(x, e.prefill_tps) for x, e in zip(ev_x, events) if e.prefill_tps]
        ttf = [(x, e.ttft) for x, e in zip(ev_x, events) if e.ttft is not None]
        self._plot(scr, "plot-prefill", lines=[],
                   points=[([x for x, _ in pre], [y for _, y in pre], "prefill tok/s", "cyan", "left"),
                           ([x for x, _ in ttf], [y for _, y in ttf], "TTFT s (right)", "magenta", "right")])
        # 3) memory, 4) GPU
        # Drawn in order, last on top: server RSS is often ~equal to host RAM used
        # (the server is most of it), so RSS goes first and host RAM over it.
        # Current values are in the labels so overlapping lines stay readable.
        mem_lines = [(list(se.rss), f"server RSS {snap.server_rss_gib:.1f}", "magenta"),
                     (list(se.ram), f"host RAM {snap.ram_used_gib:.1f} / {snap.ram_total_gib:.0f}", "cyan")]
        if snap.vram_used_gib is not None:
            mem_lines.append((list(se.vram), f"VRAM {snap.vram_used_gib:.1f} / {snap.vram_total_gib or 0:.0f}", "red"))
        peak = max([v for ys, _, _ in mem_lines for v in ys] + [1.0])
        vram_t = f"VRAM {snap.vram_used_gib:.1f}/{snap.vram_total_gib or 0:.0f} · " if snap.vram_used_gib is not None else ""
        self._title(scr, "plot-mem",
                    f"Memory GiB — {vram_t}RAM {snap.ram_used_gib:.1f}/{snap.ram_total_gib:.0f} · server {snap.server_rss_gib:.1f}",
                    f"{vram_t}RAM {snap.ram_used_gib:.1f}/{snap.ram_total_gib:.0f} GiB")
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
            " · ", ("CPU ", "bold"), f"{snap.server_cpu:.0f}%",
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

    def _update_server_menu(self, scr, st) -> None:
        menu = scr.query_one("#server-menu", OptionList)
        running = st.phase in ("starting", "ready", "external", "stopping")
        key = (self.profile.file if self.profile else None, self.selected.id if self.selected else None,
               running, len(self.profiles))
        if key != self._menu_built_for:
            self._menu_built_for = key
            hl = menu.highlighted
            opts: list = [
                Option(Text.assemble(("▶  Start   ", "bold green"),
                                     self.selected.name if self.selected else "(select a preset)"),
                       id="act:start", disabled=running),
                Option(Text("■  Stop server", style="bold red" if running else "dim"), id="act:stop",
                       disabled=not running),
                Option(Text("↻  Restart with selected preset", style="bold"), id="act:restart"),
            ]
            if len(self.profiles) > 1:
                opts.append(Option(Text(f"⚙  Card profile: {self.profile.name}  (Enter to switch)"),
                                   id="act:profile"))
            opts.append(None)
            if self.profile:
                last_engine = None
                for p in self.profile.presets:
                    if p.engine != last_engine:
                        last_engine = p.engine
                        opts.append(Option(Text(self.engines[p.engine].name, style="bold underline"),
                                           disabled=True))
                    mark = "●" if self.selected and p.id == self.selected.id else "○"
                    opts.append(Option(Text(f" {mark} {p.name}"), id=f"preset:{p.id}"))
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
        if oid and oid.startswith("preset:") and self.profile:
            p = self.profile.preset(oid.split(":", 1)[1])
        st = self.manager.state
        t = Text()
        if self.profile:
            pr = self.profile
            t.append("Card profile\n", style="bold")
            t.append(f"  {pr.name}  ·  {pr.arch}  ·  {pr.vram_gib:.0f} GB  ·  {pr.bandwidth_gbs:.0f} GB/s\n")
            t.append(f"  file: {pr.file.relative_to(REPO_ROOT)}\n", style="dim")
            if self.detected:
                t.append("  detected: " + ", ".join(f"{n} [{pci}]" for pci, n in self.detected) + "\n", style="dim")
            t.append("\n")
        if p:
            eng = self.engines[p.engine]
            sel = " (selected)" if self.selected and p.id == self.selected.id else "  — Enter to select"
            t.append(f"{p.name}{sel}\n", style="bold")
            t.append(f"  engine: {eng.name}\n  script: {eng.script.relative_to(REPO_ROOT)} serve\n", style="dim")
            t.append("\n" + p.description + "\n\n")
            t.append("Settings (environment for the script)\n", style="bold")
            for k, v in p.env.items():
                t.append(f"  {k:<16} {v}\n")
            info = self.manager.engine_paths(eng, p.env)
            if info.get("PORT"):
                t.append(f"\nEndpoint  http://{info.get('HOST', '127.0.0.1')}:{info['PORT']}/v1\n", style="bold")
        t.append("\nServer: ", style="bold")
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        t.append(label, style=color)
        if st.preset and st.phase in ("starting", "ready") and self.selected and st.preset.id != self.selected.id:
            t.append("\n  running a different preset — choose Restart to apply the selection", style="yellow")
        scr.query_one("#server-detail", Static).update(t)

    # ------------------------------------------------------- server events --
    @on(OptionList.OptionHighlighted, "#server-menu")
    def _menu_highlight(self, ev) -> None:
        if isinstance(self.screen, MainScreen):
            self._show_detail(self.screen)

    @on(OptionList.OptionSelected, "#server-menu")
    def _menu_select(self, ev: OptionList.OptionSelected) -> None:
        oid = ev.option.id or ""
        if oid == "act:start":
            self.start_selected()
        elif oid == "act:stop":
            self.stop_server()
        elif oid == "act:restart":
            self.restart_server()
        elif oid == "act:profile":
            i = self.profiles.index(self.profile)
            self.set_profile(self.profiles[(i + 1) % len(self.profiles)])
        elif oid.startswith("preset:") and self.profile:
            self.selected = self.profile.preset(oid.split(":", 1)[1])
            self.notify(f"Preset: {self.selected.name}")
        self.tick()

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
            rep = collect(self.engines, self.manager.engine_paths)
        finally:
            self._storage_busy = False
        self.call_from_thread(self._show_storage, rep)

    def _show_storage(self, rep) -> None:
        self.storage = rep
        if not isinstance(self.screen, MainScreen):
            return
        scr = self.screen
        models = sum(i.size or 0 for i in rep.items if i.kind == "model")
        engines = sum(i.size or 0 for i in rep.items if i.kind == "engine")
        s = Text()
        s.append("Models root folder: ", style="bold")
        s.append(", ".join(str(r) for r in rep.roots) or "—")
        s.append(f"\nModels use {human(models)}   ·   engine checkouts/builds {human(engines)}\n")
        for m, (tot, used, free) in rep.disks.items():
            s.append(f"Disk {m}: {human(free)} free of {human(tot)} ({used / tot * 100:.0f}% used)\n", style="dim")
        s.append("Manage with the engine scripts: models move|rm, uninstall [--models]   ·   r = rescan", style="dim")
        scr.query_one("#storage-summary", Static).update(s)
        t = scr.query_one("#storage-table", DataTable)
        t.clear()
        for i, it in enumerate(rep.items):
            note = "not downloaded" if it.size is None else (f"→ {it.link_target}" if it.link_target else "")
            if it.kind == "engine" and it.size is None:
                note = "not installed"
            t.add_row(it.engine, it.kind, str(it.path).replace(str(Path.home()), "~"), human(it.size), note,
                      key=str(i))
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
            t.append("Engine source + build (outside this repo). Removed by the engine script's `uninstall`.", style="dim")
        elif not it.files:
            t.append("(no files)", style="dim")
        for name, size in it.files:
            t.append(f"  {human(size):>10}  {name}\n")
        self.screen.query_one("#storage-files", Static).update(t)


def main() -> None:
    LocalAIApp().run()
