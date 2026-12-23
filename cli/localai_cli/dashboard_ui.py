"""Dashboard view: what the server does now, speed and memory over the last minutes."""
from __future__ import annotations

import time

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Grid, Vertical
from textual.widgets import Static
from textual_plotext import PlotextPlot

from .stats import HISTORY
from .views import View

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


class DashboardView(View, Vertical):
    DEFAULT_CSS = """
    #dash-status { height: auto; padding: 0 1; border-bottom: solid $primary-darken-3; }
    #plots { grid-size: 2 2; grid-gutter: 0 1; height: 1fr; }
    #dash-counters { height: auto; padding: 0 1; border-top: solid $primary-darken-3; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="dash-status")
        with Grid(id="plots"):
            for name in ("gen", "prefill", "mem", "gpu"):
                yield PlotextPlot(id=f"plot-{name}")
        yield Static(id="dash-counters")

    def sync(self) -> None:
        app = self.app
        st, snap = app.manager.state, app.stats.snap
        label, color = PHASE_STYLE.get(st.phase, (st.phase, "white"))
        alive = st.phase in ("starting", "ready", "stopping", "external")
        bound = ("yes — quitting the GUI stops it" if st.owned and (alive or st.phase == "unloaded") else
                 "no (started outside the GUI)" if st.phase == "external" else "—")
        preset = st.preset.name if st.preset else ("unknown (external)" if st.phase == "external" else "—")
        status = Text.assemble(
            ("State ", "bold"), (label, color), "    ", ("Engine ", "bold"), (st.engine.name if st.engine else "—"),
            "    ", ("Model ", "bold"), (app._model_name(st.preset) if st.preset else "—"),
            "\n", ("Preset ", "bold"), preset, "    ", ("PID ", "bold"), str(st.pid or "—"),
            "    ", ("Uptime ", "bold"), fmt_uptime(st.started_at) if alive else "—",
            "    ", ("Endpoint ", "bold"), (st.url or "—", "underline"),
            "\n", ("Bound to GUI ", "bold"), bound,
            "    ", ("Auto-unload ", "bold"), app.idle_text(st),
            (f"   (reloaded {st.reloads}×)" if st.reloads else "", "dim"))
        if st.phase == "crashed":
            status.append(f"\nExited with code {st.exit_code}" + (f": {st.error}" if st.error else "")
                          + " — open Logs (l) → engine log for the history", style="red")
        self.query_one("#dash-status", Static).update(status)

        se = app.stats.series
        now = snap.t or time.time()
        events = [e for e in list(se.events) if now - e.t <= HISTORY]
        ev_x = [e.t - now for e in events]

        self._fit_title("plot-gen", "Generation tok/s  (line: live · ●: per request)", "Generation tok/s")
        self._fit_title("plot-prefill", "Prompt processing tok/s  (drawn when a request finishes)", "Prefill tok/s")
        # 1) generation: live aggregate line + per-request decode speed markers
        dec = [(x, e.decode_tps) for x, e in zip(ev_x, events) if e.decode_tps]
        self._plot("plot-gen",
                   lines=[(list(se.gen_tps), "live, all requests", "green")],
                   points=[([x for x, _ in dec], [y for _, y in dec], "decode per request", "yellow", "left")])
        # 2) prompt processing per request (left axis) + TTFT (right axis)
        # TTFT is shown in the text area only
        self._plot("plot-prefill", lines=[(list(se.prefill_tps), "prefill tok/s", "cyan")])
        # 3) memory, 4) GPU
        # Drawn in order, last on top: server RSS is often ~equal to host RAM used
        # (the server is most of it), so RSS goes first and host RAM over it.
        # Current values are in the labels so overlapping lines stay readable.
        # values (used / total) live in the text area; the plot shows the trend
        mem_lines = [(list(se.rss), "server RSS", "yellow"), (list(se.ram), "host RAM", "cyan")]
        if snap.vram_used_gib is not None:
            mem_lines.append((list(se.vram), "VRAM", "red"))
        peak = max([v for ys, _, _ in mem_lines for v in ys] + [1.0])
        self._fit_title("plot-mem", "Memory  GiB", "Memory GiB")
        self._plot("plot-mem", lines=mem_lines, ymax=peak * 1.25)   # scale to the data, not to total RAM
        gpu_plot = self.query_one("#plot-gpu", PlotextPlot)
        if app.stats.gpu.available:
            gpu_plot.plt.title("GPU utilisation  %" + ("" if snap.gpu_util is not None else "  (waiting for counters…)"))
            self._plot("plot-gpu", lines=[(list(se.gpu), "busiest engine %", "yellow")], ymax=100)
        else:
            gpu_plot.plt.title("GPU utilisation  % — n/a (needs nvidia-smi, amdgpu sysfs or WSL counters)")
            self._plot("plot-gpu", lines=[], ymax=100)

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
        self.query_one("#dash-counters", Static).update(Text.assemble(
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

    def _fit_title(self, pid: str, long: str, short: str) -> None:
        """plotext drops a title wider than the plot, so pick one that fits."""
        w = self.query_one(f"#{pid}", PlotextPlot)
        w.plt.title(long if len(long) <= w.size.width - 6 else short)

    def _plot(self, pid, lines=(), points=(), ymax=None) -> None:
        """lines: [(ys, label, colour)] one value per second, newest last.
        points: [(xs, ys, label, colour, yside)] events at x = seconds ago."""
        w = self.query_one(f"#{pid}", PlotextPlot)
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
