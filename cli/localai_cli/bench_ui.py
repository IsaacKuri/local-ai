"""Benchmarks view: the benchmark web page (bench/) and the memory speed test (membench.py)."""
from __future__ import annotations

import shutil
import subprocess

from rich.text import Text
from textual import work
from textual.widgets.option_list import Option

from . import membench, memmap
from . import recommend as rec
from .config import DATA_DIR, is_wsl
from .views import MenuPane


class BenchMixin:
    """Part of LocalAIApp."""

    bench = None                             # bench.BenchServer while the page is open
    _mem_stage = ""                          # what the memory speed test measures right now ("" = not running)
    _mem_table: tuple | None = None          # (recommendations it was built from, speeds, text)

    def bench_view(self) -> MenuPane:
        return MenuPane("bench", "bench", 44, key=self.bench_key, build=self.build_bench_menu, detail=self.bench_detail,
                        act=self.bench_action)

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
                                 on_event=lambda m: self._on_ui(self._bench_event, m), memory=self._bench_memory)
        if err := self.bench.start():
            self.bench = None
            self.notify(err, severity="error", timeout=12)
            return
        self.notify(f"Benchmark page open at {self.bench.url} — it closes with this UI", timeout=12)
        self.tick()

    def _bench_memory(self, engine: str, preset: str, context: int) -> dict | None:
        """The memory map of a profile, for the page."""
        found = next(((e, p) for e, _, p in self.ctx.presets() if (e.id, p.id) == (engine, preset)), None)
        return memmap.build(self.ctx, *found, context).dict() if found else None

    def _bench_event(self, msg: str) -> None:
        self.notify(msg, timeout=10)
        self.tick()

    def bench_close(self) -> None:
        if self.bench:
            self.bench.stop("closed from the UI")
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

    def bench_key(self) -> tuple:
        return self.bench.status_text() if self.bench else "", self._bench_up, bool(self._mem_stage)

    @property
    def _bench_up(self) -> bool:
        return bool(self.bench and self.bench.running)

    def build_bench_menu(self) -> list:
        up = self._bench_up
        return [
            Option(Text("▶  Open benchmark server", style="dim" if up else "bold green"), id="bench:open", disabled=up),
            Option(Text("⧉  Open the page in a browser", style="bold" if up else "dim"), id="bench:browser",
                   disabled=not up),
            Option(Text("■  Close benchmark server", style="bold red" if up else "dim"), id="bench:close",
                   disabled=not up),
            None,
            Option(Text("⚡  Measure memory speed (10 s)", style="dim" if self._mem_stage else "bold green"),
                   id="bench:memory", disabled=bool(self._mem_stage)),
        ]

    def bench_detail(self, oid: str | None) -> Text:
        if self._mem_stage or oid == "bench:memory":
            return self._memory_text()
        up = self._bench_up
        t = Text()
        t.append("Benchmark server  ", style="bold")
        t.append(self.bench.status_text() if self.bench else "closed", style="green" if up else "grey62")
        if up:
            t.append(f"\n{self.bench.url}\n", style="bold underline")
        t.append("\n\nA local web page to test raw model performance through the model provider "
                 f"({self._bench_provider_url() or 'off'}):\n")
        t.append("  • Leaderboard with two scores from accuracy and time: Single (one question, one reply) and Agentic "
                 "(tasks worked through with tools), with search and charts to save as PNG, SVG or CSV\n"
                 "  • Math and time/date problems, graded automatically from a final ANSWER line\n"
                 "  • Agentic tasks on made-up files and records: nothing on this machine is touched\n"
                 "  • Proofs, judged by you (correct / flawed, or A/B between two models)\n"
                 "  • Visual tasks (SVG and HTML canvas), compared side by side A/B by you\n"
                 "  • Speed: time to first token, prefill and decode tok/s, measured from the stream\n"
                 "  • Memory map: which layers and parts of a model are in VRAM, host RAM or only on disk\n\n")
        t.append("The server is bound to this UI: it stops when the UI quits, from the page's Close button, "
                 "from Close here, or after 30 min without page activity while no run is active. "
                 "It listens on 127.0.0.1 only. Results are saved in ~/.local/share/ik-local-ai/bench/.\n",
                 style="dim")
        r = self.bench.runner.run if self.bench else None
        if r:
            auto = [i for i in r["items"] if i.get("correct") is not None]
            t.append(f"\nLast run {r['id']}: {r['state']} · {self.bench.runner.progress()} items", style="bold")
            if auto:
                t.append(f" · auto-graded {sum(1 for i in auto if i['correct'])}/{len(auto)} correct")
        return t

    def bench_action(self, oid: str) -> None:
        {"bench:open": self.bench_open, "bench:browser": self.bench_browser,
         "bench:close": self.bench_close, "bench:memory": self.memory_bench}[oid]()
