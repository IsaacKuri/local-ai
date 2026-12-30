"""Benchmarks view: the official benchmark (official.py), the benchmark web page (bench/) and the memory speed test (membench.py)."""
from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys

from rich.text import Text
from textual import work
from textual.widgets.option_list import Option

from . import membench, memmap, official, power
from . import models as mdl
from . import recommend as rec
from .background import background
from .config import CLI_DIR, DATA_DIR, Preset, is_wsl
from .screens import ConfirmScreen, PickScreen
from .server import _bind_to_parent
from .views import MenuPane


class BenchMixin:
    """Part of LocalAIApp."""

    bench = None                             # bench.BenchServer while the page is open
    _mem_stage = ""                          # what the memory speed test measures right now ("" = not running)
    _official: list[str] | None = None       # what the official benchmark said so far (None = not running)
    _official_proc: subprocess.Popen | None = None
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
                                 on_event=lambda m: self._on_ui(self._bench_event, m), memory=self._bench_memory,
                                 meter=self.stats.power, sessions=self._sessions)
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

    def _sessions(self) -> list[dict]:
        """The energy of the sessions for the page: the running one, then the saved ones."""
        now = self.stats.sessions.now
        head = [{**now, "kwh": now["joules"] / power.KWH, "running": True,
                 "tokens_per_watt": power.tokens_per_watt(now["tokens"], power.Energy(now["busy_j"], None, 1))}] if now else []
        return head + power.load_sessions()[:1000]

    def _bench_event(self, msg: str) -> None:
        self.notify(msg, timeout=10)
        self.tick()

    def bench_close(self) -> None:
        if self.bench:
            self.bench.stop("closed from the UI")
        self.tick()

    def bench_browser(self) -> None:
        if self.bench and self.bench.running:
            self._open_url(self.bench.url, self.bench.url)

    def _open_url(self, url: str, shown: str) -> None:
        cmds = ([["wslview", url], ["explorer.exe", url]] if is_wsl() else [["xdg-open", url]])
        for cmd in cmds:
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
                    self.notify(f"Opening {shown}")
                    return
                except OSError:
                    continue
        self.notify(f"No browser opener found: open {shown} yourself", severity="warning", timeout=12)

    # the official benchmark (official.py) runs as `bench official` in its own process
    def official_bench(self) -> None:
        if self._official is not None:
            self.push_screen(ConfirmScreen("Stop the benchmark?", "Nothing is saved from a benchmark that didn't finish.",
                                           [("no", "Let it run", "bold"), ("stop", "Stop it", "bold red")]),
                             lambda r: self._official_proc.terminate() if r == "stop" and self._official_proc else None)
            return
        if self.manager.state.phase in ("starting", "ready", "stopping", "external"):
            self.notify("Stop the running model first: the benchmark loads its own", severity="warning")
            return
        if self._mem_stage or self.jobs.active():
            self.notify("Something else is running (a build, download or speed test) and would change the result", severity="warning")
            return
        ready = {p.id: (e, p) for e, _, p in self.ctx.presets() if not self.preflight(e, p) and not official.why_not(self.ctx, p.id)
                 and mdl.status(e.models[p.model], self.ctx.cfg.models_dir).present}
        if not ready:
            self.notify("No profile is ready: install an engine and download a model first", severity="warning")
            return
        done = {r["profile"]["title"] for r in official.results()}

        def about(pid: str) -> Text:
            e, p = ready[pid]
            return Text(f"{e.name}\n\nThe same tests with the same settings for every model: three replies of 1,024 tokens to a 4K prompt for "
                        "speed and power, then recall, tools, JSON, math and, if the model can see, an image. Takes about 2 to 10 minutes, "
                        "and more for slow models.\n\nThe model is loaded on its own ports. Leave the computer alone meanwhile: "
                        "other programs change speed and power.\n\nNothing is published by this.")

        def picked(pid: str | None) -> None:
            if pid:
                self.with_support_check(ready[pid][0], "start", lambda: self._start_official(ready[pid][1]))
        self.push_screen(PickScreen("Official benchmark: which profile?", [(k, Text(("✓ " if p.name in done else "  ") + p.name), False)
                                    for k, (_, p) in ready.items()], about, start=self.selected.id if self.selected else None), picked)

    def _start_official(self, p: Preset) -> None:
        self._official = [f"Starting {p.name}…"]
        self._run_official(p)
        self.tick()

    @background
    def _run_official(self, p: Preset) -> None:
        said, result = self._official, None
        try:
            # --force: an experimental engine was confirmed in the dialog
            proc = self._official_proc = subprocess.Popen(
                [sys.executable, "-m", "localai_cli", "bench", "official", p.id, "--force", "--json"], cwd=CLI_DIR, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, preexec_fn=_bind_to_parent)
            text = []
            for line in proc.stdout:
                if text or line.startswith("{"):
                    text.append(line)
                elif line.strip():
                    said.append(line.rstrip())
            if proc.wait() == 0:
                result = json.loads("".join(text))
                msg, sev = f"{p.name}: {result['decode_tps']:.1f} tok/s, tests {official.tests_text(result)}. Benchmarks → Publish a result", "information"
            elif proc.returncode < 0:
                msg, sev = "Benchmark stopped", "warning"
            else:
                msg, sev = json.loads("".join(text)).get("error", "failed") if text else said[-1], "error"
        except (OSError, ValueError) as exc:
            msg, sev = f"{type(exc).__name__}: {exc}", "error"
        self._official = self._official_proc = None
        self._on_ui(self.rebuild_menus)
        self._on_ui(self.notify, msg, title="Official benchmark", severity=sev, timeout=20)
        self._on_ui(self.tick)

    def official_publish(self) -> None:
        rs = {r["id"]: r for r in official.results()}
        if not rs:
            self.notify("No results yet: run the official benchmark first", severity="warning")
            return

        def picked(rid: str | None) -> None:
            if not rid:
                return
            r = rs[rid]
            body = Text(official.report(r) + "\n\n", no_wrap=False)
            body.append("This is everything that is shared, besides your GitHub name. Nothing is sent before you press Submit on GitHub.\n\n", style="bold")
            body.append(official.dump(r), style="dim")
            choices = [("cancel", "Cancel", "bold"), ("issue", "Open the filled-in form on GitHub", "bold green")]
            if (official.FOLDER / "README.md").is_file():
                choices.append(("file", "Write the file for a pull request", ""))
            self.push_screen(ConfirmScreen("Publish this result?", body, choices, wide=True), lambda c: publish(r, c))

        def publish(r: dict, choice: str | None) -> None:
            if choice == "issue":
                self._open_form(r)
            elif choice == "file":
                try:
                    path = official.add(r)
                    self.notify(f"Written: {path.relative_to(official.REPO_ROOT)}, and the table in benchmarks/README.md. "
                                "Commit both on a branch and open a pull request.", timeout=20)
                except (OSError, ValueError) as exc:
                    self.notify(str(exc), severity="error", timeout=12)
        self.push_screen(PickScreen("Publish which result?", [(k, Text(f"{r['date']}  {r['profile']['title']}  ·  {r['decode_tps']:.0f} tok/s"), False)
                                                              for k, r in rs.items()], lambda rid: Text(official.report(rs[rid]))), picked)

    def _open_form(self, r: dict) -> None:
        """Through a small page: Windows can't open an address as long as a filled-in form."""
        page = official.STORE / "open-form.html"
        url = html.escape(official.issue_url(r), quote=True)
        page.write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}"><a href="{url}">Open the form on GitHub</a>\n')
        path = str(page)
        if is_wsl():
            path = subprocess.run(["wslpath", "-w", path], capture_output=True, text=True).stdout.strip() or path
        self._open_url(path, "the form on GitHub")

    # memory speed (membench.py): measured in its own process; the UI only starts it and shows the result
    def memory_bench(self) -> None:
        if self._mem_stage:
            return
        if self._official is not None:
            self.notify("The official benchmark is running", severity="warning")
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
        return self.bench.status_text() if self.bench else "", self._bench_up, bool(self._mem_stage), self._official is not None

    @property
    def _bench_up(self) -> bool:
        return bool(self.bench and self.bench.running)

    def build_bench_menu(self) -> list:
        up = self._bench_up
        busy = self._official is not None
        return [
            Option(Text("■  Stop the official benchmark" if busy else "★  Official benchmark…", style="bold red" if busy else "bold green"), id="bench:official"),
            Option(Text("↗  Publish a result…", style="bold"), id="bench:publish"),
            None,
            Option(Text("▶  Open benchmark server", style="dim" if up else "bold green"), id="bench:open", disabled=up),
            Option(Text("⧉  Open the page in a browser", style="bold" if up else "dim"), id="bench:browser",
                   disabled=not up),
            Option(Text("■  Close benchmark server", style="bold red" if up else "dim"), id="bench:close",
                   disabled=not up),
            None,
            Option(Text("⚡  Measure memory speed (10 s)", style="dim" if self._mem_stage else "bold green"),
                   id="bench:memory", disabled=bool(self._mem_stage)),
        ]

    def _official_text(self, oid: str | None) -> Text:
        t = Text("Official benchmark  ", style="bold")
        if self._official is not None:
            t.append("running\n\n", style="yellow")
            t.append("\n".join(self._official[-20:]) + "\n")
            return t
        rs = official.results()
        t.append(f"{len(rs)} result{'' if len(rs) == 1 else 's'} on this computer\n\n", style="grey62")
        if oid == "bench:publish":
            t.append("Opens a filled-in form on GitHub, or writes the file for a pull request. You see everything that is shared first, and "
                     "nothing is sent by the app.\n\n")
        else:
            t.append("The same tests with the same settings for every model, so results can be compared between computers: tokens per second, "
                     "prefill, whether all tests passed, context size and, where the hardware reports it, tokens per watt.\n\n")
        for r in rs[:6]:
            t.append(f"{r['profile']['title']}\n", style="bold")
            t.append(f"{r['date']} · {r['decode_tps']:.1f} tok/s · prefill {r['prefill_tps']:,.0f} · {official.tests_text(r)} · "
                     f"{official.watt_text(r, 'both')} tok/W\n")
        return t

    def bench_detail(self, oid: str | None) -> Text:
        if self._mem_stage or oid == "bench:memory":
            return self._memory_text()
        if self._official is not None or oid in ("bench:official", "bench:publish"):
            return self._official_text(oid)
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
                 "  • Energy: watts over time, tokens per watt, and kWh per session\n"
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
        {"bench:official": self.official_bench, "bench:publish": self.official_publish, "bench:open": self.bench_open, "bench:browser": self.bench_browser,
         "bench:close": self.bench_close, "bench:memory": self.memory_bench}[oid]()
