"""Live statistics: engine /metrics, host memory/CPU, and (on WSL) real GPU
VRAM + utilisation from Windows performance counters."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from .config import is_wsl, mem_gib
from .power import PowerMeter, Sessions, Track
from .server import _bind_to_parent

HISTORY = 180  # samples kept per series (1 per second -> 3 minutes)


def parse_prometheus(text: str) -> dict[str, float]:
    """name -> value (labelled series of the same name are summed)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = re.match(r"([^\s{]+)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


# Counters (monotonic). Only these are used for the "server restarted" check:
# gauges such as `running` legitimately go down when a request finishes.
COUNTER_KEYS = ("live_tokens", "gen_tokens", "decode_tokens", "decode_seconds", "prefill_tokens",
                "prefill_seconds", "prompt_tokens", "cached_tokens", "drafted", "accepted", "failed")


@dataclass
class RequestEvent:
    """Requests that completed during one sample interval (usually exactly one).

    The engines publish prefill/decode tokens and seconds only when a request
    finishes, so per-request numbers are events, not a continuous signal.
    """
    t: float
    n: int                          # requests completed in this interval
    ttft: float | None              # server-side time to first token = prefill time per request (s)
    prefill_tps: float | None       # prompt tokens computed per second of prefill (cache hits excluded)
    decode_tps: float | None        # tokens/s after the first token, per request
    prompt_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class Snapshot:
    """Latest scalar values for the status panels."""
    t: float = 0.0
    gen_tps: float = 0.0          # live: tokens generated per second (all requests)
    activity: str = "idle"        # idle | prefilling | generating
    last: RequestEvent | None = None
    avg_ttft: float | None = None         # over the graph window
    avg_prefill_tps: float | None = None
    avg_decode_tps: float | None = None
    window_requests: int = 0
    running: int = 0
    waiting: int = 0
    total_requests: int = 0
    total_generated: int = 0
    total_prompt: int = 0
    cached_ratio: float = 0.0
    accept_ratio: float | None = None
    failed: int = 0
    vram_used_gib: float | None = None
    vram_total_gib: float | None = None
    vram_source: str = ""
    gpu_util: float | None = None
    gpu_w: float | None = None            # power now
    cpu_w: float | None = None
    power_w: float | None = None          # both together
    tokens_per_watt: float | None = None  # while it writes
    ram_used_gib: float = 0.0
    ram_total_gib: float = 0.0
    server_rss_gib: float = 0.0
    server_cpu: float = 0.0
    metrics_ok: bool = False


@dataclass
class Series:
    gen_tps: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    # Prompt processing tok/s per second. Engines report prefill only when a
    # request finishes, so each request's prefill window is back-filled into
    # the seconds it actually ran (see StatsCollector._backfill_prefill).
    prefill_tps: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    ts: deque = field(default_factory=lambda: deque(maxlen=HISTORY))    # sample times
    vram: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    ram: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    rss: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    gpu: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    gpu_w: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    cpu_w: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    tokens_per_watt: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    events: deque = field(default_factory=lambda: deque(maxlen=2000))   # RequestEvent


class _Sampler:
    """A long-lived program that prints one reading per line; it is started again when it ends."""
    label = ""
    argv: list[str] = []

    def __init__(self) -> None:
        self.vram_bytes: float | None = None
        self.util: float | None = None
        self.updated = 0.0
        self.available = False
        self._proc: subprocess.Popen | None = None
        self._stopped = False

    def start(self) -> None:
        if self.available:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stopped:
            self._proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          text=True, bufsize=1, preexec_fn=_bind_to_parent)
            for line in self._proc.stdout:
                self.parse(line)
            if not self._stopped:
                time.sleep(2)

    def parse(self, line: str) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()


class WindowsGpuSampler(_Sampler):
    """Streams GPU counters from Windows (WSL only) via one long-lived
    powershell.exe running Get-Counter -Continuous; no per-sample spawn."""
    label = "Windows GPU counters"

    # Get-Counter is called once per loop (not -Continuous) so the wildcard
    # instances are re-resolved every sample: GPU engine instances are per
    # process and come and go, which ends a -Continuous pipeline.
    SCRIPT = r'''
$ErrorActionPreference = "SilentlyContinue"
$c = "\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage","\GPU Engine(*)\Utilization Percentage"
while ($true) {
  $r = Get-Counter -Counter $c -SampleInterval 1 -MaxSamples 1
  if (-not $r) { Start-Sleep -Milliseconds 500; continue }
  $mem = @{}; $shared = @{}; $util = @{}
  foreach ($s in $r.CounterSamples) {
    if ($s.Path -match "luid_(0x[0-9a-f]+_0x[0-9a-f]+)") { $l = $matches[1] } else { continue }
    if ($s.Path -like "*dedicated usage") { $mem[$l] = [int64]$s.CookedValue }
    elseif ($s.Path -like "*shared usage") { $shared[$l] = [int64]$s.CookedValue }
    elseif ($s.Path -match "engtype_([a-z0-9]+)") { $k = "$l|" + $matches[1]; $util[$k] = [double]$util[$k] + $s.CookedValue }
  }
  # which counter belongs to which card; again each time, a driver restart gives new ids
  $cards = @{}
  Get-ChildItem "HKLM:\SOFTWARE\Microsoft\DirectX" | ForEach-Object {
    $p = Get-ItemProperty $_.PSPath
    if ($p.AdapterLuid) {
      $l = "0x{0:x8}_0x{1:x8}" -f ($p.AdapterLuid -shr 32), ($p.AdapterLuid -band 0xffffffffL)
      $cards[$l] = "{0:x4}:{1:x4}" -f $p.VendorId, $p.DeviceId
    }
  }
  [Console]::Out.WriteLine((@{ cards = $cards; mem = $mem; shared = $shared; util = $util } | ConvertTo-Json -Compress))
  [Console]::Out.Flush()
}'''

    def __init__(self, pci: str = "") -> None:
        super().__init__()
        self._want = pci.lower()
        self.shared_bytes: float | None = None    # RAM the GPU uses; grows when Windows moves data out of VRAM
        self._luid: str | None = None
        self.available = is_wsl() and shutil.which("powershell.exe") is not None
        self.argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", self.SCRIPT]

    def parse(self, line: str) -> None:
        try:
            d = json.loads(line)
        except ValueError:
            return
        mem: dict[str, float] = {k.lower(): v for k, v in (d.get("mem") or {}).items()}
        if not mem:
            return
        # The selected card; when Windows doesn't tell which that is, the adapter with the most dedicated
        # memory in use. Stick to it once it has been seen holding > 1 GiB (also for two equal cards).
        cards = d.get("cards") or {}
        ours = [k for k in mem if self._want and cards.get(k) == self._want] or list(mem)
        busiest = max(ours, key=lambda k: mem[k])
        if self._luid not in ours or (mem[self._luid] < 2**30 and mem[busiest] > 2**30):
            self._luid = busiest
        self.vram_bytes = mem[self._luid]
        self.shared_bytes = {k.lower(): v for k, v in (d.get("shared") or {}).items()}.get(self._luid)
        per_type: dict[str, float] = {}
        for k, v in (d.get("util") or {}).items():
            luid, _, et = k.lower().partition("|")
            if luid == self._luid:
                per_type[et] = per_type.get(et, 0.0) + float(v)
        self.util = min(100.0, max(per_type.values())) if per_type else 0.0
        self.updated = time.time()


class NvidiaSmiSampler(_Sampler):
    """VRAM in use, GPU % and power of the selected NVIDIA card from one long-lived `nvidia-smi -lms`
    (works on native Linux and under WSL, where nvidia-smi is in /usr/lib/wsl/lib)."""
    label = "nvidia-smi"

    def __init__(self, pci: str = "", nth: int = 0) -> None:
        super().__init__()
        self.power = Track()
        self._nth, self._same = nth, []           # the indexes of the cards of this model, in nvidia-smi's order
        self._want = f"0x{pci.split(':')[-1].lower()}10de" if ":" in pci else ""
        self._smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi"
                                                     if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else "")
        self.available = bool(self._smi)
        self.argv = [self._smi, "--query-gpu=index,pci.device_id,memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits",
                     "-lms", "1000"]

    def parse(self, line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or (self._want and parts[1].lower() != self._want):
            return
        if parts[0] not in self._same:
            self._same.append(parts[0])
        if self._same.index(parts[0]) != self._nth:
            return
        try:
            self.vram_bytes = float(parts[2]) * 2**20
        except ValueError:
            return
        try:
            self.util = float(parts[3])
        except ValueError:                  # [N/A]: some cards report only the memory
            self.util = None
        try:
            self.power.watts_now(float(parts[4]))
        except (IndexError, ValueError):
            pass
        self.updated = time.time()


class AmdSysfsSampler(_Sampler):
    """VRAM in use and GPU % of the selected AMD card from amdgpu's sysfs files (native Linux)."""
    label = "amdgpu sysfs"

    def __init__(self, pci: str = "", nth: int = 0, root: str = "/sys/bus/pci/devices") -> None:
        super().__init__()
        same = []
        want = pci.split(":")[-1].lower() if ":" in pci else ""
        for d in sorted(Path(root).glob("*")) if Path(root).is_dir() else []:
            try:
                if (d / "vendor").read_text().strip() == "0x1002" and (d / "mem_info_vram_used").exists() \
                        and (not want or (d / "device").read_text().strip() == f"0x{want}"):
                    same.append(d)
            except OSError:
                continue
        self._dev: Path | None = same[nth if nth < len(same) else 0] if same else None
        self.available = self._dev is not None

    def sample(self) -> None:
        assert self._dev
        try:
            self.vram_bytes = float((self._dev / "mem_info_vram_used").read_text())
            busy = self._dev / "gpu_busy_percent"
            self.util = float(busy.read_text()) if busy.exists() else None
            self.updated = time.time()
        except (OSError, ValueError):
            pass

    def _run(self) -> None:
        while not self._stopped:
            self.sample()
            time.sleep(1)


def gpu_sampler(gpu=None):
    """The best live source for the selected GPU: nvidia-smi (NVIDIA), amdgpu sysfs (AMD, native
    Linux), else Windows' GPU counters (WSL, any vendor)."""
    vendor, pci, nth = (gpu.vendor, gpu.pci, gpu.nth) if gpu else ("", "", 0)
    if vendor == "nvidia":
        s = NvidiaSmiSampler(pci, nth)
        if s.available:
            return s
    if vendor == "amd" and not is_wsl():
        s = AmdSysfsSampler(pci, nth)
        if s.available:
            return s
    return WindowsGpuSampler(pci)


def _weighted(pairs) -> float | None:
    pairs = [(v, n) for v, n in pairs if v is not None and n > 0]
    tot = sum(n for _, n in pairs)
    return sum(v * n for v, n in pairs) / tot if tot else None


def scrape(st) -> dict[str, float] | None:
    """The engine's metrics under our names (engine.toml [metrics]); None when it has none or doesn't answer."""
    names = st.engine.metric_names if st.engine else {}
    if not names or not st.port:
        return None
    try:
        with urllib.request.urlopen(f"http://{st.host}:{st.port}{st.engine.metrics_path}", timeout=2) as r:
            raw = parse_prometheus(r.read().decode())
    except Exception:       # busy or gone: the caller tries again
        return None
    return {k: raw.get(v, 0.0) for k, v in names.items()}


class StatsCollector:
    """Background thread sampling once a second."""

    def __init__(self, manager, vram_total_gib: float = 0, gpu=None) -> None:
        self.manager = manager
        self.vram_total_gib = vram_total_gib
        self.snap = Snapshot()
        self.series = Series()
        self.gpu = gpu_sampler(gpu)
        self.power = PowerMeter(gpu, self.gpu)
        self.sessions = Sessions(self.power)
        self._prev: dict[str, float] | None = None
        self._prev_t = 0.0
        self._prev_cpu: tuple[float, float] | None = None
        self._last_event: RequestEvent | None = None
        self._pending_prefill: list[tuple[RequestEvent, float]] = []
        self._stop = threading.Event()

    def start(self) -> None:
        self.gpu.start()
        self.power.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.sessions.close()
        self.gpu.stop()
        self.power.stop()

    def follow_gpu(self, gpu) -> None:
        """Another card was selected: read that one."""
        self.sessions.close()
        self.gpu.stop()
        self.power.stop()
        self.gpu = gpu_sampler(gpu)
        self.power = PowerMeter(gpu, self.gpu)
        self.sessions = Sessions(self.power)
        for old in (self.series.vram, self.series.gpu, self.series.gpu_w, self.series.cpu_w, self.series.tokens_per_watt):
            old.clear()
        self.gpu.start()
        self.power.start()

    def reset_rates(self) -> None:
        self._prev = None
        self._last_event = None
        self.series.events.clear()

    @staticmethod
    def _event(t: float, d: dict[str, float], names: dict[str, str]) -> RequestEvent | None:
        """Turn one interval's counter deltas into a per-request event."""
        pre_s, dec_s = d.get("prefill_seconds", 0.0), d.get("decode_seconds", 0.0)
        if pre_s <= 0 and dec_s <= 0:
            return None
        if names.get("decode_tokens") != names.get("gen_tokens"):
            n = int(round(d.get("gen_tokens", 0) - d.get("decode_tokens", 0)))
        else:            # engines without a per-request counter: assume one request per event
            n = 1
        n = max(n, 1)
        pre_tok = d.get("prefill_tokens", 0.0)
        return RequestEvent(
            t=t, n=n,
            ttft=pre_s / n if pre_s > 0 else None,
            prefill_tps=pre_tok / pre_s if pre_s > 0 and pre_tok > 0 else None,
            decode_tps=d.get("decode_tokens", 0.0) / dec_s if dec_s > 0 else None,
            prompt_tokens=int(d.get("prompt_tokens", 0) / n),
            cached_tokens=int(d.get("cached_tokens", 0) / n))

    def _backfill_prefill(self, item: tuple[RequestEvent, float]) -> None:
        """Spread a finished request's prefill rate over the seconds it ran.

        The request ended at about ev.t; decode ran just before that and
        prefill just before decode: [t - decode - prefill, t - decode].
        Each 1-second bucket gets rate x the fraction of it that overlaps.
        """
        ev, decode_total = item
        se = self.series
        n = max(ev.n, 1)
        # Total prefill time of the request(s); drawing rate x time keeps the
        # area equal to the prompt tokens actually computed.
        pre_s = (ev.ttft or 0.0) * n
        end = ev.t - decode_total / n
        start = end - pre_s
        if pre_s <= 0:
            return
        for i, t in enumerate(se.ts):            # bucket i covers (t - 1, t]
            overlap = min(end, t) - max(start, t - 1.0)
            if overlap > 0:                      # tokens done in that second = tok/s for that bucket
                se.prefill_tps[i] += ev.prefill_tps * overlap

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.time()
            try:
                self.manager.poll()   # server state machine (health checks) off the UI thread
            except Exception:
                pass
            try:
                self._sample()
            except Exception:
                pass
            self._stop.wait(max(0.1, 1.0 - (time.time() - t0)))

    def _sample(self) -> None:
        st = self.manager.state
        s = Snapshot(t=time.time())
        # ---- host memory
        available, s.ram_total_gib = mem_gib()
        s.ram_used_gib = s.ram_total_gib - available
        # ---- server process
        if st.pid:
            try:
                status = Path(f"/proc/{st.pid}/status").read_text()
                m = re.search(r"VmRSS:\s+(\d+)", status)
                s.server_rss_gib = int(m.group(1)) * 1024 / 2**30 if m else 0.0
                f = Path(f"/proc/{st.pid}/stat").read_text().rsplit(")", 1)[1].split()
                cpu_s = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
                if self._prev_cpu:
                    dt = s.t - self._prev_cpu[1]
                    s.server_cpu = max(0.0, (cpu_s - self._prev_cpu[0]) / dt * 100) if dt > 0 else 0.0
                self._prev_cpu = (cpu_s, s.t)
            except (OSError, IndexError, ValueError):
                self._prev_cpu = None
        else:
            self._prev_cpu = None
        # ---- engine metrics
        names = st.engine.metric_names if st.engine else {}
        if cur := scrape(st) if st.phase in ("ready", "external", "starting") else None:
            try:
                s.metrics_ok = True
                s.running, s.waiting = int(cur.get("running", 0)), int(cur.get("waiting", 0))
                s.total_generated = int(cur.get("gen_tokens", 0))
                s.total_prompt = int(cur.get("prompt_tokens", 0))
                s.failed = int(cur.get("failed", 0))
                if "decode_tokens" in names and names["decode_tokens"] != names["gen_tokens"]:
                    # each request's first token is in generated but not in decoded
                    s.total_requests = int(cur.get("gen_tokens", 0) - cur.get("decode_tokens", 0))
                if cur.get("prompt_tokens"):
                    s.cached_ratio = cur.get("cached_tokens", 0.0) / cur["prompt_tokens"]
                if cur.get("drafted"):
                    s.accept_ratio = cur.get("accepted", 0.0) / cur["drafted"]
                if self._prev is not None:
                    dt = s.t - self._prev_t
                    d = {k: cur.get(k, 0.0) - self._prev.get(k, 0.0) for k in COUNTER_KEYS if k in cur}
                    if any(v < 0 for v in d.values()):       # a counter went back: server restarted
                        d = {k: 0.0 for k in d}
                        self.series.events.clear()
                    s.gen_tps = d.get("live_tokens", 0.0) / dt if dt > 0 else 0.0
                    if d.get("live_tokens", 0) > 0:
                        s.activity = "generating"
                    elif s.running > 0:
                        s.activity = "prefilling"
                    ev = self._event(s.t, d, names)
                    if ev:
                        self.series.events.append(ev)
                        self._last_event = ev
                        if ev.prefill_tps:
                            self._pending_prefill.append((ev, d.get("decode_seconds", 0.0)))
                self._prev, self._prev_t = cur, s.t
            except Exception:
                self._prev = None
        else:
            self._prev = None
        s.last = self._last_event
        win = [e for e in self.series.events if s.t - e.t <= HISTORY]
        s.window_requests = sum(e.n for e in win)
        s.avg_ttft = _weighted([(e.ttft, e.n) for e in win])
        s.avg_prefill_tps = _weighted([(e.prefill_tps, e.n) for e in win])
        s.avg_decode_tps = _weighted([(e.decode_tps, e.n) for e in win])
        # ---- GPU
        if self.gpu.available and time.time() - self.gpu.updated < 5 and self.gpu.vram_bytes is not None:
            s.vram_used_gib = self.gpu.vram_bytes / 2**30
            s.gpu_util = self.gpu.util
            s.vram_source = self.gpu.label
        s.vram_total_gib = self.vram_total_gib or None
        # ---- power
        s.gpu_w, s.cpu_w, s.power_w = self.power.gpu_w, self.power.cpu_w, self.power.total_w
        if s.power_w and s.gen_tps > 0:
            s.tokens_per_watt = s.gen_tps / s.power_w
        self.sessions.update(st, s.activity != "idle", s.total_generated, s.total_prompt)
        self.snap = s
        se = self.series
        se.gen_tps.append(s.gen_tps)
        se.prefill_tps.append(0.0)
        se.ts.append(s.t)
        for ev in self._pending_prefill:      # events seen this sample, now that the bucket exists
            self._backfill_prefill(ev)
        self._pending_prefill.clear()
        if s.vram_used_gib is not None:      # no fake zeros before the first GPU sample
            se.vram.append(s.vram_used_gib)
        se.ram.append(s.ram_used_gib)
        se.rss.append(s.server_rss_gib)
        if s.gpu_util is not None:
            se.gpu.append(s.gpu_util)
        if s.gpu_w is not None:
            se.gpu_w.append(s.gpu_w)
        if s.cpu_w is not None:
            se.cpu_w.append(s.cpu_w)
        if s.power_w:
            se.tokens_per_watt.append(s.tokens_per_watt or 0.0)
