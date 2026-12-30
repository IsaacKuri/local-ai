"""Power and energy of the graphics card and the processor, and the energy of each session.

Everything is kept as energy (joules) over time, from the counters of the hardware where they exist. The energy
between any two moments can then be read afterwards: of one reply, a benchmark or a whole session.

  graphics card   NVIDIA: nvidia-smi (stats.py) · Intel under WSL2: Intel's Control Library in Windows ·
                  AMD and Intel on native Linux: the driver's hwmon files
  processor       WSL2: the Energy Meter counters of Windows · native Linux: RAPL, which often only root may read

Tokens per watt = tokens per second ÷ watts, which is the same as tokens per joule. The processor's counter covers
everything it does, also for other programs. Some drivers report only the GPU chip, not its memory and the rest of the
card (`gpu_scope`); Intel's does on Battlemage [ref: igcl-card-energy]. RAM modules, fans, disks and the power supply's losses aren't included.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .config import DATA_DIR, Gpu, is_wsl

SESSIONS_FILE = DATA_DIR / "energy" / "sessions.jsonl"
KEEP = 4 * 3600 * 2              # readings kept per source: 4 hours
STALE_S = 5                      # a reading older than this isn't shown any more
KWH = 3.6e6                      # joules


@dataclass
class Energy:
    """Joules over `seconds`. None = that part isn't measured on this machine."""
    gpu: float | None
    cpu: float | None
    seconds: float
    shared: bool = False         # an integrated GPU: the processor's counter already contains it

    @property
    def total(self) -> float:
        return (self.cpu or 0) if self.shared and self.cpu is not None else (self.gpu or 0) + (self.cpu or 0)

    @property
    def watts(self) -> float:
        return self.total / self.seconds if self.seconds > 0 else 0.0

    def __add__(self, other: "Energy") -> "Energy":
        def both(a, b):
            return None if a is None or b is None else a + b
        return Energy(both(self.gpu, other.gpu), both(self.cpu, other.cpu), self.seconds + other.seconds, self.shared)


class Track:
    """The energy one part has used, over time."""

    def __init__(self) -> None:
        self._t: deque[float] = deque(maxlen=KEEP)
        self._j: deque[float] = deque(maxlen=KEEP)
        self._raw: float | None = None
        self._lock = threading.Lock()

    def counter(self, joules: float, t: float | None = None, wraps_at: float = 0) -> None:
        """A reading of a counter that only goes up. After a restart or an overflow it begins again."""
        with self._lock:
            step = 0.0 if self._raw is None else joules - self._raw
            if step < 0:
                step = step + wraps_at if wraps_at else 0.0
            self._raw = joules
            self._add(step, t or time.time())

    def watts_now(self, watts: float, t: float | None = None) -> None:
        """A power reading, for parts without an energy counter. It counts for the time since the last one."""
        t = t or time.time()
        with self._lock:
            self._add(watts * min(t - self._t[-1], STALE_S) if self._t else 0.0, t)

    def _add(self, joules: float, t: float) -> None:
        if not self._t or t > self._t[-1]:
            self._j.append((self._j[-1] if self._j else 0.0) + max(0.0, joules))
            self._t.append(t)

    @property
    def last(self) -> float:
        """When it was read last; 0 = never."""
        return self._t[-1] if self._t else 0.0

    @property
    def watts(self) -> float | None:
        """Over about the last second."""
        with self._lock:
            if len(self._t) < 2 or time.time() - self._t[-1] > STALE_S:
                return None
            i = len(self._t) - 2
            while i and self._t[-1] - self._t[i] < 0.9:
                i -= 1
            return (self._j[-1] - self._j[i]) / (self._t[-1] - self._t[i])

    def _at(self, ts: list[float], js: list[float], t: float) -> float | None:
        i = bisect_left(ts, t)
        if i == len(ts):                                # after the last reading: go on at the last rate, but not for long
            if t - ts[-1] > 2:
                return None
            return js[-1] + (js[-1] - js[-2]) / (ts[-1] - ts[-2]) * (t - ts[-1])
        if i == 0:
            return js[0] if ts[0] - t < 0.05 else None
        return js[i - 1] + (js[i] - js[i - 1]) * (t - ts[i - 1]) / (ts[i] - ts[i - 1])

    def between(self, a: float, b: float) -> float | None:
        """Joules used from a to b; None when it wasn't measured then."""
        with self._lock:
            if len(self._t) < 2 or b <= a:
                return None
            ts, js = list(self._t), list(self._j)
        x, y = self._at(ts, js, a), self._at(ts, js, b)
        return None if x is None or y is None else y - x


# ----------------------------------------------------------------- sources --
# One long-lived PowerShell. It reads counters directly: Get-Counter would use noticeable power itself.
# The offsets are those of Intel's igcl_api.h (ctl_power_telemetry_t, ctl_device_adapter_properties_t), 64 bit.
WINDOWS = r'''
$ErrorActionPreference = "SilentlyContinue"
$want = "@PCI@"; $nth = @NTH@
$cpu = @()
foreach ($i in (New-Object Diagnostics.PerformanceCounterCategory "Energy Meter").GetInstanceNames()) {
  if ($i -match "_PKG$") { $cpu += New-Object Diagnostics.PerformanceCounter "Energy Meter", "Energy", $i, $true }
}
$gpu = $null
if ($want -like "8086:*") {
  Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class Card {
  const CallingConvention C = CallingConvention.Cdecl;
  [DllImport("ControlLib.dll", CallingConvention = C)] static extern int ctlInit(IntPtr a, out IntPtr h);
  [DllImport("ControlLib.dll", CallingConvention = C)] static extern int ctlEnumerateDevices(IntPtr h, ref uint n, IntPtr[] d);
  [DllImport("ControlLib.dll", CallingConvention = C)] static extern int ctlGetDeviceProperties(IntPtr d, IntPtr p);
  [DllImport("ControlLib.dll", CallingConvention = C)] static extern int ctlPowerTelemetryGet(IntPtr d, IntPtr t);
  static IntPtr card, buffer = Marshal.AllocHGlobal(2048);
  static void Clear(int size, byte version) {
    Marshal.Copy(new byte[2048], 0, buffer, 2048); Marshal.WriteInt32(buffer, 0, size); Marshal.WriteByte(buffer, 4, version);
  }
  public static bool Open(int vendor, int device, int nth) {
    IntPtr h, luid = Marshal.AllocHGlobal(8);
    Clear(36, 0); Marshal.WriteInt32(buffer, 8, 0x10001);
    if (ctlInit(buffer, out h) != 0) return false;
    uint n = 0;
    if (ctlEnumerateDevices(h, ref n, null) != 0 || n == 0) return false;
    IntPtr[] all = new IntPtr[n];
    if (ctlEnumerateDevices(h, ref n, all) != 0) return false;
    foreach (IntPtr d in all) {
      Clear(320, 2); Marshal.WriteIntPtr(buffer, 8, luid); Marshal.WriteInt32(buffer, 16, 8);
      if (ctlGetDeviceProperties(d, buffer) == 0 && Marshal.ReadInt32(buffer, 64) == vendor && Marshal.ReadInt32(buffer, 68) == device && nth-- == 0) { card = d; return true; }
    }
    return false;
  }
  static double Joules(int at) {
    if (Marshal.ReadByte(buffer, at) == 0 || Marshal.ReadInt32(buffer, at + 4) != 6 || Marshal.ReadInt32(buffer, at + 8) != 9) return 0;
    return BitConverter.Int64BitsToDouble(Marshal.ReadInt64(buffer, at + 16));
  }
  // the whole card where the driver reports it, else the chip
  public static bool Whole;
  public static double Energy() {
    Clear(1024, 1);
    if (ctlPowerTelemetryGet(card, buffer) != 0) return -1;
    double whole = Joules(384);
    Whole = whole > 0;
    return Whole ? whole : Joules(32);
  }
}
'@
  $id = $want.Split(":")
  $gpu = [Card]::Open([Convert]::ToInt32($id[0], 16), [Convert]::ToInt32($id[1], 16), $nth)
}
while ($true) {
  $c = -1.0; $g = -1.0; $scope = "chip"
  if ($cpu) { $c = 0.0; foreach ($x in $cpu) { $c += $x.RawValue * 3.6e-9 } }
  if ($gpu) { $g = [Card]::Energy(); if ([Card]::Whole) { $scope = "card" } }
  [Console]::Out.WriteLine([string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F3} {1:F3} {2}", $c, $g, $scope))
  [Console]::Out.Flush()
  Start-Sleep -Milliseconds 500
}'''


def _number(p: Path) -> float | None:
    try:
        return float(p.read_text())
    except (OSError, ValueError):
        return None


def rapl_packages(root: Path = Path("/sys/class/powercap")) -> list[Path]:
    """The energy counters of the processor packages on native Linux (Intel and AMD)."""
    out = []
    for d in sorted(root.glob("intel-rapl:*")) if root.is_dir() else []:
        try:
            if (d / "name").read_text().startswith("package"):
                out.append(d)
        except OSError:
            continue
    return out


def _label(f: Path) -> str:
    try:
        return f.with_name(f.name.rsplit("_", 1)[0] + "_label").read_text().strip()
    except OSError:
        return ""


def hwmon_file(pci: str, nth: int = 0, root: Path = Path("/sys/bus/pci/devices")) -> Path | None:
    """The energy (or else power) reading of a card's Linux driver."""
    if ":" not in pci or not root.is_dir():
        return None
    vendor, device = (f"0x{x.lower()}" for x in pci.split(":"))
    same = []
    for d in sorted(root.glob("*")):
        try:
            if (d / "vendor").read_text().strip() == vendor and (d / "device").read_text().strip() == device:
                same.append(d)
        except OSError:
            continue
    if nth >= len(same):
        return None
    energy = [f for f in sorted(same[nth].glob("hwmon/hwmon*/energy*_input")) if _number(f)]
    energy.sort(key=lambda f: _label(f) != "card")                      # the whole card before the chip
    power = [f for n in ("power1_average", "power1_input") for f in same[nth].glob(f"hwmon/hwmon*/{n}") if _number(f) is not None]
    return next(iter(energy + power), None)


class PowerMeter:
    """Reads the energy of the selected card and the processor in the background."""

    def __init__(self, gpu: Gpu | None = None, sampler=None) -> None:
        """sampler: the running stats.gpu_sampler; nvidia-smi delivers the power together with the memory."""
        self.gpu = gpu
        self.shared = bool(gpu and gpu.kind == "integrated")
        self.cpu_track = Track()
        self.gpu_track = getattr(sampler, "power", None) or Track()
        # card: the whole graphics card. chip: the GPU alone, without its memory
        self.gpu_scope = "card" if gpu and gpu.vendor == "nvidia" else "chip"
        self._stop = threading.Event()
        self._proc = None

    def start(self) -> None:
        if is_wsl():
            if shutil.which("powershell.exe"):
                from .stats import _Sampler          # not at the top: stats.py imports this module
                pci = self.gpu.pci if self.gpu and re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{4}", self.gpu.pci) else ""
                self._proc = _Sampler()
                self._proc.argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                                   WINDOWS.replace("@PCI@", pci.lower()).replace("@NTH@", str(self.gpu.nth if self.gpu else 0))]
                self._proc.parse, self._proc.available = self._windows, True
                self._proc.start()
        else:
            threading.Thread(target=self._linux, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self._proc:
            self._proc.stop()

    def _windows(self, line: str) -> None:
        try:
            cpu, gpu, scope = line.split()
            cpu, gpu = float(cpu), float(gpu)
        except ValueError:
            return
        self.gpu_scope = "card" if scope == "card" else "chip"
        if cpu > 0:
            self.cpu_track.counter(cpu)
        if gpu > 0:
            self.gpu_track.counter(gpu)

    def _linux(self) -> None:
        packages = [d for d in rapl_packages() if _number(d / "energy_uj") is not None]
        wraps = sum(_number(d / "max_energy_range_uj") or 0 for d in packages[:1]) / 1e6
        card = hwmon_file(self.gpu.pci, self.gpu.nth) if self.gpu and self.gpu.vendor != "nvidia" else None
        if card and _label(card) == "card":
            self.gpu_scope = "card"
        tracks = [(d, Track()) for d in packages]
        while not self._stop.is_set():
            for d, one in tracks:
                if (uj := _number(d / "energy_uj")) is not None:
                    one.counter(uj / 1e6, wraps_at=wraps)
            if tracks and all(one._j for _, one in tracks):
                self.cpu_track.counter(sum(one._j[-1] for _, one in tracks))
            if card and (v := _number(card)) is not None:
                self.gpu_track.counter(v / 1e6) if card.name.startswith("energy") else self.gpu_track.watts_now(v / 1e6)
            self._stop.wait(0.5)

    # -------------------------------------------------------------- reading --
    @property
    def gpu_w(self) -> float | None:
        return self.gpu_track.watts

    @property
    def cpu_w(self) -> float | None:
        return self.cpu_track.watts

    @property
    def total_w(self) -> float | None:
        g, c = self.gpu_w, self.cpu_w
        return None if g is None and c is None else Energy(g, c, 1, self.shared).total

    @property
    def gpu_name(self) -> str:
        """What the GPU's watts stand for."""
        return "card" if self.gpu_scope == "card" else "GPU chip"

    @property
    def available(self) -> bool:
        return bool(self.gpu_track.last or self.cpu_track.last)

    def energy(self, a: float, b: float) -> Energy | None:
        """What was used from a to b (time.time()); None when nothing was measured then."""
        g, c = self.gpu_track.between(a, b), self.cpu_track.between(a, b)
        return None if g is None and c is None else Energy(g, c, b - a, self.shared)

    def settle(self, t: float, timeout: float = 2.0) -> None:
        """Wait for readings from after t, so that the energy until t is exact."""
        end = time.time() + timeout
        while time.time() < end and any(0 < x.last < t for x in (self.gpu_track, self.cpu_track)):
            time.sleep(0.05)

    def series(self, a: float, b: float, step: float = 2.0) -> list[list[float | None]]:
        """[seconds after the epoch, GPU watts, processor watts] for every `step` seconds: a graph."""
        out, t = [], a
        while t + step <= b + 0.01:
            if e := self.energy(t, t + step):
                out.append([round(t + step, 1), *(None if x is None else round(x / step, 1) for x in (e.gpu, e.cpu))])
            t += step
        return out


def tokens_per_watt(tokens: float, e: Energy | None) -> float | None:
    return tokens / e.total if e and e.total > 0 and tokens > 0 else None


# ---------------------------------------------------------------- sessions --
def fmt_energy(joules: float) -> str:
    """0.0042 kWh for small amounts, 1.27 kWh for large ones."""
    k = joules / KWH
    return f"{k:.4f} kWh" if k < 0.1 else f"{k:.2f} kWh"


class Sessions:
    """Adds up energy and tokens from loading a model until it is unloaded, then writes one line to SESSIONS_FILE."""

    def __init__(self, meter: PowerMeter, file: Path | None = None) -> None:
        self.meter, self.file = meter, file or SESSIONS_FILE
        self.now: dict | None = None         # the running session
        self.last: dict | None = None        # the one before it
        self._key: tuple = ()
        self._until = 0.0                    # energy is counted up to here
        self._first: tuple[int, int] | None = None

    def update(self, st, busy: bool, tokens: int = 0, prompt: int = 0) -> None:
        """Call about once a second. tokens, prompt: the engine's own counters, 0 when it didn't answer."""
        t = time.time()
        active = bool(st.engine) and st.phase in ("starting", "ready", "stopping", "external")
        key = (st.engine.id, st.started_at, st.pid) if active else ()
        if self.now and key != self._key:
            self.close()
        if not active:
            return
        if not self.now:
            self._key, self._until, self._first = key, t, None
            self.now = {"started": t, "engine": st.engine.id, "preset": st.preset.id if st.preset else "",
                        "title": st.preset.name if st.preset else f"{st.engine.name} (started elsewhere)",
                        "seconds": 0.0, "gpu_j": 0.0, "cpu_j": 0.0, "joules": 0.0, "busy_j": 0.0, "tokens": 0, "prompt_tokens": 0,
                        "measured": [], "gpu_scope": self.meter.gpu_scope}
        s = self.now
        s["seconds"] = t - s["started"]
        if tokens or prompt:
            # a server that ran before the app was opened has counted before
            self._first = self._first or ((tokens, prompt) if st.phase == "external" else (0, 0))
            s["tokens"] = max(s["tokens"], tokens - self._first[0])
            s["prompt_tokens"] = max(s["prompt_tokens"], prompt - self._first[1])
        upto = min([x.last for x in (self.meter.gpu_track, self.meter.cpu_track) if t - x.last < STALE_S], default=0)
        if upto <= self._until:
            if t - self._until > STALE_S:
                self._until = t              # nothing measured in between
            return
        if e := self.meter.energy(self._until, upto):
            s["gpu_j"] += e.gpu or 0
            s["cpu_j"] += e.cpu or 0
            s["joules"] += e.total
            s["busy_j"] += e.total if busy else 0
            s["gpu_scope"] = self.meter.gpu_scope
            s["measured"] = [n for n, v in (("gpu", e.gpu), ("cpu", e.cpu)) if v is not None]
        self._until = upto

    def close(self) -> None:
        """The model is gone, or the program ends."""
        s, self.now = self.now, None
        if not s:
            return
        self.last = s
        if s["joules"] <= 0:
            return
        s = {k: round(v, 1) if isinstance(v, float) else v for k, v in s.items()}
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file, "a") as fh:
                fh.write(json.dumps(s) + "\n")
        except OSError:                       # a full disk must not stop the program from ending
            pass


def session_text(s: dict) -> str:
    """0.0312 kWh · 14,020 tok · 0.52 tok/W: the energy of the whole session, the efficiency while it worked."""
    parts = [fmt_energy(s["joules"])]
    if s["tokens"]:
        parts.append(f"{s['tokens']:,} tok")
        if s["busy_j"] > 0:
            parts.append(f"{s['tokens'] / s['busy_j']:.2f} tok/W")
    return " · ".join(parts)


def load_sessions(file: Path | None = None) -> list[dict]:
    """The saved sessions, newest first."""
    out = []
    try:
        lines = (file or SESSIONS_FILE).read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            s = json.loads(line)
            out.append({**s, "kwh": s["joules"] / KWH, "tokens_per_watt": s["tokens"] / s["busy_j"] if s["busy_j"] and s["tokens"] else None})
        except (ValueError, KeyError, TypeError):
            continue
    return out[::-1]
