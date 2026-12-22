"""Memory speed: how fast this machine reads VRAM, host RAM and the models' disk (about 10 seconds).

Writing one token means reading the model's active weights once, so these three numbers bound how fast a
model can write, depending on where its weights are (recommend.speed_limit).

- VRAM: an OpenCL kernel sums buffers on the card. OpenCL comes with the GPU driver on most systems; without it
  the card's listed bandwidth is used and marked as such.
- RAM: threads scan memory with libc's memchr, which only reads.
- Disk: direct reads (O_DIRECT, past the page cache) from the largest files in the models folder, or from a
  temporary file when there are none.

The measurement runs in its own process (`python -m localai_cli.membench`): a driver that crashes or hangs
can't take the UI with it, and all memory is given back at the end. No dependencies beyond the standard library.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import mmap
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .config import DATA_DIR, Context, Gpu, load_cards

GIB = 1 << 30
MIB = 1 << 20
FILE = DATA_DIR / "bench" / "memory.json"
TIMEOUT_S = 120
STAGES = {"vram": "GPU memory", "ram": "host RAM", "disk": "models disk"}


@dataclass
class Speeds:
    """GB/s (10^9 bytes). 0 = not measured, see `notes`."""
    vram_gbs: float = 0
    ram_gbs: float = 0
    disk_gbs: float = 0
    vram_listed: bool = False                # from the card's data sheet, not measured
    when: str = ""
    gpu: str = ""
    models_dir: str = ""
    notes: dict[str, str] = field(default_factory=dict)      # stage -> why it is missing or less exact


# ================================================================= measuring ==
def _rate(sizes_and_times: list[tuple[int, float]]) -> float:
    return statistics.median(n / t for n, t in sizes_and_times) / 1e9


def measure_ram(total: int = 0) -> float:
    total = total or min(3 * GIB, _available_ram() // 4)
    if total < 256 * MIB:
        raise RuntimeError("less than 1 GiB of RAM is free")
    libc = C.CDLL(None)
    libc.memchr.argtypes, libc.memchr.restype = (C.c_void_p, C.c_int, C.c_size_t), C.c_void_p
    libc.memset.argtypes, libc.memset.restype = (C.c_void_p, C.c_int, C.c_size_t), C.c_void_p
    m = mmap.mmap(-1, total)
    view = C.c_char.from_buffer(m)
    base = C.addressof(view)
    cores = os.cpu_count() or 1
    best = 0.0
    try:
        for i, n in enumerate(sorted({max(1, cores // 4), max(1, cores // 2), cores})):   # all threads isn't always fastest
            part = total // n
            with ThreadPoolExecutor(n) as ex:
                if not i:                                # real pages, not the shared zero page
                    list(ex.map(lambda k: libc.memset(base + k * part, 1, part), range(n)))
                    if n * part < total:
                        libc.memset(base + n * part, 1, total - n * part)
                runs = []
                for _ in range(5):
                    t = time.perf_counter()
                    list(ex.map(lambda k: libc.memchr(base + k * part, 2, part), range(n)))
                    runs.append((n * part, time.perf_counter() - t))
            best = max(best, _rate(runs))
    finally:
        del view
        m.close()
    return best


def _available_ram() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def measure_disk(folder: Path, seconds: float = 2.5) -> tuple[float, str]:
    """(GB/s, note). 8 readers of 4 MiB blocks at random places, so nothing is read twice from a cache by chance."""
    files = []
    for f in folder.rglob("*"):
        try:
            if f.is_file() and f.stat().st_size >= GIB:
                files.append(f)
        except OSError:
            continue
    files = sorted(files, key=lambda f: -f.stat().st_size)[:8]
    tmp = None
    if not files:
        from .diskspace import free_bytes
        if free_bytes(folder) < 8 * GIB:
            raise RuntimeError("no model file of 1 GiB or more to read, and no room for a temporary one")
        while not folder.is_dir():
            folder = folder.parent
        tmp = folder / f".membench-{os.getpid()}.tmp"
    try:
        if tmp:
            with open(tmp, "wb") as fh:
                chunk = os.urandom(32 * MIB)             # not zeros: some disks compress them
                for _ in range(32):
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            files = [tmp]
        return _read_files(files, seconds)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _read_files(files: list[Path], seconds: float) -> tuple[float, str]:
    block, streak, note = 4 * MIB, 16, ""
    fds = []
    try:
        for f in files:
            try:
                fd = os.open(f, os.O_RDONLY | os.O_DIRECT)
            except OSError:                              # a file system without direct reads
                fd = os.open(f, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                note = "this file system has no direct reads: the number can include the page cache"
            fds.append((fd, os.fstat(fd).st_size))
        end = time.perf_counter() + seconds

        def reader(i: int) -> int:
            rnd, got = random.Random(time.time_ns() + i), 0
            with mmap.mmap(-1, block) as buf:            # page aligned, as direct reads need
                while True:
                    fd, size = rnd.choice(fds)
                    start = rnd.randrange(max(1, size // block - streak)) * block
                    for k in range(streak):
                        if time.perf_counter() >= end:
                            return got
                        n = os.preadv(fd, [buf], start + k * block)
                        got += n
                        if n < block:
                            break
        t = time.perf_counter()
        with ThreadPoolExecutor(8) as ex:
            got = sum(ex.map(reader, range(8)))
        return got / (time.perf_counter() - t) / 1e9, note
    finally:
        for fd, _ in fds:
            os.close(fd)


KERNEL = b"""
__kernel void scan(__global const uint16* a, __global uint* out, uint n) {
  size_t o = get_global_id(0) * n;
  uint16 s = 0;
  for (uint i = 0; i < n; i++) s ^= a[o + i];
  uint8 h = s.lo ^ s.hi; uint4 q = h.lo ^ h.hi;
  uint r = q.x ^ q.y ^ q.z ^ q.w;
  if (r == 0x12345679u) out[0] = r;     /* keeps the compiler from dropping the reads */
}"""


class _CL:
    """The few OpenCL calls needed, through ctypes."""
    GPU, READ_WRITE = 4, 1
    VENDOR, MEM, MAX_ALLOC, DEVICE_ID = 0x1001, 0x101F, 0x1010, 0x4251      # DEVICE_ID: Intel's extension

    def __init__(self) -> None:
        try:
            self.lib = C.CDLL("libOpenCL.so.1")
        except OSError:
            raise RuntimeError("OpenCL is not installed") from None
        for name in ("clCreateContext", "clCreateCommandQueueWithProperties", "clCreateProgramWithSource",
                     "clCreateKernel", "clCreateBuffer"):
            getattr(self.lib, name).restype = C.c_void_p

    def check(self, rc: int, what: str) -> None:
        if rc:
            raise RuntimeError(f"OpenCL {what} failed ({rc})")

    def make(self, name: str, *args):
        err = C.c_int()
        h = getattr(self.lib, name)(*args, C.byref(err))
        self.check(err.value, name[8:].lower())
        return C.c_void_p(h)

    def info(self, dev, key: int) -> int:
        v = C.c_ulong()
        return v.value if not self.lib.clGetDeviceInfo(dev, key, C.c_size_t(8), C.byref(v), None) else 0

    def devices(self) -> list:
        n = C.c_uint()
        if self.lib.clGetPlatformIDs(0, None, C.byref(n)) or not n.value:
            return []
        plats = (C.c_void_p * n.value)()
        self.lib.clGetPlatformIDs(n.value, plats, None)
        out = []
        for p in plats:
            m = C.c_uint()
            if self.lib.clGetDeviceIDs(C.c_void_p(p), C.c_ulong(self.GPU), 0, None, C.byref(m)) or not m.value:
                continue
            devs = (C.c_void_p * m.value)()
            self.lib.clGetDeviceIDs(C.c_void_p(p), C.c_ulong(self.GPU), m.value, devs, None)
            out += [C.c_void_p(d) for d in devs]
        return out

    def find(self, pci: str, vram_gib: float):
        """The registered card: by PCI id where the driver tells it, else the vendor's GPU closest in memory size."""
        vendor, _, device = pci.partition(":")
        try:
            vid, did = int(vendor, 16), int(device, 16)
        except ValueError:
            raise RuntimeError(f"no PCI id for this GPU ('{pci}')") from None
        same = [d for d in self.devices() if self.info(d, self.VENDOR) == vid]
        exact = [d for d in same if self.info(d, self.DEVICE_ID) == did]
        left = exact or [d for d in same if not self.info(d, self.DEVICE_ID)]
        if not left:
            raise RuntimeError("OpenCL doesn't list this GPU")
        return min(left, key=lambda d: abs(self.info(d, self.MEM) / GIB - vram_gib))


def measure_vram(pci: str, vram_gib: float) -> float:
    cl = _CL()
    lib, dev = cl.lib, cl.find(pci, vram_gib)
    size = min(GIB, cl.info(dev, cl.MAX_ALLOC), cl.info(dev, cl.MEM) // 8) // MIB * MIB
    if size < 64 * MIB:
        raise RuntimeError("too little GPU memory")
    S, U, ref = C.c_size_t, C.c_uint, C.byref
    ctx = cl.make("clCreateContext", None, 1, ref(dev), None, None)
    queue = cl.make("clCreateCommandQueueWithProperties", ctx, dev, None)
    src = C.c_char_p(KERNEL)
    prog = cl.make("clCreateProgramWithSource", ctx, 1, ref(src), None)
    cl.check(lib.clBuildProgram(prog, 1, ref(dev), None, None, None), "build")
    out = cl.make("clCreateBuffer", ctx, C.c_ulong(cl.READ_WRITE), S(64), None)
    bufs, pat = [], U(0x9E3779B9)
    for _ in range(2):
        b = cl.make("clCreateBuffer", ctx, C.c_ulong(cl.READ_WRITE), S(size), None)
        cl.check(lib.clEnqueueFillBuffer(queue, b, ref(pat), S(4), S(0), S(size), 0, None, None), "fill")
        bufs.append(b)
    cl.check(lib.clFinish(queue), "fill")
    best = 0.0
    for per_item in (64, 256, 1024):                     # cards differ in the split they like
        k = cl.make("clCreateKernel", prog, b"scan")
        n, items = U(per_item), S(size // 64 // per_item)
        cl.check(lib.clSetKernelArg(k, 1, S(8), ref(out)), "argument")
        cl.check(lib.clSetKernelArg(k, 2, S(4), ref(n)), "argument")

        def go(reps: int) -> tuple[int, float]:
            t = time.perf_counter()
            for _ in range(reps):
                for b in bufs:
                    cl.check(lib.clSetKernelArg(k, 0, S(8), ref(b)), "argument")
                    cl.check(lib.clEnqueueNDRangeKernel(queue, k, 1, None, ref(items), None, 0, None, None), "run")
            cl.check(lib.clFinish(queue), "run")
            return reps * size * len(bufs), time.perf_counter() - t
        warm = go(1)[1]
        reps = max(1, min(64, int(0.12 / warm)))
        best = max(best, _rate([go(reps) for _ in range(5)]))
    return best


# =========================================================== the own process ==
def _child(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pci", default="")
    ap.add_argument("--vram", type=float, default=0)
    ap.add_argument("--models", required=True)
    a = ap.parse_args(argv)

    def say(**kw) -> None:
        print(json.dumps(kw), flush=True)
    jobs = {"vram": lambda: (measure_vram(a.pci, a.vram), ""), "ram": lambda: (measure_ram(), ""),
            "disk": lambda: measure_disk(Path(a.models))}
    for stage, job in jobs.items():
        say(stage=stage)
        try:
            gbs, note = job()
            say(stage=stage, gbs=round(gbs, 2), note=note)
        except (RuntimeError, OSError) as exc:
            say(stage=stage, gbs=0, note=str(exc))
    return 0


def busy(ctx: Context) -> str:
    """Why measuring now would give wrong numbers ('' = go ahead)."""
    from .engine_cli import running_engines
    if on := running_engines(ctx):
        return f"{ctx.engines[on[0]['engine']].name} is running: stop it first, it uses the same memory"
    return ""


def run(ctx: Context, on_stage=lambda name: None) -> Speeds:
    """Measure and save. Raises RuntimeError when nothing could be measured."""
    g = ctx.gpu
    models = Path(ctx.cfg.models_dir)
    cmd = [sys.executable, "-m", "localai_cli.membench", "--models", str(models)]
    if g:
        cmd += ["--pci", g.pci, "--vram", str(g.vram_gib)]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    s = Speeds(when=time.strftime("%Y-%m-%d %H:%M"), gpu=g.name if g else "", models_dir=str(models))
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    timer = threading.Timer(TIMEOUT_S, proc.kill)
    timer.start()
    stage, seen = "", set()
    try:
        for line in proc.stdout:
            try:
                d = json.loads(line)
            except ValueError:                           # a driver that prints to stdout
                continue
            stage = d["stage"]
            if "gbs" not in d:
                on_stage(STAGES[stage])
                continue
            seen.add(stage)
            setattr(s, f"{stage}_gbs", d["gbs"])
            if d["note"]:
                s.notes[stage] = d["note"]
        proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    for missing in STAGES.keys() - seen:
        s.notes[missing] = ("the test stopped (driver problem?)" if missing == stage else "not reached") + f", exit {proc.returncode}"
    if not (s.vram_gbs or s.ram_gbs or s.disk_gbs):
        raise RuntimeError("; ".join(f"{STAGES[k]}: {v}" for k, v in s.notes.items()))
    if g and not s.vram_gbs and (listed := listed_bandwidth(g)):
        s.vram_gbs, s.vram_listed = listed, True
    save(g, s)
    return s


def listed_bandwidth(g: Gpu) -> float:
    """From the card's header in gpu-db/cards (0 = no header for exactly this card)."""
    cards = load_cards([])
    card = cards.get(g.profile) or next((c for c in cards.values() if g.pci and g.pci.lower() in c.pci_ids), None)
    return card.bandwidth_gbs if card else 0


# ==================================================================== results ==
def _all() -> dict:
    try:
        d = json.loads(FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _key(g: Gpu | None) -> str:
    return (g.pci or g.id) if g else "none"


def save(g: Gpu | None, s: Speeds) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({**_all(), _key(g): asdict(s)}, indent=1))
    tmp.replace(FILE)


def load(g: Gpu | None) -> Speeds | None:
    """The last result for this GPU."""
    d = _all().get(_key(g))
    if not isinstance(d, dict):
        return None
    known = {f.name for f in fields(Speeds)}
    return Speeds(**{k: v for k, v in d.items() if k in known})


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1:]))
