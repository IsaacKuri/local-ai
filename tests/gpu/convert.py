"""xe-serve's EXL3 converter on the real GPU, without a model: random matrices go through the trellis search, the
packed file format and back. Also the PyTorch operations it relies on, since a wrong one damages a model silently."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engines/xe-serve/helpers"))
import exl3  # noqa: E402

bad = 0


def check(what: str, ok: bool, detail: str = "") -> None:
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {what}  {detail}", flush=True)


exl3.pick_gpu()
gen = torch.Generator().manual_seed(0)
a, b = torch.randn(512, 512, generator=gen), torch.randint(0, 512, (3000,), generator=gen)
for what, f in {
    "matrix product": lambda d: a.to(d) @ a.to(d).T, "pick by two lists": lambda d: a.to(d)[b.to(d), b.to(d)],
    "stable sort": lambda d: torch.argsort(a.to(d).flatten(), stable=True).float(),
    "repeat": lambda d: torch.arange(700, device=d).repeat_interleave(3).float() % 16,
    "block inverse": lambda d: torch.linalg.inv((a @ a.T + 9 * torch.eye(512)).to(d))}.items():
    check(what, torch.allclose(f("cpu"), f(exl3.GPU).cpu(), rtol=1e-3, atol=1e-3))

maths = exl3.Maths(exl3.Encoder())
x = torch.randn(4096, 512, generator=gen) @ torch.randn(512, 512, generator=gen)       # inputs with a structure
H = exl3.damped((x.T @ x).to(exl3.GPU), len(x))
for bits, most in ((3, 0.03), (4, 0.008), (6, 0.0008)):
    jobs = [dict(name=str(n), w=torch.randn(512, n, generator=gen).to(exl3.GPU), bits=bits, seed=n) for n in (256, 1024)]
    for job, (name, t, err, q) in zip(jobs, maths.quantize([dict(j) for j in jobs], H)):
        read = exl3.decode(maths, t)
        gap = ((read - q).square().sum() / q.square().sum()).item()
        plain = ((read - job["w"]).square().sum() / job["w"].square().sum()).item()
        check(f"{bits} bits, 512 x {name}", err < most and gap < 1e-5, f"error {err:.5f} (weights alone {plain:.5f}), read back {gap:.1e}")
exl3.COLUMNS = 384
job = dict(name="wide", w=torch.randn(512, 1024, generator=gen).to(exl3.GPU), bits=4, seed=1)
(_, t, err, q), = maths.quantize([dict(job)], H)
check("a wide matrix in pieces", err < 0.008 and ((exl3.decode(maths, t) - q.to(exl3.GPU)).square().sum() / q.square().sum()).item() < 1e-5, f"error {err:.5f}")
for bits, most in ((4, 0.008), (8, 0.0001)):
    w = torch.randn(256, 1536, generator=gen)
    t, err = exl3.compact_vision("x.weight", w, bits)
    if bits == 4:
        p = t["x.weight_packed"]
        read = torch.stack([p & 15, p >> 4], -1).view(256, 48, 32) * t["x.weight_scale"].float()[..., None] + t["x.weight_min"].float()[..., None]
    else:
        read = t["x.weight"].view(256, 48, 32) * t["x.weight_scale"].float()[..., None]
    gap = ((read.view(256, 1536) - w).square().sum() / w.square().sum()).item()
    check(f"image part, {bits} bits", gap < most and abs(gap - err) < 1e-6, f"error {gap:.6f}")
print("all good" if not bad else f"{bad} failed")
sys.exit(bool(bad))
