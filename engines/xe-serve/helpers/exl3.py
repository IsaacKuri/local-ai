#!/usr/bin/env python3
"""Convert a 16-bit Hugging Face model to EXL3 (mul1 codebook) on an Intel GPU.

exllamav3's own converter needs CUDA or ROCm. This is the same method (calibrated LDLQ with a trellis search,
then a refit of the stored scales) on PyTorch XPU, with the trellis search written in OpenCL. The method, the
constants and the file layout come from exllamav3 1.7.4 by turboderp, MIT license [ref: exllamav3].

The model never has to fit in GPU memory: one decoder layer is loaded, measured, converted and saved at a time.
A few rows of text that calibration never sees also run through the original layers, so every conversion ends
with a measured difference from the original.
"""
import argparse
import gc
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
from lora import dense_name, fetch, gguf_header, vision_bits  # noqa: E402

MUL1 = 0x83DCD12D
CODEBOOK_SCALE = 1.24371088
DAMPING = 0.025
GPU = "xpu:0"
COLUMNS = 32768          # wider matrices (the output layer) are worked on in pieces this wide
SHIFT = 600              # seconds one process works before it hands over to a new one (see supervise)
AGAIN = 75               # its exit code for that


class Again(Exception):
    """Everything is saved; the next process goes on from here."""


TRELLIS_CL = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define ST (65536 >> K)          /* states */
#define Q (1 << K)               /* branches into each state */
#define L 256                    /* weights in one tile */

/* lut[k * ST + s] is the codebook value of the edge that enters state s from (k << (16 - 2K)) | (s >> K). */
void forward_pass(int roll, int pre, __local half *a, __local half *b, __global const half *w,
                  __global const half *lut, __global uchar *edges, int save_all)
{
    const int lid = get_local_id(0);
    __local half *inc = a, *cur = b;
    for (int o = lid; o < ST; o += WG) inc[o] = (pre < 0 || o == pre) ? (half)0 : (half)INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = 0; i < L; ++i) {
        const int ri = (i + roll) & (L - 1);
        const half t = w[ri];
        for (int o = lid; o < ST; o += WG) {
            half best = INFINITY; ushort bk = 0;
            const int p0 = o >> K;
            __attribute__((opencl_unroll_hint(Q)))
            for (int k = 0; k < Q; ++k) {
                const half d = as_half(intel_sub_group_block_read_us(
                    (__global const ushort *)(lut + k * ST + (o & ~(SG - 1))))) - t;
                const half e = mad(d, d, inc[(k << (16 - 2 * K)) | p0]);
                const short lt = isless(e, best) ? (short)-1 : (short)0;
                best = select(best, e, lt);
                bk = select(bk, (ushort)k, (ushort)lt);
            }
            cur[o] = best;
            if (save_all || ri < L / 2) edges[ri * ST + o] = (uchar)bk;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __local half *s = inc; inc = cur; cur = s;
    }
}

/* A tile is a ring: the first pass starts half way round to find the state at position 0, the second pass
   is forced to start and end there. */
__attribute__((reqd_work_group_size(WG, 1, 1), intel_reqd_sub_group_size(SG)))
__kernel void encode(__global const half *tiles, __global ushort *out, __global uchar *hist, __global const half *lut)
{
    __local half a[ST], b[ST];
    __local int end;
    const int g = get_group_id(0), lid = get_local_id(0);
    __global const half *w = tiles + g * L;
    __global uchar *edges = hist + (size_t)g * ST * L;
    forward_pass(L / 2, -1, a, b, w, lut, edges, 0);
    float m = INFINITY;
    for (int o = lid; o < ST; o += WG) m = fmin(m, (float)a[o]);
    m = work_group_reduce_min(m);
    int e = ST;
    for (int o = lid; o < ST; o += WG) if ((float)a[o] == m) e = min(e, o);
    e = work_group_reduce_min(e);
    if (e >= ST) e = 0;
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (lid == 0) {
        for (int i = L / 2 - 1; i >= 0; --i) e = (edges[i * ST + e] << (16 - 2 * K)) | (e >> K);
        end = e;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    e = end;
    forward_pass(0, e, a, b, w, lut, edges, 1);
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (lid == 0)
        for (int i = L - 1; i >= 0; --i) {
            const int p = (edges[i * ST + e] << (16 - 2 * K)) | (e >> K);
            out[g * L + i] = (ushort)((p << K) | e);
            e = p;
        }
}
"""


def pick_gpu():
    """The card the CLI selected (GPU_PCI = vendor:device), or the first one."""
    global GPU
    if not torch.xpu.is_available():
        raise SystemExit("PyTorch finds no Intel GPU here")
    want = os.environ.get("GPU_PCI", "").rpartition(":")[2]
    found = []
    for i in range(torch.xpu.device_count()):
        p = torch.xpu.get_device_properties(i)
        if want and (int(want, 16) == getattr(p, "device_id", -1) or want.lower() in p.name.lower()):
            found.append(f"xpu:{i}")
    if found:                              # several cards of this model: GPU_NTH says which
        nth = int(os.environ.get("GPU_NTH") or 0)
        GPU = found[nth if nth < len(found) else 0]
    say(f"status using {torch.xpu.get_device_name(GPU)}")


def say(*parts):
    print(*parts, flush=True)


def codebook():
    x = (np.arange(65536, dtype=np.uint64) * MUL1 & 0xFFFFFFFF).astype(np.uint32)
    total = sum((x >> s) & 255 for s in (0, 8, 16, 24)).astype(np.float32)
    k_inv, k_bias = (np.array([v], np.uint16).view(np.float16)[0].astype(np.float32) for v in (0x1EEE, 0xC931))
    return ((total + 1024) * k_inv + k_bias).astype(np.float16)


class Encoder:
    """Finds the best code for 16x16 tiles, on the GPU PyTorch is using."""

    def __init__(self):
        import pyopencl as cl
        self.cl = cl
        name = torch.xpu.get_device_name(GPU)
        devices = [d for p in cl.get_platforms() for d in p.get_devices()]
        self.dev = next((d for d in devices if d.name == name), None)
        if self.dev is None:
            raise SystemExit(f"OpenCL doesn't see {name}. It sees: {', '.join(d.name for d in devices) or 'nothing'}")
        self.ctx = cl.Context([self.dev])
        self.queue = cl.CommandQueue(self.ctx)
        self.table = codebook()
        self.values = torch.from_numpy(self.table.astype(np.float32)).to(GPU)
        self.kernels = {}

    def _kernel(self, bits):
        if bits not in self.kernels:
            cl, st, mf = self.cl, 65536 >> bits, self.cl.mem_flags
            opts = [f"-DK={bits}", "-DWG=1024", "-DSG=32", "-cl-mad-enable", "-cl-std=CL3.0"]
            kernel = cl.Kernel(cl.Program(self.ctx, TRELLIS_CL).build(opts), "encode")
            lut = np.stack([self.table[(k << (16 - bits)) | np.arange(st)] for k in range(1 << bits)])
            room = min(2**30, self.dev.max_mem_alloc_size)
            batch = min(4096, room // (st * 256))
            self.kernels[bits] = (kernel, batch, cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=lut),
                                  cl.Buffer(self.ctx, mf.READ_ONLY, batch * 512),
                                  cl.Buffer(self.ctx, mf.WRITE_ONLY, batch * 512),
                                  cl.Buffer(self.ctx, mf.READ_WRITE, batch * st * 256))
        return self.kernels[bits]

    def __call__(self, tiles, bits):
        """tiles [N, 256] float on the GPU -> (codes [N, 256] int32, their values [N, 256])."""
        cl = self.cl
        kernel, batch, lut, b_in, b_out, b_hist = self._kernel(bits)
        host = tiles.to(torch.float16).cpu().numpy()
        out = np.empty(host.shape, np.uint16)
        for i in range(0, len(host), batch):
            part = host[i:i + batch]
            cl.enqueue_copy(self.queue, b_in, part, is_blocking=False)
            kernel(self.queue, (1024 * len(part),), (1024,), b_in, b_out, b_hist, lut)
            cl.enqueue_copy(self.queue, out[i:i + batch], b_out)
        codes = torch.from_numpy(out.astype(np.int32)).to(GPU)
        return codes, self.values[codes]


# ---- the EXL3 maths. Matrices are (inputs, outputs), the transpose of a PyTorch Linear weight. ----

def _perm():
    p = []
    for t in range(32):
        r, c = (t % 4) * 2, t // 4
        p += [(r + dr) * 16 + c + dc for dc in (0, 8) for dr in (0, 1, 8, 9)]
    return torch.tensor(p)


def _hadamard():
    h = torch.ones(1, 1)
    while len(h) < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h / math.sqrt(128)


class Maths:
    def __init__(self, encoder):
        self.encode = encoder
        self.perm = _perm().to(GPU)
        self.unperm = torch.argsort(self.perm)
        self.had = _hadamard().to(GPU)

    def had_in(self, x):
        n = x.shape[1]
        for i in range(0, len(x), 2048):
            x[i:i + 2048] = (self.had @ x[i:i + 2048].reshape(-1, 128, n)).reshape(-1, n)
        return x

    def had_out(self, x):
        n = x.shape[1]
        for i in range(0, len(x), 2048):
            x[i:i + 2048] = (x[i:i + 2048].reshape(-1, 128) @ self.had).reshape(-1, n)
        return x

    def tiles(self, rows):
        """16 rows of weights -> tiles in stream order."""
        return rows.reshape(16, -1, 16).permute(1, 0, 2).reshape(-1, 256)[:, self.perm]

    def untile(self, tiles):
        return tiles[:, self.unperm].reshape(-1, 16, 16).permute(1, 0, 2).reshape(16, -1)

    def pick_scale(self, w, bits):
        """The overall scale with the least error, from a sample that touches every tile row and column."""
        tk, tn = w.shape[0] // 16, w.shape[1] // 16
        blocks = w.view(tk, 16, tn, 16)
        size = max(tk, tn)
        i = torch.arange(size, device=GPU).repeat_interleave(3)
        off = torch.arange(3, device=GPU).repeat(size)
        power = blocks.square().mean(dim=(1, 3)).flatten()
        order = torch.argsort(power, stable=True)
        x = min(max(8, size * 3 // 16), (len(power) + 1) // 2)
        extreme = torch.cat((order[-x:], order[:x]))  # not flip(): PyTorch 2.16 gets it wrong on Arc
        sample = blocks[torch.cat((i % tk, extreme // tn)), :, torch.cat(((i + off) % tn, extreme % tn)), :]
        sample = sample.reshape(-1, 256)[:, self.perm]

        def errors(scales, s):
            _, v = self.encode(torch.cat([s * f for f in scales]), bits)
            return [(q / f - s).square().mean().item() for f, q in zip(scales, v.split(len(s)))]

        coarse = [0.1 + 0.2 * j for j in range(10)]
        e = errors(coarse, sample[::3])
        centre = coarse[e.index(min(e))]
        fine = [max(centre + 0.075 * j, 0.01) for j in (-2, -1, 0, 1, 2)]
        e = errors(fine, sample)
        b = e.index(min(e))
        if 0 < b < 4:
            bend = e[b - 1] - 2 * e[b] + e[b + 1]
            shift = 0.5 * (e[b - 1] - e[b + 1]) / bend if bend > 0 else 0.0
            return max(fine[b] + 0.075 * max(-0.5, min(0.5, shift)), 0.01)
        return fine[b]

    def feedback(self, H, su):
        """Block LDL of the Hessian as the scaled weights see it: how an error in one row should move the next."""
        s = su.view(-1)
        A = H * s.unsqueeze(0) * s.unsqueeze(1)
        d = A.diagonal()
        d.clamp_(min=1e-3 * d.mean().item())
        self.had_in(self.had_out(A))
        for attempt in range(10):
            L, bad = torch.linalg.cholesky_ex(A.cpu())
            if not bad.item():
                break
            A.diagonal().add_(2 * DAMPING * A.diagonal().mean())
        else:
            raise RuntimeError("the calibration matrix could not be factored")
        del A
        n = len(L)
        L = L.to(GPU)
        blocks = torch.diagonal(L.view(n // 16, 16, n // 16, 16), dim1=0, dim2=2).permute(2, 0, 1)
        inv = torch.linalg.inv(blocks.cpu()).to(GPU)
        for j in range(n // 16):
            L[:, j * 16:j * 16 + 16] = L[:, j * 16:j * 16 + 16] @ inv[j]
        L.diagonal().zero_()
        return L

    def quantize(self, jobs, H, progress=None):
        """Convert matrices that read the same input. jobs: [{name, w (in, out) float, bits, seed}]. H is damped.

        Wide matrices are worked on in groups of columns; columns don't influence each other."""
        work = []
        for job in jobs:
            w, bits = job["w"], job["bits"]
            k, n = w.shape
            gen = torch.Generator().manual_seed(job["seed"])
            sign = lambda size: (torch.randint(0, 2, (size,), generator=gen) * 2 - 1).float().to(GPU)
            su, sv = sign(k).view(k, 1), sign(n).view(1, n)
            parts = [(a, min(a + COLUMNS, n)) for a in range(0, n, COLUMNS)]
            rms = torch.cat([w[:, a:b].to(GPU).float().square().mean(0).sqrt() for a, b in parts])
            mean = rms.mean().item()
            dead = rms < 1e-30 if mean <= 1e-30 else rms / mean < 1e-30
            scale = torch.where(dead, torch.full_like(rms, 0.1), rms / max(mean, 1e-30))
            sv = sv * scale.view(1, n)
            turned = []
            power = torch.zeros(k, device=GPU)
            for a, b in parts:
                x = self.had_out(w[:, a:b].to(GPU).float() / sv[:, a:b])
                power += x.square().sum(1)
                turned.append(x if len(parts) == 1 else x.cpu())
            sv[:, dead] = 0.0
            row = (power / n).sqrt().view(k, 1)
            row[row < 1e-30] = 0.1
            su = -su * row / CODEBOOK_SCALE
            for i, x in enumerate(turned):
                turned[i] = self.had_in(x.to(GPU) / su)
                if len(parts) > 1:
                    turned[i] = turned[i].cpu()
            g = self.pick_scale(turned[0].to(GPU), bits)
            su = su / g
            work.append(dict(job, su=su, sv=sv, parts=parts, turned=[x * g for x in turned], L=self.feedback(H, su)))
        if all(len(j["parts"]) == 1 for j in work):
            self._ldlq([(j, 0) for j in work], progress)
        else:
            for j in work:
                for i in range(len(j["parts"])):
                    self._ldlq([(j, i)], progress)
        for j in work:
            del j["L"], j["turned"]
        return [self._finish(j, H) for j in work]

    def _ldlq(self, items, progress):
        """Quantize 16 rows at a time from the last to the first, passing each error on to the rows before it.
        Matrices with the same number of inputs share each call to the GPU search."""
        k, span = items[0][0]["L"].shape[0], 128
        run = []
        for j, i in items:
            w = j["turned"][i].to(GPU)
            run.append(dict(j=j, w=w, q=torch.zeros_like(w), carry=torch.zeros_like(w),
                            codes=torch.empty(k // 16, w.shape[1] // 16, 256, dtype=torch.int32, device=GPU)))
        for hi in range(k, 0, -span):
            lo = hi - span
            for end in range(hi, lo, -16):
                at = end - 16
                for r in run:
                    if end < hi:
                        r["carry"][at:end].addmm_(r["j"]["L"][end:hi, at:end].T, r["w"][end:hi] - r["q"][end:hi])
                by_bits = {}
                for r in run:
                    by_bits.setdefault(r["j"]["bits"], []).append(r)
                for bits, rs in by_bits.items():
                    t = [self.tiles(r["w"][at:end] + r["carry"][at:end]) for r in rs]
                    codes, values = self.encode(torch.cat(t), bits)
                    sizes = [len(x) for x in t]
                    for r, c, v in zip(rs, codes.split(sizes), values.split(sizes)):
                        r["codes"][at // 16] = c
                        r["q"][at:end] = self.untile(v)
                if progress:
                    progress(sum(r["w"].shape[1] for r in run) * 16)
            for r in run:
                if lo:
                    r["carry"][:lo].addmm_(r["j"]["L"][lo:hi, :lo].T, r["w"][lo:hi] - r["q"][lo:hi])
        for r in run:
            r["j"].setdefault("q", []).append(r["q"] if len(r["j"]["parts"]) == 1 else r["q"].cpu())
            r["j"].setdefault("packed", []).append(pack(r["codes"], r["j"]["bits"]))

    def _finish(self, j, H):
        """Undo the rotation, then refit the input and output scales to what was stored."""
        su, sv, w, parts = j["su"], j["sv"], j["w"], j["parts"]
        k, n = w.shape
        Q = []
        for (a, b), q in zip(parts, j["q"]):
            q = self.had_out(self.had_in(q.to(GPU)) * su) * sv[:, a:b]
            Q.append(q if len(parts) == 1 else q.cpu())
        extra = DAMPING / (1 + DAMPING) * H.diagonal().mean()

        def error():
            num = den = 0.0
            for (a, b), q in zip(parts, Q):
                x = w[:, a:b].to(GPU).float()
                e = x - q.to(GPU)
                num += ((e * (H @ e)).sum() - extra * e.square().sum()).item()
                den += ((x * (H @ x)).sum() - extra * x.square().sum()).item()
            return num / max(den, 1e-30)

        for _ in range(2):
            A = torch.zeros(k, k, device=GPU)
            rhs = torch.zeros(k, device=GPU)
            for i, (a, b) in enumerate(parts):
                q = Q[i].to(GPU)
                hw = H @ w[:, a:b].to(GPU).float()
                num, den = (q * hw).sum(0), (q * (H @ q)).sum(0)
                c = torch.where(den > 1e-30, num / den.clamp(min=1e-30), torch.ones_like(num))
                q *= c
                sv[:, a:b] *= c
                A.addmm_(q, q.T)
                rhs += (q * hw).sum(1)
                Q[i] = q if len(parts) == 1 else q.cpu()
            A *= H
            A.diagonal().add_(1e-6 * A.diagonal().mean())
            chol, bad = torch.linalg.cholesky_ex(A.cpu())
            if not bad.item():
                r = torch.cholesky_solve(rhs.cpu().unsqueeze(1), chol).squeeze(1).to(GPU)
                r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
                su *= r.view(k, 1)
                Q = [(q.to(GPU) * r.view(k, 1)) if len(parts) == 1 else (q.to(GPU) * r.view(k, 1)).cpu() for q in Q]
            del A, chol
        tensors = {"suh": su.flatten().half().cpu(), "svh": sv.flatten().half().cpu(),
                   "trellis": torch.cat(j["packed"], 1).contiguous(),
                   "mul1": torch.tensor(MUL1 - 2**32, dtype=torch.int32)}
        return j["name"], tensors, error(), Q[0] if len(parts) == 1 else torch.cat(Q, 1)


def pack(codes, bits):
    """[rows, columns, 256] codes -> the stored int16 stream. Only the newest bits of each code are kept."""
    rows, cols, _ = codes.shape
    flat = codes.reshape(-1, 256)
    take = torch.arange(bits - 1, -1, -1, device=codes.device, dtype=torch.int32)
    weight = 2 ** torch.arange(31, -1, -1, device=codes.device, dtype=torch.int64)
    out = []
    for part in flat.split(16384):
        stream = ((part.unsqueeze(2) >> take) & 1).reshape(len(part), -1, 32)
        words = (stream.long() * weight).sum(2).cpu().numpy().astype(np.uint32)
        out.append(torch.from_numpy(words.view(np.int16).copy()))
    return torch.cat(out).reshape(rows, cols, 16 * bits)


def unpack(trellis, bits, values):
    """The stored stream -> weights before the scales, the way an engine reads it."""
    m = torch.from_numpy(trellis.numpy().view(np.uint32).astype(np.int64)).to(GPU)
    rows, cols, words = m.shape
    m = m.reshape(-1, words)
    end = torch.arange(1, 257, device=GPU) * bits
    start = (end - 16) % (256 * bits)
    w0, off = start // 32, start % 32
    pair = (m[:, w0] << 32) | m[:, (w0 + 1) % words]
    codes = (pair >> (48 - off)) & 0xFFFF
    inverse = torch.argsort(_perm().to(GPU))
    return values[codes][:, inverse].reshape(rows, cols, 16, 16).permute(0, 2, 1, 3).reshape(rows * 16, cols * 16)


def decode(maths, t):
    bits = t["trellis"].shape[2] // 16
    w = unpack(t["trellis"], bits, maths.encode.values)
    return maths.had_out(maths.had_in(w) * t["suh"].to(GPU).float().view(-1, 1)) * t["svh"].to(GPU).float()


# ---- reading the model ----

class Source:
    """The original weights, with an optional LoRA added as each tensor is read."""

    def __init__(self, folder, lora=None, strength=1.0):
        self.folder = Path(folder)
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.folder / "model.safetensors", "pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.edits = read_lora(lora, self.where) if lora else {}
        self.strength = strength

    def plain(self, name):
        with safe_open(self.folder / self.where[name], "pt") as f:
            return f.get_tensor(name)

    def get(self, name):
        t = self.plain(name)
        if name in self.edits:
            a, b, scale = self.edits[name]
            t = (t.float() + self.strength * scale * (b @ a)).to(t.dtype)
        return t


def read_lora(path, known):
    """A GGUF LoRA -> {tensor name: (A, B, scale)}. Stops if any part has no matching tensor in the model."""
    raw = Path(path).read_bytes()
    meta, tensors, start = gguf_header(raw)
    alpha = float(meta.get("adapter.lora_alpha", 0))
    pairs = {}
    for name, (shape, kind, offset) in tensors.items():
        if kind not in (0, 1):
            raise SystemExit(f"{name} in the LoRA has a number format this can't read")
        kind = np.float32 if kind == 0 else np.float16
        data = np.frombuffer(raw, kind, math.prod(shape), start + offset).astype(np.float32)
        base, side = name.rsplit(".lora_", 1)
        pairs.setdefault(base, {})[side] = torch.from_numpy(data.reshape(shape))
    out = {}
    for base, p in pairs.items():
        tail = dense_name(base)
        hits = [k for k in known if tail and (k == tail or k.endswith("." + tail)) and "vision" not in k]
        if len(hits) != 1:
            raise SystemExit(f"the LoRA edits {base}, which has no counterpart in this model")
        a, b = p["a"], p["b"]
        if base == "token_embd.weight":  # GGUF stores the two halves of an embedding edit the other way round
            a, b = b.T, a
        out[hits[0]] = (a, b, alpha / len(a) if alpha else 1.0)
    return out


def measure_strength(src, url):
    """How strongly the publisher applied the LoRA: compares one tensor of their 8-bit GGUF with the original.
    LoRA files don't say it, and a model card says it in words."""
    size = 4 << 20
    while True:                                  # the header holds the vocabulary, so its length varies
        try:
            _, tensors, start = gguf_header(fetch(url, 0, size - 1))
            break
        except (struct.error, IndexError):
            size *= 2
            if size > 256 << 20:
                raise SystemExit(f"can't read the header of {url}") from None
    for name, (shape, kind, offset) in tensors.items():
        hits = [k for k in src.edits if dense_name(name) and k.endswith(dense_name(name))]
        if kind != 8 or not name.startswith("blk.") or not hits:
            continue
        rows, width = shape[-2], shape[-1]
        data = np.frombuffer(fetch(url, start + offset, start + offset + rows * width // 32 * 34 - 1), np.uint8).reshape(rows, -1, 34)
        theirs = torch.from_numpy((data[:, :, 2:].copy().view(np.int8) * data[:, :, :2].copy().view(np.float16).astype(np.float32)).reshape(rows, -1))
        a, b, scale = src.edits[hits[0]]
        edit, gap = scale * (b @ a), theirs - src.plain(hits[0]).float()
        s = ((gap * edit).sum() / edit.square().sum()).item()
        left = (gap - s * edit).square().sum().item() / theirs.square().sum().item()
        if not 0.05 < s < 4 or left > 1e-3:
            raise SystemExit("the LoRA doesn't belong to these weights: the published model differs from them in other ways too")
        return round(s, 2)
    raise SystemExit("the published GGUF has no 8-bit tensor to measure the LoRA's strength with; give --strength")


def calibration(folder, texts, rows, held_out, cols):
    """Rows of token ids from a mix of prose, code and other languages, and separate rows for the final check."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    shares = {"c4": 20, "code": 20, "multilingual": 10, "technical": 10, "wiki": 50, "tiny": 5}
    train, test = [], []
    spread = sum(shares.values()) + 20
    for name, share in shares.items():
        text = (Path(texts) / f"{name}.utf8").read_text(encoding="utf8")
        if name in ("c4", "multilingual"):
            lines = [x for x in text.split("\n") if x.strip()]
            random.Random(0).shuffle(lines)
            text = "\n".join(lines)
        elif name == "wiki":
            text = "\n".join(x[x.find("\n") + 1:] for x in text.split("</doc>\n"))
        text = text.replace("<|endoftext|>", "\n")
        ids = tok.encode(text, add_special_tokens=False).ids
        want = max(1, int(share / spread * rows))
        fit = [ids[i:i + cols] for i in range(0, len(ids) - cols + 1, cols)]
        keep = 0 if name == "tiny" else math.ceil(held_out / 5)
        test += fit[len(fit) - keep:] if keep else []
        train += fit[:min(want, len(fit) - keep)]
    gen = torch.Generator().manual_seed(0)
    # Random tokens fill the rest, so rarely used parts of the model are measured too.
    noise = torch.randint(0, tok.get_vocab_size(with_added_tokens=False), (max(1, rows - len(train)), cols), generator=gen)
    return torch.cat((torch.tensor(train), noise)), torch.tensor(test[:held_out])


class Stub(torch.nn.Module):
    """Stands in for a decoder layer to record what the model passes to it."""

    def __init__(self, layer):
        super().__init__()
        self.calls = []
        for key, value in vars(layer).items():
            if not key.startswith("_") and key not in ("training", "calls"):
                setattr(self, key, value)

    def forward(self, hidden_states, *args, **kwargs):
        self.calls = [(args, kwargs)]
        return hidden_states


def to_gpu(x):
    if isinstance(x, torch.Tensor):
        return x.to(GPU)
    if isinstance(x, (tuple, list)):
        return type(x)(to_gpu(v) for v in x)
    return {k: to_gpu(v) for k, v in x.items()} if isinstance(x, dict) else x


class Walker:
    """Runs the model one decoder layer at a time."""

    def __init__(self, source):
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
        self.src = source
        self.config = AutoConfig.from_pretrained(source.folder)
        kind = AutoModelForImageTextToText if hasattr(self.config, "vision_config") else AutoModelForCausalLM
        with init_empty_weights(include_buffers=False):
            self.model = kind.from_config(self.config, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        self.path, self.layers = max(((n, m) for n, m in self.model.named_modules()
                                      if isinstance(m, torch.nn.ModuleList) and "vis" not in n), key=lambda x: len(x[1]))
        self.text = self.model.get_submodule(self.path.rpartition(".")[0])
        self.prefix = self.path + "."
        if not any(k.startswith(self.prefix) for k in source.where):
            raise SystemExit(f"the weights don't use the names this model type expects ({self.prefix}…)")

    def fill(self, module, prefix, device):
        for name, p in list(module.named_parameters()):
            owner, _, leaf = name.rpartition(".")
            full = f"{prefix}{name}"
            setattr(module.get_submodule(owner) if owner else module, leaf,
                    torch.nn.Parameter(self.src.get(full).to(device, torch.bfloat16), requires_grad=False))

    def start(self, ids):
        """Token ids -> the input of the first layer, and the arguments every layer gets."""
        base = self.path.rpartition(".")[0] + "."
        for name, m in self.text.named_children():
            if name != self.path.rpartition(".")[2]:
                self.fill(m, f"{base}{name}.", "cpu")
        stubs = torch.nn.ModuleList(Stub(m) for m in self.layers)
        setattr(self.text, self.path.rpartition(".")[2], stubs)
        first = {}
        stubs[0].register_forward_pre_hook(lambda m, a, k: first.update(h=a[0] if a else k["hidden_states"]), with_kwargs=True)
        states = []
        with torch.no_grad():
            for row in ids:
                self.text(input_ids=row.unsqueeze(0), use_cache=False)
                states.append(first["h"].to(torch.bfloat16))
        setattr(self.text, self.path.rpartition(".")[2], self.layers)
        self.args = [s.calls[0] for s in stubs]
        return torch.cat(states)

    def layer(self, i, device=GPU):
        layer = self.layers[i]
        self.fill(layer, f"{self.prefix}{i}.", device)
        return layer.to(device)

    def drop(self, i):
        self.layers[i].to("meta")
        tidy()

    @torch.no_grad()
    def run(self, i, states, keep=True):
        args, kwargs = to_gpu(self.args[i])
        kwargs.pop("hidden_states", None)
        a, batch, tries = 0, 4, 0
        while a < len(states):
            try:
                out = self.layers[i](states[a:a + batch].to(GPU), *args, **kwargs)
                if keep:
                    states[a:a + batch] = (out[0] if isinstance(out, tuple) else out).to("cpu", torch.bfloat16)
                a += batch
                continue
            except RuntimeError as exc:
                # keep=False is the measuring pass: repeating a batch there would count its rows twice.
                if not keep or not out_of_memory(exc) or tries == 4:
                    raise
            out, tries, batch = None, tries + 1, max(1, batch // 2)
            say(f"GPU memory ran short; going on with {batch} rows at a time")
            tidy()
            time.sleep(2 * tries)                # another program may be about to give its memory back


def out_of_memory(exc):
    """PyTorch can't ask this driver how much memory is free, and fails with that while it writes the real error."""
    return isinstance(exc, torch.OutOfMemoryError) or any(
        x in str(exc) for x in ("available free memory", "OUT_OF_DEVICE_MEMORY", "OUT_OF_RESOURCES", "ALLOCATION_FAILURE",
                                "out of memory"))


def tidy():
    gc.collect()
    torch.xpu.synchronize()
    torch.xpu.empty_cache()


class Capture:
    """Sums up x'x for the input of every Linear, once per distinct input."""

    def __init__(self, module):
        self.linears = {n: m for n, m in module.named_modules() if isinstance(m, torch.nn.Linear)}
        self.group, self.seen, self.sums, self.rows = {}, [], {}, {}
        self.hooks = [m.register_forward_pre_hook(self._hook(n)) for n, m in self.linears.items()]

    def _hook(self, name):
        def hook(_, args):
            x = args[0]
            if name not in self.group:
                same = next((g for g, y in self.seen if y is x or (y.shape == x.shape and y.data_ptr() == x.data_ptr())), name)
                self.group[name] = same
                self.seen.append((same, x))
            if self.group[name] != name:
                return
            x = x.reshape(-1, x.shape[-1])
            if name not in self.sums:
                self.sums[name] = torch.zeros(x.shape[1], x.shape[1], device=GPU)
                self.rows[name] = 0
            for part in x.split(4096):
                part = part.float()
                self.sums[name].addmm_(part.T, part)
            self.rows[name] += len(x)
        return hook

    def after_first(self):
        self.seen.clear()

    def close(self):
        for h in self.hooks:
            h.remove()


def damped(total, rows):
    H = total / rows
    mean = H.diagonal().mean().item()
    if not math.isfinite(mean) or mean < 1e-20:
        raise SystemExit("the calibration run gave unusable values; this model can't be converted here")
    H.diagonal().add_(DAMPING * mean)
    return H


class Progress:
    def __init__(self, total):
        self.total, self.done, self.fresh, self.t0, self.last = total, 0, 0, time.time(), 0

    def skip(self, n):
        self.done += n

    def add(self, n):
        self.done += n
        self.fresh += n
        if time.time() - self.last > 5:
            self.last = time.time()
            left = (self.total - self.done) / self.fresh * (time.time() - self.t0)
            say(f"progress {self.done / self.total:.4f} left {int(left)}")


def convert(a):
    out = Path(a.out)
    work = out / ".convert"
    work.mkdir(parents=True, exist_ok=True)
    src = Source(a.source, a.lora, a.strength)
    note = work / "recipe.json"
    if a.lora and a.strength_from:
        old = json.loads(note.read_text()) if note.exists() else {}
        src.strength = a.strength = old.get("strength") or measure_strength(src, a.strength_from)
        say(f"status LoRA strength {a.strength:g}, as in the published model")
    recipe = {"bits": a.bits, "head_bits": a.head_bits, "rows": a.rows, "cols": a.cols, "strength": a.strength if a.lora else 0,
              "lora": Path(a.lora).name if a.lora else "", "source": str(Path(a.source).resolve())}
    if note.exists() and json.loads(note.read_text()) != recipe:
        raise SystemExit(f"{out} holds an unfinished conversion with other settings. Delete it to start again.")
    note.write_text(json.dumps(recipe))

    pick_gpu()
    maths = Maths(Encoder())
    walk = Walker(src)
    count = len(walk.layers) if a.layers is None else a.layers
    sizes = {}
    for i in range(count):
        for n, m in walk.layers[i].named_modules():
            if isinstance(m, torch.nn.Linear):
                if m.in_features % 128 or m.out_features % 128:
                    raise SystemExit(f"{n} is {m.in_features}x{m.out_features}; EXL3 needs multiples of 128")
                sizes[i] = sizes.get(i, 0) + m.in_features * m.out_features
    head = "lm_head.weight" if "lm_head.weight" in src.where else None
    head_shape = tuple(walk.model.get_submodule("lm_head").weight.shape) if head else (0, 0)
    head_out = -(-head_shape[0] // 128) * 128
    bar = Progress(sum(sizes.values()) + head_out * head_shape[1])
    say(f"status preparing {a.rows} rows of calibration text")
    ids, test = calibration(a.source, a.texts, a.rows, a.test_rows, a.cols)
    pause, first, began = work / "resume.safetensors", 0, time.time()
    if pause.exists():
        walk.start(ids[:1])                      # only for the arguments the layers get
        with safe_open(pause, "pt") as f:
            first = int(f.metadata()["next"])
            states, plain, quant = (f.get_tensor(k).clone() for k in ("states", "plain", "quant"))
        bar.skip(sum(sizes[i] for i in range(min(first, count))))
        say(f"status going on after layer {first} of {count}")
    else:
        states = walk.start(torch.cat((ids, test)))
        states, plain = states[:len(ids)].clone(), states[len(ids):].clone()
        quant = plain.clone()

    for i in range(first, count):
        file, t0 = work / f"layer-{i:03}.safetensors", time.time()
        layer = walk.layer(i)
        if file.exists():
            say(f"status layer {i + 1} of {count}: already converted")
            walk.run(i, plain)
            saved = load_file(file)
            for n, m in layer.named_modules():
                if isinstance(m, torch.nn.Linear):
                    base = f"{walk.prefix}{i}.{n}."
                    t = {k[len(base):]: v for k, v in saved.items() if k.startswith(base)}
                    m.weight.data = decode(maths, t).T.to(torch.bfloat16)
            bar.skip(sizes[i])
        else:
            say(f"status layer {i + 1} of {count}")
            cap = Capture(layer)
            walk.run(i, states[:4], keep=False)
            cap.after_first()
            walk.run(i, states[4:], keep=False)
            cap.close()
            t1 = time.time()
            walk.run(i, plain)
            tensors, errors = {}, {}
            for lead in list(cap.sums):
                H = damped(cap.sums.pop(lead), cap.rows[lead])
                jobs = [dict(name=n, w=cap.linears[n].weight.data.T.float(), bits=a.bits, seed=i * 100 + s)
                        for s, n in enumerate(cap.linears) if cap.group[n] == lead]
                for name, t, err, q in maths.quantize(jobs, H, bar.add):
                    if not math.isfinite(err) or err > 0.5:
                        raise SystemExit(f"layer {i} {name} came out wrong (error {err:.3f}); nothing was published")
                    cap.linears[name].weight.data = q.T.to(GPU, torch.bfloat16).contiguous()
                    tensors.update({f"{walk.prefix}{i}.{name}.{k}": v for k, v in t.items()})
                    errors[name] = round(err, 5)
                del H, jobs, t, q
                tidy()
            tmp = file.with_suffix(".tmp")
            save_file(tensors, tmp)
            tmp.replace(file)
            del cap, tensors
            tidy()
            say(f"layer {i} error {json.dumps(errors)} measure {t1 - t0:.0f}s total {time.time() - t0:.0f}s")
        walk.run(i, states)
        walk.run(i, quant)
        gap = ((plain - quant).float().square().sum() / plain.float().square().sum()).item()
        walk.drop(i)
        say(f"layer {i} held-out state error {gap:.6f} elapsed {time.time() - t0:.0f}s, GPU memory still held "
            f"{torch.xpu.memory_allocated(GPU) / 2**30:.2f} GiB, highest {torch.xpu.max_memory_reserved(GPU) / 2**30:.1f}")
        if time.time() - began > SHIFT and (a.layers is None or i + 1 < count):
            tmp = pause.with_suffix(".tmp")
            save_file({"states": states, "plain": plain, "quant": quant}, tmp, metadata={"next": str(i + 1)})
            tmp.replace(pause)
            raise Again("a fresh process")
    if a.layers is not None:
        return

    norm = walk.text.norm.to(GPU)
    with torch.no_grad():
        states = torch.cat([norm(s.to(GPU)).to("cpu", torch.bfloat16) for s in states.split(4)])
        plain, quant = (torch.cat([norm(s.to(GPU)).to("cpu", torch.bfloat16) for s in x.split(4)]) for x in (plain, quant))
    file = work / "head.safetensors"
    weight = src.get(head)
    if not file.exists():
        say("status output layer")
        total = torch.zeros(head_shape[1], head_shape[1], device=GPU)
        for part in states.reshape(-1, head_shape[1]).split(4096):
            part = part.to(GPU).float()
            total.addmm_(part.T, part)
        H = damped(total, states.shape[0] * states.shape[1])
        w = torch.zeros(head_shape[1], head_out, dtype=torch.bfloat16)
        w[:, :head_shape[0]] = weight.T
        (_, t, err, _), = maths.quantize([dict(name="lm_head", w=w, bits=a.head_bits, seed=99999)], H, bar.add)
        say(f"head error {err:.6f}")
        save_file({f"lm_head.{k}": v for k, v in t.items()}, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
    t = {k[8:]: v for k, v in load_file(file).items()}
    del states
    # One piece of the head at a time: a full decode would need 5 GB.
    new = torch.cat([decode(maths, dict(t, trellis=t["trellis"][:, i:i + 512].contiguous(),
                                        svh=t["svh"][i * 16:(i + 512) * 16])).to("cpu", torch.bfloat16)
                     for i in range(0, t["trellis"].shape[1], 512)], 1).T[:head_shape[0]]
    result = compare(walk, plain, quant, weight, new, test)
    (work / "quality.json").write_text(json.dumps(result))
    say("quality " + json.dumps(result))
    publish(a, src, out, work, result)


@torch.no_grad()
def compare(walk, plain, quant, old_head, new_head, ids):
    """How far the converted model's next-word predictions are from the original's, on text it wasn't tuned on."""
    cfg = walk.config.get_text_config()
    mult, cap = getattr(cfg, "output_multiplier", 1.0), getattr(cfg, "final_logit_softcapping", None)

    def logits(x, w):
        y = (x.to(GPU).to(torch.bfloat16) @ w.T).float() * mult
        return torch.log_softmax(cap * torch.tanh(y / cap) if cap else y, -1)

    old, new = old_head.to(GPU), new_head.contiguous().to(GPU)
    kl = same = n = loss_a = loss_b = 0
    for p, q, row in zip(plain, quant, ids):
        for a in range(0, len(row) - 1, 256):
            b = min(a + 256, len(row) - 1)
            lp, lq = logits(p[a:b], old), logits(q[a:b], new)
            want = row[a + 1:b + 1].to(GPU).unsqueeze(1)
            kl += (lp.exp() * (lp - lq)).sum().item()
            same += (lp.argmax(1) == lq.argmax(1)).sum().item()
            loss_a -= lp.gather(1, want).sum().item()
            loss_b -= lq.gather(1, want).sum().item()
            n += b - a
    return {"tokens": n, "kl": round(kl / n, 5), "same_top_word": round(same / n, 4),
            "perplexity_original": round(math.exp(loss_a / n), 3), "perplexity_converted": round(math.exp(loss_b / n), 3)}


# ---- the image part ----

def compact_vision(name, w, bits):
    """One matrix of the image part in the 4 or 8-bit format of Meta's INT4 release: groups of 32 weights with their own
    scale. xe-serve reads it next to EXL3 text layers; with this part in EXL3 it turns images off.
    Returns ({tensor name: tensor}, relative error)."""
    base = name.removesuffix(".weight")
    n, k = w.shape
    x = w.float().view(n, k // 32, 32)
    if bits == 8:
        scale = (x.abs().amax(2, keepdim=True) / 127).half().float()
        q = (x / scale.clamp(min=1e-7)).round().clamp(-127, 127)
        back = q * scale
        out = {f"{base}.weight": q.view(n, k).to(torch.int8), f"{base}.weight_scale": scale.squeeze(2).half()}
    else:
        low, high = x.amin(2, keepdim=True), x.amax(2, keepdim=True)
        best, q, scale, offset = torch.full_like(low, math.inf), torch.zeros_like(x), torch.zeros_like(low), low.clone()
        for shrink in (0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16):     # cutting off the extremes often costs less
            lo = low + shrink * (high - low) / 2
            s = ((high - low) * (1 - shrink) / 15).clamp(min=1e-7)
            c = ((x - lo) / s).round().clamp(0, 15)
            cm, xm = c.mean(2, keepdim=True), x.mean(2, keepdim=True)   # the best scale and offset for these codes
            s = ((c - cm) * (x - xm)).sum(2, keepdim=True) / (c - cm).square().sum(2, keepdim=True).clamp(min=1e-7)
            s, lo = s.half().float(), (xm - s * cm).half().float()
            e = (c * s + lo - x).square().sum(2, keepdim=True)
            better = e < best
            best, q = torch.where(better, e, best), torch.where(better, c, q)
            scale, offset = torch.where(better, s, scale), torch.where(better, lo, offset)
        back = q * scale + offset
        codes = q.view(n, k).to(torch.uint8)
        out = {f"{base}.weight_packed": codes[:, ::2] | (codes[:, 1::2] << 4), f"{base}.weight_scale": scale.squeeze(2).half(),
               f"{base}.weight_min": offset.squeeze(2).half()}
    return {k: v.contiguous() for k, v in out.items()}, ((back - x).square().sum() / x.square().sum()).item()


def publish(a, src, out, work, result):
    """Gather the pieces into numbered files, with the config an engine needs to load them."""
    say("status writing the model")
    done = [work / f.name for f in sorted(work.glob("layer-*.safetensors"))] + [work / "head.safetensors"]
    replaced = set()
    for f in done:
        with safe_open(f, "pt") as s:
            replaced |= {k.rsplit(".", 1)[0] + ".weight" for k in s.keys()}
    rest, errors = {}, []
    for k in src.where:
        if k in replaced:
            continue
        t = src.get(k)
        if bits := vision_bits(k, t.shape):
            small, err = compact_vision(k, t, bits)
            rest.update(small)
            errors.append(err)
        else:
            rest[k] = t.contiguous()
    if errors:
        say(f"image part: {len(errors)} matrices in 4 and 8 bits, error {sum(errors) / len(errors):.5f}, highest {max(errors):.5f}")
        if not max(errors) < 0.05:
            raise SystemExit("the image part came out wrong; nothing was published")
    save_file(rest, work / "rest.safetensors", metadata={"format": "pt"})
    files = done + [work / "rest.safetensors"]
    where, storage, size = {}, {}, 0
    for i, f in enumerate(files, 1):
        name = f"model-{i:05}-of-{len(files):05}.safetensors"
        with safe_open(f, "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k)
                where[k] = name
                size += t.numel() * t.element_size()
                base, leaf = k.rsplit(".", 1)
                entry = storage.setdefault(base, {"stored_tensors": {}})
                entry["stored_tensors"][k] = {"shape": list(t.shape), "n_bytes": t.numel() * t.element_size(), "dtype": str(t.dtype)}
                if leaf == "trellis":
                    entry.update(quant_format="exl3", bits_per_weight=t.shape[2] // 16, mul1_multiplier=MUL1)
        f.chmod(0o644)
        f.replace(out / name)
    quant = {"quant_method": "exl3", "version": "1.7.4", "bits": float(a.bits), "head_bits": a.head_bits,
             "calibration": {"rows": a.rows, "cols": a.cols}, "out_scales": "always", "codebook": "mul1"}
    (out / "quantization_config.json").write_text(json.dumps(dict(quant, tensor_storage=storage), indent=1))
    config = json.loads((src.folder / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(dict(config, quantization_config=quant), indent=2))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": where}, indent=1))
    for f in src.folder.iterdir():
        if f.is_file() and f.suffix in (".json", ".jinja", ".model", ".txt", ".md", "") and not f.name.startswith(".") \
                and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    made = dict(json.loads((work / "recipe.json").read_text()), quality=result, converter="ik-local-ai xe-serve helpers/exl3.py")
    made["source"] = src.folder.name
    (out / "conversion.json").write_text(json.dumps(made, indent=2))
    shutil.rmtree(work)
    say("done")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--texts", required=True, help="folder with the calibration texts")
    p.add_argument("--bits", type=int, default=4, choices=range(2, 9))
    p.add_argument("--head-bits", type=int, default=6, choices=(4, 5, 6, 8))
    p.add_argument("--lora", help="GGUF LoRA to add to the weights first")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--strength-from", metavar="URL", help="measure the strength from this 8-bit GGUF of the edited model")
    p.add_argument("--rows", type=int, default=250)
    p.add_argument("--cols", type=int, default=2048)
    p.add_argument("--test-rows", type=int, default=10)
    p.add_argument("--layers", type=int, help="stop after this many layers (for testing)")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not a.worker:
        sys.exit(supervise(Path(a.out) / ".convert"))
    try:
        convert(a)
    except Again:
        sys.exit(AGAIN)
    except Exception as exc:
        if not out_of_memory(exc):
            raise
        traceback.print_exc()
        say("the GPU refused memory")
        sys.stdout.flush()
        os._exit(AGAIN)                          # a normal exit can hang in a driver that is in this state


def supervise(work):
    """Run the conversion in one process after another. After about 20 minutes of work the driver (WSL2, Arc Pro B60)
    refused memory although most of it was free, and a new process could go on."""
    def saved():
        return sorted((f.name, f.stat().st_mtime) for f in work.glob("*.safetensors"))
    stuck = 0
    while True:
        before = saved()
        rc = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker"]).returncode
        if rc != AGAIN:
            return rc
        stuck = 0 if saved() != before else stuck + 1
        if stuck == 3:
            say("the GPU refused memory three times at the same place. Close other programs that use it, then retry")
            return 1
        time.sleep(5 + 25 * stuck)


if __name__ == "__main__":
    main()
