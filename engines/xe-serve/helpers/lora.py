#!/usr/bin/env python3
"""lora.py LORA OUT_DIR [--base REPO] — write a Qwen4 LoRA the way `xe-serve --lora` loads it.

LORA is a GGUF adapter (llama.cpp) or a PEFT folder. xe-serve takes most projections as they are, but no edits of the
256 experts of a layer. LoRAs that remove a direction from the model's output ("abliterated" models) make the same edit
in every expert, and then one edit of their sum does the same: W + B A = W + U S U'W for all of them, so U S U' can be
applied to the MoE output instead [ref: m-xe-lora]. S follows from the original weights, of which about 6 MiB per layer
are read from Hugging Face. Every expert is checked; a LoRA that isn't such an edit is refused, never approximated.
Standard library only.
"""
from __future__ import annotations

import array
import http.client
import json
import math
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from operator import mul
from pathlib import Path

BASE = "Qwen/Qwen4-35B-A3B"          # the original weights
LAYER = "model.language_model.layers."
TOLERANCE = 0.01                     # relative; the rounding of a 16-bit LoRA gives 0.0003-0.0004
CHECKED = (0, 255)                   # experts compared with the original weights (all are checked for the directions)
# llama.cpp's names, for the tensors whose layout was compared with the original weights
GGUF = {"attn_output": "self_attn.o_proj", "ssm_out": "linear_attn.out_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj",
        "ffn_down_exps": "mlp.experts.down_proj"}
DENSE = re.compile(r"self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
                   r"|mlp\.shared_expert\.(gate|up|down)_proj")
EXPERTS, SHARED = "mlp.experts.down_proj", "mlp.shared_expert.down_proj"
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Unsupported(ValueError):
    """This LoRA can't be run exactly."""


# ------------------------------------------------------------------ reading --
def fetch(url: str, first: int | None = None, last: int = 0) -> bytes:
    """A small file, or bytes first..last of one. Tried again: one lost connection shouldn't end a conversion."""
    req = urllib.request.Request(url, headers={"User-Agent": "ik-local-ai-cli"})
    if first is not None:
        req.add_header("Range", f"bytes={first}-{last}")
    for wait in (1, 3, 10, 0):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429 or not wait:
                raise
        except (OSError, http.client.HTTPException):
            if not wait:
                raise
        time.sleep(wait)
    raise AssertionError


# GGUF names of the parts of a dense decoder layer, as Hugging Face checkpoints call them
DENSE_GGUF = {"attn_output": "self_attn.o_proj", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
         "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj", "ffn_down": "mlp.down_proj",
         "ffn_up": "mlp.up_proj", "ffn_gate": "mlp.gate_proj"}
WHOLE = {"token_embd.weight": "embed_tokens.weight", "output.weight": "lm_head.weight"}


def dense_name(base: str) -> str:
    """The end of the checkpoint's tensor name for a GGUF one ("blk.3.ffn_down.weight"), "" when there is none."""
    block = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", base)
    if block:
        return f"layers.{block[1]}.{DENSE_GGUF[block[2]]}.weight" if block[2] in DENSE_GGUF else ""
    return WHOLE.get(base, "")


def vision_bits(name: str, shape: list[int]) -> int:
    """Bits per weight a matrix of Muse Glimmer's image part gets in a conversion, as in Meta's INT4 release. 0 = stays 16-bit."""
    if ".vision_tower.layers." not in f".{name}" or not name.endswith(".weight") or len(shape) != 2 or shape[1] % 32:
        return 0
    return 8 if name.endswith(("attn.v_proj.weight", "mlp.fc2.weight")) else 4


def gguf_header(raw: bytes) -> tuple[dict, dict[str, tuple[list[int], int, int]], int]:
    """(metadata, name -> (shape, type, offset), start of the data). Shapes in the usual order, outermost first."""
    pos = 4

    def rd(f: str):
        nonlocal pos
        v = struct.unpack_from("<" + f, raw, pos)[0]
        pos += struct.calcsize("<" + f)
        return v

    def text() -> str:
        nonlocal pos
        n = rd("Q")
        pos += n
        return raw[pos - n:pos].decode("utf-8", "replace")

    def value(t: int):
        if t == 8:
            return text()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [value(et) for _ in range(n)]
        return rd(SCALARS[t])
    if raw[:4] != b"GGUF":
        raise Unsupported("not a GGUF file")
    rd("I")
    n_tensors, n_meta = rd("Q"), rd("Q")
    meta = {text(): value(rd("I")) for _ in range(n_meta)}
    tensors = {}
    for _ in range(n_tensors):
        name = text()
        shape = [rd("Q") for _ in range(rd("I"))][::-1]
        tensors[name] = (shape, rd("I"), rd("Q"))
    align = int(meta.get("general.alignment", 32))
    return meta, tensors, (pos + align - 1) // align * align


def floats(raw: bytes, dtype: str) -> array.array:
    if dtype == "BF16":
        wide = bytearray(2 * len(raw))
        wide[2::4], wide[3::4] = raw[0::2], raw[1::2]
        return array.array("f", bytes(wide))
    if dtype == "F16":
        return array.array("f", struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "F32":
        return array.array("f", raw)
    raise Unsupported(f"number format {dtype}")


class Lora:
    """parts: (layer, module) -> {"a"|"b": (shape, floats)}; one rank and strength for all of them."""

    def __init__(self, path: Path) -> None:
        self.parts: dict[tuple[int, str], dict] = {}
        if path.is_dir():
            self._peft(path)
        else:
            self._gguf(path.read_bytes())
        ranks = {p["a"][0][-2] for p in self.parts.values() if len(p) == 2}
        if any(len(p) != 2 for p in self.parts.values()) or len(ranks) != 1:
            raise Unsupported("incomplete, or parts with different ranks")
        self.rank = ranks.pop()

    def _gguf(self, raw: bytes) -> None:
        meta, tensors, start = gguf_header(raw)
        check_gguf(meta, tensors)
        for name, (shape, typ, off) in tensors.items():
            _, layer, part, _, ab = name.split(".")
            size = math.prod(shape) * (4 if typ == 0 else 2)
            v = floats(raw[start + off:start + off + size], {0: "F32", 1: "F16", 30: "BF16"}.get(typ, f"GGUF type {typ}"))
            if part == "ssm_out" and ab == "lora_a":
                v = heads_as_original(v, shape)
            self.parts.setdefault((int(layer), GGUF[part]), {})[ab[-1]] = (shape, v)
        self.alpha = float(meta["adapter.lora.alpha"])

    def _peft(self, d: Path) -> None:
        cfg = json.loads((d / "adapter_config.json").read_text())
        raw = (d / "adapter_model.safetensors").read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        head = {k: v for k, v in json.loads(raw[8:8 + n]).items() if k != "__metadata__"}
        check_peft(cfg, head)
        for name, t in head.items():
            layer, module, ab = peft_name(name)
            a, b = t["data_offsets"]
            self.parts.setdefault((layer, module), {})[ab] = (t["shape"], floats(raw[8 + n + a:8 + n + b], t["dtype"]))
        self.alpha = float(cfg["lora_alpha"]) * (math.sqrt(cfg["r"]) if cfg.get("use_rslora") else 1)


def heads_as_original(a: array.array, shape: list[int], groups: int = 16, width: int = 128) -> array.array:
    """llama.cpp stores the 32 value heads of linear attention as 2 x 16; the original has them as 16 x 2."""
    out = array.array("f")
    per = shape[1] // (groups * width)
    for r in range(shape[0]):
        for g in range(groups):
            for k in range(per):
                at = r * shape[1] + (k * groups + g) * width
                out += a[at:at + width]
    return out


# ------------------------------------------- can it run? (from the header only) --
def check_gguf(meta: dict, tensors: dict) -> None:
    if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
        raise Unsupported("not a LoRA")
    if not str(meta.get("general.architecture", "")).startswith("qwen4"):
        raise Unsupported(f"made for {meta.get('general.architecture')}; xe-serve applies LoRAs to Qwen4-35B-A3B only")
    odd = sorted({n.split(".")[2] if n.count(".") == 4 else n for n in tensors} - set(GGUF))
    if odd:
        raise Unsupported(f"it changes {', '.join(odd[:4])}, which can't be converted")


def peft_name(name: str) -> tuple[int, str, str]:
    m = re.fullmatch(r"(?:base_model\.model\.)?model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_([AB])\.weight", name)
    if not m or not (DENSE.fullmatch(m[2]) or m[2] == EXPERTS):
        raise Unsupported(f"it changes {name}, which xe-serve can't apply")
    return int(m[1]), m[2], m[3].lower()


def check_peft(cfg: dict, tensors) -> None:
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise Unsupported("only plain LoRAs with one rank and strength are supported")
    if (cfg.get("bias") or "none") != "none" or cfg.get("modules_to_save"):
        raise Unsupported("it also replaces other weights")
    for n in tensors:
        peft_name(n)


# --------------------------------------------------------- the original weights --
class Original:
    def __init__(self, repo: str) -> None:
        self.url = f"https://huggingface.co/{repo}/resolve/main/"
        self.index = json.loads(self._get("model.safetensors.index.json"))["weight_map"]
        self.heads: dict[str, tuple[int, dict]] = {}

    def _get(self, name: str, first: int | None = None, last: int = 0) -> bytes:
        return fetch(self.url + urllib.parse.quote(name), first, last)

    def matrix(self, name: str, expert: int | None = None) -> tuple[list[int], array.array]:
        file = self.index[name]
        if file not in self.heads:
            n = struct.unpack("<Q", self._get(file, 0, 7))[0]
            self.heads[file] = 8 + n, json.loads(self._get(file, 8, 7 + n))
        start, head = self.heads[file]
        t = head[name]
        a, b = t["data_offsets"]
        shape = t["shape"]
        if expert is not None:
            step = (b - a) // shape[0]
            a, b, shape = a + expert * step, a + (expert + 1) * step, shape[1:]
        return shape, floats(self._get(file, start + a, start + b - 1), t["dtype"])


# ------------------------------------------------------------------- algebra --
def dot(x, y) -> float:
    return sum(map(mul, x, y))


def rows(shape: list[int], v) -> list:
    return [v[i * shape[1]:(i + 1) * shape[1]] for i in range(shape[0])]


def cols(shape: list[int], v) -> list:
    return [v[j::shape[1]] for j in range(shape[1])]


def combine(m: list, vs: list) -> list[list[float]]:
    """m x vs, for a small m and long rows."""
    return [[sum(map(mul, r, c)) for c in zip(*vs)] for r in m]


def basis(vs: list) -> list[list[float]]:
    out: list[list[float]] = []
    for v in vs:
        w = list(v)
        for _ in range(2):                          # twice: exact enough in floating point
            for u in out:
                k = dot(u, w)
                w = [x - k * y for x, y in zip(w, u)]
        n = math.sqrt(dot(w, w))
        if n < 1e-6 * math.sqrt(dot(v, v)):
            raise Unsupported("its directions depend on each other")
        out.append([x / n for x in w])
    return out


def solve(a: list, b: list) -> list[list[float]]:
    """X with X a = b, for small square a."""
    n = len(a)
    m = [[a[c][r] for c in range(n)] + [row[r] for row in b] for r in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        m[c] = [x / m[c][c] for x in m[c]]
        for r in range(n):
            if r != c:
                m[r] = [x - m[r][c] * y for x, y in zip(m[r], m[c])]
    return [[m[r][n + k] for r in range(n)] for k in range(len(b))]


def off(want: list, got: list) -> float:
    d = sum((x - y) ** 2 for p, q in zip(want, got) for x, y in zip(p, q))
    return math.sqrt(d / max(sum(x * x for p in want for x in p), 1e-300))


def down(u: list, w: tuple[list[int], array.array]) -> list[list[float]]:
    """u' W, for W [hidden, inner]."""
    return [[dot(v, c) for c in cols(*w)] for v in u]


def moe_output_edit(layer: int, experts: dict, shared: dict, base: Original) -> tuple[list, list, float]:
    """(U as rows, S U', largest deviation) for one layer; Unsupported unless all experts share the edit."""
    ub = cols(*shared["b"])
    u = basis(ub)
    r = len(u)
    prefix = f"{LAYER}{layer}."
    inner = combine([[dot(v, c) for c in ub] for v in u], rows(*shared["a"]))        # U'B A
    p = down(u, base.matrix(prefix + SHARED + ".weight"))
    s = solve([[dot(x, y) for y in p] for x in p], [[dot(x, y) for y in p] for x in inner])
    worst = off(inner, combine(s, p))
    (n, rank, width), a = experts["a"]
    (_, hidden, _), b = experts["b"]
    for e in range(n):
        eb = cols([hidden, rank], b[e * hidden * rank:(e + 1) * hidden * rank])
        ea = rows([rank, width], a[e * rank * width:(e + 1) * rank * width])
        c = [[dot(v, x) for x in eb] for v in u]
        aa = [[dot(x, y) for y in ea] for x in ea]
        size = lambda g: sum(g[i][j] * aa[i][j] for i in range(rank) for j in range(rank))
        whole = size([[dot(x, y) for y in eb] for x in eb])
        inside = size([[sum(c[k][i] * c[k][j] for k in range(r)) for j in range(rank)] for i in range(rank)])
        outside = math.sqrt(max(0.0, 1 - inside / whole)) if whole else 0.0
        if outside > TOLERANCE:
            raise Unsupported(f"the experts of layer {layer} are edited differently (expert {e}: {outside:.0%}), so they can't be "
                              "replaced by one edit")
        if e in CHECKED:
            worst = max(worst, off(combine(c, ea), combine(s, down(u, base.matrix(prefix + EXPERTS, e)))))
    if worst > TOLERANCE:
        raise Unsupported(f"layer {layer}: the edit doesn't follow from the original weights ({worst:.0%} off)")
    return u, combine(s, u), worst


# ------------------------------------------------------------------- writing --
def write(out: Path, lora: Lora, tensors: dict[str, tuple[list[int], array.array]]) -> None:
    head, at = {}, 0
    for name, (shape, v) in tensors.items():
        head[name] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + 4 * len(v)]}
        at += 4 * len(v)
    raw = json.dumps(head, separators=(",", ":")).encode()
    out.mkdir(parents=True, exist_ok=True)
    part = out / "adapter_model.safetensors.part"
    with open(part, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)) + raw)
        for _, v in tensors.values():
            v.tofile(fh)
    names = sorted({n.split(".lora_")[0].rsplit(".", 1)[1] for n in tensors})
    (out / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": lora.rank, "lora_alpha": lora.alpha, "target_modules": names}, indent=1) + "\n")
    part.rename(out / "adapter_model.safetensors")          # last: this file says the conversion is complete


def convert(src: Path, out: Path, base_repo: str = BASE) -> None:
    lora = Lora(src)
    tensors: dict[str, tuple[list[int], array.array]] = {}
    layers = sorted(la for la, m in lora.parts if m == EXPERTS)
    if gone := [la for la in layers if (la, SHARED) not in lora.parts]:
        raise Unsupported(f"layer {gone[0]} edits the experts but not the shared one")
    worst = 0.0
    if layers:
        base = Original(base_repo)
        with ThreadPoolExecutor(6) as pool:                 # the time goes into waiting for small downloads
            edits = pool.map(lambda la: moe_output_edit(la, lora.parts[la, EXPERTS], lora.parts[la, SHARED], base), layers)
            for layer, (u, su, err) in zip(layers, edits):
                key, h = f"base_model.model.{LAYER}{layer}.mlp.moe_out.lora_", len(u[0])
                tensors[key + "A.weight"] = [len(su), h], array.array("f", (x for row in su for x in row))
                tensors[key + "B.weight"] = [h, len(u)], array.array("f", (x for row in zip(*u) for x in row))
                worst = max(worst, err)
                print(f"layer {layer}: {lora.parts[layer, EXPERTS]['a'][0][0]} experts as one edit, {err:.1e} off", flush=True)
    for (layer, module), p in sorted(lora.parts.items()):
        if module == EXPERTS or (module == SHARED and layer in layers):
            continue                                        # in the edit of the sum
        key = f"base_model.model.{LAYER}{layer}."
        for ab in "ab":
            tensors[f"{key}{module}.lora_{ab.upper()}.weight"] = p[ab]
    write(out, lora, tensors)
    print(f"{out}: {len(tensors) // 2} edits, rank {lora.rank}" + (f", largest deviation {worst:.1e}" if layers else ""))


if __name__ == "__main__":
    args = sys.argv[1:]
    repo = args.pop(args.index("--base") + 1) if "--base" in args else BASE
    args = [a for a in args if a != "--base"]
    if len(args) != 2:
        sys.exit(__doc__)
    try:
        convert(Path(args[0]), Path(args[1]), repo)
    except (Unsupported, OSError, KeyError) as exc:
        sys.exit(f"LoRA {args[0]}: {exc}")
