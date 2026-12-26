"""What a model is, read from its own files: GGUF metadata or a Hugging Face config.json.

Used by the guided model setup to estimate memory for models that have no curated manifest:
KV cache per token, the attention layout (full, sliding-window, linear/hybrid, shared KV),
context limit, MoE experts and multi-token-prediction heads. Nothing here knows a specific
model: every number comes from the metadata.

GGUF: the header is read straight from Hugging Face (one streaming request that stops after
the metadata, a few MB at most), so nothing has to be downloaded first [ref: gguf-spec].
"""
from __future__ import annotations

import json
import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

HF = "https://huggingface.co"
UA = {"User-Agent": "ik-local-ai-cli"}


@dataclass
class ArchInfo:
    arch: str = ""                        # gemma4, qwen4moe, llama, ...
    layers: int = 0
    kv_layers: int = 0                    # layers that keep a KV entry for every token of the context
    window_layers: int = 0                # sliding-window layers (KV bounded by the window)
    window: int = 0
    kv_heads: int = 0
    head_dim_k: int = 0
    head_dim_v: int = 0
    window_dim: int = 0                   # K+V width of a sliding-window layer's head (0 = same as full)
    context: int = 0                      # trained context length
    experts: int = 0                      # MoE experts (0 = dense)
    mtp_layers: int = 0                   # built-in multi-token-prediction heads
    params: str = ""
    notes: list[str] = field(default_factory=list)
    vocab: int = 0
    hidden: int = 0

    @property
    def embed_gib(self) -> float:
        """The token-embedding table in 16-bit (one GPU buffer in most engines)."""
        return self.vocab * self.hidden * 2 / 2**30

    def kv_kib_per_token(self, bytes_per_elem: float) -> float:
        """KV cache per token of context, one sequence, all full-attention layers."""
        return self.kv_layers * self.kv_heads * (self.head_dim_k + self.head_dim_v) * bytes_per_elem / 1024

    def window_gib(self, bytes_per_elem: float, slots: int = 1) -> float:
        """Fixed KV of the sliding-window layers (independent of the context)."""
        dim = self.window_dim or (self.head_dim_k + self.head_dim_v)
        return self.window_layers * self.window * self.kv_heads * dim * bytes_per_elem * slots / 2**30

    @property
    def features(self) -> list[str]:
        return (["mtp"] if self.mtp_layers else []) + (["offload"] if self.experts else [])


# ================================================================== GGUF ==
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Reader:
    def __init__(self, fh) -> None:
        self.fh, self.n = fh, 0

    def read(self, k: int) -> bytes:
        out = b""
        while len(out) < k:
            chunk = self.fh.read(k - len(out))
            if not chunk:
                raise EOFError("GGUF header ended early")
            out += chunk
        self.n += k
        return out

    def scalar(self, t: int):
        fmt = _SCALAR[t]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.read(self.scalar(10)).decode("utf-8", "replace")

    def value(self, t: int, keep: bool = True):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.scalar(4), self.scalar(10)
            if not keep or n > 4096:                 # vocabularies: skip, keep only the length
                if et in _SCALAR:
                    self.read(struct.calcsize(_SCALAR[et]) * n)
                else:
                    for _ in range(n):
                        self.value(et, keep=False)
                return n
            return [self.value(et) for _ in range(n)]
        return self.scalar(t)


def read_gguf_meta(fh) -> dict:
    """Metadata key/values of a GGUF stream (stops before the tensor infos)."""
    return _gguf_head(_Reader(fh))[0]


def gguf_tensors(fh, size: int) -> dict[str, int]:
    """name -> bytes of every tensor of a GGUF file of `size` bytes."""
    r = _Reader(fh)
    meta, count = _gguf_head(r)
    at = {}
    for _ in range(count):
        name = r.string()
        r.read(8 * r.scalar(4) + 4)                # dimensions and type
        at[name] = r.scalar(10)
    align = int(meta.get("general.alignment", 32))
    order = sorted(at, key=at.get)
    ends = [at[n] for n in order[1:]] + [size - -(-r.n // align) * align]
    return {n: end - at[n] for n, end in zip(order, ends)}


def _gguf_head(r: _Reader) -> tuple[dict, int]:
    """(metadata, number of tensors); the reader is then at the first tensor info."""
    if r.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.scalar(4)
    if version < 2:
        raise ValueError(f"GGUF version {version} is too old")
    tensors = r.scalar(10)
    out = {}
    for _ in range(r.scalar(10)):
        key = r.string()
        out[key] = r.value(r.scalar(4), keep=not key.startswith("tokenizer.ggml."))
    return out, tensors


def gguf_meta_remote(repo: str, path: str, revision: str = "main") -> dict:
    url = f"{HF}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return read_gguf_meta(r)


def _first(v, default=0):
    if isinstance(v, list):
        nz = [x for x in v if x]
        return max(nz) if nz else default
    return v if v is not None else default


def from_gguf(meta: dict) -> ArchInfo:
    a = str(meta.get("general.architecture", ""))
    g = lambda k, d=0: meta.get(f"{a}.{k}", d)
    layers = int(g("block_count", 0))
    heads = int(_first(g("attention.head_count", 0)))
    kv_heads_raw = g("attention.head_count_kv", heads)
    kv_heads = int(_first(kv_heads_raw, heads))
    emb = int(g("embedding_length", 0))
    kd = int(g("attention.key_length", 0) or (emb // heads if heads else 0))
    vd = int(g("attention.value_length", 0) or kd)
    info = ArchInfo(arch=a, layers=layers, kv_heads=kv_heads, head_dim_k=kd, head_dim_v=vd,
                    context=int(g("context_length", 0)), experts=int(g("expert_count", 0)),
                    mtp_layers=int(g("nextn_predict_layers", 0)), params=str(meta.get("general.size_label", "")),
                    hidden=emb, vocab=int(g("vocab_size", 0) or _first(meta.get("tokenizer.ggml.tokens", 0)) or 0))
    kv_layers = layers
    # layers with no KV heads (linear attention / recurrent) keep no per-token cache
    if isinstance(kv_heads_raw, list):
        kv_layers = sum(1 for x in kv_heads_raw if x)
    interval = int(g("full_attention_interval", 0))
    if interval > 1:                               # hybrid: every Nth layer is full attention
        kv_layers = layers // interval
        info.notes.append(f"hybrid attention: {kv_layers} of {layers} layers keep a KV cache")
    window = int(g("attention.sliding_window", 0))
    pattern = g("attention.sliding_window_pattern", None)
    if window:
        if isinstance(pattern, list) and pattern:
            sliding = sum(1 for x in pattern[:layers] if x)
        elif isinstance(pattern, int) and pattern > 1:   # every Nth layer is full attention
            sliding = layers - layers // pattern
        else:
            sliding = 0                                  # unknown layout: count every layer as full
        kv_layers -= sliding
        info.window_layers, info.window = sliding, window
        if sliding:
            info.notes.append(f"{sliding} sliding-window layers ({window} tokens)")
    if g("attention.key_length_swa", 0):
        info.window_dim = int(g("attention.key_length_swa", 0)) + int(g("attention.value_length_swa", 0) or g("attention.key_length_swa", 0))
    shared = int(g("attention.shared_kv_layers", 0))
    if shared and layers:                          # the last layers reuse earlier layers' KV
        kv_layers = max(1, kv_layers - shared * kv_layers // layers)
        info.window_layers -= shared * info.window_layers // layers
        info.notes.append(f"{shared} layers share KV with earlier ones")
    info.kv_layers = max(0, kv_layers)
    return info


# ============================================================ config.json ==
def config_remote(repo: str, revision: str = "main") -> dict:
    url = f"{HF}/{repo}/resolve/{urllib.parse.quote(revision or 'main', safe='')}/config.json"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return json.load(r)


def from_config(cfg: dict) -> ArchInfo:
    """A transformers config.json (multimodal configs keep the language model in text_config)."""
    c = cfg.get("text_config") or cfg.get("language_config") or cfg
    heads = int(c.get("num_attention_heads", 0) or 0)
    layers = int(c.get("num_hidden_layers", 0) or 0)
    hd = int(c.get("head_dim", 0) or (int(c.get("hidden_size", 0)) // heads if heads else 0))
    info = ArchInfo(arch=str(c.get("model_type", cfg.get("model_type", ""))), layers=layers,
                    kv_heads=int(c.get("num_key_value_heads", heads) or heads), head_dim_k=hd, head_dim_v=hd,
                    context=int(c.get("max_position_embeddings", 0) or 0),
                    experts=int(c.get("num_experts", 0) or c.get("num_local_experts", 0) or c.get("n_routed_experts", 0) or 0),
                    mtp_layers=int(c.get("num_nextn_predict_layers", 0) or c.get("mtp_num_hidden_layers", 0) or 0),
                    vocab=int(c.get("vocab_size", 0) or cfg.get("vocab_size", 0) or 0), hidden=int(c.get("hidden_size", 0) or 0))
    types = c.get("layer_types")
    kv_layers = layers
    if isinstance(types, list) and types:
        kv_layers = sum(1 for t in types if "full" in str(t))
        sliding = sum(1 for t in types if "sliding" in str(t))
        if sliding and c.get("sliding_window"):
            info.window_layers, info.window = sliding, int(c["sliding_window"])
        if kv_layers < layers:
            info.notes.append(f"{kv_layers} of {layers} layers keep a full KV cache")
    elif int(c.get("full_attention_interval", 0) or 0) > 1:
        kv_layers = layers // int(c["full_attention_interval"])
    shared = int(c.get("num_kv_shared_layers", 0) or 0)
    if shared:
        kv_layers = max(1, kv_layers - shared * kv_layers // max(1, layers))
    info.kv_layers = kv_layers
    return info
