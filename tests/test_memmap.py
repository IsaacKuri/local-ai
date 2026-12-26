"""The memory map: sizes from the files' headers, and what the profile's settings move out of VRAM."""
import io
import json
import struct
from dataclasses import replace

import pytest
from localai_cli import memmap, modelinfo

MB = 2**20


def safetensors(path, tensors):
    """A file with only a header: the sizes are read, never the data."""
    head, at = {}, 0
    for name, size in tensors.items():
        head[name] = {"dtype": "U8", "shape": [size], "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


@pytest.fixture
def profile(ctx, home):
    """A mixture-of-experts model of 4 layers with images and a drafter, 400 MB of experts per layer."""
    e = ctx.engines["fake"]
    p = next(x for eng, _, x in ctx.presets() if eng.id == "fake" and x.id == "fake-small")
    m, d = e.models[p.model], home / "models/fake-model"
    m.paths_raw = ["{models}/fake-model"]
    (d / "model.bin").unlink()
    (d / "drafter").mkdir()
    layers = {f"model.layers.{i}.{k}": n * MB for i in range(4) for k, n in (("self_attn.q.weight", 100), ("mlp.experts.0.w", 400))}
    safetensors(d / "model.safetensors", {"model.embed_tokens.weight": 300 * MB, "lm_head.weight": 200 * MB, "vision_tower.x": 150 * MB,
                                          "model.lookup.weight": 1000 * MB, **layers})
    safetensors(d / "drafter/model.safetensors", {"layers.0.q": 80 * MB})
    e.host_tensors, e.expert_host_env, e.cpu_offload = "lookup", "HOST_GB", "CPU_LAYERS"
    return ctx, e, p


def sizes(m, place):
    return {x.kind: round(x.gib * 1024) for x in m.parts if x.place == place and x.kind != "work"}


def test_parts_and_layers(profile):
    m = memmap.build(*profile)
    assert m.from_files and not m.measured and len(m.layers) == 4
    in_vram = sizes(m, "vram")
    assert (in_vram["layers"], in_vram["experts"], in_vram["tables"], in_vram["drafter"]) == (400, 1600, 500, 80)
    assert in_vram["context"] == 2048                                   # 32K tokens x 64 KiB
    assert sizes(m, "ram")["lookup"] == 1000
    assert m.total("vram") == pytest.approx(m.vram_gib, abs=0.01)       # the parts add up to the app's own number
    assert "Lookup table" in memmap.render(m).plain
    json.dumps(m.dict())


def test_settings_move_experts(profile):
    ctx, e, p = profile
    half = memmap.build(ctx, e, replace(p, env={**p.env, "HOST_GB": "0.78125"}))          # 800 of 1600 MB
    assert sizes(half, "vram")["experts"] == sizes(half, "ram")["experts"] == 800
    assert {round(x.vram_gib * 1024) for x in half.layers} == {300}
    first = memmap.build(ctx, e, replace(p, env={**p.env, "CPU_LAYERS": "1"}))
    assert [round(x.vram_gib * 1024) for x in first.layers] == [100, 500, 500, 500]


def test_context_lengths(profile):
    m = memmap.build(*profile, 131072)
    assert m.context == 131072 and sizes(m, "vram")["context"] == 8192
    rows = {c.context: c for c in m.contexts}
    assert max(rows) == 131072                                          # the model's own maximum
    assert rows[131072].vram_gib - rows[32768].vram_gib == pytest.approx(6)
    assert rows[32768].fits == "yes"


def test_measured_total_wins(ctx):
    e, _, p = next(x for x in ctx.presets() if x[2].id == "fake-big")
    m = memmap.build(ctx, e, p)
    assert m.measured and m.vram_gib == 23.5 and m.contexts[-1].fits == "tight"


def test_without_files(profile, home):
    for f in (home / "models/fake-model").rglob("*.safetensors"):
        f.unlink()
    m = memmap.build(*profile)
    assert not m.from_files and m.vram_gib and m.notes
    memmap.render(m)


def test_gguf_tensor_sizes():
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    info = lambda name, at: s(name) + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", at)
    raw = b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + s("general.alignment") + struct.pack("<II", 4, 64) + info("a", 0) + info("b", 128)
    start = -(-len(raw) // 64) * 64
    assert modelinfo.gguf_tensors(io.BytesIO(raw), start + 200) == {"a": 128, "b": 72}
