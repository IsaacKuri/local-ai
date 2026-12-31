"""Models an engine makes itself from downloaded originals: the download that includes a conversion, what counts as
done, the originals afterwards, and xe-serve's choice of what it can convert."""
import hashlib
import json
import struct
import sys

import pytest
from conftest import REPO

sys.path.insert(0, str(REPO / "engines/xe-serve/helpers"))
import lora  # noqa: E402
import repo as xe_repo  # noqa: E402

MODEL = {"id": "made", "name": "Made · 4 bit", "family": "Made", "quant": "4 bit", "env": {"MODEL": "{models}/made", "FROM": "{models}/orig"},
         "sources": [{"repo": "me/orig", "dest": "orig", "include": ["*"], "size_gib": 0.001, "temporary": True}],
         "convert": {"to": "made", "note": "Takes a while."}, "fit": {"file_gib": 0.001, "max_context": 8192}}
ORIGINAL = b"x" * (1 << 20)


@pytest.fixture
def made(home, monkeypatch):
    """(ctx, engine, model, download()) with a fake engine whose `prepare` makes models/made from models/orig."""
    toml, helper = home / "engines/fake/engine.toml", home / "engines/fake/helpers/engine.py"
    toml.write_text(toml.read_text() + '\n[setup]\nmodels = "manifests"\nrepos = true\nprepare = true\n')
    text = helper.read_text()
    helper.write_text(text.replace("# more commands of single tests go here\n", f"""elif cmd == "repo":
    print({json.dumps({"models": [MODEL]})!r})
elif cmd == "prepare":
    made, orig = Path(E["MODEL"]), Path(E["FROM"])
    if not (orig / "w").is_file():
        sys.exit(1)
    print("status layer 1 of 2", "progress 0.5 left 60", "layer 0 fine", sep="\\n")
    made.mkdir(parents=True, exist_ok=True)
    if (orig / "refuse").is_file():
        sys.exit(1)
    (made / "w.bin").write_bytes(b"weights\\n")
"""))
    from localai_cli import models, modelsetup, server
    from localai_cli.config import Context
    from localai_cli.jobs import Job
    monkeypatch.setattr(server, "running_engines", lambda ctx: [])
    sha = hashlib.sha256(ORIGINAL).hexdigest()
    monkeypatch.setattr(models, "_remote_files", lambda m: [("me/orig", "orig", "w", len(ORIGINAL), sha, "main") for _ in m.sources])
    ctx = Context()
    eng = ctx.engines["fake"]
    m = modelsetup.add(ctx, eng, modelsetup.repo_candidates(ctx, eng, "me/orig")[0], {}, source="test")
    (home / "models/orig").mkdir()
    (home / "models/orig/w").write_bytes(ORIGINAL)

    def download():
        job = Job(1, "fake", "download made", eng.log_dir / "models.log")
        return models.download(ctx, ctx.engines["fake"], m, job), job
    return ctx, ctx.engines["fake"], m, download


def test_the_manifest_says_what_is_made_from_what(made):
    _, _, m, _ = made
    assert (m.made, m.made_note, m.sources[0].temporary) == ("made", "Takes a while.", True)


def test_it_counts_as_there_only_once_it_is_made(made, home):
    from localai_cli import models
    ctx, eng, m, download = made
    md = home / "models"
    assert not models.status(m, md).present and not models.source_files(ctx, m)       # the originals are still needed
    (md / "orig/refuse").touch()
    assert "conversion failed" in download()[0]
    assert not models.status(m, md).present and not models.source_files(ctx, m)
    (md / "orig/refuse").unlink()
    err, job = download()
    assert err is None and models.status(m, md).present
    assert "layer 0 fine" in job.lines and not any("progress" in x for x in job.lines)


def test_the_originals_can_go_and_the_model_stays(made, home):
    from localai_cli import models
    ctx, eng, m, download = made
    md = home / "models"
    assert download()[0] is None
    assert models.delete_sources(ctx, eng, m) == len(ORIGINAL)
    assert not (md / "orig").exists() and models.status(m, md).present and not models.source_files(ctx, m)
    assert download()[0] is None and not (md / "orig").exists()                        # nothing to fetch again


def test_originals_another_model_needs_stay(made, home):
    from dataclasses import replace
    from localai_cli import models
    ctx, eng, m, download = made
    assert download()[0] is None
    other = replace(m, id="other", made="", sources=[replace(m.sources[0], temporary=False)], size_gib=0)
    eng.models["other"] = other
    assert not models.source_files(ctx, m) and models.delete_sources(ctx, eng, m) == 0
    assert (home / "models/orig/w").exists()


def test_verify_notices_a_damaged_conversion(made, home):
    from localai_cli import models
    from localai_cli.jobs import Job
    ctx, eng, m, download = made
    assert download()[0] is None
    verify = lambda: models.verify(ctx, eng, m, Job(2, "fake", "verify made", eng.log_dir / "models.log"))
    assert verify() is None
    (home / "models/made/w.bin").write_bytes(b"WEIGHTS\n")
    assert "problem" in verify() and not models.status(m, home / "models").present


def test_one_job_has_the_gpu(made, home):
    from localai_cli import gpulock
    from localai_cli.server import ServerManager
    ctx, _, _, download = made
    preset = ctx.find_preset("fake-small")[2]
    with gpulock.hold("converting something"):
        assert "converting something has the GPU" in download()[0]
        mgr = ServerManager(ctx)
        assert "converting something" in mgr.start(preset) and "converting something" in mgr.hopeless(preset)
    assert not gpulock.holder() and download()[0] is None


def test_a_running_engine_is_not_pushed_aside(made, monkeypatch):
    from localai_cli import server
    monkeypatch.setattr(server, "running_engines", lambda ctx: [{"engine": "fake", "port": 1, "pid": 1}])
    assert "is running" in made[3]()[0]


def test_progress_of_a_helper():
    from pathlib import Path
    from localai_cli.jobs import Job
    j = Job(1, "x", "download y", Path("/dev/null"), total_bytes=10, done_bytes=10)
    assert j.progress == 1
    assert not j.report("status layer 3 of 52") and j.stage == "layer 3 of 52" and j.progress is None
    assert j.report("progress 0.25 left 90") and (j.progress, j.eta) == (0.25, 90)
    assert not j.report("progress is slow") and not j.report("progress 7")


def test_the_command_line_offers_the_originals(made, capsys):
    from localai_cli.setup_cli import run as cli
    assert cli(["model", "download", "fake", "made"]) == 0
    assert "model originals fake made --delete" in capsys.readouterr().out
    assert cli(["model", "originals", "fake", "made", "--delete", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"model": "made", "originals_bytes": 0, "freed_bytes": len(ORIGINAL)}


# ------------------------------------------------------- xe-serve: what it converts --
def _weights(names):
    head = json.dumps({n: {"dtype": "BF16", "shape": s, "data_offsets": [0, 0]} for n, s in names.items()}).encode()
    return struct.pack("<Q", len(head)) + head


def _lora(part):
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    names = [f"{part}.weight.lora_{x}" for x in "ab"]
    return b"GGUF" + struct.pack("<IQQ", 3, len(names), 0) + b"".join(text(n) + struct.pack("<IQQIQ", 2, 1, 8, 1, 0) for n in names)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/xe_check_hf_quant.py").write_text("def inspect_target(repo, revision):\n    return {'quant': {}, 'weight_stats': {}}\n")
    orig = {"config.json": b'{"model_type": "muse_glimmer"}', "model.safetensors": _weights({
        "model.language_model.layers.0.mlp.up_proj.weight": [4096, 4096], "lm_head.weight": [4096, 1024],
        "model.language_model.embed_tokens.weight": [4096, 1024], "model.vision_tower.x.weight": [1024, 1024]})}

    def go(files, base="me/orig"):
        repos = {"me/orig": orig, "me/edited": files}

        def api(path):
            rid = "/".join(path.split("/")[:2])
            if "/tree/" in path:
                return [{"type": "file", "path": p, "size": len(v)} for p, v in repos[rid].items()]
            return {"cardData": {"base_model": [base] if rid == "me/edited" else None}}
        monkeypatch.setattr(xe_repo, "api", api)
        def fetch(url, first=None, last=0):
            raw = repos["/".join(url.split("/")[3:5])][url.split("/resolve/main/")[1]]
            return raw if first is None else raw[first:last + 1]
        monkeypatch.setattr(xe_repo, "fetch", fetch)
        return xe_repo.look("me/edited", "main", tmp_path)["models"]
    go.orig = orig
    return go


def test_16_bit_weights_are_converted_here(hub):
    four, five, three = hub(hub.orig)
    assert [m["quant"] for m in (four, five, three)] == ["EXL3 4 bpw", "EXL3 5 bpw", "EXL3 3 bpw"]
    assert four["sources"][0]["temporary"] and "CONVERT_LORA" not in four["env"]
    assert four["env"]["MODEL_DIR"] == "{models}/" + four["convert"]["to"] and len({m["convert"]["to"] for m in (four, five, three)}) == 3
    want = (2 * (4096 * 1024 + 1024 * 1024) + 4096 * 1024 * 6 / 8 + 4096 * 4096 / 2) / 2**30
    assert abs(four["fit"]["file_gib"] - want) < 0.011


def test_a_lora_is_added_to_the_original_first(hub):
    m = hub({"x-LoRA.gguf": _lora("blk.3.ffn_down"), "x-Q8_0.gguf": b"big", "mmproj-x-Q8_0.gguf": b"no"})[0]
    assert [s["repo"] for s in m["sources"]] == ["me/orig", "me/edited"] and m["sources"][1]["include"] == ["x-LoRA.gguf"]
    assert m["env"]["CONVERT_FROM"] == "{models}/orig" and m["env"]["CONVERT_STRENGTH_FROM"].endswith("/x-Q8_0.gguf")
    assert "mmproj" not in m["env"]["CONVERT_STRENGTH_FROM"]


def test_muse_30b_comes_with_its_drafter(hub):
    small = hub(hub.orig)[0]
    assert "DFLASH" not in small["env"] and len(small["sources"]) == 1                # another size: the drafter doesn't fit it
    config = json.dumps({"model_type": "muse_glimmer", "text_config": {"hidden_size": 6656, "num_hidden_layers": 52}}).encode()
    m = hub(hub.orig | {"config.json": config})[0]
    assert m["env"]["DFLASH"] == "{models}/" + m["sources"][-1]["dest"] and not m["sources"][-1].get("temporary")
    assert m["fit"]["file_gib"] > small["fit"]["file_gib"] + 1


def test_the_image_part_gets_metas_bits():
    layer = "model.vision_tower.layers.7."
    assert [lora.vision_bits(layer + n, [1536, 1536]) for n in ("attn.q_proj.weight", "attn.v_proj.weight", "mlp.fc2.weight")] == [4, 8, 8]
    assert not lora.vision_bits(layer + "attn.q_proj.bias", [1536]) and not lora.vision_bits("model.vision_adapter.fc1.weight", [4096, 6144])
    assert not lora.vision_bits("model.language_model.layers.7.mlp.up_proj.weight", [19968, 6656])


def test_a_lora_that_changes_other_parts_is_refused(hub):
    with pytest.raises(lora.Unsupported, match="can't add"):
        hub({"x-lora.gguf": _lora("blk.3.ffn_down_exps")})


def test_names_of_dense_layers():
    assert lora.dense_name("blk.12.attn_output.weight") == "layers.12.self_attn.o_proj.weight"
    assert lora.dense_name("token_embd.weight") == "embed_tokens.weight" and not lora.dense_name("blk.1.attn_norm.weight")
