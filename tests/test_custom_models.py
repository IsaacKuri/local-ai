"""Models from Hugging Face repositories for engines that don't run every format: what the engine's helper
says about a repository, the setup steps built on it, and xe-serve's LoRA conversion."""
import array
import asyncio
import hashlib
import json
import random
import struct
import sys
import time

import pytest
from conftest import REPO

sys.path.insert(0, str(REPO / "engines/xe-serve/helpers"))
import lora  # noqa: E402
import repo as xe_repo  # noqa: E402


# ------------------------------------------------------------ xe-serve: LoRAs --
def _mul(a, b):
    return [[sum(x * y for x, y in zip(r, c)) for c in zip(*b)] for r in a]


def _flat(m):
    return array.array("f", (x for r in m for x in r))


def _edit(n=4, hidden=8, inner=6, same=True):
    """A LoRA that makes one edit U S U' in n experts and the shared one, with the weights it was made for."""
    rnd = random.Random(1)
    mat = lambda r, c: [[rnd.gauss(0, 1) for _ in range(c)] for _ in range(r)]
    u = lora.basis(mat(2, hidden))
    ut, s = [list(c) for c in zip(*u)], [[-1.0, 0.1], [0.2, -0.7]]
    w, shared = [mat(hidden, inner) for _ in range(n)], mat(hidden, inner)
    b = [ut] * n
    if not same:
        b = [*b[:-1], mat(hidden, 2)]
    a = [_mul(s, _mul(u, x)) for x in w]
    experts = {"a": ([n, 2, inner], array.array("f", (v for x in a for v in _flat(x)))),
               "b": ([n, hidden, 2], array.array("f", (v for x in b for v in _flat(x))))}

    class Base:
        def matrix(self, name, expert=None):
            return [hidden, inner], _flat(shared if expert is None else w[expert])
    return experts, {"a": ([2, inner], _flat(_mul(s, _mul(u, shared)))), "b": ([hidden, 2], _flat(ut))}, Base(), _mul(ut, _mul(s, u))


def test_one_edit_of_the_sum_replaces_the_same_edit_in_every_expert(monkeypatch):
    monkeypatch.setattr(lora, "CHECKED", (0, 3))
    experts, shared, base, want = _edit()
    u, su, worst = lora.moe_output_edit(0, experts, shared, base)
    got = _mul([list(c) for c in zip(*u)], su)
    assert worst < 1e-4 and max(abs(x - y) for p, q in zip(want, got) for x, y in zip(p, q)) < 1e-4


def test_a_lora_that_edits_experts_differently_is_refused(monkeypatch):
    monkeypatch.setattr(lora, "CHECKED", (0,))
    with pytest.raises(lora.Unsupported, match="edited differently"):
        lora.moe_output_edit(0, *_edit(same=False)[:3])


def test_value_heads_return_to_the_original_order():
    original = array.array("f", range(16 * 2 * 4))                       # 16 groups of 2 heads, 4 wide
    stored = array.array("f", (original[(g * 2 + k) * 4 + i] for k in range(2) for g in range(16) for i in range(4)))
    assert lora.heads_as_original(stored, [1, len(stored)], width=4) == original


# ------------------------------------------------------ xe-serve: repositories --
def _gguf(arch="qwen4exp", part="ffn_down_exps"):
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    meta = {"general.type": "adapter", "adapter.type": "lora", "general.architecture": arch}
    names = [f"blk.3.{part}.weight.lora_{x}" for x in "ab"]
    return (b"GGUF" + struct.pack("<IQQ", 3, len(names), len(meta) + 1)
            + b"".join(text(k) + struct.pack("<I", 8) + text(v) for k, v in meta.items())
            + text("adapter.lora.alpha") + struct.pack("<If", 6, 2.0)
            + b"".join(text(n) + struct.pack("<IQQIQ", 2, 2, 8, 1, 0) for n in names))


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """hub({path: content or size}, branches) -> what the helper says about such a repository."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/xe_check_hf_quant.py").write_text(
        "def inspect_target(repo, revision):\n"
        "    return {'quant': {'quant_method': 'exl3', 'bits': 4.0}, 'compatibility': {'errors': []},\n"
        "            'weight_stats': {'mul1_entries': 9, 'has_mtp': True}}\n")

    def go(files, branches=None):
        size = lambda v: v if isinstance(v, int) else len(v)

        def api(path):
            if path.endswith("/refs"):
                return {"branches": [{"name": n} for n in branches or {}]}
            if "/tree/" in path:
                rev = path.split("/tree/")[1].split("?")[0]
                return [{"type": "file", "path": p, "size": size(v)} for p, v in (branches or {}).get(rev, files).items()]
            return {"cardData": {"license": "mit"}}
        monkeypatch.setattr(xe_repo, "api", api)
        monkeypatch.setattr(xe_repo, "fetch", lambda url, first=None, last=0: files[url.split("/resolve/main/")[1]])
        return xe_repo.look("me/Some-Model-GGUF", "main", tmp_path)
    return go


def test_a_gguf_repository_runs_through_its_lora(hub):
    m, = hub({"big-Q4.gguf": 20 << 30, "x-LoRA.gguf": _gguf()})["models"]
    assert m["quant"] == "XeBit4.3+LoRA" and "can't read the repository's GGUF weights" in m["notes"][0]
    assert m["env"]["LORA"].endswith("/x-LoRA.gguf") and "lora" in m["features"]
    lora_files = m["sources"][1]["include"]                 # the converted files are the model's too
    assert lora_files[0] == "x-LoRA.gguf" and m["env"]["LORA_DIR"].endswith("/" + lora_files[1].removesuffix("/*"))


def test_qwen4_exl3_weights_use_the_separate_drafter(hub):
    m, = hub({"config.json": b'{"model_type": "qwen4_moe"}', "model.safetensors": 15 << 30})["models"]
    drafter = m["env"]["EXTRA_ARGS"].split("/")[-1]
    assert m["quant"] == "EXL3 4 bpw" and any(s["include"] == [drafter] for s in m["sources"])


def test_several_loras_have_ids_of_their_own(hub):
    got = hub({"main-lora.gguf": _gguf(), "other-lora.gguf": _gguf(), "trial-7/a-lora.gguf": _gguf()})["models"]
    assert [m["quant"].split("LoRA-")[1] for m in got] == ["main-lora", "other-lora", "trial-7"]
    assert len({m["id"] for m in got}) == 3


@pytest.mark.parametrize("files, why", [
    ({"big-Q4.gguf": 20 << 30}, "GGUF files, which xe-serve can't read"),
    ({"x-lora.gguf": _gguf(arch="llama")}, "Qwen4-35B-A3B only"),
    ({"x-lora.gguf": _gguf(part="token_embd")}, "can't be converted"),
    ({"README.md": 10}, "no model weights"),
    ({"config.json": b'{"model_type": "bert"}', "model.safetensors": 1 << 30}, "architecture"),
])
def test_what_cannot_run_says_why(hub, files, why):
    with pytest.raises(lora.Unsupported, match=why):
        hub(files)


def test_sizes_on_branches_are_listed(hub):
    got = hub({"README.md": 10}, {"main": {"README.md": 10}, "4bpw": {"model.safetensors": 8 << 30}})
    assert got == {"branches": [{"name": "4bpw", "size_gib": 8.0}]}


# ------------------------------------------------------------- the setup steps --
MODEL = {"id": "tiny", "name": "Tiny · Q4", "family": "Tiny", "quant": "Q4", "notes": ["a note"], "env": {"MODEL": "{models}/tiny"},
         "sources": [{"repo": "me/tiny", "dest": "tiny", "include": ["*"], "size_gib": 0.001}],
         "fit": {"file_gib": 0.001, "max_context": 8192}}


@pytest.fixture
def custom(home, monkeypatch):
    """The fake engine, reading repositories: me/tiny runs, me/sizes has branches, everything else is refused."""
    toml, helper = home / "engines/fake/engine.toml", home / "engines/fake/helpers/engine.sh"
    toml.write_text(toml.read_text() + '\n[setup]\nmodels = "manifests"\nrepos = true\nsearch = ["exl3", ""]\nprepare = true\n')
    says = {"me/tiny main": {"models": [MODEL]}, "me/sizes main": {"branches": [{"name": "4bpw", "size_gib": 8.0}]},
            "me/sizes 4bpw": {"models": [MODEL]}}
    cases = "".join(f"'{k}') echo '{json.dumps(v)}' ;; " for k, v in says.items())
    text = helper.read_text()
    assert "  *) exit 1 ;;" in text
    helper.write_text(text.replace("  *) exit 1 ;;", f"  repo) case \"$2 $3\" in {cases} *) echo '{{\"error\": \"wrong format\"}}' ;; esac ;;\n"
                                   "  prepare) [[ ! -f \"$MODEL/refuse\" ]] || exit 1; touch \"$MODEL/prepared\" ;;\n  *) exit 1 ;;"))
    from localai_cli import modelsetup
    from localai_cli.config import Context
    monkeypatch.setattr(modelsetup, "check_sources", lambda c, picks=None, eng=None: (c, modelsetup.SourceCheck()))
    return Context()


def test_repo_ids_and_links():
    from localai_cli.hf import repo_id
    assert repo_id("me/tiny") == repo_id("https://huggingface.co/me/tiny/tree/main") == repo_id("hf.co/me/tiny/") == "me/tiny"
    assert repo_id("gemma 4") == repo_id("gemma") == ""


def test_candidates_branches_and_refusals(custom):
    from localai_cli import modelsetup as ms
    eng = custom.engines["fake"]
    c, = ms.repo_candidates(custom, eng, "me/tiny")
    assert (c.id, c.origin, c.notes) == ("tiny", "huggingface", ["a note"])
    with pytest.raises(ms.PickBranch, match="4bpw"):
        ms.repo_candidates(custom, eng, "me/sizes")
    assert ms.repo_candidates(custom, eng, "me/sizes", "4bpw")
    with pytest.raises(ValueError, match="wrong format"):
        ms.repo_candidates(custom, eng, "me/other")


def test_add_from_the_command_line(custom, home, capsys):
    from localai_cli.setup_cli import run as cli
    assert cli(["model", "add", "fake", "https://huggingface.co/me/tiny", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "tiny"
    assert 'MODEL = "{models}/tiny"' in (home / "config/models/fake/tiny.toml").read_text()
    assert cli(["model", "add", "fake", "me/other", "--json"]) == 1
    assert "wrong format" in "".join(capsys.readouterr())


@pytest.mark.parametrize("refuse", [False, True])
def test_a_download_is_prepared_before_it_counts_as_done(custom, home, monkeypatch, refuse):
    from localai_cli import models
    from localai_cli import modelsetup as ms
    from localai_cli.jobs import Job
    eng = custom.engines["fake"]
    m = ms.add(custom, eng, ms.repo_candidates(custom, eng, "me/tiny")[0], {}, source="test")
    sha = hashlib.sha256(b"x" * (1 << 20)).hexdigest()
    monkeypatch.setattr(models, "_remote_files", lambda m: [("me/tiny", "tiny", "w", 1 << 20, sha, "main")])
    d = home / "models/tiny"
    d.mkdir()
    (d / "w").write_bytes(b"x" * (1 << 20))
    if refuse:
        (d / "refuse").touch()
    eng = custom.engines["fake"]
    err = models.download(custom, eng, m, Job(1, "fake", "download tiny", eng.log_dir / "models.log"))
    assert ("preparing the files failed" in err) if refuse else err is None
    assert (d / "prepared").exists() is not refuse
    assert (d / ".ik-local-ai-tiny.json").exists() is not refuse


def test_the_wizard(custom):
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import ConfirmScreen, InputScreen, PickScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20, (type(app.screen).__name__, getattr(app.screen, "title_text", ""))
                    await pilot.pause(0.1)

            async def search(text):
                app.setup_search(eng)
                await until(lambda: isinstance(app.screen, InputScreen) and app.screen.query("#input-line"))
                app.screen.query_one("#input-line").value = text
                await pilot.press("enter")

            def showing(title):
                return isinstance(app.screen, PickScreen) and title in app.screen.title_text and app.screen.query("#pick-list")
            await until(lambda: isinstance(app.screen, MainScreen))
            eng = app.ctx.engines["fake"]
            await search("me/other")
            await until(lambda: isinstance(app.screen, ConfirmScreen))          # why it can't run
            await pilot.press("escape")
            await until(lambda: isinstance(app.screen, MainScreen))
            await search("https://huggingface.co/me/sizes")
            await until(lambda: showing("size (branch)"))
            await pilot.press("enter")
            await until(lambda: showing("3. Quantization"))
            assert "tiny" in [i for i, _, _ in app.screen.items]
    asyncio.run(go())
