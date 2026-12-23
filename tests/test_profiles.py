"""Customizing profiles: your version replaces the curated one, is tagged, and can be undone."""
import json
import tomllib

import pytest

from localai_cli import profiles as pf
from localai_cli.config import Context


def get(ctx, pid="fake-small"):
    return ctx.find_preset(pid)[2]


def mine(home):
    f = home / "config/profiles/fake/test-card.toml"
    return tomllib.loads(f.read_text()).get("preset", []) if f.exists() else []


def test_customize_and_go_back(ctx, home):
    p = get(ctx)
    assert p.base is None and pf.save_fields(ctx, "fake-small", {**p.env, "CTX": "65536"}) == "fake-small"
    p = get(Context())
    assert p.origin == "custom" and p.context == 65536 and p.name == "Fake · 64K · Q0 · 2 slots"
    assert pf.changes(p) == ["CTX 32768 → 65536"]
    assert [x.id for _, _, x in ctx.presets()] == ["fake-small", "fake-big"]            # replaced, not added
    pf.save_fields(ctx, "fake-small", {**p.env, "CTX": "16384"})
    assert len(mine(home)) == 1 and get(ctx).base.context == 32768                      # still against the curated one
    assert pf.reset(ctx, "fake-small") is True and get(ctx).context == 32768 and mine(home) == []
    with pytest.raises(pf.ProfileError, match="nothing to undo"):
        pf.reset(ctx, "fake-small")


def test_measured_numbers_go_when_the_settings_change(ctx):
    big = get(ctx, "fake-big")
    pf.save_fields(ctx, "fake-big", big.env, "Renamed")
    assert get(ctx, "fake-big").vram_gib == 23.5 and get(ctx, "fake-big").variant == "Renamed"
    pf.save_fields(ctx, "fake-big", {**big.env, "CTX": "65536"})
    assert get(ctx, "fake-big").vram_gib == 0


def test_an_edited_ai_tuned_profile_says_so(ctx, home):
    pf.copy(ctx, "fake-small", "Tuned")
    f = home / "config/profiles/fake/test-card.toml"
    f.write_text(f.read_text().replace('model       = "fake-model"', 'model       = "fake-model"\ntuning = { by = "ai", agent = "x" }'))
    ctx.reload()
    p = get(ctx, "fake-small-tuned")
    assert p.ai_tuned and "edited" not in p.tuning
    pf.save_text(ctx, p.id, pf.snippet(ctx, p.id).replace('"32768"', '"65536"'))
    p = get(ctx, "fake-small-tuned")
    assert p.ai_tuned and p.tuning["edited"] and p.context == 65536


def test_the_text_starts_as_the_whole_profile(ctx):
    text = pf.snippet(ctx, "fake-small")
    d = tomllib.loads(text)["preset"][0]
    assert d == {"id": "fake-small", "name": "Small", "model": "fake-model", "env": {"CTX": "32768", "SLOTS": "2"}}
    assert "# Context (tokens)" in text
    head = "# a comment for the reader\n\n"
    assert pf.save_text(ctx, "fake-small", head + text.replace('"2"', '"4"') + "# my note\n") == "fake-small"
    assert get(ctx).slots == 4 and "# my note" in pf.snippet(ctx, "fake-small")         # your own text comes back


def test_another_id_makes_a_new_profile(ctx):
    assert pf.save_text(ctx, "fake-small", pf.snippet(ctx, "fake-small").replace('"fake-small"', '"mine"')) == "mine"
    assert get(ctx, "mine").base is None and get(ctx, "mine").origin == "custom" and get(ctx).origin == "default"
    assert pf.copy(ctx, "mine", "Long context") == "mine-long-context" and pf.copy(ctx, "mine", "Long context") == "mine-long-context-2"
    assert pf.reset(ctx, "mine") is False and ctx.find_preset("mine") is None and ctx.find_preset("mine-long-context")


@pytest.mark.parametrize("a,b,why", [
    ('"32768"', "32768 x", "Not valid TOML"), ("[[preset]]", "[preset]", "missing"), ('"fake-model"', '"nope"', "no model 'nope'"),
    ('"fake-small"', '"fake-big"', "already used"), ('"fake-small"', '"a b"', "id must be"), ('"32768"', "[1]", "one value per setting"),
    ("[preset.env]", "vram_gib = true\n[preset.env]", "must be a number"), ("[preset.env]", "[profile]", "exactly one")])
def test_what_cannot_work_is_not_saved(ctx, home, a, b, why):
    pf.copy(ctx, "fake-small", "Other")
    before = (home / "config/profiles/fake/test-card.toml").read_text()
    with pytest.raises(pf.ProfileError, match=why):
        pf.save_text(ctx, "fake-small", pf.snippet(ctx, "fake-small").replace(a, b))
    assert (home / "config/profiles/fake/test-card.toml").read_text() == before and get(ctx).origin == "default"


def test_an_error_elsewhere_in_the_file_is_not_made_worse(ctx, home):
    f = home / "config/profiles/fake/test-card.toml"
    f.parent.mkdir(parents=True)
    f.write_text("oops\n")
    with pytest.raises(pf.ProfileError, match="error elsewhere"):
        pf.save_fields(ctx, "fake-small", {"CTX": "4096"})
    assert f.read_text() == "oops\n"


def test_the_older_file_is_handled_too(ctx, home):
    f = home / "engines/fake/gpu-profiles/test-card/_custom.toml"
    f.write_text('[[preset]]\nid = \'fake-small\'\nmodel = "fake-model"\nenv = { CTX = "8192" }\n\n[[preset]]\nid = "keep"\nmodel = "fake-model"\n')
    ctx.reload()
    assert get(ctx).base and pf.changes(get(ctx))[0] == "CTX 32768 → 8192"
    pf.save_fields(ctx, "fake-small", {"CTX": "4096"})
    assert get(ctx).context == 4096 and "fake-small" not in f.read_text()
    pf.reset(ctx, "fake-small")
    assert get(ctx).context == 32768 and ctx.find_preset("keep")


def test_fields_left_alone_are_not_written(ctx, eng):
    eng.models["fake-model"].env_raw["SLOTS"] = "3"
    p = get(ctx)
    del p.env["SLOTS"]
    p.env["EXTRA"] = "--x"
    ps, v = pf.fields(ctx, eng, p)
    assert [x.env for x in ps] == [pf.NAME, "CTX", "SLOTS", "EXTRA"] and v["SLOTS"] == "3" and v[pf.NAME] == "Small"
    assert pf.env_of(ctx, eng, p, v) == {"CTX": "32768", "EXTRA": "--x"}
    assert pf.env_of(ctx, eng, p, {**v, "SLOTS": "5", "EXTRA": ""}) == {"CTX": "32768", "SLOTS": "5"}


def test_cli(ctx, capsys, monkeypatch, tmp_path):
    from localai_cli.setup_cli import run as cli
    assert cli(["profile", "set", "fake-small", "--set", "context=65536", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["changes"] == ["CTX 32768 → 65536"]
    assert cli(["profile", "list", "--json"]) == 0
    assert [r["kind"] for r in json.loads(capsys.readouterr().out)] == ["customized", "curated"]
    assert cli(["profile", "show", "fake-small"]) == 0
    (tmp_path / "x.toml").write_text(capsys.readouterr().out.replace("65536", "8192"))
    assert cli(["profile", "save", "fake-small", str(tmp_path / "x.toml")]) == 0
    assert get(Context()).context == 8192
    assert cli(["profile", "copy", "fake-small", "Second"]) == 0 and cli(["profile", "reset", "fake-small-second"]) == 0
    assert cli(["profile", "reset", "fake-small"]) == 0 and get(Context()).origin == "default"
    assert cli(["profile", "set", "nope"]) != 0 and cli(["profile", "set", "fake-small", "--set", "bogus=1"]) != 0
