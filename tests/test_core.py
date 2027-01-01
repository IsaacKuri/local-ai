"""Settings shared by several processes, reloads, and the command line."""
import json

from localai_cli import updates
from localai_cli.idle import Settings
from localai_cli.modelsetup import apply_overrides


def test_a_stale_copy_does_not_undo_what_another_process_saved(home):
    Settings(idle_unload_minutes=15).save()
    ui, cli = Settings.load(), Settings.load()
    cli.lan_enabled, cli.guards = True, {"all": {"enforce": True}}
    cli.save()
    cli = Settings.load()
    cli.lan_enabled = False
    cli.patches_off = {"fake": ["big"]}
    cli.save()
    ui.last_preset = "fake-big"
    ui.save()
    s = Settings.load()
    assert (s.last_preset, s.lan_enabled, s.guards, s.patches_off) == ("fake-big", False, {"all": {"enforce": True}}, {"fake": ["big"]})
    assert ui.guards == s.guards                        # the UI sees them from then on
    ui.guards["all"]["stall_min"] = 5                   # changed in place counts as a change
    ui.save()
    assert Settings.load().guards == {"all": {"enforce": True, "stall_min": 5}}


def test_settings_of_one_run_survive_a_reload(served, ctx):
    eng, _, p = ctx.find_preset("fake-small")
    q, done = apply_overrides(ctx, eng, p, {"context": "8192"})
    assert done == {"CTX": "8192"}
    served.ctl.start_on_main(q)
    served.wait_phase("ready")
    assert served.mgr.unload()
    assert served.chat("hello")[0] == 200 and served.mgr.state.preset.env["CTX"] == "8192"
    served.mgr.state.edited = p                         # the profile was edited meanwhile: the new settings win
    assert served.mgr.unload()
    assert served.chat("hello")[0] == 200 and served.mgr.state.preset.env["CTX"] == "32768"


def test_engine_install_shows_the_changelog_first(ctx, monkeypatch, capsys):
    from localai_cli.engine_cli import run as cli
    rels = [updates.Release(tag=t, name=t, date="2026-01-01", body=f"notes of {t}", prerelease=False, url="") for t in ("v2", "v1")]
    monkeypatch.setattr(updates, "fetch_releases", lambda *a, **k: rels)
    assert cli(["engine", "install", "fake", "v2", "--json"]) == 3
    assert "notes of v2" in json.loads(capsys.readouterr().out)["changelog"]


def test_a_bad_set_is_an_error(ctx, capsys):
    import argparse
    from localai_cli.headless import run
    a = argparse.Namespace(gpu=None, preset="fake-small", engine=None, model=None, set=["CTX"], force=False, idle=None, quiet=True)
    assert run(a) == 2 and "expected KEY=VALUE" in capsys.readouterr().out
    a.preset = None
    assert run(a) == 2 and "--set needs --preset" in capsys.readouterr().out


def test_broken_releases_are_not_offered(eng, tmp_path, monkeypatch):
    from dataclasses import asdict, replace

    from localai_cli import updates
    monkeypatch.setattr(updates, "CACHE_DIR", tmp_path)
    (tmp_path / "releases").mkdir()
    rels = [updates.Release(tag=t, name=t, date="", prerelease=False, body="", url="") for t in ("v3", "v2", "v1")]
    (tmp_path / "releases/fake.json").write_text(json.dumps([asdict(r) for r in rels]))
    fake = replace(eng, github="a/b", broken={"intel": ["v2"]})
    offered = lambda vendor, installed=None: updates.fetch_releases(fake, vendor=vendor, installed=installed)
    tags = lambda rels: [r.tag for r in rels]
    assert tags(offered("intel")) == ["v3", "v1"]
    assert tags(offered("nvidia")) == tags(offered("")) == ["v3", "v2", "v1"]
    assert tags(updates.updates_available(offered("intel", "v2"), "v2")) == ["v3"]       # the way out of a broken one
