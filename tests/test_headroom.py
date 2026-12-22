"""VRAM and RAM headroom: checked before a load, handed to the engine, enforced for RAM."""
import re
import time

import pytest

from localai_cli import headroom as hr
from localai_cli import sandbox
from localai_cli.guard import Safeguards, check_load
from localai_cli.idle import Settings
from localai_cli.server import ServerManager


def preset(ctx, pid):
    return ctx.find_preset(pid)[2]


def save(**kw):
    s = Settings.load()
    s.headroom = kw
    s.save()


def run(mgr, p):
    assert mgr.start(p) is None
    t0 = time.time()
    while mgr.state.phase == "starting" and time.time() - t0 < 30:
        mgr.poll()
        time.sleep(0.05)
    return mgr.state


def test_values_and_defaults():
    h = hr.Headroom.from_dict({"vram_gib": 2, "engines": {"fake": {"ram_gib": 3}, "x": {"vram_gib": "bad"}}})
    v = h.for_engine("fake")
    assert (v.vram, v.ram_gib) == (2, 3) and h.for_engine("other").ram_gib is None
    assert h.to_dict() == {"vram_gib": 2.0, "engines": {"fake": {"ram_gib": 3.0}}}
    assert hr.Values().vram == 1 and hr.ram_reserve(None, 50) == 6 and hr.ram_reserve(None, 16) == pytest.approx(3.2)
    assert hr.ram_limit(6, 49, 50) == 43 and hr.ram_limit(0, 49, 50) == 0 and hr.ram_limit(6, 5, 50) == hr.MIN_LIMIT_GIB


def test_vram_check_and_the_context_that_fits(ctx):
    small, big = preset(ctx, "fake-small"), preset(ctx, "fake-big")       # ~12 and 23.5 of 24 GiB
    assert hr.check(ctx, small, hr.Values(), None) is None
    a = hr.check(ctx, big, hr.Values(), None)
    assert "23.5 GiB" in a.text and a.context == 122880                   # 0.5 GiB less = 8K tokens of 64 KiB
    assert hr.check(ctx, big, hr.Values(vram_gib=0.0), None) is None      # headroom off
    assert "11.0 GiB is free" in hr.check(ctx, small, hr.Values(), 13).text


def test_safeguards_refuse_what_headroom_warns_about(ctx):
    big = preset(ctx, "fake-big")
    a = hr.check(ctx, big, hr.Values(), None)
    assert check_load(Safeguards(enabled=False), ctx, big, 1, 50, a) is None
    assert "120K would fit" in check_load(Safeguards(enabled=True, vram_max_pct=100), ctx, big, 1, 50, a)


def test_the_helper_gets_the_values(ctx, install):
    install("v1", test=False)
    mgr = ServerManager(ctx)
    try:
        assert run(mgr, preset(ctx, "fake-small")).phase == "ready"
        assert "IK_VRAM_RESERVE_MB" not in "".join(mgr.lines)             # automatic: the engine's own default
        mgr.stop()
        save(engines={"fake": {"vram_gib": 1.5}})
        run(mgr, preset(ctx, "fake-small"))
        assert re.search(r'"IK_VRAM_RESERVE_MB": "1536"', "".join(mgr.lines))
    finally:
        mgr.shutdown()


@pytest.mark.skipif(not sandbox.can_limit_memory(), reason="no systemd user session")
def test_the_ram_limit_stops_the_engine_only(ctx, install, monkeypatch):
    install("v1", test=False)
    monkeypatch.setattr(hr, "ram_limit", lambda *a: 0.25)
    monkeypatch.setenv("FAKE_EAT_MB", "600")
    mgr = ServerManager(ctx)
    try:
        st = run(mgr, preset(ctx, "fake-small"))
        assert st.phase == "crashed" and "RAM limit" in st.crash_text
    finally:
        mgr.shutdown()


def test_stale_vram_samples_are_ignored(ctx):
    class S:
        vram_bytes, updated = 20 * 2**30, time.time()
    mgr = ServerManager(ctx)
    mgr.sampler = S
    assert mgr.vram_in_use() == 20
    mgr.last_exit = time.time()                                           # still counts the engine that just ended
    assert mgr.vram_in_use() is None


def test_cli(ctx, capsys):
    from localai_cli.setup_cli import run as cli
    assert cli(["settings", "headroom", "--vram", "2", "--ram", "auto"]) == 0
    assert cli(["settings", "headroom", "--engine", "fake", "--vram", "off"]) == 0
    assert Settings.load().headroom == {"vram_gib": 2.0, "engines": {"fake": {"vram_gib": 0.0}}}
    assert cli(["settings", "reply-checks", "--stall", "5"]) == 0
    assert cli(["settings", "safeguards", "--on", "--vram-max", "90"]) == 0
    s = Settings.load()
    assert s.reply_checks["stall_min"] == 5 and s.safeguards["enabled"] and s.safeguards["vram_max_pct"] == 90
    assert cli(["settings", "headroom", "--vram", "99"]) != 0
