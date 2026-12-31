"""VRAM and RAM headroom: checked before a load, handed to the engine, enforced for RAM."""
import re
import time

import pytest

from localai_cli import headroom as hr
from localai_cli import sandbox
from localai_cli import safeguards as sg
from localai_cli.idle import Settings
from localai_cli.server import ServerManager


def preset(ctx, pid):
    return ctx.find_preset(pid)[2]


def save(scope, **kw):
    s = Settings.load()
    sg.save(s, scope, kw)
    s.save()


def run(mgr, p):
    assert mgr.start(p) is None
    t0 = time.time()
    while mgr.state.phase == "starting" and time.time() - t0 < 30:
        mgr.poll()
        time.sleep(0.05)
    return mgr.state


def test_values_and_defaults():
    s = Settings(guards={"all": {"vram_free_gib": 2}, "engines": {"fake": {"ram_free_gib": 3}, "x": {"vram_free_gib": "bad"}}})
    v = sg.limits(s, engine="fake").room
    assert (v.vram, v.ram_gib) == (2, 3) and sg.limits(s, engine="x").room == hr.Values(2, None)
    assert hr.Values().vram == 1 and hr.ram_reserve(None, 50) == 6 and hr.ram_reserve(None, 16) == pytest.approx(3.2)
    assert hr.ram_limit(6, 49, 50) == 43 and hr.ram_limit(0, 49, 50) == 0 and hr.ram_limit(6, 5, 50) == hr.MIN_LIMIT_GIB


def test_vram_check_and_the_context_that_fits(ctx):
    small, big = preset(ctx, "fake-small"), preset(ctx, "fake-big")       # ~12 and 23.5 of 24 GiB
    assert hr.check(ctx, small, hr.Values(), None) is None
    a = hr.check(ctx, big, hr.Values(), None)
    assert "23.5 GiB" in a.text and a.context == 122880                   # 0.5 GiB less = 8K tokens of 64 KiB
    assert hr.check(ctx, big, hr.Values(vram_gib=0.0), None) is None      # headroom off
    assert "11.0 GiB is free" in hr.check(ctx, small, hr.Values(), 13).text


def test_enforced_limits_refuse_what_is_only_asked_otherwise(ctx):
    a = hr.check(ctx, preset(ctx, "fake-big"), hr.Values(), None)
    assert sg.refusal(sg.Limits(), a) is None and sg.refusal(sg.Limits(enforce=True), None) is None
    assert "120K would fit" in sg.refusal(sg.Limits(enforce=True), a)


@pytest.mark.parametrize("room,trips", [(hr.Values(2, 0), "VRAM"), (hr.Values(0, 8), "RAM"), (hr.Values(0, 0), None)])
def test_each_limit_can_be_off_on_its_own(ctx, room, trips):
    """0.5 GiB of VRAM and 2 GiB of RAM are left."""
    w, lim = sg.Watchdog(), sg.Limits(room, True, 2)
    got = [w.feed(lim, 48, 50, 23.5, 24) for _ in range(4)]
    assert got[0] is None and got[2] is None and got[3] is None          # after 2 s, once
    assert (trips in got[1] if trips else got[1] is None)
    assert w.feed(sg.Limits(room, False, 2), 48, 50, 23.5, 24) is None
    assert hr.check(ctx, preset(ctx, "fake-big"), hr.Values(0, 0), 20, 0.5, 50) is None


def test_a_model_may_use_what_the_engine_left_free():
    """An engine that fills the card leaves the amount itself; other programs taking a little is no emergency."""
    w = sg.Watchdog()
    assert all(w.feed(sg.Limits(hr.Values(1, 0), True, 1), 0, 50, used, 24) is None for used in (23.0, 23.2, 23.4))
    assert "0.4 GiB of VRAM left" in w.feed(sg.Limits(hr.Values(1, 0), True, 1), 0, 50, 23.6, 24)


def test_the_helper_gets_the_values(ctx, install):
    install("v1", test=False)
    mgr = ServerManager(ctx)
    try:
        assert run(mgr, preset(ctx, "fake-small")).phase == "ready"
        assert "IK_VRAM_RESERVE_MB" not in "".join(mgr.lines)             # automatic: the engine's own default
        mgr.stop()
        save("fake", vram_free_gib=1.5)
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


class Others:
    """A GPU sampler: what other programs hold."""
    available, gib = True, 0
    vram_bytes = property(lambda self: self.gib * 2**30)
    updated = property(lambda self: time.time())


def test_a_load_right_after_another_waits_for_the_vram_reading(served):
    save("", enforce=True)
    served.mgr.sampler = Others()
    assert served.chat("hello")[0] == 200
    served.mgr.stop()
    served.mgr.sampler.gib = 13
    code, text = served.chat("hello")
    assert code == 503 and "11.0 GiB is free" in text
    served.mgr.sampler.available = False                                  # no counters: no waiting
    assert not served.mgr.vram_pending(preset(served.ctx, "fake-small"))


def test_a_profile_that_ran_short_is_blocked_until_its_limits_change(served):
    """Wherever they are changed: here in the settings file, as the command line does."""
    p = preset(served.ctx, "fake-small")
    save("", enforce=True, vram_free_gib=4, sustain_s=5)
    assert served.chat("hello")[0] == 200
    assert "of VRAM left" in [served.mgr.check_memory(0, 50, 23, 24) for _ in range(5)][-1]
    served.mgr.unload()
    code, text = served.chat("hello")
    assert code == 503 and "ran short" in text
    save("other-engine", vram_free_gib=2)
    assert "ran short" in served.mgr.refusal(p)
    save("", enforce=True, vram_free_gib=1)
    assert served.mgr.refusal(p) is None and served.chat("hello")[0] == 200


def test_cli(ctx, capsys):
    from localai_cli.setup_cli import run as cli
    assert cli(["settings", "safeguards", "--keep-vram", "2", "--keep-ram", "off", "--enforce", "on", "--stall", "5"]) == 0
    assert cli(["settings", "safeguards", "--engine", "fake", "--keep-vram", "auto"]) == 0
    g = {"all": {"vram_free_gib": 2.0, "ram_free_gib": 0, "enforce": True, "stall_min": 5}, "engines": {"fake": {"vram_free_gib": "auto"}}}
    assert Settings.load().guards == g
    assert cli(["settings", "safeguards", "--keep-vram", "99"]) != 0 and cli(["settings", "safeguards", "--clear"]) != 0
    assert cli(["settings", "safeguards", "--engine", "fake", "--clear"]) == 0
    assert cli(["settings", "safeguards", "--stall", "10", "--keep-ram", "auto"]) == 0           # defaults aren't stored
    assert Settings.load().guards == {"all": {"vram_free_gib": 2.0, "enforce": True}, "engines": {}}


def test_the_older_commands_still_work(ctx):
    from localai_cli.setup_cli import run as cli
    assert cli(["settings", "headroom", "--vram", "2", "--ram", "auto"]) == 0
    assert cli(["settings", "headroom", "--engine", "fake", "--vram", "off"]) == 0
    assert cli(["settings", "reply-checks", "--noise", "off", "--stall", "5"]) == 0
    assert Settings.load().guards == {"all": {"vram_free_gib": 2.0, "noise": False, "stall_min": 5}, "engines": {"fake": {"vram_free_gib": 0}}}
    assert cli(["settings", "headroom", "--engine", "fake", "--vram", "auto"]) == 0              # = as for all engines
    assert cli(["settings", "safeguards", "--on", "--vram-max", "90"]) == 0
    s = Settings.load()
    assert sg.own(s, "")["enforce"] and sg.own(s, "")["vram_free_gib"] == 2.4 and not sg.own(s, "fake")


def test_settings_of_beta_3_are_taken_over(home, monkeypatch):
    import json
    monkeypatch.setattr(hr, "mem_gib", lambda: (45.0, 50.0))
    monkeypatch.setattr("localai_cli.idle.mem_gib", lambda: (45.0, 50.0))
    f = home / "config/settings.json"
    old = {"safeguards": {"enabled": True, "vram_max_pct": 95, "ram_max_pct": 90, "sustain_s": 10},
           "headroom": {"vram_gib": 1.0, "engines": {"fake": {"vram_gib": 0.5, "ram_gib": 8}}}, "reply_checks": {"stall_min": 20, "noise": True}}
    f.write_text(json.dumps(old))
    s = Settings.load()                                 # 95 % of 24 GiB = 1.2 free; 90 % of 50 = 5, less than automatic
    assert s.guards == {"all": {"vram_free_gib": 1.2, "enforce": True, "sustain_s": 10, "stall_min": 20},
                        "engines": {"fake": {"vram_free_gib": 1.2, "ram_free_gib": 8}}}
    s.save()
    data = json.loads(f.read_text())
    assert {k: data[k] for k in old} == old             # still there for a rollback to beta.3
    sg.save(s, "", {})
    s.save()
    assert sg.own(Settings.load(), "") == {}            # and never read again
    f.write_text(json.dumps({"safeguards": {"enabled": False, "vram_max_pct": 80}, "headroom": {"ram_gib": 0}}))
    assert Settings.load().guards == {"all": {"ram_free_gib": 0}}
    f.write_text("{}")
    assert Settings.load().guards == {}
