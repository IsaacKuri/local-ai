"""A damaged model is found and replaced, replies are recorded for the UI, and models can have their own safeguards."""
import json
import time

import pytest

from localai_cli import replies, selftest
from localai_cli import safeguards as sg
from localai_cli.idle import Settings

GIB = 1 << 30


@pytest.fixture(autouse=True)
def self_test_on(home):
    s = Settings.load()
    sg.save(s, "", {"selftest": True})
    s.save()


def self_tests(served):
    return sum(r.path == "self-test" for r in served.router.tape.list())


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/api/chat"])
def test_a_damaged_model_never_answers_the_next_request(served, path):
    shared = [GIB]
    served.router.shared = lambda: shared[0]
    assert "three" in served.chat("hello", path=path)[1] and self_tests(served) == 1
    served.chat("damage")
    first = served.mgr.state.pid
    shared[0] += GIB                                              # Windows moved something out of VRAM
    code, text = served.chat("hello", path=path)
    assert code == 200 and "three" in text and "9999" not in text
    assert served.mgr.state.pid != first and served.router.recoveries == 1
    assert "damaged" in served.router.last_error


def test_off_by_default(served):
    """Nothing is asked, but a reply that looks like garbage is still marked in Live output."""
    s = Settings.load()
    sg.save(s, "", {})
    s.save()
    served.chat("hello")
    served.chat("damage")
    assert "9999" in served.chat("hello")[1] and served.router.tape.list()[-1].odd
    assert self_tests(served) == 0 and served.router.recoveries == 0


def test_no_reason_no_test(served):
    served.router.shared = lambda: GIB
    for _ in range(5):
        served.chat("hello")
    assert self_tests(served) == 1


def test_a_healthy_model_survives_moved_memory(served):
    shared = [GIB]
    served.router.shared = lambda: shared[0]
    served.chat("hello")
    first = served.mgr.state.pid
    for _ in range(3):
        shared[0] += GIB
        assert "three" in served.chat("hello")[1]
    shared[0] = 0                                                 # and falling is no reason
    served.chat("hello")
    assert self_tests(served) == 4 and served.mgr.state.pid == first


def test_garbage_is_tested_before_the_next_request(served):
    """Without GPU counters (native Linux) the text is the only sign."""
    served.chat("hello")
    served.chat("damage")
    assert "9999" in served.chat("hello")[1]
    assert served.router.tape.list()[-1].odd
    assert "three" in served.chat("hello")[1] and served.router.recoveries == 1


def test_garbage_after_memory_moved_is_stopped_at_once(served, monkeypatch):
    shared = [GIB]
    served.router.shared = lambda: shared[0]
    served.chat("hello")
    served.chat("damage")
    shared[0] += GIB
    monkeypatch.setattr(served.router, "_intact", lambda e: _true())     # as if it broke while this reply ran
    code, text = served.chat("hello")
    assert "damaged" in text and "[DONE]" not in text


async def _true():
    return True


def test_a_passing_peak_is_remembered(served):
    shared = [GIB]
    served.router.shared = lambda: shared[0]
    served.chat("hello")
    served.chat("damage")
    shared[0] += GIB
    served.router.memory_moved()                                  # the every-second look
    shared[0] -= GIB
    assert "three" in served.chat("hello")[1] and served.router.recoveries == 1


def test_falling_vram_is_a_reason_too(served):
    vram = [20 * GIB]
    served.router.vram = lambda: vram[0]
    served.chat("hello")
    served.chat("damage")
    vram[0] -= 2 * GIB
    assert "three" in served.chat("hello")[1] and served.router.recoveries == 1


@pytest.mark.parametrize("moved,limit", [(True, 3000), (False, 8192)])
def test_a_reply_that_goes_silent_is_ended(served, monkeypatch, moved, limit):
    from localai_cli import health
    monkeypatch.setattr(health, "HOLLOW_CHECK_S", 0.1)
    shared = [GIB]
    served.router.shared = lambda: shared[0]
    served.chat("hello")
    if moved:
        monkeypatch.setattr(served.router, "_intact", lambda e: _true())
        shared[0] += GIB
    text = served.chat("fades")[1]
    n = int(text.split("generated ")[1].split()[0])
    assert "without any new text" in text and limit <= n < limit + 5000 - 1000 * moved


def test_a_thin_reply_is_followed_by_a_test(served):
    """Many tokens, little text, and nobody saw memory move."""
    served.chat("hello")
    served.chat("thin")
    assert served.router.tape.list()[-1].odd
    served.chat("hello")
    assert self_tests(served) == 2 and served.router.recoveries == 0


def test_a_table_of_zeros_is_not_damage(served):
    served.chat("hello")
    assert "[DONE]" in served.chat("zeros")[1] and served.router.tape.list()[-1].odd
    assert "three" in served.chat("hello")[1] and served.router.recoveries == 0


@pytest.mark.parametrize("text,odd", [
    ("553333a4a1c3c3a7c778a4a5b5a5c5b5b5b5b55c55c5588858585858858" * 8, True), ("9" * 400, True),
    ("The quick brown fox jumps over the lazy dog. " * 10, False), ("def f(x):\n    return x + 1\n" * 20, False), (" \n" * 400, False)])
def test_gibberish(text, odd):
    assert selftest.Gibberish().feed(text) is odd


# ------------------------------------------------------------------------------------ recorded replies
def test_replies_are_recorded(served):
    served.chat("hello there")
    served.chat("noise")
    a, b = [r for r in served.router.tape.list() if r.path != "self-test"]
    assert a.asked == "hello there" and not a.running and not a.note
    assert "".join(t for _, t in served.router.tape.text(a)) == "one two three"
    assert "unreadable" in b.note and "\ufffd" in "".join(t for _, t in served.router.tape.text(b))


def test_the_tape_is_capped():
    tape = replies.Tape()
    for _ in range(replies.KEEP + 5):
        r = tape.start("m", "p", "q")
    for i in range(20000):
        tape.write(r, [("text", f"{i:09d} ")])
    assert len(tape.list()) == replies.KEEP and r.chars == 200000 and r.kept <= replies.MAX_CHARS
    assert tape.text(r)[-1][1].endswith("000019999 ") and sum(len(t) for _, t in tape.text(r, 100)) == 100
    tape.write(r, [("text", "x" * 200000)])
    assert r.kept == replies.MAX_CHARS and len(r.parts) == 1


def test_recording_is_cheap():
    tape = replies.Tape()
    r = tape.start("m", "p", "q")
    t0 = time.perf_counter()
    for _ in range(20000):
        tape.write(r, [("text", "word ")])
    assert (time.perf_counter() - t0) / 20000 < 100e-6            # 1 % of a core at 100 tok/s


def test_model_text_cannot_control_the_terminal():
    from localai_cli.output_ui import printable
    assert printable("a\x1b[2Jb\x9bc\r\n\td") == "a\ufffd[2Jb\ufffdc\n\td"


# --------------------------------------------------------------------------------- per-model safeguards
def preset(ctx, pid="fake-small"):
    return ctx.find_preset(pid)[2]


def test_the_most_specific_value_wins(ctx):
    s, p, m = Settings(), preset(ctx), "fake/fake-model"
    sg.save(s, "", {"enforce": True, "vram_free_gib": 1, "stall_min": 5})
    sg.save(s, "fake", {"vram_free_gib": 2, "ram_free_gib": 3})
    assert sg.limits(s, ctx, p).room.vram == 2
    ctx.engines["fake"].models["fake-model"].safeguards = {"vram_free_gib": 3, "ram_free_gib": 4}
    sg.save(s, m, {"vram_free_gib": "auto", "noise": False})
    lim, w = sg.limits(s, ctx, p), sg.watch(s, ctx, p)
    assert (lim.enforce, lim.room.vram_gib, lim.room.ram_gib, w.noise, w.stall_min) == (True, None, 4, False, 5)
    assert sg.effective(s, ctx, m)["ram_free_gib"] == (4, "model file")
    assert sg.effective(s, ctx, m, without_own=True)["vram_free_gib"] == (3, "model file")
    assert sg.limits(s, ctx).room.vram == 1 and sg.watch(s, ctx, None).noise
    s.guards["all"]["stall_min"] = 30                             # what isn't set follows the general value
    assert sg.watch(s, ctx, p).stall_min == 30
    assert sg.exceptions(s) == ["fake", m]
    sg.save(s, m, {})
    assert sg.exceptions(s) == ["fake"]


def test_one_bad_value_does_not_switch_off_the_others(ctx):
    s = Settings(guards={"all": {"enforce": True, "ram_free_gib": -1}, "engines": "x",
                         "models": {"fake/fake-model": {"vram_free_gib": "x", "stall_min": 7, "bogus": 1, "enforce": 3}}})
    s.guards["engines"] = {}
    lim = sg.limits(s, ctx, preset(ctx))
    assert lim.enforce and lim.room.vram == 1 and lim.room.ram_gib is None and sg.watch(s, ctx, preset(ctx)).stall_min == 7


def test_enforced_for_one_model_only(ctx):
    s = Settings()
    assert not sg.any_enforced(s, ctx)
    sg.save(s, "fake/fake-model", {"enforce": True})
    assert sg.any_enforced(s, ctx) and not sg.limits(s, ctx).enforce


def test_checks_off_for_one_model(served):
    s = Settings.load()
    sg.save(s, "fake/fake-model", {"selftest": False, "noise": False})
    s.save()
    assert served.chat("noise")[0] == 200 and self_tests(served) == 0 and served.router.recoveries == 0


def test_cli_for_one_model(ctx, capsys):
    from localai_cli.setup_cli import run as cli
    m = ["--model", "fake/fake-model"]
    assert cli(["settings", "safeguards", *m, "--enforce", "on", "--self-test", "off", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["effective"]["selftest"] == {"value": False, "from": "this model"}
    assert Settings.load().guards["models"] == {"fake/fake-model": {"enforce": True, "selftest": False}}
    assert cli(["settings", "safeguards", *m, "--clear"]) == 0
    assert Settings.load().guards["models"] == {}
    assert cli(["settings", "safeguards", "--model", "fake/nope", "--on"]) != 0
    assert cli(["settings", "safeguards", *m, "--keep-vram", "-5"]) != 0
