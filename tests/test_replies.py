"""The provider notices an engine that answers wrongly, tells the client, and starts it fresh."""
import json
import time

import pytest

from localai_cli import health
from localai_cli.health import CrashLimiter, NoiseDetector, Watch

BAD = "\ufffd"


def fast(served, **kw):
    w = Watch(**{"noise": True, "stall_min": 1 / 60, "first_min": 5, **kw})      # 1 s
    served.router.watch = lambda: w


def pid(served):
    return served.mgr.state.pid


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("mode", ["noise", "late-noise"])
def test_noise_ends_the_reply_and_restarts_the_engine(served, path, stream, mode):
    code, text = served.chat("hello", path=path, stream=stream)
    assert code == 200 and "three" in text and served.router.recoveries == 0
    first = pid(served)
    code, text = served.chat(mode, path=path, stream=stream)
    assert "unreadable" in text and code == (200 if stream else 502)
    assert text.count(BAD) + text.count("\\ufffd") < 300 and "[DONE]" not in text
    code, text = served.chat("hello", path=path, stream=stream)         # waits for the fresh engine
    assert code == 200 and "three" in text and pid(served) != first and served.router.recoveries == 1


@pytest.mark.parametrize("path,body", [("/api/chat", {}), ("/api/v1/chat", {})])
def test_noise_on_the_other_dialects(served, path, body):
    code, text = served.chat("noise", path=path, stream=False)
    if path == "/api/v1/chat":
        from conftest import call
        code, text = call(path, {"model": "fake-small", "input": "noise", "stream": False})
    assert "unreadable" in text and code >= 500


def test_stop_when_the_engine_has_just_ended(served):
    """It used to raise ProcessLookupError and leave the port taken."""
    import os
    import signal
    served.chat("hello")
    served.stop_ev.set()                               # nobody polls: the manager doesn't know yet
    served.thread.join()
    os.killpg(pid(served), signal.SIGKILL)
    served.mgr.proc.wait()
    assert served.mgr.stop() and served.mgr.proxy is None


def test_short_noise(served):
    served.chat("short-noise")
    served.wait_phase("unloaded")
    assert served.router.recoveries == 1


def test_a_request_that_quotes_noise_is_left_alone(served):
    code, text = served.chat("late-noise " + BAD * 20)
    assert code == 200 and "[DONE]" in text and served.router.recoveries == 0


def test_stall(served):
    fast(served)
    t0 = time.time()
    code, text = served.chat("stall")
    assert "wrote nothing new" in text and time.time() - t0 < 20
    fast(served, stall_min=5)
    assert "three" in served.chat("hello")[1]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
@pytest.mark.parametrize("mode,stream,why", [("nan", True, "damaged"), ("nan", False, "damaged"), ("empty", True, "without any text"),
                                             ("empty", False, "without any text"), ("hollow", True, "without any text")])
def test_a_damaged_model_is_restarted(served, monkeypatch, path, mode, stream, why):
    """Tokens without text, or the engine's own error for it [ref: m-wsl-evict]."""
    monkeypatch.setattr(health, "HOLLOW_CHECK_S", 0.2)
    served.chat("hello")
    first = pid(served)
    t0 = time.time()
    code, text = served.chat(mode, path=path, stream=stream)
    assert why in text and time.time() - t0 < 15
    assert "three" in served.chat("hello")[1] and pid(served) != first and served.router.recoveries == 1


def test_one_character_over_and_over(served):
    served.chat("same")
    served.wait_phase("unloaded")
    assert served.router.recoveries == 1
    assert NoiseDetector().feed("!" * 1000) and not NoiseDetector().feed("-" * 300 + "\n" + " " * 2000)


def test_checks_can_be_turned_off(served):
    fast(served, noise=False)
    assert served.chat("nan")[0] == 500 and served.chat("empty")[0] == 200 and served.router.recoveries == 0


def test_no_answer_at_all(served):
    fast(served, first_min=1 / 60)
    code, text = served.chat("silent")
    assert code == 504 and "did not answer" in text


def test_a_long_prompt_is_not_a_stall(served):
    fast(served)                                       # 1 s between texts, but 3 s of pings before the first
    code, text = served.chat("slow")
    assert "three" in text and served.router.recoveries == 0


def test_cut_connection_is_an_error(served):
    code, text = served.chat("cut")
    assert "closed the connection" in text and "[DONE]" not in text


def test_crash_loop_is_stopped(served, monkeypatch):
    monkeypatch.setattr(health, "CRASH_WAIT_S", (0, 0))
    for _ in range(3):
        code, _ = served.chat("crash")
        assert code == 502
        served.wait_phase("crashed")
    code, text = served.chat("hello")
    assert code == 503 and "3 times" in text
    served.mgr.limiter.clear("fake-small")             # what starting it by hand does
    assert served.chat("hello")[0] == 200


def test_limiter_waits_and_forgets():
    now = [1000.0]
    lim = CrashLimiter(lambda: now[0])
    lim.failed("p")
    assert lim.wait_s("p") == 0 and not lim.blocked("p")
    lim.failed("p")
    assert 14 < lim.wait_s("p") <= 15
    lim.failed("p")
    assert lim.blocked("p") and not lim.blocked("q")
    now[0] += health.CRASH_WINDOW_S + 1
    assert not lim.blocked("p") and lim.wait_s("p") == 0


@pytest.mark.parametrize("text", [
    "Plain English, with a stray \ufffd or two \ufffd.", "日本語のテキストと絵文字 🎉👩‍💻 " * 30, "\ta\n" * 500,
    "def f():\n    return '\\x00'\n" * 50, "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 → ≈ ∑ ░▒▓█ ┌─┐ " * 40, "العربية עברית हिन्दी ไทย " * 40])
def test_real_text_is_not_noise(text):
    d = NoiseDetector()
    assert not d.feed(text) and not d.finish()


def test_the_incident_is_noise():
    """30 % unreadable, the share measured in the Muse incident [ref: m-muse-noise]."""
    d = NoiseDetector()
    assert d.feed(("abcdefg" + BAD * 3) * 60) and d.total < 300


def test_settings_survive_bad_values():
    assert Watch.from_dict({"stall_min": "x", "first_min": -1, "noise": False}) == Watch(noise=False)
    assert Watch.from_dict(json.loads(json.dumps(Watch(stall_min=5).to_dict()))).stall_min == 5
