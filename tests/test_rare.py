"""Rare moments: clients that give up, values nobody expects, files that can't be read just now."""
import http.client
import io
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import call


# -------------------------------------------------------------- odd values --
CHAT, MSG = "/v1/chat/completions", [{"role": "user", "content": "hello"}]
ODD = ["text", -1, 1e999, [], {}, [[]], None, True, "\ud800", [None], {"a": []}]
FIELDS = {
    CHAT: ["model", "messages", "tools", "tool_choice", "max_tokens", "temperature", "stream", "stream_options", "response_format",
           "reasoning_effort", "reasoning", "chat_template_kwargs", "stop", "parallel_tool_calls"],
    "/v1/responses": ["input", "reasoning", "text", "tools", "max_output_tokens", "instructions"],
    "/v1/messages": ["messages", "system", "thinking", "tools", "max_tokens"],
    "/api/chat": ["model", "messages", "options", "format", "think", "tools", "keep_alive", "stream"],
    "/api/generate": ["prompt", "images", "options", "suffix", "raw", "system", "format"],
    "/api/show": ["model", "name"],
    "/api/v1/chat": ["model", "input", "context_length", "reasoning", "previous_response_id", "system_prompt", "max_output_tokens", "store"],
    "/api/v1/models/load": ["model", "context_length"],
}


@pytest.mark.parametrize("path", FIELDS)
def test_every_request_is_answered(served, path):
    """A closed connection without an answer tells the client nothing, and many try again and again."""
    base = {"model": "fake-small", "stream": False, "messages": MSG, "input": "hello", "prompt": "hello"}
    assert call(path, base)[0] == 200
    odd = [{**base, f: v} for f in FIELDS[path] for v in ODD]
    odd += [{**base, "messages": [m]} for m in ({"role": "assistant", "tool_calls": [1]}, {"role": "tool"}, {"content": 5}, {"role": [], "content": [1]},
                                                {"role": "user", "content": [{"type": "image_url", "image_url": 3}]},
                                                {"role": "assistant", "tool_calls": [{"function": "x"}]})]
    silent = []
    for body in odd:
        try:
            code, text = call(path, body, timeout=20)
            if not text:
                silent.append((code, body))
        except (OSError, http.client.HTTPException) as exc:
            silent.append((repr(exc), body))
    assert not silent, f"{len(silent)} of {len(odd)}: {silent[:4]}"
    assert served.chat("hello")[0] == 200 and served.router.inflight == served.router.waiting == 0


# ----------------------------------------------------- clients that give up --
def leave(model, after, text="hello"):
    c = http.client.HTTPConnection("127.0.0.1", 28741, timeout=10)
    c.request("POST", CHAT, json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}))
    time.sleep(after)
    c.close()


def test_clients_that_leave_during_a_load_block_nobody(served, monkeypatch):
    """Each one used to keep a worker thread until the model was loaded: a client that tries again every few
    seconds took them all, and then not even /health was answered."""
    monkeypatch.setenv("FAKE_LOAD_S", "6")
    served.router._loop.set_default_executor(ThreadPoolExecutor(3))
    for _ in range(6):
        leave("fake-small", 0.1)
    t0 = time.time()
    assert call("/health", timeout=20)[0] == 200 and time.time() - t0 < 2
    assert served.chat("hello")[0] == 200                       # joins the load that is running
    assert served.router.waiting == served.router.inflight == 0 and not served.router.swapping


def test_a_switch_nobody_waits_for_cuts_no_reply(served, monkeypatch):
    assert served.chat("hello")[0] == 200
    real = served.mgr.hopeless
    monkeypatch.setattr(served.mgr, "hopeless", lambda p: time.sleep(1.5) or real(p))
    leave("fake-big", 0.3)                                    # the switch goes on for another second
    code, text = served.chat("slow")                            # 3 s: must not start on the engine that is about to stop
    assert code == 200 and "three" in text and "error" not in text


# ------------------------------------------------------------------- files --
@pytest.mark.parametrize("damage", ["unreadable", "half"])
def test_api_keys_survive_a_bad_moment(home, monkeypatch, damage):
    """Saving the use counts used to write an empty list back when the file couldn't be read just then."""
    from localai_cli import security
    ks = security.KeyStore()
    _, secret = ks.add("laptop")
    before = security.KEYS_FILE.read_text()
    assert ks.check(secret)
    with monkeypatch.context() as m:
        if damage == "unreadable":
            def no(path):
                raise PermissionError(13, "in use")
            m.setattr(security.HOST, "read_text", no)
        else:
            security.KEYS_FILE.write_text(before[:40])
        ks.flush()
        assert security.KEYS_FILE.read_text() == (before if damage == "unreadable" else before[:40])
        with pytest.raises(ValueError, match="can't be read"):
            ks.add("phone")
    assert security.KEYS_FILE.read_text() == (before if damage == "unreadable" else before[:40])
    if damage == "unreadable":
        assert security.KeyStore().check(secret)


def test_a_damaged_settings_file_is_kept(home):
    from localai_cli import idle
    idle.SETTINGS_FILE.write_text('{"idle_unload_minutes": 45, "require_key_local": true,}')      # a comma too many
    s = idle.Settings.load()
    s.last_preset = "x"
    s.save()
    assert idle.Settings.load().last_preset == "x"
    assert "45" in idle.SETTINGS_FILE.with_suffix(".json.damaged").read_text()


# -------------------------------------------------------------------- jobs --
def test_a_job_stopped_as_it_starts_its_command(tmp_path):
    from localai_cli.jobs import Job
    job = Job(1, "fake", "build x", tmp_path / "log")
    job.cancel.set()                                            # stop() came just before the process was there
    t0 = time.time()
    job.run_cmd([sys.executable, "-c", "import time; time.sleep(8)"], None)
    assert time.time() - t0 < 4


def test_stopping_a_job_that_just_ended(tmp_path):
    from localai_cli.jobs import Job

    class Proc:
        pid = 2**22 + 5

        def poll(self):
            job.proc = None                                     # run_cmd() is done in the other thread

        def terminate(self):
            pass
    job = Job(1, "fake", "build x", tmp_path / "log")
    job.proc = Proc()
    job.stop()


# ------------------------------------------------------------ Hugging Face --
def test_repositories_with_many_files(home, monkeypatch):
    """The API lists at most 1000 files per answer and links to the next part."""
    import urllib.request

    from localai_cli import hf, models
    from localai_cli.config import ModelManifest, ModelSource
    pages = {"": 2, "&cursor=b": 1}

    class R(io.BytesIO):
        headers = {}

    def urlopen(req, timeout=0):
        url = req if isinstance(req, str) else req.full_url
        if "/tree/" not in url:
            return R(b"{}")
        part = "&cursor=b" if "cursor=b" in url else ""
        r = R(json.dumps([{"type": "file", "path": f"{part[-1:]}{i}.gguf", "size": 1} for i in range(pages[part])]).encode())
        r.headers = {} if part else {"Link": f'<{url}&cursor=b>; rel="next"'}
        return r
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hf, "CACHE_DIR", home / "cache")
    m = ModelManifest(id="m", engine="fake", name="m", file=home, sources=[ModelSource(repo="a/b", dest="m", include=["*"])])
    assert [f[2] for f in models._remote_files(m)] == ["0.gguf", "1.gguf", "b0.gguf"]
    for _ in range(2):                                          # the second time from the cache
        assert len(hf.tree("a/b")) == 3 and len(hf.gguf_repo("a/b").quants) == 3


def test_two_jobs_of_one_engine_wait_for_each_other(tmp_path):
    """A job that can't write its log still runs; it used to keep the engine busy for ever."""
    from localai_cli.jobs import JobRunner
    r = JobRunner()
    (tmp_path / "file").write_text("")
    gate = threading.Event()
    a = r.start("fake", "download a", tmp_path / "a.log", lambda j: gate.wait(5) and None)
    b = r.start("fake", "download b", tmp_path / "file/b.log", lambda j: None, queue=True)
    c = r.start("fake", "download c", tmp_path / "c.log", lambda j: None, queue=True)
    gate.set()
    end = time.time() + 5
    while c.status in ("queued", "running") and time.time() < end:
        time.sleep(0.02)
    assert (a.status, b.status, c.status) == ("ok", "ok", "ok")


# ------------------------------------------------------- when things hang --
def test_quitting_with_an_engine_that_does_not_die(ctx, install, monkeypatch):
    """The driver can keep a killed engine for minutes. The UI used to stay open, and 'q' did nothing any more."""
    import asyncio

    from localai_cli.app import LocalAIApp
    app = LocalAIApp()

    def stop(*a, **k):
        app.manager.state.phase = "stopping"
        return "The engine was killed but hasn't ended yet"
    app.manager.stop = stop

    async def go():
        async with app.run_test(size=(120, 40)) as p:
            await p.pause(0.5)
            app.manager.state.owned, app.manager.state.phase = True, "ready"
            app.action_quit_app()
            for _ in range(60):
                await p.pause(0.05)
                if app._exit:
                    return True
        return False
    assert asyncio.run(go())


def test_the_gpu_reader_starts_again(monkeypatch):
    from localai_cli import stats
    s = stats._Sampler()
    s.available, s.argv, seen = True, ["/no/such/program"], []
    s.parse = seen.append
    monkeypatch.setattr(stats, "RESTART_S", 0.05, raising=False)
    s.start()
    time.sleep(0.3)
    s.argv = [sys.executable, "-c", "print('reading')"]          # the driver update is done
    end = time.time() + 5
    while not seen and time.time() < end:
        time.sleep(0.02)
    s.stop()
    assert seen


def test_messages_to_a_closed_terminal(monkeypatch):
    from localai_cli import headless

    class Gone(io.StringIO):
        def write(self, s):
            raise OSError(5, "Input/output error")
    monkeypatch.setattr(sys, "stdout", Gone())
    headless.say("stopping…")
