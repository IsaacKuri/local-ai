"""Things that must not break the app: engines that die badly, clients that leave, full disks, damaged downloads,
quick keys, and work that overlaps."""
import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from conftest import REPO, call
from localai_cli.idle import Settings


def until(cond, s=10.0):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < s, "timed out"
        time.sleep(0.02)


def in_thread(fn, *args, **kw):
    """Start fn; returns a list that receives its result (or its exception)."""
    out = []

    def run():
        try:
            out.append(fn(*args, **kw))
        except Exception as exc:
            out.append(exc)
    threading.Thread(target=run, daemon=True).start()
    return out


# ------------------------------------------------------------ engine lifecycle --
def test_an_engine_that_is_slow_to_die(served, monkeypatch):
    served.chat("hello")
    proc = served.mgr.proc

    def never(timeout=None):
        raise subprocess.TimeoutExpired("engine", timeout)
    monkeypatch.setattr(proc, "wait", never)
    assert "hasn't ended yet" in served.mgr.stop(timeout=0.1)
    served.wait_phase("stopped")                        # once it is gone, by itself
    assert "three" in served.chat("hello")[1]


def test_stop_during_a_load_stays_stopped(served, monkeypatch):
    monkeypatch.setenv("FAKE_LOAD_S", "3")
    replies = [in_thread(served.chat, "hello") for _ in range(2)]
    served.wait_phase("starting")
    time.sleep(0.3)
    served.mgr.stop()
    until(lambda: all(replies))
    assert all(r[0][0] >= 500 for r in replies), replies
    time.sleep(0.6)
    assert served.mgr.state.phase == "stopped"
    monkeypatch.delenv("FAKE_LOAD_S")
    assert "three" in served.chat("hello")[1]           # a new request loads it again


def test_a_failed_info_is_asked_again(ctx, eng, install, monkeypatch):
    from localai_cli.server import ServerManager
    install("v1", test=False)
    mgr, run = ServerManager(ctx), type(eng).run
    monkeypatch.setattr(type(eng), "run", lambda *a, **k: subprocess.CompletedProcess([], 1, "", "busy"))
    assert not mgr.engine_paths(eng).get("PORT")
    monkeypatch.setattr(type(eng), "run", run)
    assert mgr.engine_paths(eng)["PORT"] == "28742"


def test_a_full_disk_does_not_stop_the_engine(served, eng):
    eng.log_dir.mkdir(parents=True, exist_ok=True)
    (eng.log_dir / "server.log").unlink(missing_ok=True)
    (eng.log_dir / "server.log").symlink_to("/dev/full")
    assert "three" in served.chat("chatty")[1]          # prints more than a pipe holds
    assert "three" in served.chat("chatty")[1]


def test_a_silent_crash_is_not_blamed_on_the_run_before(served):
    served.chat("crash")
    until(lambda: served.mgr.state.phase == "crashed")
    assert "device lost" in served.mgr.state.error
    served.chat("hello")
    os.killpg(served.mgr.proc.pid, signal.SIGKILL)
    served.wait_phase("crashed")
    assert served.mgr.state.error == ""


def test_an_external_server_that_refuses_to_stop(ctx, eng, monkeypatch):
    from localai_cli.server import ServerManager, ServerState
    mgr = ServerManager(ctx)
    mgr.state = ServerState(engine=eng, phase="external", pid=1)
    monkeypatch.setattr(type(eng), "run", lambda *a, **k: subprocess.CompletedProcess([], 1, "", "WARN: held by the UI"))
    assert mgr.stop().startswith("Not stopped") and mgr.state.phase == "external"


def test_another_program_on_the_engines_port(ctx, install):
    from localai_cli.server import ServerManager, running_engines
    install("v1", test=False)
    p = subprocess.Popen([sys.executable, "-m", "http.server", "28742", "--bind", "127.0.0.1"], cwd="/",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until(lambda: _open(28742))
        mgr = ServerManager(ctx)
        mgr.scan_external()
        assert mgr.state.phase == "stopped" and running_engines(ctx) == []
        assert mgr.start(ctx.find_preset("fake-small")[2]) == "port 28742 is busy"
    finally:
        p.kill()
        p.wait()


def _open(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_a_refused_start_keeps_an_unloaded_model_reachable(served, ctx):
    served.chat("hello")
    served.mgr.unload()
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 28743))
        s.listen()
        assert "busy" in served.mgr.start(ctx.find_preset("fake-big")[2])
    assert served.mgr.state.phase == "unloaded" and _open(28742)


def test_a_switch_that_would_be_refused_keeps_the_running_model(served):
    s = Settings.load()
    s.guards = {"all": {"vram_free_gib": 2, "ram_free_gib": 0, "enforce": True}}
    s.save()
    served.chat("hello")
    pid = served.mgr.state.pid
    code, text = served.chat("hello", model="fake-big")
    assert code >= 500 and "safeguard" in text
    assert served.mgr.state.pid == pid and served.mgr.state.phase == "ready"


def test_the_queue_of_the_main_thread_closes():
    from localai_cli.controller import MainThreadQueue
    q = MainThreadQueue()
    waiting = in_thread(q.call, print)
    time.sleep(0.1)
    q.close()
    until(lambda: waiting, 2)
    assert isinstance(waiting[0], RuntimeError)
    with pytest.raises(RuntimeError):
        q.call(print)


def test_headless_early_requests_and_nohup(install):
    """A request sent while --preset loads waits for it; nohup's 'ignore SIGHUP' holds; SIGTERM ends it soon."""
    install("v1", test=False)
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli"), "FAKE_LOAD_S": "2"}
    p = subprocess.Popen([sys.executable, "-m", "localai_cli", "--headless", "--preset", "fake-small"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    try:
        until(lambda: _open(28741), 20)
        code, text = call("/v1/chat/completions", {"model": "fake-small", "messages": [{"role": "user", "content": "hi"}]})
        assert code == 200 and "three" in text, text
        p.send_signal(signal.SIGHUP)
        time.sleep(1)
        assert p.poll() is None
        p.terminate()
        assert p.wait(15) == 0
    finally:
        if p.poll() is None:
            p.kill()


# ------------------------------------------------------------------- provider --
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
def test_a_client_that_leaves_frees_the_engine(served, path):
    served.chat("hello")
    body = json.dumps({"model": "fake-small", "stream": False, "messages": [{"role": "user", "content": "silent"}]}).encode()
    s = socket.create_connection(("127.0.0.1", 28741))
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:28741\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    until(lambda: served.router.inflight == 1)
    s.close()
    until(lambda: served.router.inflight == 0, 3)
    assert "three" in served.chat("hello", path=path)[1]


def test_an_error_inside_a_stream_reloads_the_engine(served):
    """The status was 200 long before: a lost device shows up as an event."""
    served.chat("hello")
    pid = served.mgr.state.pid
    served.chat("error-event")
    code, text = served.chat("hello")
    assert code == 200 and "three" in text and served.mgr.state.pid != pid


def test_plain_json_is_not_a_tool_call():
    from localai_cli.toolemu import Parser
    p = Parser([])
    text = '{"name": "Ada", "age": 36}'
    assert p.feed(text) + p.finish() == text and not p.calls


def test_images_are_looked_for_only_in_messages():
    from localai_cli.entries import has_images
    call_ = {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"type": "image", "images": [1]}}}]}
    use = {"role": "assistant", "content": [{"type": "tool_use", "name": "f", "input": {"images": ["x"]}}]}
    assert not has_images({"messages": [call_, use]})
    img = {"type": "image", "source": {}}
    for msg in ({"content": [img]}, {"content": [{"type": "tool_result", "content": [img]}]}, {"content": "x", "images": ["b"]},
                {"content": [{"type": "image_url", "image_url": {}}]}):
        assert has_images({"messages": [{"role": "user", **msg}]}), msg
    assert has_images({"input": [{"role": "user", "content": [{"type": "input_image"}]}]})


def test_encoded_ids_and_the_shape_of_errors(served):
    assert call("/v1/models/fake%2Dsmall")[0] == 200
    msg = {"model": "nope", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    code, text = call("/v1/messages", msg)
    assert code == 404 and json.loads(text)["type"] == "error" and json.loads(text)["error"]["type"] == "not_found_error"
    code, text = call("/api/chat", msg)
    assert code == 404 and isinstance(json.loads(text)["error"], str)


def test_a_key_that_could_not_be_sent_is_refused(home):
    from localai_cli import security
    for bad in ("mi-contraseña-secreta-2026", "a key with spaces in it"):
        with pytest.raises(ValueError, match="plain letters"):
            security.KeyStore().add("x", bad)


# ------------------------------------------------------------------- downloads --
@pytest.fixture
def files(monkeypatch):
    """A Hugging Face stand-in: files[name] = content. .sent counts the bytes it handed out."""
    from localai_cli import models
    store = SimpleNamespace(files={}, sent=0, cut=None)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            raw = store.files[unquote(self.path.split("/resolve/main/")[1])]
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            part = raw[start:store.cut]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(raw) - start))
            self.end_headers()
            self.wfile.write(part)
            store.sent += len(part)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(models, "HF", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(models, "_remote_files", lambda m: [
        ("nobody/fake", "fake-model", n, len(c), hashlib.sha256(c).hexdigest(), "main") for n, c in store.files.items()])
    yield store
    srv.shutdown()


def get(ctx, eng, fn="download"):
    from localai_cli import models
    from localai_cli.jobs import Job
    m = replace(eng.models["fake-model"], size_gib=0)
    try:
        err = getattr(models, fn)(ctx, eng, m, Job(1, "fake", f"{fn} fake-model", eng.log_dir / "models.log"))
    except Exception as exc:
        err = str(exc)
    return err, models.status(m, ctx.cfg.models_dir)


def test_a_file_of_another_version_is_replaced(ctx, eng, home, files):
    f = home / "models/fake-model/model.bin"
    for old in (b"o" * 1000, b"o" * 600):                # the same size, and one that looks like a started download
        f.write_bytes(old)
        files.files = {"model.bin": os.urandom(1000)}
        assert get(ctx, eng)[0] is None and f.read_bytes() == files.files["model.bin"]


def test_a_stopped_download_is_unfinished_and_resumes(ctx, eng, home, files):
    f = home / "models/fake-model/model.bin"
    f.unlink()
    files.files, files.cut = {"model.bin": os.urandom(100_000)}, 80_000
    err, st = get(ctx, eng)
    assert err and not st.present and st.size == 80_000 and not f.exists()
    files.cut, files.sent = None, 0
    err, st = get(ctx, eng)
    assert err is None and st.present and f.read_bytes() == files.files["model.bin"] and files.sent == 20_000


def test_repair_replaces_a_damaged_file(ctx, eng, home, files):
    f = home / "models/fake-model/model.bin"
    files.files = {"model.bin": os.urandom(5000), "a name with # and é.bin": b"x" * 10}
    assert get(ctx, eng)[0] is None
    files.sent = 0
    assert get(ctx, eng)[0] is None and files.sent == 0    # nothing to do: checked before
    f.write_bytes(b"0" * 5000)
    assert "problem" in get(ctx, eng, "verify")[0]
    assert get(ctx, eng)[0] is None and f.read_bytes() == files.files["model.bin"]


def test_repositories_with_the_same_name_stay_apart(ctx, eng):
    from localai_cli import modelsetup as ms
    m = eng.models["fake-model"]
    mine = replace(m, id="tiny", origin="user", sources=[replace(m.sources[0], repo="me/tiny", dest="tiny")])
    eng.models["tiny"] = mine
    assert ms._dest(ctx, "me/tiny", "") == "tiny" and ms._own_id(eng, "me/tiny", "tiny") == "tiny"
    assert ms._dest(ctx, "you/tiny", "") == "you--tiny" and ms._own_id(eng, "you/tiny", "tiny") == "tiny-you"
    assert ms._own_id(eng, "you/x", "fake-model") == "fake-model-hf"          # a curated model


def test_a_linked_model_folder_is_in_use(ctx, home):
    from localai_cli.storage import collect
    real = home / "models/store/real"
    real.mkdir(parents=True)
    (home / "models/fake-model/model.bin").rename(real / "model.bin")
    (home / "models/fake-model").rmdir()
    (home / "models/fake-model").symlink_to(real)
    assert not [i.label for i in collect(ctx).items if i.kind == "other"]


def test_a_damaged_export_changes_nothing(home):
    from localai_cli import backup
    (home / "config/settings.json").write_text('{"idle_unload_minutes": 7}')
    z, _ = backup.export(home / "x.zip")
    raw = bytearray(z.read_bytes())
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        info = next(i for i in zf.infolist() if i.filename.endswith("config.toml"))
    at = info.header_offset + 30 + len(info.filename) + 4
    raw[at:at + 8] = b"\xff" * 8
    z.write_bytes(raw)
    (home / "config/settings.json").write_text('{"idle_unload_minutes": 9}')
    with pytest.raises(ValueError, match="damaged"):
        backup.import_(z)
    assert "9" in (home / "config/settings.json").read_text()
    z.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a zip"):
        backup.inspect(z)


def test_two_threads_write_one_file(tmp_path):
    from localai_cli.config import write_atomic
    f = tmp_path / "f"
    done = [in_thread(lambda c=c: [write_atomic(f, c * 1000) for _ in range(100)]) for c in "ab"]
    until(lambda: all(done))
    assert not [d for d in done if isinstance(d[0], Exception)], done
    assert f.read_text() in ("a" * 1000, "b" * 1000) and os.listdir(tmp_path) == ["f"]


# -------------------------------------------------------------- builds, tools --
def test_the_load_test_skips_models_the_build_cannot_run(ctx, eng, tmp_path, monkeypatch):
    from localai_cli import builds, patches
    assert builds._test_preset(ctx, eng, tmp_path)
    monkeypatch.setattr(patches, "blocker", lambda ctx, eng, model, src=None: "needs a patch" if src == tmp_path else None)
    assert builds._test_preset(ctx, eng, tmp_path) is None


@pytest.mark.parametrize("body", [b"<html>log in</html>", b'{"message": "no"}', b'[{"tag_na'])
def test_an_unreadable_answer_from_github(eng, monkeypatch, body):
    from localai_cli import updates
    monkeypatch.setattr(updates.urllib.request, "urlopen", lambda *a, **k: contextlib.closing(io.BytesIO(body)))
    with pytest.raises(RuntimeError, match="can't be read"):
        updates.fetch_releases(replace(eng, github="a/b"), force=True)


def test_an_interrupted_update_goes_back(home, monkeypatch):
    from localai_cli import selfupdate as su
    at = ["old"]

    def git(*a):
        if a[0] == "checkout":
            at[0] = a[-1]
        return SimpleNamespace(returncode=0, stdout=at[0] if a[-1] == "HEAD" else "", stderr="")
    monkeypatch.setattr(su, "_git", git)
    monkeypatch.setattr(su, "can_switch", lambda force=False: None)
    monkeypatch.setattr(su, "_requirements", lambda ref: [at[0]])
    pip = []

    def install(log):
        pip.append(at[0])
        if at[0] != "old":
            raise KeyboardInterrupt
        return True
    monkeypatch.setattr(su, "_pip_install", install)
    with pytest.raises(KeyboardInterrupt):
        su._switch(su.Version.parse("9.9.9"), False, lambda s: None)
    assert at == ["old"] and pip == ["v9.9.9", "old"] and not su.previous()


def test_vram_of_the_selected_card():
    from localai_cli.stats import NvidiaSmiSampler, WindowsGpuSampler
    line = json.dumps({"mem": {"0x0_0x1": 2 << 30, "0x0_0x2": 21 << 30}, "cards": {"0x0_0x1": "8086:1", "0x0_0x2": "8086:e211"},
                       "util": {"0x0_0x2|3d": 40}})
    for pci, gib in (("8086:E211", 21), ("8086:1", 2), ("", 21), ("10de:9", 21)):
        s = WindowsGpuSampler(pci)
        s.parse(line)
        assert s.vram_bytes == gib << 30 and s.updated, pci
    n = NvidiaSmiSampler()
    n.parse("0, 0x1, 1000, [N/A]")
    assert n.vram_bytes == 1000 << 20 and n.util is None and n.updated


# ------------------------------------------------------------------------- UI --
def test_the_ui_survives(ctx, install, home, monkeypatch):
    install("v1", test=False)
    from textual import events
    from localai_cli import updates
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.background import spawn
    from localai_cli.engines_ui import EngineInfo
    from localai_cli.jobs import Job
    from localai_cli.screens import ParamScreen, PickScreen, parse_tokens
    assert [parse_tokens(x) for x in ("64k", "1.5m", "--2", "²", ".", "")] == [65536, 1572864, None, None, None, None]

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 40)) as pilot:
            async def wait(cond, s=20):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < s, [type(x).__name__ for x in app.screen_stack]
                    await pilot.pause(0.05)
            await wait(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            # quick keys close one dialog, not the screen below it
            for key, n in (("enter", 3), ("escape", 2)):
                app.choose_idle()
                await wait(lambda: isinstance(app.screen, PickScreen) and app.screen.query("#pick-list"))
                await pilot.pause(0.2)
                for _ in range(n):
                    app.post_message(events.Key(key, None))
                await pilot.pause(0.4)
                assert isinstance(app.screen, MainScreen)
            app.action_open_logs()
            await pilot.pause(0.3)
            for _ in range(2):
                app.post_message(events.Key("escape", None))
            await pilot.pause(0.3)
            assert isinstance(app.screen, MainScreen)
            # text in brackets is text
            app.notify("cannot open [/usr/lib/x.so]", title="[/b]")
            spawn(app, lambda: 1 / 0)                              # an error in a thread is shown, not fatal
            await pilot.pause(0.4)
            # editing: the arrows move the cursor, and nonsense is refused
            p = [SimpleNamespace(env="N", label="Slots", kind="int", min=1, max=8, choices=[], help="")]
            est = lambda v: SimpleNamespace(vram_gib=0)
            app.push_screen(ParamScreen("t", p, {"N": "4"}, est, [], {"N": "4"}))
            await wait(lambda: isinstance(app.screen, ParamScreen) and app.screen.query("#modal-choices"))
            await pilot.pause(0.2)
            await pilot.press("enter")
            inp = app.screen.query_one("#param-input")
            inp.value = "--2"
            inp.cursor_position = 3
            await pilot.press("left")
            assert inp.cursor_position == 2
            await pilot.press("enter")
            assert app.screen.values == {"N": "4"}
            await pilot.press("escape", "escape")
            await wait(lambda: isinstance(app.screen, MainScreen))
            # a slow engine check that ends after a newer one doesn't bring the old version back
            rel = [updates.Release(tag="v9", name="v9", date="", prerelease=False, body="", url="")]
            app._engines_run += 2
            app._engines_refreshed(app._engines_run, {"fake": EngineInfo(version="v2", checked=1)})
            app._engines_refreshed(app._engines_run - 1, {"fake": EngineInfo(version="v1", releases=rel, checked=1)})
            assert app.engine_info["fake"].version == "v2" and app.engine_info["fake"].releases == rel
            # files of a running model or download can't go, also when it began after the dialog opened
            eng = app.ctx.engines["fake"]
            m = eng.models["fake-model"]
            assert not app.in_use(eng, m)
            job = Job(99, "fake", "download fake-model", home / "x.log")
            app.jobs.jobs.append(job)
            assert app.in_use(eng, m)
            app._clear_files(eng, m)
            assert (home / "models/fake-model/model.bin").exists()
            app.jobs.jobs.remove(job)
            # after a config reload the running server still belongs to its engine
            app.selected = app.ctx.find_preset("fake-small")[2]
            app.start_selected()
            await wait(lambda: app.manager.state.phase == "ready")
            assert app.in_use(eng, m)
            app.reload_context()
            eng = app.ctx.engines["fake"]
            assert app.manager.state.engine is not eng and app.manager.serves(eng)
            app._uninstall(eng)
            await wait(lambda: app.manager.state.phase == "stopped" and not app.jobs.active() and app.jobs.jobs)
            assert not updates.installed_version(app.ctx, eng)
            app.exit()
    asyncio.run(go())


def test_reload_from_live_output_keeps_the_selection(ctx, install):
    from localai_cli.app import LocalAIApp
    app = LocalAIApp.__new__(LocalAIApp)
    big, small = ctx.find_preset("fake-big")[2], ctx.find_preset("fake-small")[2]
    started = []
    app._stop_then = lambda after: after()
    app.start_selected = lambda p=None: started.append(p)
    app.selected = small
    LocalAIApp.stop_then_start(app, big)
    assert started == [big] and app.selected is small


# ------------------------------------------------------------------ the shell side --
def bash(script, home, **env):
    r = subprocess.run(["bash", "-c", f"set -euo pipefail; REPO_ROOT={REPO}; GPU_DB_DIR={REPO}/gpu-db; . {REPO}/lib/common.sh; {script}"],
                       env={**os.environ, "HOME": str(home), **env}, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


def test_every_known_card_registers(home):
    """The installer runs with set -e: a helper that returns 1 ends it without a word."""
    rows = [ln.split("\t")[:2] for ln in (REPO / "gpu-db/known-gpus.tsv").read_text().splitlines() if ln and ln[0] != "#"]
    pick = {(v, bool(i % 2)): (v, d) for i, (v, d) in enumerate(rows)}.values()
    calls = "".join(f'gpu_resolve {v} {d} x; ' for v, d in [*pick, ("10de", "0000"), ("1002", "0000"), ("8086", "0000")])
    code, out = bash(f". {REPO}/lib/gpu.sh; gpu_vram_detect() {{ echo 8; }}; {calls} echo END", home)
    assert code == 0 and out.strip().endswith("END"), out


def test_config_toml_keeps_what_is_yours(home):
    f = home / "config/config.toml"
    f.write_text('# mine\nmodels_dir = "/old"\n\n[provider]\nenabled = false\nport = 0   # off\n')
    code, out = bash('echo "port=$(ik_conf port 1 provider)"; ik_conf_set models_dir \'"/new"\'; '
                     'ik_conf_set src \'"/s"\' engines.x; echo "src=$(ik_conf src "" engines.x)"', home)
    assert code == 0 and "port=0\n" in out and "src=/s" in out, out
    assert f.read_text().startswith('# mine\nmodels_dir = "/new"\n\n[provider]\nenabled = false\nport = 0   # off\n')


def test_stop_leaves_other_programs_alone(home):
    p = subprocess.Popen([sys.executable, "-m", "http.server", "28745", "--bind", "127.0.0.1"], cwd="/",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until(lambda: _open(28745))
        code, out = bash('SCRIPT_DIR=/x/engines/fake/helpers; SESSION=ik-none; HOST=127.0.0.1; PORT=28745; '
                         'cmd_info() { echo ENGINE_DIR=/nowhere; echo BIN=; }; stop_server; '
                         f'cmd_info() {{ echo "BIN={os.path.realpath(sys.executable)}"; }}; echo "ours=$(engine_pids)"', home)
        assert code == 0 and "left alone" in out and f"ours={p.pid}" in out, out
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()


def test_a_broken_apt_source_does_not_skip_the_install(home, tmp_path):
    (tmp_path / "sudo").write_text('#!/bin/bash\necho "sudo $*"\n[[ "$*" != *update* && "$*" != *missing* ]]\n')
    (tmp_path / "sudo").chmod(0o755)
    path = f"{tmp_path}:{os.environ['PATH']}"
    code, out = bash(f". {REPO}/lib/deps.sh; apt_install tmux; echo DONE", home, PATH=path)
    assert code == 0 and "install -y tmux" in out and "DONE" in out, out
    code, out = bash(f". {REPO}/lib/deps.sh; apt_install missing; echo DONE", home, PATH=path)
    assert code != 0 and "DONE" not in out, out


def test_the_log_pipe_passes_everything_on(tmp_path):
    p = subprocess.Popen([sys.executable, "-m", "localai_cli.enginelog", "tee", str(tmp_path / "e.log"), "t"], cwd=REPO / "cli",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write(b"ok \xff\nContinue? [y/N] ")
    p.stdin.flush()
    got = b""
    while not got.endswith(b"[y/N] "):                      # before the line ends
        got += os.read(p.stdout.fileno(), 100)
    p.stdin.close()
    assert p.wait(10) == 0 and got == b"ok \xff\nContinue? [y/N] "
    assert len(re.findall(r"\[t\]", (tmp_path / "e.log").read_text())) == 2


def test_uninstall_follows_a_linked_shell_file():
    assert "sed -i --follow-symlinks" in Path(REPO / "install.sh").read_text()
