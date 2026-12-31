"""helper.py: what the engines' Python helpers share, run as a user runs them by hand (no CLI)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import REPO

from localai_cli import helper
from localai_cli.config import Gpu
from localai_cli.platforms import HOST

XE = REPO / "engines/xe-serve/helpers/engine.py"
SERVER = f'''#!{sys.executable}
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if "--list-devices" in sys.argv: sys.exit()
class H(BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers()
print("args", sys.argv[1:], flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


@pytest.fixture
def xe(tmp_path):
    """xe(command, ...) with a scripted xe-serve in a home folder of its own."""
    src = tmp_path / "engines/src"
    (src / "build").mkdir(parents=True)
    (src / "build/xe-serve").write_text(SERVER)
    (src / "build/xe-serve").chmod(0o755)
    (tmp_path / "models/m").mkdir(parents=True)
    (tmp_path / "models/m/config.json").write_text('{"model_type": "gemma4"}')
    env = {**os.environ, "HOME": str(tmp_path), "IK_DATA_DIR": str(tmp_path / "data/ik"), "ENGINE_SRC": str(src), "LOG_DIR": str(tmp_path / "data/logs"),
           "MODEL_DIR": str(tmp_path / "models/m"), "PORT": "28745", "SESSION": "ik-test-xe", "TMUX_TMPDIR": str(tmp_path), "GPU_PCI": ""}
    for k in ("TMUX", "IK_ACTIVITY_BY_CLI", "IK_ENGINE_LOGGED"):
        env.pop(k, None)

    def go(*args, **more):
        r = subprocess.run([sys.executable, XE, *args], env={**env, **more}, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout + r.stderr
    yield go
    go("stop")
    subprocess.run(["tmux", "kill-server"], env=env, capture_output=True)


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux")
def test_start_status_stop(xe, tmp_path):
    code, out = xe("start", EXTRA_ARGS="--name it's")
    assert code == 0 and "ik-test-xe" in out, out
    end = time.time() + 20
    while "Health: ok" not in (out := xe("status")[1]):
        assert time.time() < end, out
        time.sleep(0.2)
    assert "session 'ik-test-xe': running" in out
    code, out = xe("start")
    assert code == 1 and "already running" in out
    assert "\"it's\"" in (tmp_path / "data/logs/server.log").read_text()
    code, out = xe("stop")
    assert code == 0 and "Server stopped" in out and HOST.port_pids(28745) == [], out
    assert "[server] args" in (tmp_path / "data/logs/engine.log").read_text()
    assert "was not running" in xe("stop")[1]


def test_other_programs_and_the_ui_are_left_alone(xe, tmp_path):
    (tmp_path / "localai_cli.py").write_text(SERVER)
    for argv, said, code in (([sys.executable, "-m", "http.server", "28745", "--bind", "127.0.0.1"], "left alone", 0),
                             ([sys.executable, str(tmp_path / "localai_cli.py"), "--port", "28745"], "terminal UI", 1)):
        p = subprocess.Popen(argv, cwd="/", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            end = time.time() + 10
            while not HOST.port_pids(28745):
                assert time.time() < end
                time.sleep(0.05)
            got = xe("stop")
            assert got[0] == code and said in got[1] and p.poll() is None, got
        finally:
            p.kill()
            p.wait()


def test_uninstall_by_hand(xe, tmp_path):
    code, out = xe("uninstall")
    assert code == 1 and "re-run with -y" in out and (tmp_path / "engines/src").exists()
    code, out = xe("uninstall", "-y")
    assert code == 0 and not (tmp_path / "engines/src").exists() and (tmp_path / "models/m").exists(), out
    log = (tmp_path / "data/ik/activity.log").read_text().splitlines()
    assert ["failed(1)" in log[0], "ok" in log[1]] == [True, True] and all("helper" in x and "uninstall" in x and "xe-serve" in x for x in log), log


def test_a_failed_command_says_why(xe, tmp_path):
    code, out = xe("serve", MODEL_DIR="/missing")
    assert code == 1 and "ERROR:" in out and "model missing: /missing" in out and "Traceback" not in out
    code, out = xe("install", "v1", GPU_VENDOR="intel", PATH=str(tmp_path))
    assert code == 1 and "needs cmake" in out and "install exited with code 1" in (tmp_path / "data/logs/engine.log").read_text()


def test_safe_rm(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "a/b").mkdir(parents=True)
    (tmp_path / "keep").mkdir()
    (tmp_path / "a/link").symlink_to(tmp_path / "keep")
    for bad in (Path(""), tmp_path, tmp_path / "a", tmp_path / "a/../../x/y", Path("/etc/hosts")):
        if bad != tmp_path / "a/../../x/y":
            with pytest.raises(helper.Fail):
                helper.safe_rm(bad)
    helper.safe_rm(tmp_path / "a/b", tmp_path / "a/link", tmp_path / "a/none")
    assert list((tmp_path / "a").iterdir()) == [] and (tmp_path / "keep").exists()


def test_the_card_is_found_by_its_id(tmp_path, monkeypatch):
    h = helper.Helper.__new__(helper.Helper)
    for n, (gpu, dev) in enumerate([(0, 0), (11, 29772), (12, 5710), (13, 29772)]):
        (tmp_path / f"{n * 5}").mkdir()
        (tmp_path / f"{n * 5}/gpu_id").write_text(f"{gpu}\n")
        (tmp_path / f"{n * 5}/properties").write_text(f"cpu_cores_count 0\ndevice_id {dev}\n")
    for nth, want in ((0, "0"), (1, "2"), (5, "0")):
        h.gpu = Gpu("", "amd", "", pci="1002:744C", nth=nth)
        assert h.hip_index(tmp_path) == want
    (tmp_path / "nvidia-smi").write_text("#!/bin/sh\nprintf '0, 0x250310DE\\n1, 0x268410DE\\n2, 0x268410DE\\n'\n")
    (tmp_path / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    for pci, nth, want in (("10de:2684", 0, "1"), ("10de:2684", 1, "2"), ("10de:ffff", 0, ""), ("", 0, "")):
        h.gpu = Gpu("", "nvidia", "", pci=pci, nth=nth)
        assert h.cuda_index() == want


def test_driver_settings_can_be_overridden(monkeypatch):
    for k in ("ZE_ENABLE_ALT_DRIVERS", "NEOReadDebugKeys", "KEY_A", "KEY_B"):
        monkeypatch.setenv(k, "")
    helper.Helper.intel_driver()
    helper.Helper.intel_debug_key("KEY_B", "")
    assert os.environ["ZE_ENABLE_ALT_DRIVERS"] == "libze_intel_gpu.so.1" and os.environ["NEOReadDebugKeys"] == os.environ["KEY_B"] == ""
    monkeypatch.setenv("KEY_A", "7")
    helper.Helper.intel_debug_key("KEY_A", "1")
    assert os.environ["KEY_A"] == "7" and os.environ["NEOReadDebugKeys"] == "1"


def test_repo_command_passes_the_answer_on(xe):
    code, out = xe("repo")
    assert code == 1 and "usage" in out
    code, out = xe("info")
    assert code == 0 and json.dumps(dict(x.split("=", 1) for x in out.splitlines())["PORT"]) == '"28745"'


STRATA = REPO / "engines/strata/helpers/engine.py"
TERMINAL = """#!/bin/bash
# a scripted Strata: `launch` leaves a server running and returns, `launch --stop` ends it
d="$STRATA_HOME"; echo "$*" >> "$d/calls"
case "$1 $2" in
  "launch --stop") [ -f "$d/pid" ] && kill "$(cat "$d/pid")"; rm -f "$d/pid" ;;
  "launch --status"|"launch --plan") ;;
  "launch "*) sleep "${SLOW:-0}"; "$PYTHON" "$d/server.py" --port 28745 > /dev/null 2>&1 & echo $! > "$d/pid"; sleep "${SLOW:-0}"; exit "${RC:-0}" ;;
esac
"""


@pytest.fixture
def strata(tmp_path):
    """strata(command, ...) -> a running helper. NVIDIA, so that nothing needs bubblewrap."""
    home = tmp_path / "engines/strata"
    (home / "terminal/current/bin").mkdir(parents=True)
    (home / "terminal/current/bin/strata").write_text(TERMINAL)
    (home / "terminal/current/bin/strata").chmod(0o755)
    (home / "server.py").write_text(SERVER)
    env = {**os.environ, "HOME": str(tmp_path), "STRATA_HOME": str(home), "STRATA_DATA": str(tmp_path / "models/strata"), "LOG_DIR": str(tmp_path / "data/logs"),
           "PORT": "28745", "SESSION": "ik-none", "GPU_VENDOR": "nvidia", "GPU_PCI": "", "PYTHON": sys.executable, "IK_ACTIVITY_BY_CLI": "1"}
    for k in ("XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        env.pop(k, None)

    def go(*args, **more):
        return subprocess.Popen([sys.executable, STRATA, *args], env={**env, **more}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True, stdin=subprocess.DEVNULL)
    go.home = home
    yield go
    if (home / "pid").exists():
        os.kill(int((home / "pid").read_text()), signal.SIGKILL)


def until(cond, s=20):
    end = time.time() + s
    while not cond():
        assert time.time() < end
        time.sleep(0.05)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_strata_stops_its_server_with_it(strata, sig):
    p = strata("serve", STRATA_ARGS="--mtp on")
    for line in p.stdout:
        if "Serving on" in line:
            break
    until(lambda: HOST.port_pids(28745))
    p.send_signal(sig)
    assert p.wait(10) == 0 and HOST.port_pids(28745) == []
    calls = (strata.home / "calls").read_text().splitlines()
    assert len(calls) == 2 and calls[0].startswith("launch --family qwen") and calls[0].endswith("--backend nvidia --mtp on") and calls[1] == "launch --stop"


def test_strata_told_to_stop_while_it_loads(strata):
    """The launch ends first: only then is there a server to stop. Also when the signal reaches the launch and it fails."""
    for rc in ("0", "1"):
        p = strata("serve", SLOW="1", RC=rc)
        until(lambda: (strata.home / "calls").exists())
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        p.send_signal(signal.SIGTERM)
        assert p.wait(15) == 0 and "Serving on" not in p.stdout.read() and HOST.port_pids(28745) == []
        assert (strata.home / "calls").read_text().splitlines()[-1] == "launch --stop"
        (strata.home / "calls").unlink()


def test_strata_that_stops_answering_is_an_error(strata):
    p = strata("serve")
    until(lambda: HOST.port_pids(28745))
    os.kill(int((strata.home / "pid").read_text()), signal.SIGKILL)
    out = p.communicate(timeout=40)[0]
    assert p.returncode == 1 and "stopped answering" in out and (strata.home / "calls").read_text().splitlines()[-1] == "launch --stop"
    (strata.home / "pid").unlink(missing_ok=True)


def test_strata_uninstall_keeps_what_was_there_before(strata, tmp_path):
    for d in (".local/share/strata", ".local/state/strata", ".config/strata"):
        (tmp_path / d).mkdir(parents=True)
    (strata.home / ".ik-created").write_text(f"{tmp_path}/.local/state/strata\n")
    (tmp_path / "models/strata/models/m").mkdir(parents=True)
    out = strata("uninstall", "-y")
    text = out.communicate(timeout=30)[0]
    assert out.returncode == 0 and f"Kept: {tmp_path}/.config/strata" in text, text
    assert [(tmp_path / d).exists() for d in (".local/share/strata", ".local/state/strata", ".config/strata", "models/strata/models/m", "engines/strata")] == [True, False, True, True, False]


def test_llama_cpp_takes_the_newest_build_with_its_archives(monkeypatch):
    """GitHub's "latest" is a vX.Y.Z without Linux archives, and a new build can still miss some."""
    import importlib.util
    import urllib.error
    spec = importlib.util.spec_from_file_location("llama_engine", REPO / "engines/llama-cpp/helpers/engine.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, m)       # Helper looks its file up there
    spec.loader.exec_module(m)
    monkeypatch.setenv("BACKEND", "cuda")
    monkeypatch.setenv("CUDA_SERIES", "13.5")
    monkeypatch.delenv("INSTALL_METHOD", raising=False)
    feed = "".join(f'<link href="{m.RELEASES}/tag/{t}"/>' for t in ("v1.2.0", "b9", "b8", "b7"))
    monkeypatch.setattr(m, "http_get", lambda url: feed.encode())
    asked, code = [], 404

    class Found:
        def close(self): pass

    def urlopen(req, timeout):
        asked.append(req.full_url.rpartition("/")[2])
        if "b9" in req.full_url or ("b8" in req.full_url and "cudart" in req.full_url):       # b8 lacks one of its two
            raise urllib.error.HTTPError(req.full_url, code, "no", {}, None)
        return Found()
    monkeypatch.setattr(m.urllib.request, "urlopen", urlopen)
    h = m.LlamaCpp()
    assert h.method == "prebuilt"
    monkeypatch.setenv("BACKEND", "hip")
    assert m.LlamaCpp().method == "source"             # there is no prebuilt ROCm build any more
    h.backend = "sycl"
    assert [h.prebuilt_assets(t)[0] for t in ("b13816", "b13833")] == ["llama-b13816-bin-ubuntu-sycl-fp16-x64.tar.gz", "llama-b13833-bin-ubuntu-sycl-x64.tar.gz"]
    h.backend = "cuda"
    assert h.newest_build() == "b7" and not any("v1.2.0" in a for a in asked)
    code = 503                                         # GitHub is down: not a reason to install an older build
    with pytest.raises(helper.Fail, match="503"):
        h.newest_build()
    code, feed = 404, feed.replace("b8", "b9").replace("b7", "b9")
    with pytest.raises(helper.Fail, match="none of the newest"):
        h.newest_build()
