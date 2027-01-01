"""Every test runs against its own config, data and model folders and the fake engine: nothing of the
user's is read or written. Ports: 28741 provider, 28742/28743 engine."""
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BASE = Path(tempfile.mkdtemp(prefix="ik-tests-")).resolve()     # Windows can give a short name such as RUNNER~1
os.environ.update(IK_CONFIG_DIR=str(BASE / "config"), IK_DATA_DIR=str(BASE / "data"), XDG_CACHE_HOME=str(BASE / "cache"),
                  IK_ENGINES_DIR=str(BASE / "engines"), IK_PROVIDER_PORT="28741", MODELS_DIR=str(BASE / "models"),
                  OUTSIDE=str(BASE), MY_API_TOKEN="hunter2", PYTHONPATH=str(REPO / "cli"), PYTHONUTF8="1")
for k in ("PORT", "ENGINE_SRC", "FAKE_MODE", "IK_BUILD_SANDBOX"):
    os.environ.pop(k, None)
sys.path.insert(0, str(REPO / "cli"))
if sys.platform == "win32":                # about Linux' processes, Bash and apt; test_windows.py is the counterpart
    collect_ignore = ["test_platforms.py", "test_helper.py", "test_gpus.py"]


linux_only = pytest.mark.skipif(sys.platform == "win32", reason="Bash, /proc or symbolic links")


def pytest_unconfigure(config):
    shutil.rmtree(BASE, ignore_errors=True)


@pytest.fixture(autouse=True)
def home(monkeypatch):
    """A clean machine: one 24 GiB test card, one downloaded model, no engine installed."""
    for d in BASE.iterdir():
        # an engine of the previous test can still write its last log line: don't trip over it
        shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink()
    shutil.copytree(REPO / "tests/fake-engines", BASE / "engines", dirs_exist_ok=True)
    cfg = BASE / "config"
    (cfg / "cards").mkdir(parents=True)
    (BASE / "data").mkdir(exist_ok=True)
    (cfg / "config.toml").write_text(f'models_dir = "{BASE.as_posix()}/models"\n')
    (cfg / "gpus.toml").write_text('selected = "gpu0"\n\n[[gpu]]\nid = "gpu0"\nvendor = "test"\narch = "t1"\n'
                                   'pci = "ffff:0001"\nname = "Test card"\nvram_gib = 24\n')
    (cfg / "cards/test-card.toml").write_text('[card]\nname = "Test card"\nvendor = "test"\narchs = ["t1"]\nvram_gib = 24\n')
    (cfg / "provider-keys.json").write_text('{"secret": true}')
    (BASE / "models/fake-model").mkdir(parents=True)
    (BASE / "models/fake-model/model.bin").write_bytes(b"x" * (1 << 20))
    from localai_cli import diskspace, power
    monkeypatch.setattr(diskspace, "host_disk", lambda: None)      # the tests' disk isn't the machine's
    monkeypatch.setattr(power.PowerMeter, "start", lambda self: None)       # nor is its power
    return BASE


@pytest.fixture
def on(monkeypatch):
    """on("wsl") or on("linux"): the program believes to run there."""
    if sys.platform == "win32":
        pytest.skip("these classes need a Linux Python")
    import importlib
    from localai_cli.platforms.linux import Linux
    from localai_cli.platforms.wsl import Wsl

    def go(name):
        for m in ("config", "patches", "builds", "diskspace"):
            monkeypatch.setattr(importlib.import_module(f"localai_cli.{m}"), "HOST", {"wsl": Wsl, "linux": Linux}[name]())
    return go


@pytest.fixture
def ctx(home):
    from localai_cli.config import Context
    c = Context()
    assert not c.warnings, c.warnings
    return c


@pytest.fixture
def eng(ctx):
    return ctx.engines["fake"]


@pytest.fixture
def install(ctx, eng):
    """install(ref) -> the finished job."""
    from localai_cli import builds
    from localai_cli.jobs import JobRunner

    def go(ref, test=True, wait=True):
        job = JobRunner().start("fake", f"build {ref}", eng.log_dir / "install.log",
                                lambda j: builds.install(ctx, eng, ref, j, test))
        while wait and job.status == "running":
            time.sleep(0.05)
        return job
    return go


def call(path, body=None, port=28741, timeout=60):
    """(status, text) of a request to the provider."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


class Served:
    """The provider with a real ServerManager, driven the way headless.py drives it."""

    def __init__(self, ctx):
        import threading
        from localai_cli.controller import Controller, MainThreadQueue
        from localai_cli.provider import make_router
        from localai_cli.server import ServerManager
        self.ctx, self.mgr, self.said, self.stop_ev = ctx, ServerManager(ctx), [], threading.Event()
        q = MainThreadQueue()
        ctl = self.ctl = Controller(ctx, self.mgr, lambda p: q.call(self.mgr.start, p), self.said.append, self.stop_ev.is_set)
        self.router, _ = make_router(ctx, self.mgr, ctl.ensure, lambda: "fake-small", self.mgr.touch, unload=ctl.unload)
        assert self.router.start() is None

        def loop():
            while not self.stop_ev.is_set():
                q.run_pending()
                self.mgr.poll()
                time.sleep(0.02)
        self.thread = threading.Thread(target=loop)
        self.thread.start()

    def chat(self, text, model="fake-small", stream=True, path="/v1/chat/completions", **kw):
        body = {"model": model, "stream": stream, **kw}
        body.update({"input": text} if path == "/v1/responses" else {"messages": [{"role": "user", "content": text}]})
        return call(path, body)

    def wait_phase(self, *phases, s=10):
        t0 = time.time()
        while self.mgr.state.phase not in phases:
            assert time.time() - t0 < s, f"still {self.mgr.state.phase}"
            time.sleep(0.02)

    def close(self):
        self.stop_ev.set()
        self.thread.join(10)
        self.router.stop()
        self.mgr.shutdown()


@pytest.fixture
def served(ctx, install):
    assert install("v1", test=False).status == "ok"
    s = Served(ctx)
    yield s
    s.close()
