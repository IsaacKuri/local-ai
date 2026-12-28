"""The download queue, and dependencies that a platform brings along."""
import asyncio
import os
import subprocess
import threading
import time
import tomllib

import pytest
from conftest import REPO

from localai_cli import config
from localai_cli.config import DepSpec, Gpu
from localai_cli.jobs import JobRunner


def until(cond, s=10):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < s
        time.sleep(0.01)


@pytest.fixture
def queue(home):
    """A runner whose jobs end when their gate opens: add(name) -> job, gates[name].set()."""
    r, gates, order = JobRunner(), {}, []

    def add(name, engine="fake", **kw):
        gates[name] = threading.Event()

        def work(job):
            order.append(name)
            while not gates[name].wait(0.01):
                if job.cancel.is_set():
                    return None
            return "broken" if name == "bad" else None
        return r.start(engine, f"download {name}", home / f"{engine}.log", work, **{"queue": True, **kw})
    r.add, r.gates, r.order = add, gates, order
    yield r
    r.cancel_all()


def test_downloads_wait_their_turn(queue):
    a, bad, c, other = queue.add("a"), queue.add("bad"), queue.add("c"), queue.add("x", engine="second")
    assert [j.status for j in (a, bad, c, other)] == ["running", "queued", "queued", "running"]     # one line per engine
    assert queue.add("bad") == "download bad is already queued"
    assert queue.add("build", queue=False) == "fake is busy: download a"
    assert queue.retry(c) == "download c is still queued"
    queue.gates["a"].set()
    until(lambda: bad.status == "running")
    queue.gates["bad"].set()                                # one that fails doesn't hold up the rest
    until(lambda: c.status == "running")
    queue.gates["c"].set()
    until(lambda: c.status == "ok")
    assert (a.status, bad.status) == ("ok", "failed") and [n for n in queue.order if n != "x"] == ["a", "bad", "c"]
    queue.gates["bad"].clear()
    again = queue.retry(bad)
    assert again.status == "running" and again.retry_of == bad.id


def test_leaving_the_queue(queue):
    a, b, c, d = (queue.add(n) for n in "abcd")
    queue.stop(b)
    assert b.status == "cancelled" and not b.log_started and a.status == "running"
    queue.stop(a)
    until(lambda: c.status == "running")
    queue.cancel_all()                                      # closing the app: nothing new starts
    until(lambda: c.status == "cancelled")
    time.sleep(0.1)
    assert d.status == "cancelled" and queue.order == ["a", "c"] and not queue.active(queued=True)


def test_queue_in_the_ui(ctx, install, monkeypatch):
    install("v1", test=False)
    from localai_cli import models as mdl
    from localai_cli.app import LocalAIApp, MainScreen
    gate = threading.Event()
    monkeypatch.setattr(mdl, "download", lambda ctx, eng, m, job: gate.wait(20) and None)
    monkeypatch.setattr(mdl, "verify", lambda ctx, eng, m, job: None)

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 40)) as pilot:
            async def wait(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20
                    await pilot.pause(0.05)
            await wait(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            e = app.ctx.engines["fake"]
            m = e.models["fake-model"]
            app._model_action(e, m, "download")
            app._model_action(e, m, "verify")
            first, second = app.jobs.jobs
            assert (first.status, second.status) == ("running", "queued")
            menu = "\n".join(str(o.prompt) for o in app.build_downloads_menu() if o)
            assert "Now (1)" in menu and "Waiting (1)" in menu and "This session" not in menu
            assert "Starts when these are done" in str(app.downloads_detail(f"dl:job:{second.id}"))
            await pilot.pause(0.3)
            assert "1 more waiting" in str(app.screen.query_one("#side-status").render())
            app.downloads_action(f"dl:job:{second.id}")
            await wait(lambda: app.screen.query("#modal-choices"))
            app.screen.dismiss("unqueue")
            await wait(lambda: second.status == "cancelled")
            gate.set()
            await wait(lambda: first.status == "ok")
            app.exit()
    asyncio.run(go())


# ---------------------------------------------------------------- dependencies
@pytest.mark.parametrize("engine", ["llama-cpp", "strata", "vllm"])
def test_nothing_of_nvidia_is_installed_in_wsl(engine):
    gpu = Gpu(**{"id": "g", "vendor": "nvidia", "arch": "sm_89", "pci": "10de:2684", "name": "RTX 4090", "vram_gib": 24})
    specs = [DepSpec(**{"name": d["id"], **d}) for d in tomllib.loads((REPO / f"engines/{engine}/deps.toml").read_text())["dep"]]
    for plat, wanted in (("wsl", False), ("linux", True)):
        found = {d.id: plat not in d.not_needed for d in specs if d.applies(gpu, plat) and ("nvidia" in d.id or "cuda" in d.id)}
        assert found and set(found.values()) == {wanted}, (plat, found)


def test_the_helper_refuses_the_cuda_package_in_wsl(tmp_path):
    """Also when it is run by hand. The fake grep makes any machine look like WSL; the fake sudo installs nothing."""
    for name, body in (("grep", "exit 0"), ("sudo", 'echo "$@" >> "$ASKED"'), ("apt-get", 'echo "$@" >> "$ASKED"')):
        (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ASKED": str(tmp_path / "asked")}
    for dep in ("cuda-toolkit", "nvidia-driver"):
        r = subprocess.run([REPO / "engines/llama-cpp/helpers/deps.sh", "install", dep], env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "Windows" in r.stdout + r.stderr, (dep, r)
    assert not (tmp_path / "asked").exists()


def test_a_missing_nvidia_driver_is_said(tmp_path):
    (tmp_path / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
    (tmp_path / "nvidia-smi").chmod(0o755)
    run = lambda path: subprocess.run([REPO / "engines/llama-cpp/helpers/deps.sh", "check", "nvidia-driver"], capture_output=True,
                                      text=True, timeout=30, env={**os.environ, "PATH": path})
    r = run(f"{tmp_path}:{os.environ['PATH']}")
    assert r.returncode == 1 and "no GPU answered" in r.stdout
    if not any(os.access(f"{d}/nvidia-smi", os.X_OK) for d in [*os.environ["PATH"].split(":"), "/usr/lib/wsl/lib"]):
        r = run(os.environ["PATH"])
        assert r.returncode == 1 and "no NVIDIA driver visible" in r.stdout


def test_not_needed_is_not_missing(ctx, eng, home, monkeypatch):
    from localai_cli import engine_cli
    helper = home / "deps.sh"
    helper.write_text("#!/bin/sh\necho 'missing: it'\nexit 1\n")
    helper.chmod(0o755)
    monkeypatch.setattr(eng, "deps_helper", helper)
    monkeypatch.setattr(eng, "deps", [DepSpec("driver", "Driver", sudo=False, not_needed={"wsl": "Windows has it"}),
                                      DepSpec("tools", "Tools")])
    for plat, missing in (("wsl", ["tools"]), ("linux", ["driver", "tools"])):
        monkeypatch.setattr(config, "platform_id", lambda: plat)
        rows = engine_cli.deps(ctx, eng)
        assert [r["id"] for r in rows if not r["ok"]] == missing
        assert [r["id"] for r in rows if r["install_command"]] == missing
    monkeypatch.setattr(config, "platform_id", lambda: "wsl")
    assert engine_cli.deps(ctx, eng)[0]["detail"] == "not needed on WSL2: Windows has it · missing: it"
