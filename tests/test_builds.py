"""Side-by-side builds: a failure never touches the active build; rollback is instant."""
import json
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from localai_cli import builds, headless, sandbox, tune, updates


def versions(eng):
    return sorted(p.name.split("-2")[0] for p in (builds.root(eng) / "versions").iterdir())


def active(ctx, eng):
    return updates.installed_version(ctx, eng)


def test_install_upgrade_rollback(ctx, eng, install, home):
    job = install("v1")
    assert job.status == "ok", list(job.lines)
    assert any("Load test passed" in x for x in job.lines)
    assert active(ctx, eng) == "v1" and builds.previous(eng) is None
    assert install("v2").status == "ok"
    assert active(ctx, eng) == "v2" and updates.load_state(eng).previous == "v1"
    assert (home / "data/activated").read_text().strip() == str(builds.current(eng))
    assert builds.rollback(ctx, eng) is None
    st = updates.load_state(eng)
    assert (active(ctx, eng), st.version, st.ref, st.previous) == ("v1", "v1", "v1", "v2")
    assert builds.rollback(ctx, eng) is None                       # and forward again
    assert active(ctx, eng) == "v2" and updates.load_state(eng).previous == "v1"
    assert install("v3").status == "ok"
    assert versions(eng) == ["v2", "v3"]                           # active + previous only


@pytest.mark.parametrize("ref,why", [("broken-build", "exit 2"), ("broken-load", "stopped while loading"),
                                     ("noise", "unreadable output")])
def test_failure_keeps_the_active_build(ctx, eng, install, ref, why):
    install("v1"), install("v2")
    job = install(ref)
    assert job.status == "failed" and why in job.message and "v2 is still installed" in job.message, job.message
    st = updates.load_state(eng)
    assert active(ctx, eng) == "v2" and versions(eng) == ["v1", "v2"]
    assert (st.version, st.previous, st.status, st.failed_ref) == ("v2", "v1", "ok", ref)


def test_cancel(ctx, eng, install):
    install("v1")
    job = install("hang-build", wait=False)
    while not any("building hang-build" in x for x in job.lines):
        time.sleep(0.05)
    assert install("v2").message.startswith("another install")     # one at a time, also across processes
    t0 = time.time()
    job.stop()
    while job.status == "running":
        assert time.time() - t0 < 10
        time.sleep(0.05)
    assert job.status == "cancelled" and active(ctx, eng) == "v1" and versions(eng) == ["v1"]


def test_disk_space_is_checked_first(ctx, eng, install):
    install("v1")
    eng.build_disk_gib = 1e6
    job = install("v2")
    assert "not enough disk space" in job.message and active(ctx, eng) == "v1"


def test_build_from_before_becomes_previous(ctx, eng, install, home):
    old = home / "data/engines/fake/src"
    old.mkdir(parents=True)
    (old / "version").write_text("v0\n")
    assert active(ctx, eng) == "v0"
    assert install("v1").status == "ok"
    assert active(ctx, eng) == "v1" and builds.previous(eng) == old
    assert builds.rollback(ctx, eng) is None and active(ctx, eng) == "v0"


def test_uninstall_removes_every_build(ctx, eng, install):
    from localai_cli.jobs import Job
    install("v1"), install("v2")
    assert builds.uninstall(ctx, eng, Job(1, "fake", "uninstall", eng.dir / "u.log")) == 0
    assert active(ctx, eng) is None and not (builds.root(eng) / "versions").exists()


def test_in_place_engine_keeps_its_rollback_target(ctx, eng, install):
    eng.isolated = False
    install("v1"), install("v2")
    assert install("broken-build").status == "failed"
    assert updates.load_state(eng).previous == "v1"
    install("v2")                                                  # a reinstall isn't an upgrade either
    assert updates.load_state(eng).previous == "v1"


@pytest.mark.skipif(not sandbox.can_isolate(), reason="bubblewrap doesn't work here")
def test_sandbox_hides_home_and_secrets(install, home):
    job = install("snoop", test=False)
    out = [x for x in job.lines if x.startswith("SNOOP")]
    assert job.status == "ok"
    # a write outside fails or lands in the sandbox's own temporary folder, depending on where the tests run
    assert out[1:] == ["SNOOP keys hidden", "SNOOP token=none", "SNOOP bus hidden"]
    assert not os.path.exists(os.path.expanduser("~/escaped")) and not (home / "escaped").exists()


def test_sandbox_can_be_required(install, monkeypatch):
    monkeypatch.setenv("IK_BUILD_SANDBOX", "require")
    monkeypatch.setattr(sandbox, "can_isolate", lambda: False)
    assert "bubblewrap" in install("v1").message


def test_bwrap_is_expected_in_ci():
    """CI installs bubblewrap: the sandbox test above must not be skipped there unnoticed."""
    if os.environ.get("CI") and sys.platform != "win32":
        assert shutil.which("bwrap") and sandbox.can_isolate()


def test_load_test_uses_the_name_the_engine_answers_to():
    class Picky(BaseHTTPRequestHandler):
        def reply(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {"data": [{"id": "my-model"}]})

        def do_POST(self):
            name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            ok = name == "my-model"
            self.reply(200 if ok else 404, {"choices": [{"message": {"content": "one two three"}}]} if ok else {"error": "unknown model"})

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Picky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert builds._ask(srv.server_port, served_model=True) is None
        assert "404" in builds._ask(srv.server_port)
    finally:
        srv.shutdown()


def test_a_trial_can_be_forced_on_an_experimental_engine(monkeypatch):
    seen = []
    monkeypatch.setattr(headless, "preflight", lambda ctx, eng, p, force: seen.append(force) or "stop here")
    ctx = SimpleNamespace(find_preset=lambda pid: (None, None, None))
    monkeypatch.setattr(tune.ms, "apply_overrides", lambda *a: (None, {}))
    for force in (False, True):
        with pytest.raises(tune.TrialError, match="stop here"):
            tune.run_trial(ctx, "p", {}, [], force=force)
    assert seen == [False, True]
