"""platforms/windows.py on Windows itself, and the parts of its setup that can be checked anywhere."""
import os
import signal
import socket
import subprocess
import sys
import time

import pytest
from conftest import REPO

from localai_cli import winsetup
from localai_cli.platforms import HOST

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def until(cond, s=10):
    end = time.time() + s
    while not cond():
        assert time.time() < end
        time.sleep(0.02)


# ------------------------------------------------------------------ setup --
def test_cards_are_looked_up_like_in_the_installer():
    g, known = winsetup.resolve("8086:e211", "Intel(R) Arc(TM) Pro B60 Graphics", 0)
    assert known and (g.vendor, g.arch, g.vram_gib, g.profile) == ("intel", "bmg-g21", 24, "intel-arc-pro-b60")
    g, known = winsetup.resolve("10de:ffff", "NVIDIA Something", 12 * 2**30 - 5)
    assert not known and (g.vendor, g.vram_gib) == ("nvidia", 12)


def test_the_registry_it_writes(home, monkeypatch, capsys):
    from localai_cli.config import load_gpus
    cards = [("8086:7d67", "Intel(R) Graphics", 0), ("8086:e211", "B60", 0), ("8086:e211", "B60", 0), ("1414:008e", "Remote", 0)]
    monkeypatch.setattr(HOST, "graphics_cards", lambda: cards, raising=False)
    winsetup.gpus()
    gpus, selected = load_gpus()
    assert [(g.id, g.nth, g.kind) for g in gpus] == [("gpu0", 0, "discrete"), ("gpu1", 1, "discrete")] and selected == "gpu0"
    assert gpus[1].name.endswith("#2")
    from localai_cli.config import save_selected_gpu
    save_selected_gpu("gpu1")
    winsetup.gpus()                                   # detecting again keeps the choice
    assert load_gpus()[1] == "gpu1"
    monkeypatch.setattr(HOST, "graphics_cards", lambda: cards[:1], raising=False)
    winsetup.gpus()                                   # an integrated one counts when it is the only one
    assert [g.kind for g in load_gpus()[0]] == ["integrated"]


# -------------------------------------------------------------- processes --
@windows
def test_a_group_ends_with_everything_it_started():
    code = ("import subprocess; from localai_cli.platforms import HOST; HOST.prepare(); "
            f"p = subprocess.Popen({SLEEP!r}); print(p.pid, flush=True); p.wait()")
    for kill in (False, True):
        p = subprocess.Popen([sys.executable, "-c", code], cwd=REPO / "cli", stdout=subprocess.PIPE, text=True, **HOST.spawn(group=True))
        child = int(p.stdout.readline())
        assert HOST.command(child)
        HOST.end_group(p.pid, kill=kill)
        p.wait(5)
        until(lambda: not HOST.command(child))
        with pytest.raises(ProcessLookupError):
            HOST.end_group(p.pid)


@windows
def test_a_tied_child_ends_with_its_parent():
    code = (f"import subprocess, os; from localai_cli.platforms import HOST; p = subprocess.Popen({SLEEP!r}, **HOST.spawn(group=True, tied=True)); "
            "print(p.pid, flush=True); os._exit(3)")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO / "cli", stdout=subprocess.PIPE, text=True, timeout=30)
    assert r.returncode == 3
    until(lambda: not HOST.command(int(r.stdout)))


@windows
def test_become_waits_and_passes_the_code_on():
    code = ("import sys; from localai_cli.platforms import HOST; "
            "HOST.become([sys.executable, '-c', {!r}])")
    for inner, rc in (("print('hello'); raise SystemExit(7)", 7), ("import os; os._exit(-1073741819)", 0xC0000005)):
        r = subprocess.run([sys.executable, "-c", code.format(inner)], cwd=REPO / "cli", stdout=subprocess.PIPE, text=True, timeout=30)
        assert r.returncode == rc and ("hello" in r.stdout) == (rc == 7)


@windows
@pytest.mark.parametrize("kill", [False, True])
def test_a_command_that_became_ends_with_its_helper(kill):
    """Politely the command gets the signal and decides; by force nothing stays behind."""
    inner = ("import signal, sys, time\nsignal.signal(signal.SIGBREAK, lambda *_: (print('bye', flush=True), sys.exit(5)))\n"
             "import os; print(os.getpid(), flush=True)\nwhile True: time.sleep(0.05)")
    p = subprocess.Popen([sys.executable, "-c", f"import sys; from localai_cli.platforms import HOST; HOST.become([sys.executable, '-c', {inner!r}])"],
                         cwd=REPO / "cli", stdout=subprocess.PIPE, text=True, **HOST.spawn(group=True))
    pid = int(p.stdout.readline())
    gib, seconds = HOST.usage(p.pid)
    assert gib > HOST.usage(pid)[0] > 0
    HOST.end_group(p.pid, kill=kill)
    rc = p.wait(10)
    until(lambda: not HOST.command(pid))
    assert kill or (rc == 5 and "bye" in p.stdout.read())


@windows
def test_ports_and_processes():
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        with socket.socket(family) as s:
            s.bind((address, 0))
            s.listen()
            port = s.getsockname()[1]
            assert HOST.port_pids(port) == [os.getpid()]
        assert HOST.port_pid(port) is None
    p = subprocess.Popen([*SLEEP, "with space", 'quo"te', "ü"])
    try:
        until(lambda: HOST.command(p.pid))
        assert HOST.command(p.pid)[-4:-1] == ["with space", 'quo"te', "ü"] and HOST.command(p.pid)[-1].lower().endswith("python.exe")
        assert abs(HOST.started_at(p.pid) - time.time()) < 10
        HOST.end(p.pid)
        p.wait(5)
        assert HOST.command(p.pid) == [] and HOST.usage(p.pid) is None and HOST.started_at(p.pid) == 0
    finally:
        p.kill()


# ------------------------------------------------------------------ files --
@windows
def test_locks_leave_the_text_readable(tmp_path):
    a = open(tmp_path / "l", "a+")
    HOST.lock(a)
    a.write("who")
    a.flush()
    with open(tmp_path / "l") as b:
        for shared in (True, False):
            with pytest.raises(BlockingIOError):
                HOST.lock(b, shared=shared)
        assert b.read() == "who"
        HOST.unlock(a)
        HOST.unlock(a)                                # not locked any more: nothing happens
        HOST.lock(b, shared=True)
        with open(tmp_path / "l") as c:
            HOST.lock(c, shared=True)
            with pytest.raises(BlockingIOError):
                HOST.lock(a)
    HOST.lock(a)                                      # closing a file frees its lock
    a.close()


@windows
def test_links_and_replacing(tmp_path):
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "f").write_text(name)
        HOST.point(tmp_path / "current", tmp_path / name)
        assert (tmp_path / "current").resolve().name == name and (tmp_path / "current/f").read_text() == name
    (tmp_path / "current").unlink()                   # the link goes, the folder stays
    assert (tmp_path / "two/f").is_file() and HOST.dir_size(tmp_path / "one") == 3
    (tmp_path / "new").write_text("2")
    held = open(tmp_path / "one/f")
    with pytest.raises(PermissionError):
        HOST.replace(tmp_path / "new", tmp_path / "one/f")
    held.close()
    HOST.replace(tmp_path / "new", tmp_path / "one/f")
    assert (tmp_path / "one/f").read_text() == "2"


@windows
def test_a_log_starts_over_while_others_write_it(tmp_path):
    from localai_cli.enginelog import RotatingLog
    a, b = (RotatingLog(tmp_path / "engine.log", cap=2000, keep=3) for _ in range(2))
    for i in range(100):
        a.write("x", f"a{i} ä")
        b.write("x", f"b{i}")
    a.close()
    b.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["engine.log", "engine.log.1", "engine.log.2"]
    assert "b99" in (tmp_path / "engine.log").read_text(encoding="utf-8")


@windows
def test_reading_past_the_cache(tmp_path):
    import mmap
    data = os.urandom(3 << 20)
    (tmp_path / "f").write_bytes(data)
    fd, direct = HOST.open_direct(tmp_path / "f")
    with mmap.mmap(-1, 1 << 20) as buf:
        assert HOST.read_at(fd, buf, 1 << 20) == 1 << 20 and buf[:] == data[1 << 20:2 << 20]
        assert HOST.read_at(fd, buf, 3 << 20) == 0
    os.close(fd)


@windows
def test_the_machine():
    free, total = HOST.mem_gib()
    name, flags = HOST.cpu()
    assert 0 < free <= total and name and isinstance(flags, list) and HOST.cores() >= 1
    assert signal.SIGBREAK in HOST.exit_signals and all(d.is_dir() for d in HOST.folders()[:2])


@windows
def test_who_reads_a_file_while_it_is_replaced_gets_all_of_it(tmp_path):
    """A failed read would count as a missing file: default settings, no API keys."""
    code = ("import sys, time; from pathlib import Path; from localai_cli.config import write_atomic\n"
            "end = time.time() + 3\nwhile time.time() < end: write_atomic(Path(sys.argv[1]), 'x' * 5000)")
    f = tmp_path / "settings.json"
    f.write_text("x" * 5000)
    p = subprocess.Popen([sys.executable, "-c", code, str(f)], cwd=REPO / "cli")
    reads = 0
    while p.poll() is None:
        assert HOST.read_text(f) == "x" * 5000
        reads += 1
    assert p.returncode == 0 and reads > 100


@windows
def test_the_editor(monkeypatch, tmp_path):
    for k in ("VISUAL", "EDITOR"):
        monkeypatch.delenv(k, raising=False)
    assert HOST.editor() == ["notepad.exe"]
    (tmp_path / "my editor.exe").touch()
    monkeypatch.setenv("EDITOR", str(tmp_path / "my editor.exe"))
    assert HOST.editor() == [str(tmp_path / "my editor.exe")]
    monkeypatch.setenv("EDITOR", f'"{tmp_path}\\my editor.exe" --wait')
    assert HOST.editor() == [str(tmp_path / "my editor.exe"), "--wait"]


@windows
def test_deleting_read_only_files_and_links(ctx):
    import _winapi

    from localai_cli import storage
    md = ctx.cfg.models_dir
    (md / "old/sub").mkdir(parents=True)
    (md / "old/sub/a").write_text("1")
    (md / "single").write_text("1")
    for f in (md / "old/sub/a", md / "single"):
        os.chmod(f, 0o444)
    elsewhere = md.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep").write_text("1")
    _winapi.CreateJunction(str(elsewhere), str(md / "linked"))
    for name in ("old", "single", "linked"):
        storage._delete_other(ctx, md / name)
        assert not os.path.lexists(md / name)
    assert (elsewhere / "keep").is_file()


@windows
def test_the_background_service(home, monkeypatch):
    import winreg

    from localai_cli import winservice as sv
    monkeypatch.setattr(sv, "RUN_KEY", r"Software\ik-local-ai-test")       # not the user's own sign-in programs
    try:
        assert sv.registered() == "" and sv.status().startswith("not installed")
        sv.command("install")
        pid = sv.running()
        assert pid and "background.pyw" in sv.registered() and "background.pyw" in " ".join(HOST.command(pid))
        until(lambda: HOST.port_pid(28741), 30)                            # the provider answers
        sv.start()
        assert sv.running() == pid                                         # one is enough
        sv.command("restart")
        assert sv.running() not in (None, pid)
        until(lambda: HOST.port_pid(28741), 30)
        sv.command("remove")
        until(lambda: not HOST.port_pid(28741))                            # the provider ends with it
        assert sv.running() is None and sv.registered() == ""
        sv.command("remove")
    finally:
        sv.stop()
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sv.RUN_KEY)
