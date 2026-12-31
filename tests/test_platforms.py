"""platforms/: what the program asks the operating system for, on native Linux and under WSL2."""
import os
import signal
import socket
import subprocess
import sys
import time

import pytest
from conftest import REPO

from localai_cli.platforms import HOST
from localai_cli.platforms import linux as linux_mod
from localai_cli.platforms.linux import Linux
from localai_cli.platforms.wsl import Wsl


def test_a_group_ends_with_everything_it_started():
    p = subprocess.Popen(["sh", "-c", "sleep 60 & echo $!; wait"], stdout=subprocess.PIPE, text=True, **HOST.spawn(group=True))
    child = int(p.stdout.readline())
    HOST.end_group(p.pid)
    p.wait(5)
    end = time.time() + 5
    while HOST.command(child) and time.time() < end:
        time.sleep(0.02)
    assert not any("sleep" in a for a in HOST.command(child))
    with pytest.raises(OSError):
        while time.time() < end:                  # a killed process counts until the system has cleaned it up
            HOST.end_group(p.pid)
            time.sleep(0.02)


def test_a_tied_child_ends_with_its_parent():
    code = ("import subprocess, os; from localai_cli.platforms import HOST; "
            "p = subprocess.Popen(['sleep', '60'], **HOST.spawn(tied=True)); print(p.pid, flush=True); os.kill(os.getpid(), 9)")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO / "cli", stdout=subprocess.PIPE, text=True)
    end = time.time() + 5
    while HOST.command(int(r.stdout)) and time.time() < end:
        time.sleep(0.02)
    assert r.returncode == -signal.SIGKILL and not any("sleep" in a for a in HOST.command(int(r.stdout)))


def test_become_leaves_no_trace_of_python():
    """An engine that inherits an ignored SIGPIPE behaves differently from one started by a shell."""
    code = "from localai_cli.platforms import HOST; import os; print(os.getpid()); HOST.become(['sh', '-c', 'echo $$; grep SigIgn /proc/$$/status'])"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO / "cli", capture_output=True, text=True).stdout.split()
    assert out[0] == out[1] and int(out[3], 16) & (1 << signal.SIGPIPE - 1) == 0, out


def test_ports_and_processes():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert HOST.port_pids(port) == [os.getpid()] and HOST.port_pid(port) == os.getpid()
    assert HOST.port_pid(port) is None
    assert any("pytest" in a for a in HOST.command(os.getpid())) and time.time() - HOST.started_at(os.getpid()) < 3600
    gib, seconds = HOST.usage(os.getpid())
    assert 0 < gib < 10 and seconds > 0
    assert HOST.command(2**22 + 1) == [] and HOST.usage(2**22 + 1) is None and HOST.started_at(2**22 + 1) == 0


def test_locks_and_links(tmp_path):
    a, b = open(tmp_path / "l", "w"), open(tmp_path / "l")
    HOST.lock(a)
    with pytest.raises(BlockingIOError):
        HOST.lock(b, shared=True)
    HOST.unlock(a)
    HOST.lock(b, shared=True)
    b.close()
    a.close()
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        HOST.point(tmp_path / "current", tmp_path / name)
        assert (tmp_path / "current").resolve().name == name
    assert sorted(p.name for p in tmp_path.iterdir()) == ["current", "l", "one", "two"]


def test_the_machine():
    free, total = HOST.mem_gib()
    assert 0 < free <= total and HOST.cores() >= 1 and isinstance(HOST.cpu()[1], list)


def test_what_is_different_under_wsl(monkeypatch, tmp_path):
    for name in ("xdg-open", "wslview", "wl-copy", "clip.exe"):
        (tmp_path / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {tmp_path}/ran; [ {name} = clip.exe ] || exit 0; cat >> {tmp_path}/clip\n')
        (tmp_path / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    for host, opener in ((Linux(), "xdg-open"), (Wsl(), "wslview")):
        (tmp_path / "ran").write_text("")
        assert host.open("http://x") and host.copy("ä")
        end = time.time() + 5
        while f"{opener} http://x" not in (tmp_path / "ran").read_text():
            assert time.time() < end
            time.sleep(0.02)
        assert ("clip.exe" in (tmp_path / "ran").read_text()) == (host.id == "wsl")
    assert (tmp_path / "clip").read_bytes() == "ä".encode("utf-16-le")

    monkeypatch.setattr("localai_cli.platforms.base.output", lambda *a: "PCI\\VEN_8086&DEV_7D67&X|1.0\nPCI\\VEN_8086&DEV_E211&X|32.0.101.8976")
    monkeypatch.setattr(linux_mod, "output", lambda *a: "7.1.0")
    assert Wsl().driver_version("8086:e211") == "32.0.101.8976" and Linux().driver_version("8086:e211") == "kernel 7.1.0"
    assert (Linux().windows_tools, Linux().windows_driver, Wsl().windows_tools, Wsl().windows_driver) == (False, False, False, True)
