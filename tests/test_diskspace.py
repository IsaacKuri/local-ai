"""WSL's disk file: when to tell the user it could shrink, and what to tell them."""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localai_cli import diskspace as ds

G = 1 << 30


def disk(file, used, free=400, total=1000, distro="Ubuntu"):
    return ds.WslDisk(distro, Path("/mnt/c/Users/x/wsl/ext4.vhdx"), file * G, used * G, free * G, total * G)


@pytest.mark.parametrize("d,tell", [(disk(567, 157, 69), True), (disk(160, 157), False), (disk(200, 155), False),
                                    (disk(210, 155), True), (disk(175, 157, free=60), True), (disk(165, 157, free=60), False),
                                    (disk(100, 157), False)])
def test_when_to_tell(d, tell):
    assert d.excessive is tell and d.slack >= 0


def test_help_has_the_commands_and_the_warnings():
    t = ds.shrink_help(disk(567, 157, distro="My Distro"))
    assert "about 410 GiB" in t and "C:" in t and 'wsl --manage "My Distro" --compact' in t
    assert t.index("Before you start") < t.index("wsl --shutdown") and all(w in t for w in ds.WARNINGS)


def test_disk_file_comes_from_the_registry(monkeypatch):
    out = {"v": ""}
    monkeypatch.setattr(ds, "is_wsl", lambda: True)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(ds.Path, "is_mount", lambda p: str(p) == "/mnt/d")
    monkeypatch.setattr(ds.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out["v"], ""))
    find = ds.host_disk_uncached
    for v, want in ((r"D:\wsl\{ab}|ext4.vhdx" + "\r\n", "/mnt/d/wsl/{ab}/ext4.vhdx"), (r"\\?\D:\a b|" + "\r\n", "/mnt/d/a b/ext4.vhdx"),
                    (r"E:\wsl|ext4.vhdx", None), ("", None)):
        out["v"] = v
        assert find() == (Path(want) if want else None)
    monkeypatch.setenv("WSL_DISTRO_NAME", "x'; calc; '")
    out["v"] = r"D:\wsl|ext4.vhdx"
    assert find() is None


def test_free_space_counts_what_linux_can_reuse(monkeypatch, tmp_path):
    usage = type("U", (), {"free": 800 * G})
    monkeypatch.setattr(ds.shutil, "disk_usage", lambda p: usage)
    monkeypatch.setattr(ds.os, "stat", lambda p, **k: type("S", (), {"st_dev": 1}))
    monkeypatch.setattr(ds.Path, "exists", lambda p: True)
    monkeypatch.setattr(ds, "wsl_disk", lambda: disk(567, 157, 69))
    assert ds.free_bytes(tmp_path) == (69 + 410) * G
    monkeypatch.setattr(ds, "wsl_disk", lambda: disk(567, 157, 700))
    assert ds.free_bytes(tmp_path) == 800 * G
    monkeypatch.setattr(ds, "wsl_disk", lambda: None)
    assert ds.free_bytes(tmp_path) == 800 * G


def test_ui_tells_once_and_shows_the_steps(ctx, monkeypatch):
    from localai_cli.app import LocalAIApp
    from localai_cli.screens import ConfirmScreen
    now = {"d": disk(567, 157, 69)}
    monkeypatch.setattr(ds, "wsl_disk", lambda: now["d"])

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            told = lambda: [n for n in app._notifications if "Windows could get back" in n.message]
            t0 = time.time()
            while not told():
                assert time.time() - t0 < 20
                await pilot.pause(0.05)
            app.disk_changed()
            await pilot.pause(0.5)
            assert len(told()) == 1                      # the same amount isn't repeated
            now["d"] = disk(667, 157, 69)
            app.disk_changed()
            while len(told()) < 2:
                assert time.time() - t0 < 20
                await pilot.pause(0.05)
            app.show_wsl_disk()
            while not (isinstance(app.screen, ConfirmScreen) and app.screen.query("#modal-choices")):
                assert time.time() - t0 < 20
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            assert "--compact" in str(app.screen.body) and [c[0] for c in app.screen.choices] == ["close", "copy"]
            await pilot.press("down", "enter")
            await pilot.pause(0.2)
            assert app.clipboard == now["d"].commands
            app.exit()
    asyncio.run(go())


def test_command_on_native_linux(ctx):
    import os
    from conftest import REPO
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli"), "WSL_DISTRO_NAME": ""}
    r = subprocess.run([sys.executable, "-m", "localai_cli", "settings", "disk", "--json"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout) == {"wsl": False}, r.stderr
