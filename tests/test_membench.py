"""Memory speed: the measurements run, a crashing driver is survived, and the limits come out right."""
import asyncio
import json
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import pytest

from localai_cli import membench as mb
from localai_cli import recommend as rec
from localai_cli.config import USER_CARDS_DIR, ModelFit, QuantFit

SPEEDS = dict(vram_gbs=400, ram_gbs=80, disk_gbs=4, when="2026-01-01 10:00", gpu="Test card")
GB = 1e9 / 2**30          # one GB in GiB


def result(file_gib, share, fit=rec.GPU, off=0.0):
    return rec.QuantResult(QuantFit("q", file_gib, 0), None, fit, 0, 0, 0, False, offload_gib=off, read_share=share)


@pytest.mark.parametrize("params,read,file,want", [("35B-A3B", 0, 19, 3 / 35), ("21B-A3.6B", 0, 11, 3.6 / 21), ("30B", 0, 18, 0),
                                                   ("30B", 9, 18, 0.5), ("", 0, 5, 0), ("35B-A3B", 40, 20, 1)])
def test_share_read_per_token(params, read, file, want):
    assert rec.read_share(NS(params=params, fit=ModelFit(file_gib=file, read_gib=read))) == pytest.approx(want)


def test_limits():
    s = mb.Speeds(**SPEEDS)
    assert rec.speed_limit(result(16 * GB, 1), s) == pytest.approx(25)
    assert rec.speed_limit(result(16 * GB, 1, rec.PARTIAL, off=8 * GB), s) == pytest.approx(1 / (8 / 400 + 8 / 80))
    assert rec.speed_limit(result(16 * GB, 0), s) == 0                       # not known how much is read
    assert rec.speed_limit(result(16 * GB, 1, rec.NONE), s) == 0
    assert rec.speed_limit(result(16 * GB, 1), None) == 0
    assert rec.speed_limit(result(16 * GB, 1, rec.PARTIAL, off=8 * GB), mb.Speeds(vram_gbs=400)) == 0


def test_ram_and_disk_are_read(tmp_path):
    assert mb.measure_ram(256 * mb.MIB) > 0.5
    f = tmp_path / "m.bin"
    f.write_bytes(b"x" * (80 * mb.MIB))
    gbs, _ = mb._read_files([f], 0.2)
    assert gbs > 0


real_popen = subprocess.Popen


def child(monkeypatch, code):
    monkeypatch.setattr(mb.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, "-c", code], **kw))


def test_a_crashing_driver_leaves_the_rest_usable(ctx, monkeypatch):
    child(monkeypatch, "import os\nprint('driver banner')\nprint('{\"stage\": \"vram\"}', flush=True)\nos.abort()")
    with pytest.raises(RuntimeError, match="GPU memory: the test stopped"):
        mb.run(ctx)
    assert mb.load(ctx.gpu) is None                                          # nothing half-measured is saved
    lines = [{"stage": "vram"}, {"stage": "vram", "gbs": 0, "note": "OpenCL is not installed"}, {"stage": "ram"},
             {"stage": "ram", "gbs": 80, "note": ""}, {"stage": "disk"}, {"stage": "disk", "gbs": 4, "note": ""}]
    child(monkeypatch, "print(" + repr("\n".join(map(json.dumps, lines))) + ")")
    (USER_CARDS_DIR / "test-card.toml").write_text('[card]\nname = "Test card"\npci_ids = ["ffff:0001"]\nbandwidth_gbs = 450\n')
    stages = []
    s = mb.run(ctx, stages.append)
    assert (s.vram_gbs, s.vram_listed, s.ram_gbs, s.disk_gbs) == (450, True, 80, 4) and len(stages) == 3
    assert mb.load(ctx.gpu) == s and "listed for the card" in "\n".join(rec.speed_lines(s))


def test_damaged_result_file_is_ignored(ctx):
    mb.FILE.parent.mkdir(parents=True, exist_ok=True)
    for bad in ("{", "[]", '{"ffff:0001": 3}'):
        mb.FILE.write_text(bad)
        assert mb.load(ctx.gpu) is None


def test_ui(ctx, monkeypatch):
    from textual.widgets import ContentSwitcher, OptionList, Static
    from localai_cli.app import LocalAIApp, MainScreen
    ran = []

    def fake(c, on_stage):
        ran.append(1)
        on_stage("GPU memory")
        time.sleep(0.5)
        s = mb.Speeds(**SPEEDS)
        mb.save(c.gpu, s)
        return s
    monkeypatch.setattr(mb, "run", fake)

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20
                    await pilot.pause(0.05)
            await until(lambda: isinstance(app.screen, MainScreen) and app.screen.query("#bench-menu"))
            app.screen.query_one("#nav").index = MainScreen.VIEWS.index("bench")
            await until(lambda: app.screen.query_one("#content", ContentSwitcher).current == "bench")
            menu = app.screen.query_one("#bench-menu", OptionList)
            await until(lambda: menu.option_count)
            menu.focus()
            text = lambda: str(app.screen.query_one("#bench-detail", Static).render())
            await pilot.press("end")
            await until(lambda: "not measured yet" in text())
            phase = app.manager.state.phase
            app.manager.state.phase = "ready"                                # a model runs: refused
            app.memory_bench()
            app.manager.state.phase = phase
            assert not ran
            await pilot.press("enter")
            await until(lambda: "measuring GPU memory" in text())
            assert "memory speed test" in app._provider_start(None)          # a request doesn't load a model meanwhile
            await until(lambda: "400.0 GB/s" in text() and "Models that fit" in text())
            assert ran == [1]
            app.exit()
    asyncio.run(go())


def test_command(ctx, capsys):
    from localai_cli import bench_cli
    assert bench_cli.run(["memory", "--show"]) == 1
    mb.save(ctx.gpu, mb.Speeds(**SPEEDS))
    capsys.readouterr()
    assert bench_cli.run(["memory", "--show", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["vram_gbs"] == 400 and isinstance(d["models"], list)


def test_tables_fit_the_panel_of_a_120_column_terminal():
    rows = [rec.SpeedRow("engine", "Some-Model-35B-A3B", "A-very-long-quantization", 1234.0, 107, 17.2), rec.SpeedRow("engine", "Other", "Q4", 0, 0, 0)]
    lines = rec.speed_lines(mb.Speeds(**SPEEDS)) + rec.speed_table(rows)
    tabular = [x for x in lines if not x.startswith(("limit:", "measured:", "load:", "A dense"))]
    assert max(map(len, tabular)) <= 39, max(tabular, key=len)
