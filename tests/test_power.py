"""Power, energy per session, and the official benchmark with its result files."""
import importlib.util
import json
import re
import time
import types
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import REPO, linux_only

from localai_cli import official, power
from localai_cli.config import Gpu
from localai_cli.power import Energy, PowerMeter, Sessions, Track

T0 = 1_000_000.0


def steady(watts, seconds=20, t0=T0):
    t = Track()
    for i in range(seconds * 2 + 1):
        t.counter(5000 + watts * i / 2, t0 + i / 2)
    return t


def meter(gpu_w=100, cpu_w=50, seconds=20, t0=T0, **gpu):
    m = PowerMeter(Gpu(id="g", name="Card", vendor=gpu.pop("vendor", "nvidia"), **gpu))
    m.gpu_track = steady(gpu_w, seconds, t0) if gpu_w else Track()
    m.cpu_track = steady(cpu_w, seconds, t0) if cpu_w else Track()
    return m


# ------------------------------------------------------------------ energy --
def test_energy_between_two_moments():
    t = steady(100)
    assert t.between(T0 + 1.2, T0 + 4.7) == pytest.approx(350)
    assert t.between(T0 + 19, T0 + 21) == pytest.approx(200)           # just after the last reading
    assert t.between(T0 - 5, T0 + 1) is None and t.between(T0 + 1, T0 + 30) is None and t.between(T0 + 2, T0 + 2) is None
    assert Track().between(0, 1) is None and Track().watts is None


def test_a_counter_that_starts_again():
    t = Track()
    for i, j in enumerate((10, 110, 5, 105)):                          # the driver restarted
        t.counter(j, T0 + i)
    assert t.between(T0, T0 + 3) == pytest.approx(200)
    t = Track()
    for i, j in enumerate((900, 990, 80)):                             # it overflowed at 1000
        t.counter(j, T0 + i, wraps_at=1000)
    assert t.between(T0, T0 + 2) == pytest.approx(180)


def test_power_readings_add_up():
    t = Track()
    for i in range(5):
        t.watts_now(200, T0 + i)
    assert t.between(T0, T0 + 4) == pytest.approx(800)
    t.watts_now(200, T0 + 1000)                                        # a long gap isn't filled with a guess
    assert t.between(T0, T0 + 1000) == pytest.approx(1800)


def test_totals():
    assert Energy(100, 50, 1).total == 150 and Energy(None, 50, 1).total == 50
    assert Energy(20, 50, 1, shared=True).total == 50                  # an integrated GPU is part of the processor
    assert (Energy(1, 2, 3) + Energy(1, 2, 3)).watts == 1 and (Energy(1, None, 1) + Energy(1, 2, 1)).cpu is None
    assert power.tokens_per_watt(300, Energy(100, 50, 1)) == 2 and power.tokens_per_watt(300, None) is None
    assert meter().series(T0, T0 + 4) == [[T0 + 2, 100.0, 50.0], [T0 + 4, 100.0, 50.0]]
    assert meter(cpu_w=0).series(T0, T0 + 2) == [[T0 + 2, 100.0, None]]


def test_readings_from_windows():
    m = PowerMeter(Gpu(id="g", name="x", vendor="intel", pci="8086:e211"))
    for line in ("", "nonsense", "-1.000 -1.000 chip", "10.000 -1.000 chip"):
        m._windows(line)
    assert m.cpu_track.last and not m.gpu_track.last and m.available
    m._windows("11.0 500.0 card")
    assert m.gpu_track.last and m.gpu_scope == "card"
    m._windows("12.0 501.0 chip")
    assert m.gpu_scope == "chip" and m.gpu_name == "GPU chip"


def test_nvidia_smi_delivers_the_power():
    from localai_cli.stats import NvidiaSmiSampler
    s = NvidiaSmiSampler("10de:2684")
    s.parse("0, 0x268410DE, 1000, 50, 320.5")
    s.parse("0, 0x268410DE, 1000, 50, [N/A]")
    s.parse("0, 0x268410DE, 1000, 50")
    m = PowerMeter(Gpu(id="g", name="x", vendor="nvidia"), s)
    assert m.gpu_track is s.power and s.power.last and s.vram_bytes and m.gpu_scope == "card"


@linux_only
def test_linux_files(tmp_path):
    for i, (name, label) in enumerate((("package-0", ""), ("core", ""))):
        d = tmp_path / f"cap/intel-rapl:{i}"
        d.mkdir(parents=True)
        (d / "name").write_text(name)
    assert [d.name for d in power.rapl_packages(tmp_path / "cap")] == ["intel-rapl:0"] and power.rapl_packages(tmp_path / "none") == []
    for n in (1, 2):
        h = tmp_path / f"pci/0000:0{n}:00.0/hwmon/hwmon{n}"
        h.mkdir(parents=True)
        (h.parent.parent / "vendor").write_text("0x8086\n")
        (h.parent.parent / "device").write_text("0xe211\n")
        for k, label in ((1, "pkg"), (2, "card")):
            (h / f"energy{k}_input").write_text("1000000")
            (h / f"energy{k}_label").write_text(label)
    f = power.hwmon_file("8086:E211", 1, tmp_path / "pci")
    assert f.name == "energy2_input" and "hwmon2" in str(f)            # the whole card, of the second card
    assert power.hwmon_file("8086:e211", 2, tmp_path / "pci") is None and power.hwmon_file("1002:e211", 0, tmp_path / "pci") is None


# ---------------------------------------------------------------- sessions --
def state(phase="ready", started=1.0):
    return types.SimpleNamespace(engine=types.SimpleNamespace(id="e", name="E"), preset=types.SimpleNamespace(id="p", name="P"),
                                 phase=phase, started_at=started, pid=1)


def test_a_session_adds_up(tmp_path, monkeypatch):
    m, clock = meter(gpu_w=0, cpu_w=0), [T0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    s = Sessions(m, tmp_path / "s.jsonl")
    s.update(state("stopped"), False)
    assert s.now is None
    for i in range(61):                                                # 60 s at 150 W, 20 of them busy
        clock[0] = T0 + i
        m.gpu_track.counter(100 * i, clock[0])
        m.cpu_track.counter(50 * i, clock[0])
        s.update(state("starting" if i < 5 else "ready"), 20 < i <= 40, tokens=min(i, 40) * 10 if i > 5 else 0)
    assert s.now["joules"] == pytest.approx(9000) and s.now["busy_j"] == pytest.approx(3000) and s.now["tokens"] == 400
    s.update(state(started=2.0), False)                                # another model was loaded: a new session
    assert s.last["preset"] == "p" and s.now["joules"] == 0
    s.close()                                                          # nothing measured: not saved
    saved = power.load_sessions(tmp_path / "s.jsonl")
    assert len(saved) == 1 and saved[0]["kwh"] == pytest.approx(0.0025) and saved[0]["tokens_per_watt"] == pytest.approx(400 / 3000)
    assert power.session_text(saved[0]) == "0.0025 kWh · 400 tok · 0.13 tok/W"


def test_a_server_from_elsewhere_has_counted_before(tmp_path):
    s = Sessions(meter(), tmp_path / "s.jsonl")
    s.update(state("external"), False, tokens=5000)
    s.update(state("external"), True, tokens=5100)
    assert s.now["tokens"] == 100
    (tmp_path / "bad.jsonl").write_text('{"joules": 1}\nnot json\n[]\n')
    assert power.load_sessions(tmp_path / "bad.jsonl") == []


# ------------------------------------------------------------ benchmark page --
def test_items_get_their_energy(tmp_path):
    from localai_cli.bench.runner import Runner
    from localai_cli.bench.scoring import leaderboard
    r = Runner("http://127.0.0.1:1/v1", tmp_path, meter=meter())
    run = {"started": T0, "items": []}
    turn = {"at": (T0 + 1, T0 + 2, T0 + 12), "usage": {"completion_tokens": 1501}}
    assert r._energy(run, [turn]) == {"joules": 1650.0, "tokens_per_watt": 1.0}
    assert len(run["power"]) == 6 and run["joules"] == 1800
    r._energy(run, [{"at": (T0 + 13, T0 + 14, T0 + 15), "usage": {"completion_tokens": 9}}])
    assert [p[0] for p in run["power"]] == [T0 + 2 * i for i in range(1, 8)]            # goes on where it stopped
    assert r._energy(run, [{"error": "x"}]) == {} and Runner("http://x/v1", tmp_path)._energy(run, [turn]) == {}
    item = {"model": "m", "prompt": "p", "status": "done", "correct": True, "seconds": 1, "tokens_per_watt": 1.5}
    assert leaderboard([{"started": 1, "items": [item]}], {"p": {"category": "math", "sig": "s"}})[0]["tokens_per_watt"] == 1.5


# ------------------------------------------------------- official benchmark --
def result(**kw):
    r = {"format": official.FORMAT, "id": "20261229-test-card-fake-model-120000", "date": "2026-12-29", "app_version": "1",
         "cards": [{"name": "Test card", "vram_gib": 24, "pci": "ffff:0001", "driver": "1.2"}],
         "system": {"platform": "WSL2", "cpu": "CPU", "ram_gib": 64}, "engine": {"id": "fake", "version": "v1"},
         "model": {"name": "Model", "quantization": "Q4", "source": "https://huggingface.co/a/b"},
         "profile": {"title": "Model · 128K", "kind": "curated", "settings": {}}, "context": 131072, "slots": 1,
         "decode_tps": 100.04, "prefill_tps": 5000, "ttft_s": 0.8, "vram_gib": 18, "load_s": 9,
         "tests": {"passed": 5, "total": 5, "all_passed": True, "failed": [], "skipped": ["vision"]},
         "power": {"measured": ["gpu", "cpu"], "gpu_scope": "chip", "gpu_w": 60, "cpu_w": 60, "total_w": 120, "idle_w": 50, "tokens_per_watt": 0.8,
                   "tokens_per_watt_gpu": 1.6}, "kwh": 0.001}
    return {**r, **kw}


def test_a_valid_result():
    assert official.problems(result()) == [] and official.problems(result(power=None)) == []
    r = result(power={"measured": ["gpu"], "gpu_scope": "card", "tokens_per_watt": 1.6, "tokens_per_watt_gpu": 1.6})
    assert official.problems(r) == [] and official.watt_text(r, "both") == "–" and official.watt_text(r, "gpu") == "1.60"
    assert official.watt_text(result(), "gpu") == "1.60 (chip)"
    assert "not measured" in official.report(result(power=None)) and "without its memory" in official.report(result())


@pytest.mark.parametrize("change", [
    {"format": "other/1"}, {"id": "../../etc/passwd"}, {"id": "a" * 200}, {"date": "today"}, {"cards": []}, {"cards": ["x"]},
    {"cards": [{"name": "a | b", "vram_gib": 1, "driver": "1"}]}, {"cards": [{"name": "Card", "vram_gib": 24, "driver": ""}]},
    {"model": {"name": "<img src=x>"}}, {"model": {"name": "a\n## b"}}, {"model": None}, {"engine": {"id": "[x](http://e)", "version": "1"}},
    {"decode_tps": "fast"}, {"decode_tps": True}, {"decode_tps": float("nan")}, {"decode_tps": 0}, {"prefill_tps": None}, {"context": 4096}, {"tests": None},
    {"tests": {"passed": 5, "total": 5, "all_passed": True, "failed": ["math"]}}, {"tests": {"passed": 4, "total": 5, "all_passed": True, "failed": ["math"]}},
    {"power": {"measured": []}}, {"power": {"measured": ["gpu"], "gpu_scope": "all", "tokens_per_watt": 1, "tokens_per_watt_gpu": 1}}])
def test_invalid_results(change):
    assert official.problems(result(**change)), change


def test_publishing(tmp_path):
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    (folder / "README.md").write_text(f"# B\n{official.MARKS[0]}\n{official.MARKS[1]}\nend\n")
    two = {**result()["cards"][0]}
    official.add(result(), folder)
    official.add(result(id="20261230-two-cards-120000", cards=[two, two], tests={"passed": 4, "total": 5, "all_passed": False, "failed": ["math"]}), folder)
    text = (folder / "README.md").read_text()
    assert "### Test card\n" in text and "### 2× Test card\n" in text and text.endswith("end\n")
    assert "| 128K | 100.0 | 5,000 | ✓ 5/5 | 1.60 (chip) | 0.80 (chip) |" in text and "✗ 4/5 (math failed)" in text
    assert official.write_table(folder, check=True)
    with pytest.raises(ValueError):
        official.add(result(id="../x"), folder)


def test_the_form_is_filled_in():
    url = official.issue_url(result(profile={"title": "Model · 128K", "kind": "yours", "settings": {f"setting-{i}": "value" for i in range(12)}}))
    assert len(url) < 7500                                             # GitHub refuses addresses over 8 KB
    q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
    form = (REPO / ".github/ISSUE_TEMPLATE" / q["template"]).read_text()
    ids = set(re.findall(r"^    id: (\w+)$", form, re.M))
    assert set(q) - {"template", "title"} == ids and all(q[i] for i in ids)
    spec = importlib.util.spec_from_file_location("benchmarks_tool", REPO / "tools/benchmarks.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    # what GitHub makes of the form, and back
    assert official.problems(tool.read(f"### Card\r\n\r\nx\r\n\r\n### Result file\r\n\r\n```json\r\n{q['result']}\r\n```\r\n")) == []
    assert tool.check() == []                                          # the published results


def trial(ctx, monkeypatch, **kw):
    rec = {"status": "ok", "id": "20261229-120000-fake-small", "created": "2026-12-29 12:00:00", "engine_version": "v1", "preset": {"id": "fake-small"},
           "score": {"passed": 5, "total": 5}, "skipped_tests": ["vision"], "log": "x.log", "vram_gib": 1.0, "load_s": 1.0, "power": None, "kwh": None,
           "tests": [{"name": "speed", "ok": True, "runs": [{"completion_tokens": n, "client_decode_tps": v, "client_prefill_tps": 10 * v, "ttft_s": 1}
                                                            for n, v in ((1024, 50), (1024, 70), (1024, 60), (3, 9999))]}], **kw}
    asked = {}
    monkeypatch.setattr(official.tune, "run_trial", lambda *a, **k: asked.update(k) or rec)
    monkeypatch.setattr(official, "driver_version", lambda g: "1.2.3")
    return asked


def test_the_official_benchmark(ctx, install, monkeypatch, capsys):
    from localai_cli import bench_cli
    asked = trial(ctx, monkeypatch)
    r = official.run(ctx, "fake-small")
    assert asked["prompt_tokens"] == 4096 and asked["gen_tokens"] == 1024 and asked["repeat"] == 3
    assert r["decode_tps"] == 60 and r["prefill_tps"] == 600                                # the median, without the run that hardly wrote
    assert official.results() == [r] and official.find("fake") == r
    assert bench_cli.run(["results"]) == 0 and "60.0 tok/s" in capsys.readouterr().out
    assert bench_cli.run(["publish", r["id"]]) == 0 and "issues/new?template=3-benchmark.yml" in capsys.readouterr().out
    assert bench_cli.run(["publish", "nope"]) == 1
    assert bench_cli.run(["energy", "--json"]) == 0
    trial(ctx, monkeypatch, status="crashed", cause="device lost")
    assert bench_cli.run(["official", "fake-small"]) == 1 and "device lost" in capsys.readouterr().err
    assert "unknown profile" in official.why_not(ctx, "nope")


def test_paths_and_free_arguments_stay_private(ctx, monkeypatch):
    trial(ctx, monkeypatch)
    ctx.find_preset("fake-small")[2].env.update(EXTRA_ARGS="--api-key hunter2", MODEL_FILE="/home/me/x.gguf")
    assert "hunter2" not in json.dumps(official.run(ctx, "fake-small")) and "/home/me" not in json.dumps(official.results())


def test_every_graph_can_be_reached():
    """All six on a large terminal; on a small one `g` switches to the power graphs."""
    import asyncio
    from localai_cli.app import LocalAIApp, MainScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(170, 48)) as pilot:
            t0 = time.time()
            while not (isinstance(app.screen, MainScreen) and app.screen.query("#plot-watt")):
                assert time.time() - t0 < 20
                await pilot.pause(0.05)
            await pilot.pause()
            shown = lambda: [n for n in ("gen", "prefill", "mem", "gpu", "power", "watt") if app.screen.query_one(f"#plot-{n}").display]
            assert len(shown()) == 6 and "g" not in {b.key for b in app.screen.active_bindings.values() for b in [b.binding]}
            await pilot.resize_terminal(120, 30)
            await pilot.pause(0.2)
            assert shown() == ["gen", "prefill", "mem", "gpu"]
            await pilot.press("g")
            assert shown() == ["power", "watt"] and app.screen.query_one("#plot-power").size.height >= 8
            await pilot.press("g")
            assert len(shown()) == 4
            await pilot.resize_terminal(170, 48)
            await pilot.pause(0.2)
            assert len(shown()) == 6
            app.exit()
    asyncio.run(go())
