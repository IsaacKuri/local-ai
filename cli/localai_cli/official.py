"""The official benchmark: the same tests with the same settings for every model, and a result file to publish.

It is a trial (tune.py) of a profile with fixed settings. The result says which card, model, engine and driver it comes
from, how fast it was, whether all tests passed and, where the hardware reports it, tokens per watt. Nothing is sent
anywhere: `issue_url` fills in a form on GitHub that the user sends, `add` writes the file for a pull request.

What is measured may only change together with VERSION: results of different versions can't be compared.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode

from . import __version__, tune
from . import modelsetup as ms
from .config import DATA_DIR, REPO_ROOT, Context, Gpu, is_wsl, mem_gib, platform_label, slug, write_atomic

VERSION = 1
FORMAT = f"ik-local-ai-benchmark/{VERSION}"
# 3 runs of 1,024 tokens: long enough for steady power readings, also on a fast card
SETTINGS = {"prompt_tokens": 4096, "gen_tokens": 1024, "repeat": 3, "needle_tokens": 4096}
MIN_CONTEXT = 8192
MIN_WRITTEN = 256                    # a run that wrote less says little about speed
STORE = DATA_DIR / "bench" / "official"
FOLDER = REPO_ROOT / "benchmarks"    # published results: results/*.json and the table in README.md
REPO_URL = "https://github.com/IsaacKuri/local-ai"
FORM = "3-benchmark.yml"
MARKS = ("<!-- results: written by tools/benchmarks.py -->", "<!-- end of results -->")


# ------------------------------------------------------------- the machine --
def _out(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def driver_version(gpu: Gpu | None) -> str:
    """Under WSL2 the driver in Windows; on native Linux NVIDIA's own version, else the kernel's."""
    if not gpu:
        return ""
    if gpu.vendor == "nvidia" and (smi := shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"):
        if v := _out(smi, "--query-gpu=driver_version", "--format=csv,noheader").splitlines():
            return v[0].strip()
    if is_wsl():
        rows = _out("powershell.exe", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.DriverVersion }")
        vendor, _, device = gpu.pci.upper().partition(":")
        return next((r.split("|")[1].strip() for r in rows.splitlines() if f"VEN_{vendor}&DEV_{device}" in r.upper()), "")
    return f"kernel {_out('uname', '-r')}"


def cpu_name() -> str:
    try:
        m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    except OSError:
        m = None
    return re.sub(r"\s+", " ", re.sub(r"\((R|TM)\)", "", m[1])).strip() if m else ""


# ----------------------------------------------------------------- running --
def why_not(ctx: Context, preset_id: str) -> str:
    """Why this profile can't do the benchmark, or ""."""
    found = ctx.find_preset(preset_id)
    if not found:
        return f"unknown profile '{preset_id}' (see: ik-local-ai-cli --list presets)"
    if found[2].context and found[2].context < MIN_CONTEXT:
        return f"the benchmark needs {MIN_CONTEXT // 1024}K of context, this profile has {found[2].context // 1024}K"
    return ""


def run(ctx: Context, preset_id: str, say=lambda s: None, force: bool = False, ports=tune.TEST_PORTS) -> dict:
    """Run it, save the result and return it. Raises tune.TrialError when the model didn't get through."""
    if why := why_not(ctx, preset_id):
        raise tune.TrialError(why)
    rec = tune.run_trial(ctx, preset_id, {}, list(tune.TESTS), **SETTINGS, ports=ports, request_timeout=1800,
                         note=f"official benchmark v{VERSION}", say=say, force=force)
    if rec["status"] != "ok":
        raise tune.TrialError(f"no result: {rec['status']}: {rec.get('cause')} (log: {rec['log']})")
    result = build(ctx, rec)
    if bad := problems(result):
        raise tune.TrialError(f"no valid result: {'; '.join(bad)} (trial {rec['id']})")
    write_atomic(STORE / f"{result['id']}.json", dump(result))
    return result


def build(ctx: Context, rec: dict) -> dict:
    """The result of a finished trial."""
    eng, _, p = ctx.find_preset(rec["preset"]["id"])
    m = eng.models.get(p.model)
    g = ctx.gpu
    runs = next((t.get("runs") or [] for t in rec["tests"] if t["name"] == "speed"), [])
    runs = [r for r in runs if r["completion_tokens"] >= MIN_WRITTEN]

    def med(key: str) -> float | None:
        vals = [r[key] for r in runs if r.get(key)]
        return round(statistics.median(vals), 2) if vals else None
    failed = [t["name"] for t in rec["tests"] if not t["ok"]]
    # only settings the engine declares: free-form arguments can hold paths or keys
    shown = {x.id: str(p.env[x.env]) for x in (ms.params(eng, m, ctx.cfg.models_dir) if m else []) if p.env.get(x.env)}
    title = m.base_model if m else p.name
    return {
        "format": FORMAT, "id": f"{time.strftime('%Y%m%d')}-{slug(g.name if g else 'cpu')}-{slug(eng.id)}-{slug(title)}-{rec['id'][9:15]}"[:120],
        "date": rec["created"][:10], "app_version": __version__,
        # a list, so that results of several cards fit the same format
        "cards": [{"name": g.name, "vram_gib": g.vram_gib, "pci": g.pci, "driver": driver_version(g)}] if g else [],
        "system": {"platform": platform_label(), "cpu": cpu_name(), "ram_gib": round(mem_gib()[1])},
        "engine": {"id": eng.id, "version": rec["engine_version"] or ""},
        "model": {"name": title, "quantization": m.quant if m else "", "source": m.origins[0] if m and m.origins else ""},
        "profile": {"title": p.name, "kind": "yours" if p.origin != "default" else "curated", "settings": shown},
        "context": p.context, "slots": p.slots,
        "decode_tps": med("client_decode_tps"), "prefill_tps": med("client_prefill_tps"), "ttft_s": med("ttft_s"),
        "vram_gib": rec.get("vram_gib"), "load_s": rec.get("load_s"),
        "tests": {"passed": rec["score"]["passed"], "total": rec["score"]["total"], "all_passed": not failed, "failed": failed,
                  "skipped": rec["skipped_tests"]},
        "power": rec.get("power"), "kwh": rec.get("kwh"),
    }


# ------------------------------------------------------------- result files --
def dump(r: dict) -> str:
    return json.dumps(r, indent=1, ensure_ascii=False) + "\n"


TEXT = re.compile(r"[^\x00-\x1f\x7f<>|`\[\]\\]*")       # goes into a Markdown table: no markup, no line breaks


def problems(r) -> list[str]:
    """What is wrong with a result file; it can come from anyone. Empty = it can be published."""
    if not isinstance(r, dict) or r.get("format") != FORMAT:
        return [f"not a result in the format {FORMAT}"]
    bad = []

    def at(path: str):
        v = r
        for k in path.split("."):
            v = v.get(k) if isinstance(v, dict) else None
        return v

    def text(path: str, v, required: bool = True, most: int = 160) -> None:
        if not isinstance(v, str) or len(v) > most or not TEXT.fullmatch(v) or (required and not v.strip()):
            bad.append(f"{path} is {'missing or ' if required else ''}not plain text")

    def number(path: str, v, low: float, high: float, required: bool = True) -> None:
        if v is None and not required:
            return
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
            bad.append(f"{path} is not a number from {low} to {high}")
    if not isinstance(r.get("id"), str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{8,119}", r["id"]) or ".." in r["id"]:
        bad.append("id is not a valid file name")
    if not re.fullmatch(r"20\d\d-[01]\d-[0-3]\d", str(r.get("date"))):
        bad.append("date is not YYYY-MM-DD")
    cards = r.get("cards")
    if not isinstance(cards, list) or not 1 <= len(cards) <= 16 or not all(isinstance(c, dict) for c in cards):
        bad.append("cards: name at least one")
    else:
        for i, c in enumerate(cards):
            text(f"cards[{i}].name", c.get("name"))
            text(f"cards[{i}].driver", c.get("driver"))
            number(f"cards[{i}].vram_gib", c.get("vram_gib"), 0, 4096)
    for path in ("app_version", "system.platform", "engine.id", "engine.version", "model.name", "profile.title"):
        text(path, at(path))
    for path in ("system.cpu", "model.quantization", "model.source"):
        text(path, at(path), required=False)
    number("context", r.get("context"), MIN_CONTEXT, 1 << 27)
    number("slots", r.get("slots"), 1, 1024)
    number("decode_tps", r.get("decode_tps"), 0.01, 1e5)
    number("prefill_tps", r.get("prefill_tps"), 0.01, 1e7)
    t = r.get("tests")
    if not isinstance(t, dict) or not isinstance(t.get("failed"), list) or not set(map(str, t["failed"])) <= set(tune.TESTS):
        bad.append("tests is missing")
    else:
        number("tests.total", t.get("total"), 5, len(tune.TESTS))
        number("tests.passed", t.get("passed"), 0, len(tune.TESTS))
        if not bad and (t["passed"] + len(t["failed"]) != t["total"] or t.get("all_passed") is not (not t["failed"])):
            bad.append("tests doesn't add up")
    if (p := r.get("power")) is not None:
        if not isinstance(p, dict) or not isinstance(p.get("measured"), list) or not p["measured"] or not set(map(str, p["measured"])) <= {"gpu", "cpu"}:
            bad.append("power.measured says neither gpu nor cpu")
        else:
            if "gpu" in p["measured"] and p.get("gpu_scope") not in ("card", "chip"):
                bad.append("power.gpu_scope is not card or chip")
            number("power.tokens_per_watt", p.get("tokens_per_watt"), 0, 1000)
            number("power.tokens_per_watt_gpu", p.get("tokens_per_watt_gpu"), 0, 1000, required="gpu" in p["measured"])
            for k in ("gpu_w", "cpu_w", "total_w", "idle_w"):
                number(f"power.{k}", p.get(k), 0, 20000, required=False)
    return bad


def load(file: Path) -> dict | None:
    try:
        r = json.loads(file.read_text())
    except (OSError, ValueError):
        return None
    return r if not problems(r) else None


def results(folder: Path | None = None) -> list[dict]:
    """The valid results in a folder, newest first."""
    found = [r for f in (folder or STORE).glob("*.json") if (r := load(f))]
    return sorted(found, key=lambda r: (r["date"], r["id"]), reverse=True)


def find(rid: str) -> dict:
    hits = [r for r in results() if r["id"] == rid] or [r for r in results() if rid in r["id"]]
    if len(hits) != 1:
        raise ValueError(f"no result '{rid}' (see: ik-local-ai-cli bench results)" if not hits else f"'{rid}' matches {len(hits)} results")
    return hits[0]


# -------------------------------------------------------------- publishing --
def ctx_text(n: int) -> str:
    return f"{n / 2**20:g}M" if n >= 2**20 else f"{n / 1024:g}K"


def cards_text(r: dict) -> str:
    names = [c["name"] for c in r["cards"]]
    return " + ".join(f"{names.count(n)}× {n}" if names.count(n) > 1 else n for n in dict.fromkeys(names))


def tests_text(r: dict) -> str:
    t = r["tests"]
    return f"{'✓' if t['all_passed'] else '✗'} {t['passed']}/{t['total']}" + (f" ({', '.join(t['failed'])} failed)" if t["failed"] else "")


def watt_text(r: dict, part: str) -> str:
    """part: gpu, or both. "–" when that wasn't measured."""
    p = r["power"] or {}
    if part == "both" and set(p.get("measured", [])) != {"gpu", "cpu"}:
        return "–"
    v = p.get("tokens_per_watt" if part == "both" else "tokens_per_watt_gpu")
    return f"{v:.2f}" + (" (chip)" if p.get("gpu_scope") == "chip" else "") if v else "–"


def lines(r: dict) -> list[tuple[str, str]]:
    """The result as (what, value)."""
    p = r["power"]
    out = [("Card", " + ".join(f"{c['name']} {c['vram_gib']:g} GB" for c in r["cards"])),
           ("Driver", ", ".join(dict.fromkeys(c["driver"] for c in r["cards"]))),
           ("System", ", ".join(x for x in (r["system"]["platform"], r["system"].get("cpu"), f"{r['system'].get('ram_gib')} GB RAM") if x)),
           ("Model", r["model"]["name"] + (f" · {r['model']['quantization']}" if r["model"].get("quantization") else "")),
           ("Engine", f"{r['engine']['id']} {r['engine']['version']}"),
           ("Context", f"{ctx_text(r['context'])}, {r['slots']} slot{'s' if r['slots'] > 1 else ''}"),
           ("Writing", f"{r['decode_tps']:.1f} tokens/s"), ("Prefill", f"{r['prefill_tps']:,.0f} tokens/s"),
           ("Tests", tests_text(r) + (f", no {', '.join(r['tests']['skipped'])}" if r["tests"].get("skipped") else ""))]
    if not p:
        return out + [("Tokens per watt", "not measured on this machine")]
    gpu = "whole card" if p.get("gpu_scope") == "card" else "GPU chip without its memory"
    used = " + ".join({"gpu": gpu, "cpu": "processor"}[x] for x in p["measured"])
    out.append(("Tokens per watt", f"{p['tokens_per_watt']:.2f} ({used})" + (f", {p['tokens_per_watt_gpu']:.2f} without the processor" if len(p["measured"]) > 1 else "")))
    out.append(("Power", " + ".join(f"{n} {p[k]:.0f} W" for n, k in (("card" if p.get("gpu_scope") == "card" else "GPU chip", "gpu_w"), ("processor", "cpu_w")) if p.get(k) is not None)
                + (f" while writing; {p['idle_w']:.0f} W before loading" if p.get("idle_w") else "")))
    return out


def report(r: dict) -> str:
    return "\n".join(f"  {k:<16} {v}" for k, v in lines(r))


def issue_url(r: dict) -> str:
    """GitHub's form for results, filled in. The user reads and sends it."""
    fields = dict(lines(r))
    q = {"template": FORM, "title": f"Benchmark: {r['model']['name']} on {cards_text(r)}", "card": fields["Card"], "driver": fields["Driver"],
         "system": fields["System"], "model": fields["Model"], "engine": fields["Engine"], "context": fields["Context"],
         "decode": f"{r['decode_tps']:.1f}", "prefill": f"{r['prefill_tps']:.0f}", "tests": fields["Tests"],
         "watt": fields["Tokens per watt"], "result": json.dumps(r, ensure_ascii=False, separators=(",", ":"))}
    return f"{REPO_URL}/issues/new?{urlencode(q)}"


def table(rs: list[dict]) -> str:
    """The published results by card, fastest first."""
    if not rs:
        return "No results yet."
    out = []
    for card in sorted({cards_text(r) for r in rs}):
        mine = sorted((r for r in rs if cards_text(r) == card), key=lambda r: -r["decode_tps"])
        out += [f"### {card}", "", "| Model | Engine | Context | Writing tok/s | Prefill tok/s | Tests | Tok/W, card | Tok/W, card + processor | System, driver | Date |",
                "|---|---|--:|--:|--:|---|--:|--:|---|---|"]
        out += [f"| {r['model']['name']} {r['model'].get('quantization') or ''} | {r['engine']['id']} {r['engine']['version']} | {ctx_text(r['context'])} | "
                f"{r['decode_tps']:.1f} | {r['prefill_tps']:,.0f} | {tests_text(r)} | {watt_text(r, 'gpu')} | {watt_text(r, 'both')} | "
                f"{r['system']['platform']}, {r['cards'][0]['driver']} | [{r['date']}](results/{r['id']}.json) |" for r in mine]
        out.append("")
    return "\n".join(out).rstrip()


def write_table(folder: Path = FOLDER, check: bool = False) -> bool:
    """Put the table into README.md. check: only say whether it is up to date."""
    f = folder / "README.md"
    s = f.read_text()
    a, b = s.index(MARKS[0]) + len(MARKS[0]), s.index(MARKS[1])
    new = f"{s[:a]}\n\n{table(results(folder / 'results'))}\n\n{s[b:]}"
    if not check and new != s:
        write_atomic(f, new)
    return new == s


def add(r: dict, folder: Path = FOLDER) -> Path:
    """Write a result into the repository's folder and update the table."""
    if bad := problems(r):
        raise ValueError("; ".join(bad))
    if not (folder / "README.md").is_file():
        raise ValueError(f"{folder} is not there: use a clone of {REPO_URL}")
    out = folder / "results" / f"{r['id']}.json"
    write_atomic(out, dump(r))
    write_table(folder)
    return out
