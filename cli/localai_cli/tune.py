"""AI tuning: measured trials of a preset with changed settings, and saving the best as an AI-tuned preset.

A *trial* starts a preset (optionally with overrides) headless on test ports, waits until it is
ready, runs a fixed test set through the model provider (speed, long-context recall, tool calls,
JSON mode, a reasoning check, vision when the model has it), records GPU memory, stops it and
writes one JSON file. Nothing in the user's settings changes. `save` turns a trial into a preset
marked `tuning = { by = "ai", agent = …, trial = … }`; the title and provider model id carry
"AI-tuned". Guide: docs/AI-TUNING.md.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import secrets
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from . import activity, enginelog
from . import modelsetup as ms
from .config import AI_TUNED, CLI_DIR, DATA_DIR, Context, Preset, slug
from .power import KWH, Energy, PowerMeter, tokens_per_watt

TRIALS_DIR = DATA_DIR / "tuning" / "trials"
TESTS = ("speed", "needle", "tools", "json", "math", "vision")
DEFAULT_TESTS = TESTS
IDLE_S = 5                             # how long the power without the model is measured
TEST_PORTS = (28741, 28742)            # provider, engine (the engine itself listens on engine+1)
MIN_POWER_S = 2.0                      # shorter replies hold too few power readings
CHARS_PER_TOKEN = 3.6                  # filler sizing only; the reports use the engine's own token counts


class TrialError(ValueError):
    pass


# -------------------------------------------------------------------- HTTP ---
def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise TrialError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}") from None


def _get(url: str, timeout: float = 3) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except OSError:
        return 0, b""


def _stream(url: str, body: dict, timeout: float) -> dict:
    """Streamed chat completion: time to first token, generated pieces, usage and engine timings."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    clock = time.time() - t0            # the power readings use the time of day
    first = last = 0.0
    pieces, usage, timings, text = 0, {}, {}, []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                except ValueError:
                    continue
                usage = d.get("usage") or usage
                timings = d.get("timings") or timings
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                    if piece:
                        now = time.perf_counter()
                        first = first or now
                        last = now
                        pieces += 1
                        text.append(delta.get("content") or "")
    except urllib.error.HTTPError as exc:
        raise TrialError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}") from None
    end = time.perf_counter()
    return {"ttft": (first - t0) if first else None, "gen_s": (last - first) if first else None, "total_s": end - t0,
            "wrote": (clock + first, clock + last) if first else None, "pieces": pieces, "usage": usage, "timings": timings, "text": "".join(text)}


def _filler(tokens: int, seed: str) -> str:
    words = ("river", "copper", "lantern", "harbor", "violet", "engine", "meadow", "signal", "granite", "orbit",
             "willow", "ember", "canyon", "quartz", "falcon", "tundra", "beacon", "saffron", "glacier", "pylon")
    rnd = int(seed, 16)
    out, n, i = [], 0, 0
    target = int(tokens * CHARS_PER_TOKEN)
    while n < target:
        rnd = (rnd * 1103515245 + 12345) & 0x7FFFFFFF
        sent = " ".join(words[(rnd >> (3 * k)) % len(words)] for k in range(8)).capitalize() + f" (line {i})."
        out.append(sent)
        n += len(sent) + 1
        i += 1
    return " ".join(out)


def _png(rgb=(220, 20, 20), w=64, h=64) -> str:
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def _content(d: dict) -> str:
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    c = msg.get("content")
    if isinstance(c, list):
        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


# ------------------------------------------------------------------- tests ---
def _test_speed(url, model, prompt_tokens, gen_tokens, repeat, timeout, meter=None) -> dict:
    runs, used, wrote = [], None, 0
    for _ in range(max(1, repeat)):
        nonce = secrets.token_hex(4)          # a new prefix every run: no prompt cache hits
        prompt = (f"[{nonce}] Background notes follow.\n{_filler(prompt_tokens, nonce)}\n\n"
                  "Ignore the notes above. Write a long, detailed story about a lighthouse keeper. Keep going.")
        r = _stream(url, {"model": model, "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": gen_tokens, "temperature": 0.7}, timeout)
        u, tm = r["usage"], r["timings"]
        ptok = int(u.get("prompt_tokens") or 0)
        ctok = int(u.get("completion_tokens") or 0) or r["pieces"]
        run = {"prompt_tokens": ptok, "completion_tokens": ctok, "ttft_s": round(r["ttft"] or 0, 3),
               "client_prefill_tps": round(ptok / r["ttft"], 1) if ptok and r["ttft"] else None,
               "client_decode_tps": round((ctok - 1) / r["gen_s"], 1) if ctok > 1 and r["gen_s"] else None,
               "engine_prefill_tps": round(tm["prompt_per_second"], 1) if tm.get("prompt_per_second") else None,
               "engine_decode_tps": round(tm["predicted_per_second"], 1) if tm.get("predicted_per_second") else None}
        runs.append(run)
        if meter and r["wrote"] and r["gen_s"] >= MIN_POWER_S:
            meter.settle(r["wrote"][1])
            if e := meter.energy(*r["wrote"]):
                used, wrote = used + e if used else e, wrote + ctok - 1

    def med(key):
        vals = [x[key] for x in runs if x.get(key)]
        return round(statistics.median(vals), 1) if vals else None
    decode = med("engine_decode_tps") or med("client_decode_tps")
    prefill = med("engine_prefill_tps") or med("client_prefill_tps")
    return {"name": "speed", "ok": bool(decode), "decode_tps": decode, "prefill_tps": prefill,
            "ttft_s": med("ttft_s"), "source": "engine timings" if med("engine_decode_tps") else "client clock",
            "power": power_summary(wrote, used), "runs": runs, "detail": f"decode {decode} tok/s, prefill {prefill} tok/s at ~{runs[-1]['prompt_tokens']} tokens"}


def power_summary(tokens: int, e: Energy | None) -> dict | None:
    """Watts and tokens per watt while the model wrote; None when it wasn't measured or was too short."""
    if not e:
        return None
    return {"measured": [n for n, v in (("gpu", e.gpu), ("cpu", e.cpu)) if v is not None], "seconds": round(e.seconds, 1),
            "gpu_w": None if e.gpu is None else round(e.gpu / e.seconds, 1), "cpu_w": None if e.cpu is None else round(e.cpu / e.seconds, 1),
            "total_w": round(e.watts, 1), "tokens_per_watt": round(tokens_per_watt(tokens, e) or 0, 3),
            "tokens_per_watt_gpu": round(tokens / e.gpu, 3) if e.gpu else None}


def _test_needle(url, model, tokens, timeout) -> dict:
    code = f"{secrets.randbelow(9000) + 1000}-{secrets.token_hex(2).upper()}"
    nonce = secrets.token_hex(4)
    prompt = (f"Remember this: the access code is {code}.\n\n{_filler(tokens, nonce)}\n\n"
              "What is the access code mentioned at the very beginning? Reply with the code only.")
    # recall, not reasoning: ask without thinking, or a model that reasons at length by default
    # (Muse Glimmer: xhigh) spends the whole budget thinking and answers nothing
    d = _post(url, {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 2048,
                    "temperature": 0, "reasoning_effort": "none"}, timeout)
    out = _content(d)
    return {"name": "needle", "ok": code in out, "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens"),
            "detail": f"expected {code}, got {out.strip()[-80:]!r}"}


def _test_tools(url, model, timeout) -> dict:
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    d = _post(url, {"model": model, "messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}],
                    "tools": [tool], "tool_choice": "auto", "max_tokens": 2048, "temperature": 0}, timeout)
    calls = ((d.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
    ok, detail = False, f"no tool call; reply {_content(d).strip()[-80:]!r}"
    if calls:
        fn = calls[0].get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        ok = fn.get("name") == "get_weather" and "paris" in str(args.get("city", "")).lower()
        detail = f"{fn.get('name')}({fn.get('arguments')})"
    return {"name": "tools", "ok": ok, "detail": detail}


def _test_json(url, model, timeout) -> dict:
    d = _post(url, {"model": model, "response_format": {"type": "json_object"}, "max_tokens": 2048, "temperature": 0,
                    "messages": [{"role": "user", "content": "Return a JSON object with keys \"name\" (string) and "
                                  "\"year\" (integer): the first person to walk on the Moon and the year."}]}, timeout)
    out = _content(d).strip()
    try:
        obj = json.loads(out)
        ok = isinstance(obj, dict) and isinstance(obj.get("year"), int) and isinstance(obj.get("name"), str)
    except ValueError:
        ok = False
    return {"name": "json", "ok": ok, "detail": out[:120]}


def _test_math(url, model, timeout) -> dict:
    d = _post(url, {"model": model, "max_tokens": 4096, "temperature": 0, "messages": [{"role": "user", "content":
              "A shop sells pens at 17 for $23. How many dollars do 391 pens cost? End with a line 'ANSWER: <number>'."}]},
              timeout)
    out = _content(d)
    m = re.findall(r"ANSWER:\s*\$?([\d,\.]+)", out)
    ok = bool(m) and m[-1].replace(",", "").rstrip(".") in ("529", "529.00", "529.0")
    return {"name": "math", "ok": ok, "detail": (m[-1] if m else out.strip()[-80:])}


def _test_vision(url, model, timeout) -> dict:
    d = _post(url, {"model": model, "max_tokens": 1024, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What single colour fills this image? One word."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}}]}]}, timeout)
    out = _content(d).lower()
    return {"name": "vision", "ok": "red" in out, "detail": out.strip()[-60:]}


# ------------------------------------------------------------------- trial ---
def _port_free(port: int) -> bool:
    from .server import port_pid
    return not port_pid(port)


def _sample_vram(sampler, stop: threading.Event, peak: list) -> None:
    while not stop.wait(0.5):
        v = getattr(sampler, "vram_bytes", None)
        if v:
            peak[0] = max(peak[0], v)


def new_id(p: Preset) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(p.id)[:40]}"


def run_trial(ctx: Context, preset_id: str, sets: dict[str, str], tests: list[str], prompt_tokens: int = 4096,
              gen_tokens: int = 256, repeat: int = 2, needle_tokens: int = 0, agent: str = "",
              ports: tuple[int, int] = TEST_PORTS, load_timeout: float = 900, request_timeout: float = 900,
              allow_busy_gpu: bool = False, note: str = "", say=lambda s: None, force: bool = False) -> dict:
    found = ctx.find_preset(preset_id)
    if not found:
        raise TrialError(f"unknown preset '{preset_id}' (see: ik-local-ai-cli --list presets)")
    eng, _prof, base = found
    trial_p, overrides = ms.apply_overrides(ctx, eng, base, sets)
    from .headless import preflight
    with contextlib.redirect_stdout(sys.stderr):
        if err := preflight(ctx, eng, base, force=force):
            raise TrialError(err)
    pport, eport = ports
    for port in (pport, eport, eport + 1):
        if not _port_free(port):
            raise TrialError(f"test port {port} is busy; pick others with --ports PROVIDER,ENGINE")
    from .server import running_engines
    busy = running_engines(ctx)
    if busy and not allow_busy_gpu:
        b = busy[0]
        raise TrialError(f"{b['engine']} is running (port {b['port']}, pid {b['pid']}) and holds GPU memory: the trial "
                         "would measure wrong or fail to load. Ask the user to stop it, or pass --allow-busy-gpu.")
    from .describe import facts
    has_vision = facts(eng, trial_p, ctx.gpu, ctx.cfg.models_dir).vision == "yes"
    skipped = [t for t in tests if t == "vision" and not has_vision]
    tests = [t for t in tests if t not in skipped]

    tid = new_id(base)
    out_dir = TRIALS_DIR / eng.id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{tid}.log"
    from . import updates
    rec: dict = {"id": tid, "kind": "trial", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "agent": agent, "note": note,
                 "engine": eng.id, "engine_version": updates.installed_version(ctx, eng),
                 "gpu": ctx.gpu.label if ctx.gpu else None,
                 "preset": {"id": base.id, "title": base.name, "model": base.model, "ai_tuned": base.ai_tuned},
                 "trial_title": trial_p.name, "base_env": base.env, "overrides": overrides, "env": trial_p.env,
                 "context": trial_p.context, "slots": trial_p.slots,
                 "settings": {"prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens, "repeat": repeat,
                              "needle_tokens": needle_tokens or prompt_tokens, "tests": tests},
                 "skipped_tests": skipped, "status": "running", "cause": "", "load_s": None, "vram_gib": None, "vram_peak_gib": None,
                 "vram_baseline_gib": None, "vram_source": None, "tests": [], "log": str(log_path),
                 "engine_log": str(eng.log_dir / enginelog.NAME)}
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    from .server import _bind_to_parent
    from .stats import gpu_sampler
    sampler = gpu_sampler(ctx.gpu)
    peak, stop_s = [0.0], threading.Event()
    try:
        sampler.start()
        for _ in range(16):
            if getattr(sampler, "vram_bytes", None):
                break
            time.sleep(0.5)
    except Exception:  # no telemetry is a missing number, not a failed trial
        sampler = None
    baseline = getattr(sampler, "vram_bytes", None) if sampler else None
    meter = PowerMeter(ctx.gpu, sampler)
    meter.start()
    end = time.time() + 6
    while not meter.available and time.time() < end:
        time.sleep(0.1)
    if meter.available:
        time.sleep(IDLE_S + 3)    # the start of this program is over by then:               # what the machine uses without the model
    idle = meter.energy(time.time() - IDLE_S, time.time())
    if sampler:
        rec["vram_source"] = getattr(sampler, "label", type(sampler).__name__)
        threading.Thread(target=_sample_vram, args=(sampler, stop_s, peak), daemon=True).start()

    cmd = [sys.executable, "-m", "localai_cli", "--headless", *(["--force"] if force else []), "--quiet", "--idle", "off", "--exit-on-crash",
           "--preset", base.id]
    for k, v in overrides.items():
        cmd += ["--set", f"{k}={v}"]
    env = {**os.environ, "IK_PROVIDER_PORT": str(pport), "PORT": str(eport), "PYTHONUNBUFFERED": "1",
           "IK_TRIAL": "1", "IK_LAN": "0", "IK_REQUIRE_KEY_LOCAL": "0"}        # the trial's own provider: test ports, no LAN, no key
    say(f"trial {tid}: starting {trial_p.name}" + (f" with {overrides}" if overrides else ""))
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, cwd=CLI_DIR, env=env, stdin=subprocess.DEVNULL, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=_bind_to_parent)         # a trial that is killed takes its model along
    try:
        url = f"http://127.0.0.1:{pport}/v1"
        model_key = ""
        while True:
            if proc.poll() is not None:
                rec["status"] = "load_failed"
                break
            if time.time() - t0 > load_timeout:
                rec["status"] = "load_timeout"
                break
            code, _ = _get(f"http://127.0.0.1:{eport}/health")
            if code == 200:
                c2, body = _get(f"{url}/models")
                if c2 == 200:
                    try:
                        for e in json.loads(body).get("data", []):
                            if (e.get("ik_local_ai") or {}).get("preset_id") == base.id:
                                model_key = e["id"]
                    except ValueError:
                        pass
                    model_key = model_key or trial_p.model_key
                    break
            time.sleep(1)
        if rec["status"] == "running":
            rec["load_s"] = round(time.time() - t0, 1)
            rec["provider_model"] = model_key
            say(f"ready after {rec['load_s']} s ({model_key})")
            chat = f"{url}/chat/completions"
            with contextlib.suppress(TrialError, OSError):
                _post(chat, {"model": model_key, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8},
                      request_timeout)                                   # warm-up (kernel compiles, caches)
            runners = {"speed": lambda: _test_speed(chat, model_key, prompt_tokens, gen_tokens, repeat, request_timeout, meter),
                       "needle": lambda: _test_needle(chat, model_key, needle_tokens or prompt_tokens, request_timeout),
                       "tools": lambda: _test_tools(chat, model_key, request_timeout),
                       "json": lambda: _test_json(chat, model_key, request_timeout),
                       "math": lambda: _test_math(chat, model_key, request_timeout),
                       "vision": lambda: _test_vision(chat, model_key, request_timeout)}
            began = time.time()
            for t in tests:
                ts = time.time()
                try:
                    res = runners[t]()
                except (TrialError, OSError, ValueError, KeyError) as exc:
                    res = {"name": t, "ok": False, "error": str(exc)[:300], "detail": f"request failed: {exc}"[:300]}
                res["seconds"] = round(time.time() - ts, 1)
                rec["tests"].append(res)
                res["detail"] = " ".join(str(res.get("detail", "")).split())
                say(f"  {'✔' if res['ok'] else '✖'} {t:<7} {res['detail'][:110]}")
                if proc.poll() is not None:
                    rec["status"] = "crashed"
                    break
            if rec["status"] == "running":
                rec["status"] = "ok"
            meter.settle(time.time())
            used = meter.energy(began, time.time())
            rec["kwh"] = round(used.total / KWH, 5) if used else None
            rec["power_series"] = meter.series(began, time.time())
    finally:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(90)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(10)
        stop_s.set()
        meter.stop()
        if sampler:
            with contextlib.suppress(Exception):
                sampler.stop()
    if baseline and peak[0]:
        rec["vram_baseline_gib"] = round(baseline / 2**30, 2)
        rec["vram_peak_gib"] = round(peak[0] / 2**30, 2)
        rec["vram_gib"] = round(max(0.0, peak[0] - baseline) / 2**30, 2)
    errs = enginelog.read(eng.log_dir / enginelog.NAME, errors_only=True, since=started, limit=15)
    rec["engine_errors"] = [str(e) for e in errs]
    # the provider outlives an engine crash for a moment, so tests can "finish" against a dead engine
    if rec["status"] == "ok" and any("server exited with code" in e.text and "(stopped)" not in e.text for e in errs):
        rec["status"] = "crashed"
    if rec["status"] != "ok":
        rec["cause"] = next((e.text.split("crash: ", 1)[-1].rstrip(")") for e in reversed(errs)
                             if "server exited" in e.text), "") or (errs[-1].text if errs else "") or \
            enginelog.last_error(log_path.read_text(errors="replace").splitlines()[-200:]) or rec["status"]
    sp = next((t for t in rec["tests"] if t["name"] == "speed"), {})
    rec["decode_tps"], rec["prefill_tps"] = sp.get("decode_tps"), sp.get("prefill_tps")
    rec["power"] = {**sp["power"], "idle_w": round(idle.watts, 1) if idle else None} if sp.get("power") else None
    if rec["power"] and "gpu" in rec["power"]["measured"]:
        rec["power"]["gpu_scope"] = meter.gpu_scope
    ran = rec["tests"]
    rec["score"] = {"passed": sum(1 for t in ran if t["ok"]), "failed": sum(1 for t in ran if not t["ok"]),
                    "total": len(ran)}
    rec["duration_s"] = round(time.time() - t0, 1)
    (out_dir / f"{tid}.json").write_text(json.dumps(rec, indent=1))
    activity.record("trial", f"{base.id}" + (" " + " ".join(f"{k}={v}" for k, v in overrides.items()) if overrides else ""),
                    engine=eng.id, result=rec["status"], source="ai" if agent else "cli",
                    detail=(f"agent {agent}; " if agent else "") + f"decode {rec['decode_tps']} prefill {rec['prefill_tps']} "
                    f"vram {rec['vram_gib']} tests {rec['score']['passed']}/{rec['score']['total']}")
    return rec


# ------------------------------------------------------------ trials on disk --
def trials(engine: str = "", preset: str = "", model: str = "") -> list[dict]:
    out = []
    for f in sorted(TRIALS_DIR.glob(f"{engine or '*'}/*.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if preset and r.get("preset", {}).get("id") != preset:
            continue
        if model and r.get("preset", {}).get("model") != model:
            continue
        out.append(r)
    return out


def get_trial(tid: str) -> dict:
    hits = list(TRIALS_DIR.glob(f"*/{tid}.json")) or [f for f in TRIALS_DIR.glob("*/*.json") if f.stem.startswith(tid)]
    if len(hits) != 1:
        raise TrialError(f"no trial '{tid}'" if not hits else f"'{tid}' matches {len(hits)} trials")
    return json.loads(hits[0].read_text())


# -------------------------------------------------------------------- save ---
def save(ctx: Context, tid: str, agent: str, name: str = "", pid: str = "", notes: str = "",
         baseline: str = "", force: bool = False) -> tuple[str, Path, dict]:
    if not agent.strip():
        raise TrialError("--agent is required: who tuned it (e.g. \"Claude Opus 5 via Hermes\")")
    r = get_trial(tid)
    if r["status"] != "ok":
        raise TrialError(f"trial {tid} did not complete ({r['status']}: {r.get('cause')})")
    failed = [t["name"] for t in r["tests"] if not t["ok"]]
    if failed and not force:
        raise TrialError(f"trial {tid} failed tests: {', '.join(failed)} (--force saves it anyway, noted in the preset)")
    eng = ctx.engines.get(r["engine"])
    m = eng.models.get(r["preset"]["model"]) if eng else None
    if not eng or not m:
        raise TrialError(f"engine/model of trial {tid} no longer exists")
    base = ctx.find_preset(r["preset"]["id"])
    variant = name or (base[2].variant if base else "Tuned")
    b = get_trial(baseline) if baseline else None
    changes = " ".join(f"{k}={v}" for k, v in r["overrides"].items()) or "no setting changes"
    today = time.strftime("%Y-%m-%d")
    desc = (f"{AI_TUNED} by {agent} on {today} from preset {r['preset']['id']} ({changes}). "
            f"Measured: decode {r.get('decode_tps')} tok/s, prefill {r.get('prefill_tps')} tok/s"
            + (f", VRAM {r['vram_gib']} GiB" if r.get("vram_gib") else "")
            + f"; tests {r['score']['passed']}/{r['score']['total']} passed"
            + (f" (failed: {', '.join(failed)})" if failed else "") + "."
            + (f" Baseline {b['id']}: decode {b.get('decode_tps')}, prefill {b.get('prefill_tps')} tok/s"
               + (f", VRAM {b['vram_gib']} GiB" if b.get("vram_gib") else "") + "." if b else "")
            + (f" {notes}" if notes else ""))
    tuning = {"by": "ai", "agent": agent, "at": today, "trial": r["id"], "base_preset": r["preset"]["id"],
              "changes": changes, "engine_version": r.get("engine_version") or ""}
    if b:
        tuning["baseline"] = b["id"]
    if failed:
        tuning["failed_tests"] = ", ".join(failed)
    if notes:
        tuning["notes"] = notes
    measured = {"vram_gib": r.get("vram_gib") or 0, "decode_tps": r.get("decode_tps") or 0,
                "prefill_tps": r.get("prefill_tps") or 0}
    new_id, path = ms.save_preset(ctx, eng, m, dict(r["env"]), variant, pid, source="ai", description=desc,
                                  measured=measured, tuning=tuning, id_suffix="-ai")
    activity.record("ai-tune", f"{new_id} from trial {r['id']}", engine=eng.id, path=path, source="ai",
                    detail=f"agent {agent}; {changes}")
    return new_id, path, r


def remove(ctx: Context, pid: str) -> Path:
    """Delete an AI-tuned preset (only those: curated and hand-made presets are not touched)."""
    found = ctx.find_preset(pid)
    if not found:
        raise TrialError(f"unknown preset '{pid}'")
    eng, _prof, p = found
    if not p.ai_tuned:
        raise TrialError(f"preset '{pid}' is not AI-tuned; remove it in the UI (Model profiles) or with `profile reset`")
    from . import profiles
    path = _prof.custom_file
    profiles.reset(ctx, pid, source="ai")
    return path
