"""Benchmark runs: send prompts to the model provider, time them, grade them.

Talks to the provider only over HTTP (/v1/models, /v1/chat/completions), so it
works with any model the provider serves and never touches engines directly.
One run at a time; each finished item is saved at once, so a crash or a
closed server loses at most the item in progress.
"""
from __future__ import annotations

import http.client
import json
import re
import secrets
import threading
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

from . import agentic, scoring

PROMPTS_FILE = Path(__file__).with_name("prompts.toml")
AUTO = ("math", "time")
JUDGED = ("proof", "visual")
# Room to think: a reply cut off by the limit is a wrong answer, and time is scored anyway.
DEFAULT_MAX_TOKENS = {"math": 16384, "time": 16384, "proof": 16384, "visual": 16384, "speed": 900}
ITEM_TIMEOUT_S = 1800            # one generation; long-thinking models can need many minutes
ANSWER_RULE = ("Think it through, then end your reply with one final line of the form "
               "\"ANSWER: <answer>\" and nothing after it.")
MIN_POWER_S = 2.0                # shorter replies hold too few power readings
TOKENS_PER_LOG_LINE = 74         # measured: 177 lines of this log = 13,125 tokens (Qwen4), 13,646 (Gemma-4)


def load_prompts() -> list[dict]:
    data = tomllib.loads(PROMPTS_FILE.read_text())
    out = []
    for p in data.get("prompt", []):
        p.setdefault("answer", [])
        p.setdefault("max_tokens", DEFAULT_MAX_TOKENS.get(p.get("category", ""), 4096))
        out.append(p)
    out += agentic.load_tasks()
    return [{**p, "sig": scoring.signature(p)} for p in out]


def synthetic_log(tokens: int) -> str:
    lines = max(1, tokens // TOKENS_PER_LOG_LINE)
    return "\n".join(f'10.0.{i % 256}.{i % 97} - - [12/Dec/2026:10:{i % 60:02d}:{i * 7 % 60:02d} +0000] '
                     f'"GET /api/v1/items/{i}?page={i % 13} HTTP/1.1" {200 if i % 17 else 404} {i * 7 % 5000} '
                     f'"-" "client/{i % 5}.{i % 3}"' for i in range(lines))


# ------------------------------------------------------------------ grading --
def _norm(s: str) -> str:
    s = s.strip().strip("`*_ ").rstrip(".").strip("`*_ ").lower()
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "")
    s = re.sub(r"\s*:\s*", ":", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_answer(text: str) -> str | None:
    hits = re.findall(r"ANSWER\s*[:：]\s*(.+)", text, flags=re.I)
    return hits[-1].strip() if hits else None


def grade(prompt: dict, content: str) -> tuple[str | None, bool | None]:
    """(extracted answer, correct) for auto-graded prompts; (None, None) otherwise."""
    if prompt.get("category") not in AUTO:
        return None, None
    got = extract_answer(content)
    if got is None:
        return None, False
    g = _norm(got)
    for want in prompt.get("answer", []):
        w = _norm(str(want))
        if g == w or g.startswith(w + " ") or g.split(" (")[0] == w:
            return got, True
        try:
            if abs(float(g) - float(w)) < 1e-9:
                return got, True
        except ValueError:
            pass
    return got, False


def extract_artifact(render: str, content: str) -> str:
    """The SVG or HTML document inside a reply (code fences or bare)."""
    if render == "svg":
        m = re.search(r"<svg[\s\S]*</svg>", content, flags=re.I)
        return m.group(0) if m else ""
    m = re.search(r"```(?:html)?\s*\n([\s\S]*?)```", content, flags=re.I)
    if m and "<" in m.group(1):
        return m.group(1)
    m = re.search(r"(<!doctype html[\s\S]*</html>|<html[\s\S]*</html>)", content, flags=re.I)
    return m.group(1) if m else ""


# ------------------------------------------------------------------- client --
class Cancelled(Exception):
    pass


def _internal() -> dict:
    """The provider in this process lets its own benchmark page in when it requires API keys."""
    from ..provider import INTERNAL_HEADER, SELF_ID
    return {INTERNAL_HEADER: SELF_ID}


def stream_chat(base: str, body: dict, cancel: threading.Event, timeout: float = ITEM_TIMEOUT_S) -> dict:
    """POST a streamed chat completion; returns timings, text and usage."""
    u = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=min(timeout, 600))
    t0 = time.time()
    first = None
    content, reasoning, calls, usage, finish, err = [], [], {}, {}, None, None
    try:
        conn.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json", "Accept": "text/event-stream", **_internal()})
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read(4000).decode(errors="replace")
            try:
                raw = json.loads(raw).get("error", {}).get("message", raw)
            except (ValueError, AttributeError):
                pass
            return {"error": f"HTTP {resp.status}: {raw}", "seconds": time.time() - t0}
        while True:
            if cancel.is_set():
                raise Cancelled()
            if time.time() - t0 > timeout:
                err = f"timed out after {timeout:.0f} s"
                break
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c, r = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                if (c or r) and first is None:
                    first = time.time()
                content.append(c)
                reasoning.append(r)
                for tc in d.get("tool_calls") or []:
                    call = calls.setdefault(tc.get("index", len(calls)), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    call["id"] = tc.get("id") or call["id"]
                    for k, v in (tc.get("function") or {}).items():
                        if k in call["function"]:
                            call["function"][k] += v or ""
                finish = ch.get("finish_reason") or finish
    except Cancelled:
        raise
    except (OSError, http.client.HTTPException) as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()
    end = time.time()
    out = {"at": (t0, first, end), "content": "".join(content), "reasoning": "".join(reasoning), "usage": usage, "finish": finish,
           "tool_calls": [{**c, "id": c["id"] or f"call_{i}"} for i, c in calls.items()], "seconds": end - t0, "ttft": (first - t0) if first else None, "error": err}
    ct, pt = usage.get("completion_tokens") or 0, usage.get("prompt_tokens") or 0
    if first and ct > 1 and end > first:
        out["decode_tps"] = (ct - 1) / (end - first)
    if first and pt:
        out["prefill_tps"] = pt / (first - t0)
    return out


def together(turns: list[dict]) -> dict:
    """The numbers of an agentic task from its turns. No prefill speed: most of each prompt is cached."""
    used = [t.get("usage") or {} for t in turns]
    timed = [(u["completion_tokens"] - 1, t["decode_tps"]) for t, u in zip(turns, used) if t.get("decode_tps")]
    return {"seconds": sum(t["seconds"] for t in turns), "ttft": turns[0].get("ttft"), "finish": turns[-1].get("finish"),
            "decode_tps": sum(n for n, _ in timed) / sum(n / v for n, v in timed) if timed else None,
            "reasoning": "".join(t.get("reasoning", "") for t in turns),
            "usage": {"prompt_tokens": max((u.get("prompt_tokens") or 0 for u in used), default=0),
                      "completion_tokens": sum(u.get("completion_tokens") or 0 for u in used)}}


# ---------------------------------------------------------------------- runs --
class Runner:
    def __init__(self, provider_url: str, store: Path, on_event=lambda msg: None, meter=None) -> None:
        self.meter = meter                            # power.PowerMeter, or None: no energy in the results
        self.base = provider_url.rstrip("/")          # http://127.0.0.1:18740/v1
        self.store = store
        (store / "runs").mkdir(parents=True, exist_ok=True)
        self.on_event = on_event
        self.prompts = {p["id"]: p for p in load_prompts()}
        self.run: dict | None = None
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()       # guards run dicts shared with the HTTP threads

    @property
    def busy(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def models(self) -> list[dict]:
        with urllib.request.urlopen(urllib.request.Request(self.base + "/models", headers=_internal()), timeout=10) as r:
            data = json.load(r).get("data", [])
        out = []
        for m in data:
            x = m.get("ik_local_ai") or {}
            out.append({"id": m["id"], "name": m.get("name") or m["id"], "base": x.get("base_model") or m["id"],
                        "context": m.get("context_length") or 0,
                        **{k: x.get(k) or "" for k in ("engine", "engine_name", "quantization", "origin", "preset_id", "state", "setup")},
                        "slots": x.get("slots") or 1, "aliases": x.get("aliases") or []})
        return out

    def start(self, models: list[str], prompt_ids: list[str], options: dict) -> dict:
        if self.busy:
            raise RuntimeError("a run is already in progress")
        prompts = [self.prompts[p] for p in prompt_ids if p in self.prompts]
        if not models or not prompts:
            raise ValueError("pick at least one model and one prompt")
        run = {"id": time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2), "started": time.time(),
               "finished": None, "state": "running", "options": options, "models": models,
               "loads": {}, "items": [{"model": m, "prompt": p["id"], "category": p["category"],
                                       "status": "pending"} for m in models for p in prompts]}
        self._cancel.clear()
        with self._lock:
            self.run = run
        self._save(run)
        self._thread = threading.Thread(target=self._work, args=(run,), name="bench-run", daemon=True)
        self._thread.start()
        return run

    def cancel(self) -> None:
        self._cancel.set()

    def _work(self, run: dict) -> None:
        opts = run["options"]
        try:
            setups = {m["id"]: m["setup"] for m in self.models()}      # tells results before and after a change of the profile apart
            for model in run["models"]:
                if self._cancel.is_set():
                    break
                # load the model first so its load time is not counted as TTFT of the first prompt
                t0 = time.time()
                warm = stream_chat(self.base, {"model": model, "messages": [{"role": "user", "content": "Say OK."}],
                                               "max_tokens": 16, "stream": True}, self._cancel, timeout=1800)
                with self._lock:
                    run["loads"][model] = {"seconds": round(time.time() - t0, 1), "error": warm.get("error")}
                    if warm.get("error"):
                        for it in run["items"]:
                            if it["model"] == model:
                                it.update(status="error", error=f"model did not load: {warm['error']}")
                if warm.get("error"):
                    self._save(run)
                    continue
                for it in [i for i in run["items"] if i["model"] == model]:
                    if self._cancel.is_set():
                        break
                    self._one(run, it, opts, setups)
            run["state"] = "cancelled" if self._cancel.is_set() else "done"
        except Cancelled:
            run["state"] = "cancelled"
        except Exception as exc:          # a bug here must not take the UI down
            run["state"] = "error"
            run["error"] = f"{type(exc).__name__}: {exc}"
        with self._lock:
            for it in run["items"]:
                if it["status"] in ("pending", "running"):
                    it["status"] = "skipped"
            run["finished"] = time.time()
        self._save(run)
        self.on_event(f"Benchmark run {run['id']} {run['state']}")

    def _energy(self, run: dict, turns: list[dict]) -> dict:
        """Energy of an item, and tokens per watt while it wrote. Adds the time since the last item to the run's power graph."""
        turns = [t for t in turns if t.get("at")]
        if not self.meter or not turns:
            return {}
        start, end = turns[0]["at"][0], turns[-1]["at"][2]
        self.meter.settle(end)
        wrote = [(((t.get("usage") or {}).get("completion_tokens") or 0) - 1, self.meter.energy(t["at"][1], t["at"][2])) for t in turns
                 if t["at"][1] and t["at"][2] - t["at"][1] >= MIN_POWER_S]
        wrote = [(n, e.total) for n, e in wrote if n > 0 and e and e.total]
        whole = self.meter.energy(start, end)
        with self._lock:
            points = run.setdefault("power", [])
            points += self.meter.series(points[-1][0] if points else run["started"], end)
            total = self.meter.energy(run["started"], end)
            run["gpu_scope"] = self.meter.gpu_scope
            if total:
                run["joules"] = round(total.total, 1)
        return {"joules": round(whole.total, 1) if whole else None,
                "tokens_per_watt": round(sum(n for n, _ in wrote) / sum(j for _, j in wrote), 4) if wrote else None}

    def _one(self, run: dict, it: dict, opts: dict, setups: dict[str, str]) -> None:
        p = self.prompts[it["prompt"]]
        text = p["prompt"]
        agent = p["category"] == "agent"
        if p.get("synthetic_tokens"):
            text += "\n\n" + synthetic_log(int(p["synthetic_tokens"]))
        messages = [{"role": "user", "content": text}]
        if p["category"] in AUTO:
            messages.insert(0, {"role": "system", "content": ANSWER_RULE})
        body = {"model": it["model"], "messages": messages, "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": int(opts.get("max_tokens") or p["max_tokens"])}
        effort = opts.get("reasoning", "default")
        if effort == "off":
            body["reasoning_effort"] = "none"
        elif effort in ("low", "high"):
            body["reasoning_effort"] = effort
        with self._lock:
            it.update(status="running", started=time.time(), sig=p["sig"], setup=setups.get(it["model"], ""))
        self._save(run)
        if agent:
            end = time.time() + ITEM_TIMEOUT_S
            left = lambda: end - time.time()
            did = agentic.attempt(p, body, lambda b: stream_chat(self.base, b, self._cancel, max(1, left())), left)
            r = {**together(did["turns"]), "content": did["content"], "error": did["error"]}
            energy = self._energy(run, did["turns"])
        else:
            r = stream_chat(self.base, body, self._cancel)
            energy = self._energy(run, [r])
        upd = dict(status="error" if r.get("error") and not r.get("content") else "done", error=r.get("error"),
                  seconds=round(r["seconds"], 2), ttft=r.get("ttft"), decode_tps=r.get("decode_tps"),
                  prefill_tps=r.get("prefill_tps"), finish=r.get("finish"),
                  prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"),
                  completion_tokens=(r.get("usage") or {}).get("completion_tokens"),
                  reply=r.get("content", ""), reasoning_chars=len(r.get("reasoning", "")), **energy)
        if agent:
            upd.update(quality=did["quality"], checks=did["checks"], log=did["log"], turns=len(did["turns"]))
        if p["category"] in AUTO:
            upd["answer"], upd["correct"] = grade(p, upd["reply"])
        if p["category"] == "visual":
            upd["artifact"] = extract_artifact(p.get("render", "html"), upd["reply"])
        with self._lock:
            it.update(upd)
        self._save(run)

    # ------------------------------------------------------------- storage --
    def _save(self, run: dict) -> None:
        f = self.store / "runs" / f"{run['id']}.json"
        with self._lock:
            raw = json.dumps(run, indent=1)
        tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(raw)
        tmp.replace(f)

    def snapshot(self, run: dict) -> str:
        """JSON of a run, consistent even while the worker updates it."""
        with self._lock:
            return json.dumps(run)

    def _all(self) -> list[dict]:
        """Every saved run, newest first."""
        ids = (f.stem for f in sorted((self.store / "runs").glob("*.json"), reverse=True))
        return [r for r in map(self.load_run, ids) if r and all(k in r for k in ("id", "state", "started", "models", "items"))]

    def runs(self) -> list[dict]:
        return [{**{k: r[k] for k in ("id", "state", "started", "models")}, "items": len(r["items"]),
                 "categories": sorted({i["category"] for i in r["items"]}),
                 "joules": r.get("joules"), "settings": scoring.settings_label(r.get("options") or {})} for r in self._all()]

    def leaderboard(self, run_id: str = "", models: list[dict] | None = None) -> list[dict]:
        """Scores of all runs together, or of one. Older model ids count for the model they are an alias of."""
        runs = [r for r in [self.load_run(run_id)] if r] if run_id else self._all()
        try:
            now = {a: m["id"] for m in (self.models() if models is None else models) for a in m["aliases"]}
        except (OSError, ValueError):
            now = {}                          # the provider is away: older names stay as they are
        with self._lock:
            return scoring.leaderboard(runs, self.prompts, lambda m: now.get(m, m))

    def progress(self) -> str:
        """"3/21", or "" without a run."""
        items = self.run["items"] if self.run else []
        return f"{sum(i['status'] not in ('pending', 'running') for i in items)}/{len(items)}" if items else ""

    def load_run(self, run_id: str) -> dict | None:
        if self.run and self.run["id"] == run_id:
            return self.run
        if not re.fullmatch(r"[\w-]+", run_id):
            return None
        f = self.store / "runs" / f"{run_id}.json"
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            return None

    def set_verdict(self, run_id: str, idx: int, verdict: str) -> bool:
        run = self.load_run(run_id)
        if not run or not 0 <= idx < len(run["items"]) or verdict not in ("correct", "flawed", ""):
            return False
        with self._lock:
            run["items"][idx]["verdict"] = verdict or None
        self._save(run)
        return True

    def vote(self, rec: dict) -> None:
        with open(self.store / "votes.jsonl", "a") as fh:
            fh.write(json.dumps({**rec, "t": time.time()}) + "\n")

    def votes(self) -> list[dict]:
        try:
            return [json.loads(x) for x in (self.store / "votes.jsonl").read_text().splitlines() if x.strip()]
        except (OSError, ValueError):
            return []
