"""Scores: one number per suite, from how often a model is right and how long it takes.

  single    one question, one reply: the math and time prompts of prompts.toml
  agentic   a task worked through with tools: tasks.toml

A result earns   100 x quality x (0.7 + 0.3 x par / (par + seconds)).
Quality is 0 or 1 for a question, and the share of the goals reached for a task. A right answer is worth 70 points at any
speed, 85 at par time and close to 100 when it is instant; a wrong one is worth nothing however fast it was. A suite's score
is the average over its prompts. Of each prompt the last REPEATS results count, so a new engine version replaces old ones;
results from before the profile was changed don't count once there is a newer one.
Loading the model isn't part of the time.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

SUITES = {"single": ("math", "time"), "agentic": ("agent",)}
PAR_S = {"single": 60, "agentic": 120}
RIGHT = 0.7                           # share of the points that doesn't depend on time
REPEATS = 3
FORMULA = (f"100 × quality × ({RIGHT} + {1 - RIGHT:.1f} × par ÷ (par + seconds)), averaged over the suite's prompts. "
           f"Par: {PAR_S['single']} s for a question, {PAR_S['agentic']} s for a task.")


def suite_of(category: str) -> str:
    return next((s for s, cats in SUITES.items() if category in cats), "")


def signature(prompt: dict) -> str:
    """Changes when a prompt or its expected result does: results of the older version don't count any more."""
    asked = {k: v for k, v in prompt.items() if k not in ("title", "notes", "source", "max_tokens")}
    return hashlib.sha256(json.dumps(asked, sort_keys=True, default=str).encode()).hexdigest()[:12]


def quality(item: dict) -> float | None:
    """0..1, or None when the item says nothing about the model (not run, not graded, the model didn't load)."""
    if item.get("quality") is not None:
        return float(item["quality"])
    if item.get("correct") is not None:
        return float(item["correct"])
    return 0.0 if item.get("status") == "error" and item.get("started") and suite_of(item.get("category", "")) else None


def points(q: float, seconds: float, suite: str) -> float:
    par = PAR_S[suite]
    return 100 * q * (RIGHT + (1 - RIGHT) * par / (par + max(0.0, seconds)))


def settings_label(options: dict) -> str:
    """How a run differs from the defaults: "reasoning low · 4096 tokens at most"."""
    out = []
    if options.get("reasoning", "default") not in ("default", "", None):
        out.append(f"reasoning {options['reasoning']}")
    if options.get("max_tokens"):
        out.append(f"{options['max_tokens']} tokens at most")
    return " · ".join(out)


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    values = sorted(v for v in values if v is not None)
    return values[len(values) // 2] if values else None


def leaderboard(runs: list[dict], prompts: dict[str, dict], canonical=lambda model: model) -> list[dict]:
    """One row per model and settings, best first. `runs` newest first; `canonical` maps older model ids to today's."""
    got: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for it in run["items"]:
            p = prompts.get(it["prompt"])
            if not p or it.get("sig", p["sig"]) != p["sig"] or it.get("status") not in ("done", "error"):
                continue
            kept = got[canonical(it["model"]), settings_label(run.get("options") or {})][it["prompt"]]
            if len(kept) < REPEATS and (not kept or kept[0].get("setup") == it.get("setup")):
                kept.append({**it, "at": run["started"]})
    rows = []
    for (model, settings), by_prompt in got.items():
        row = {"model": model, "settings": settings, "last": max(i["at"] for x in by_prompt.values() for i in x)}
        for suite, cats in SUITES.items():
            wanted = [pid for pid, p in prompts.items() if p["category"] in cats]
            tried = {pid: graded for pid in wanted if (graded := [i for i in by_prompt.get(pid, []) if quality(i) is not None])}
            each = lambda fn: _mean([_mean([fn(i) for i in graded]) for graded in tried.values()])
            row[suite] = {
                "score": each(lambda i: points(quality(i), i.get("seconds") or 0, suite)), "accuracy": each(quality),
                "seconds": each(lambda i: i.get("seconds")), "done": len(tried), "total": len(wanted),
                "results": sum(map(len, tried.values()))} if tried else None
        items = [i for x in by_prompt.values() for i in x if i.get("status") == "done"]
        row["decode_tps"] = _median([i.get("decode_tps") for i in items])
        row["tokens_per_watt"] = _median([i.get("tokens_per_watt") for i in items])
        row["ttft"] = _median([i.get("ttft") for i in items if (i.get("prompt_tokens") or 0) < 1000])
        row["prefill_tps"] = _median([i.get("prefill_tps") for i in items if (i.get("prompt_tokens") or 0) > 1000])
        if any(row[s] for s in SUITES) or row["decode_tps"]:
            rows.append(row)
    return sorted(rows, key=lambda r: rank(r, "single"))


def rank(row: dict, suite: str) -> tuple:
    """Sort key: complete results first, then the score. A model that did only the easy prompts can't lead."""
    s = row[suite]
    return (0, -s["score"]) if s and s["done"] == s["total"] else (1, -s["score"]) if s else (2, 0.0)
