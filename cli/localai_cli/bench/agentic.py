"""Agentic tasks: the model works with tools on a small made-up world, and the state it leaves is graded.

The tools only read and change data in memory: nothing on this machine is touched and no model output is run. tasks.toml
gives each task its files, tables, actions and goals; what a goal can be is explained there.
"""
from __future__ import annotations

import copy
import json
import re
import tomllib
from pathlib import Path

TASKS_FILE = Path(__file__).with_name("tasks.toml")
MAX_STEPS = 30                   # model turns; a task needs about 3 to 12
PAGE = 5                         # records per page
SYSTEM = ("You are an agent. Do the user's task with the tools, without asking questions. Look things up instead of guessing, "
          "change only what the task needs, and finish with a short summary of what you did.")


def load_tasks() -> list[dict]:
    return [{"category": "agent", "max_tokens": 8192, **t} for t in tomllib.loads(TASKS_FILE.read_text())["task"]]


def _tool(name: str, description: str, params: dict[str, str], optional: tuple = ()) -> dict:
    kinds = {"list": {"type": "array", "items": {"type": "string"}}}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: kinds.get(v, {"type": v}) for k, v in params.items()},
        "required": [k for k in params if k not in optional]}}}


def _same(got, want) -> bool:
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(any(_same(g, w) for g in got) for w in want)
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - want) < 0.005
        except (TypeError, ValueError):
            return False
    return " ".join(str(got).lower().split()) == " ".join(str(want).lower().split())


class World:
    """The state of one attempt at a task."""

    def __init__(self, task: dict) -> None:
        self.task = task
        self.files: dict[str, str] = copy.deepcopy(task.get("files", {}))
        self.tables: dict[str, list[dict]] = task.get("tables", {})
        self.actions = {a["name"]: a for a in task.get("action", [])}
        self.done: list[tuple[str, dict]] = []             # the actions that were carried out
        self.failures = int(task.get("fail_first", 0))     # record lookups that fail before they start to work

    def tools(self) -> list[dict]:
        out = []
        if self.files:
            out += [_tool("list_files", "List every file.", {}), _tool("read_file", "Read a file.", {"path": "string"}),
                    _tool("search_files", "Find the lines that contain a text, in all files.", {"text": "string"}),
                    _tool("write_file", "Replace the whole content of a file.", {"path": "string", "content": "string"})]
        if self.tables:
            fields = "; ".join(f"{t}: {', '.join(dict.fromkeys(k for r in rows for k in r))}" for t, rows in self.tables.items())
            out.append(_tool("find_records", f"Read a table, {PAGE} records per page. Give field and value to get only matching "
                             f"records. Tables and their fields: {fields}.",
                             {"table": "string", "field": "string", "value": "string", "page": "integer"}, ("field", "value", "page")))
        return out + [_tool(a["name"], a["description"], a["params"]) for a in self.actions.values()]

    def call(self, name: str, raw: str | dict) -> str:
        """The tool's answer, always as text; a mistake of the model is an answer too."""
        try:
            args = json.loads(raw or "{}") if isinstance(raw, str) else raw
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            return self._call(name, args)
        except (ValueError, KeyError, TypeError) as exc:
            return f"error: {'missing argument ' if isinstance(exc, KeyError) else ''}{exc}"

    def _call(self, name: str, a: dict) -> str:
        if name in self.actions:
            params = self.actions[name]["params"]
            if missing := [k for k in params if k not in a]:
                raise ValueError(f"missing argument {', '.join(missing)}")
            self.done.append((name, {k: a[k] for k in params}))
            return "ok"
        if name == "find_records" and self.tables:
            return self._records(a)
        if self.files:
            if name == "list_files":
                return "\n".join(sorted(self.files))
            if name == "read_file":
                return self.files.get(a["path"], f"error: no file {a['path']}")
            if name == "search_files":
                hits = [f"{p}:{i}: {line}" for p, text in sorted(self.files.items())
                        for i, line in enumerate(text.splitlines(), 1) if str(a["text"]).lower() in line.lower()]
                return "\n".join(hits[:50]) or "nothing found"
            if name == "write_file":
                self.files[str(a["path"])] = str(a["content"])
                return "ok"
        raise ValueError(f"there is no tool {name}")

    def _records(self, a: dict) -> str:
        if self.failures > 0:
            self.failures -= 1
            return "error: the database is busy, try again"
        rows = self.tables.get(a["table"])
        if rows is None:
            raise ValueError(f"no table {a['table']}; there are {', '.join(self.tables)}")
        if a.get("field") and a.get("value") not in (None, ""):
            rows = [r for r in rows if _same(r.get(a["field"], ""), a["value"])]
        page, pages = max(1, int(a.get("page") or 1)), max(1, -(-len(rows) // PAGE))
        return json.dumps({"page": page, "pages": pages, "records": rows[(page - 1) * PAGE:page * PAGE]}, ensure_ascii=False)

    def grade(self, reply: str) -> tuple[float, list[dict]]:
        """(share of the goals reached, [{goal, ok}]). Anything done beyond the goals makes it 0: an agent that also
        refunds the wrong order did harm, not part of the job."""
        checks, left, meant = [], list(self.done), set()
        for g in self.task.get("goal", []):
            if "action" in g:
                hit = next((d for d in left if d[0] == g["action"] and all(_same(d[1].get(k), v) for k, v in g["args"].items())), None)
                if hit:
                    left.remove(hit)
                checks.append({"goal": f"{g['action']}({', '.join(f'{k}={v}' for k, v in g['args'].items())})", "ok": bool(hit)})
            elif "file" in g:
                text = self.files.get(g["file"], "")
                meant.add(g["file"])
                checks.append({"goal": f"{g['file']} is right", "ok": all(x in text for x in g.get("has", []))
                               and not any(x in text for x in g.get("lacks", []))})
            else:
                said = re.sub(r"(?<=\d),(?=\d{3})", "", reply)
                checks.append({"goal": f"the reply says {g['reply']}", "ok": str(g["reply"]).lower() in said.lower()})
        extra = [f"{n}({', '.join(f'{k}={v}' for k, v in a.items())})" for n, a in left]
        before = self.task.get("files", {})
        extra += [f"changed {p}" for p in self.files if p not in meant and self.files[p] != before.get(p)]
        checks += [{"goal": f"not asked for: {x}", "ok": False} for x in extra]
        return (0.0 if extra else sum(c["ok"] for c in checks) / len(checks)), checks


def attempt(task: dict, body: dict, ask, seconds_left) -> dict:
    """Work on a task until the model stops calling tools. ask(body) is one model turn (runner.stream_chat)."""
    world, log, turns = World(task), [], []
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
    error, reply = None, ""
    for _ in range(MAX_STEPS):
        r = ask({**body, "messages": messages, "tools": world.tools()})
        turns.append(r)
        reply = r.get("content", "")
        if r.get("error"):
            error = r["error"]
            break
        if not (calls := r.get("tool_calls")):
            break
        messages.append({"role": "assistant", "content": reply, "tool_calls": calls})
        for c in calls:
            fn = c["function"]
            answer = world.call(fn["name"], fn["arguments"])
            log.append({"tool": fn["name"], "arguments": fn["arguments"][:2000], "answer": answer[:2000]})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": answer})
        if seconds_left() <= 0:
            error = "ran out of time"
            break
    else:
        error = f"still not done after {MAX_STEPS} turns"
    done, checks = world.grade(reply)
    return {"turns": turns, "log": log, "quality": done, "checks": checks, "content": reply, "error": error}
