"""Tool calling for models whose engine can't do it natively.

The provider describes the tools in a system message, asks the model to answer
with <tool_call>{"name": ..., "arguments": {...}}</tool_call> blocks, and turns
those blocks back into OpenAI `tool_calls`. Tool history (assistant tool calls,
`tool` results) is rewritten as plain text, so the engine only ever sees
ordinary chat messages.
"""
from __future__ import annotations

import json
import re
import secrets

OPEN, CLOSE = "<tool_call>", "</tool_call>"


def _fn(tool: dict) -> dict:
    return tool.get("function") if isinstance(tool.get("function"), dict) else tool


def tool_names(tools: list) -> list[str]:
    return [str(_fn(t).get("name")) for t in tools if isinstance(t, dict) and _fn(t).get("name")]


def wants(data: dict) -> bool:
    """The request uses tools: definitions, or tool calls / results in its history."""
    if data.get("tools"):
        return True
    for m in data.get("messages") or []:
        if isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls")):
            return True
    return False


def system_text(tools: list, choice) -> str:
    lines = [json.dumps({"name": _fn(t).get("name"), "description": _fn(t).get("description", ""),
                         "parameters": _fn(t).get("parameters") or {"type": "object", "properties": {}}},
                        ensure_ascii=False) for t in tools if isinstance(t, dict)]
    rule = "Call a function only when it helps; otherwise answer normally."
    if choice == "required":
        rule = "You must call at least one function in this reply."
    elif isinstance(choice, dict):
        name = _fn(choice).get("name") or (choice.get("function") or {}).get("name")
        if name:
            rule = f"You must call the function \"{name}\" in this reply."
    return ("# Tools\n\nYou can call these functions (JSON Schema signatures):\n<tools>\n" + "\n".join(lines) +
            "\n</tools>\n\nTo call a function, reply with one block per call, exactly in this form:\n"
            f"{OPEN}\n{{\"name\": \"<function name>\", \"arguments\": {{<arguments as a JSON object>}}}}\n{CLOSE}\n"
            "Always wrap each call in the tags, and escape backslashes in JSON strings (\"C:\\\\dir\"). "
            "Write nothing after the last block: the results come back to you in <tool_response> blocks, "
            "and then you continue. " + rule)


def _content_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return "" if c is None else str(c)


def _args_obj(a):
    if isinstance(a, str):
        try:
            return json.loads(a or "{}")
        except ValueError:
            return a
    return a or {}


def rewrite(data: dict) -> dict:
    """A chat-completions body with tools -> the same request without them."""
    data = dict(data)
    tools = data.pop("tools", None) or []
    choice = data.pop("tool_choice", None)
    data.pop("parallel_tool_calls", None)
    names: dict[str, str] = {}          # tool_call_id -> function name
    out: list[dict] = []
    for m in data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            blocks = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                names[str(tc.get("id", ""))] = fn.get("name", "")
                blocks.append(f"{OPEN}\n" + json.dumps({"name": fn.get("name"), "arguments": _args_obj(fn.get("arguments"))},
                                                       ensure_ascii=False) + f"\n{CLOSE}")
            text = _content_text(m.get("content")).strip()
            out.append({"role": "assistant", "content": (text + "\n" if text else "") + "\n".join(blocks)})
        elif role == "tool":
            name = m.get("name") or m.get("tool_name") or names.get(str(m.get("tool_call_id", "")), "")
            block = f"<tool_response name=\"{name}\">\n{_content_text(m.get('content'))}\n</tool_response>"
            if out and out[-1].get("_tool"):                    # several results answer one turn
                out[-1]["content"] += "\n" + block
            else:
                out.append({"role": "user", "content": block, "_tool": True})
        else:
            out.append({k: v for k, v in m.items() if k not in ("tool_calls", "tool_call_id")})
    for m in out:
        m.pop("_tool", None)
    if tools and choice != "none":
        sys_text = system_text(tools, choice)
        if out and out[0].get("role") in ("system", "developer"):
            out[0] = dict(out[0], content=_content_text(out[0].get("content")).rstrip() + "\n\n" + sys_text)
        else:
            out.insert(0, {"role": "system", "content": sys_text})
    data["messages"] = out
    return data


# Where a call starts: the tag, or a bare {"name": ...} object (optionally in a ``` fence). Models slip
# into the bare form mid-answer ("Let me look first.{"name": "read_file", ...}"), Inkling-2 included.
START = re.compile(r'<tool_call>|(?:```(?:json)?\s*)?\{\s*"(?:name|function)"\s*:')
HOLD = 24        # a "{" or "`" this close to the end may still turn into a call: wait for more


def _obj_end(s: str, i: int) -> int:
    """Index just past the JSON object starting at s[i] == "{", or -1 if it isn't closed."""
    depth, in_str, esc = 0, False, False
    for k in range(i, len(s)):
        ch = s[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return k + 1
    return -1


def _loads(text: str):
    """json.loads, then a retry that keeps stray backslashes (unescaped Windows paths) literal."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    fixed = re.sub(r'\\(.)', lambda m: m.group(0) if m.group(1) in '"\\/' else "\\\\" + m.group(1), text,
                   flags=re.S)
    try:
        return json.loads(fixed)
    except ValueError:
        return None


class Parser:
    """Streams content through, holding back anything that may become a tool call."""

    def __init__(self, tools: list, parallel: bool = True):
        self.names = set(tool_names(tools))
        self.parallel = parallel
        self.raw = ""
        self.sent = 0                  # chars of raw already released as content
        self.calls: list[dict] = []

    def _safe_end(self) -> int:
        """How much of raw can be released without cutting into a possible tool call."""
        m = START.search(self.raw, self.sent)
        if m:
            return m.start()
        n = len(self.raw)
        for k in range(max(self.sent, n - HOLD), n):
            ch = self.raw[k]
            tail = self.raw[k:]
            if ch == "<" and OPEN.startswith(tail):
                return k
            if ch in "{`" and "}" not in tail:
                return k
        return n

    def feed(self, text: str) -> str:
        self.raw += text
        end = self._safe_end()
        out, self.sent = self.raw[self.sent:end], max(self.sent, end)
        return out

    def finish(self) -> str:
        """Parse the held-back tail. Returns the content still to send; fills self.calls."""
        text, calls = self._parse(self.raw[self.sent:])
        self.calls = calls[:1] if (calls and not self.parallel) else calls
        return text if not self.calls else text.rstrip()

    def from_reasoning(self, reasoning: str) -> None:
        """No answer at all, but the call was written inside the thinking: use it."""
        if self.calls or self.raw.strip():
            return
        starts = [m.start() for m in START.finditer(reasoning)]
        if starts:
            calls = self._parse(reasoning[starts[-1]:])[1]
            self.calls = calls[:1] if (calls and not self.parallel) else calls

    def _call(self, obj) -> dict | None:
        if not isinstance(obj, dict):
            return None
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else {}
        name = obj.get("name") or fn.get("name")
        if not isinstance(name, str) or (self.names and name not in self.names):
            return None
        src = obj if any(k in obj for k in ("arguments", "parameters", "args", "input")) else fn
        args = next((src[k] for k in ("arguments", "parameters", "args", "input") if k in src), {})
        args = _args_obj(args)
        if not isinstance(args, dict):
            args = {"value": args}
        return {"id": f"call_{secrets.token_hex(6)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}

    def _objects(self, s: str) -> tuple[list, int]:
        """Every JSON object (or one list of them) at the start of s; returns (objects, end)."""
        objs, pos = [], 0
        while True:
            b = len(s) - len(s[pos:].lstrip())
            if b < len(s) and s[b] == "[":
                v = _loads(s[b:].split("]", 1)[0] + "]") if "]" in s[b:] else None
                return (v if isinstance(v, list) else []), len(s)
            if b >= len(s) or s[b] != "{":
                return objs, pos
            e = _obj_end(s, b)
            if e < 0:                                   # cut off: try to read it anyway
                v = _loads(s[b:] + "}" * max(1, s[b:].count("{") - s[b:].count("}")))
                return objs + ([v] if v is not None else []), len(s)
            v = _loads(s[b:e])
            if v is None:
                return objs, pos
            objs.append(v)
            pos = e
            if s[pos:].lstrip()[:1] not in ("{", ","):
                return objs, pos
            pos = len(s) - len(s[pos:].lstrip().lstrip(","))

    def _parse(self, s: str) -> tuple[str, list[dict]]:
        text, calls, pos = "", [], 0
        while True:
            m = START.search(s, pos)
            if not m:
                text += s[pos:]
                break
            text += s[pos:m.start()]
            tagged = m.group(0) == OPEN
            body_at = m.end() if tagged else s.index("{", m.start())
            objs, end = self._objects(s[body_at:])
            got = [c for c in (self._call(o) for o in objs) if c]
            if not got or len(got) != len(objs):
                text += s[m.start():m.end()]               # not a call after all: keep it as text
                pos = m.end()
                continue
            calls += got
            pos = body_at + end
            rest = s[pos:]
            closer = CLOSE if tagged else "```" if m.group(0).startswith("```") else ""
            if closer and rest.lstrip().startswith(closer):
                pos += len(rest) - len(rest.lstrip()) + len(closer)
        return text, calls
