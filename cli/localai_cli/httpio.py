"""Small async HTTP/1.1 helpers for the model provider (stdlib only).

The provider speaks to clients and to the engines with these: request parsing
(Expect: 100-continue, chunked bodies), canned responses, close-delimited
streams (NDJSON / SSE) and an engine client that decodes Content-Length,
chunked and close-delimited bodies and parses Server-Sent Events.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

MAX_HEAD = 1 << 20
REASONS = {200: "OK", 201: "Created", 204: "No Content", 400: "Bad Request", 401: "Unauthorized",
           403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
           413: "Payload Too Large", 500: "Internal Server Error", 501: "Not Implemented",
           502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout"}
HOP_HEADERS = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
               "content-length", "host", "expect"}
# Browsers may only call the provider from local pages (like Ollama's default
# OLLAMA_ORIGINS): any website could otherwise drive the local models.
_LOCAL_ORIGIN = re.compile(r"^(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?|app://.*|file://.*|null)$", re.I)


def status_line(code: int) -> str:
    return f"HTTP/1.1 {code} {REASONS.get(code, 'Status')}"


@dataclass
class Request:
    method: str
    target: str
    headers: list[tuple[str, str]]
    body: bytes
    _json: object = field(default=None, repr=False)
    _parsed: bool = field(default=False, repr=False)

    @property
    def path(self) -> str:
        return self.target.split("?", 1)[0].rstrip("/") or "/"

    @property
    def query(self) -> str:
        return self.target.split("?", 1)[1] if "?" in self.target else ""

    def header(self, name: str, default: str = "") -> str:
        name = name.lower()
        return next((v for k, v in self.headers if k.lower() == name), default)

    def json(self):
        """Parsed JSON body, or None (empty / not JSON)."""
        if not self._parsed:
            self._parsed = True
            if self.body:
                try:
                    self._json = json.loads(self.body)
                except (ValueError, UnicodeDecodeError):
                    self._json = None
        return self._json

    def cors(self) -> list[str]:
        origin = self.header("origin")
        if not origin or not _LOCAL_ORIGIN.match(origin):
            return []
        return [f"Access-Control-Allow-Origin: {origin}", "Vary: Origin",
                "Access-Control-Allow-Credentials: true"]


async def read_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> Request | None:
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60)
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
        return None
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split()
    if len(parts) < 3:
        return None
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers.append((k.strip(), v.strip()))
    h = {k.lower(): v for k, v in headers}
    if h.get("expect", "").lower() == "100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        await writer.drain()
    body = b""
    if "chunked" in h.get("transfer-encoding", "").lower():
        chunks = []
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";")[0].strip() or b"0", 16)
            if size == 0:
                await reader.readuntil(b"\r\n")
                break
            chunks.append(await reader.readexactly(size))
            await reader.readexactly(2)
        body = b"".join(chunks)
    elif h.get("content-length"):
        body = await reader.readexactly(int(h["content-length"]))
    return Request(parts[0].upper(), parts[1], headers, body)


def response(code: int, body: object = b"", ctype: str | None = None, extra: list[str] | None = None,
             head_only: bool = False) -> bytes:
    """A complete response. dict/list bodies become JSON, str becomes text/plain."""
    if isinstance(body, (dict, list)):
        raw, ctype = json.dumps(body).encode(), ctype or "application/json"
    elif isinstance(body, str):
        raw, ctype = body.encode(), ctype or "text/plain; charset=utf-8"
    else:
        raw = body or b""
    lines = [status_line(code)]
    if ctype:
        lines.append(f"Content-Type: {ctype}")
    lines += [f"Content-Length: {len(raw)}", *(extra or []), "Connection: close", "", ""]
    return "\r\n".join(lines).encode("latin-1") + (b"" if head_only else raw)


def stream_head(code: int, ctype: str, extra: list[str] | None = None) -> bytes:
    """Head of a close-delimited stream (no Content-Length: the body ends when we close)."""
    lines = [status_line(code), f"Content-Type: {ctype}", "Cache-Control: no-cache", *(extra or []),
             "Connection: close", "", ""]
    return "\r\n".join(lines).encode("latin-1")


def sse(data: object, event: str | None = None) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data)
    return ((f"event: {event}\n" if event else "") + f"data: {payload}\n\n").encode()


def ndjson(obj: object) -> bytes:
    return (json.dumps(obj) + "\n").encode()


# ============================================================ engine client ==
class EngineError(Exception):
    def __init__(self, status: int, message: str, body: bytes = b""):
        super().__init__(message)
        self.status, self.message, self.body = status, message, body


@dataclass
class EngineResponse:
    status: int
    headers: list[tuple[str, str]]
    head_lines: list[str]
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter

    def header(self, name: str, default: str = "") -> str:
        name = name.lower()
        return next((v for k, v in self.headers if k.lower() == name), default)

    @property
    def is_sse(self) -> bool:
        return "text/event-stream" in self.header("content-type").lower()

    @property
    def is_json(self) -> bool:
        return "json" in self.header("content-type").lower()

    async def chunks(self) -> AsyncIterator[bytes]:
        """The decoded body, piece by piece."""
        if "chunked" in self.header("transfer-encoding").lower():
            while True:
                line = await self.reader.readuntil(b"\r\n")
                size = int(line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    try:
                        await self.reader.readuntil(b"\r\n")
                    except (asyncio.IncompleteReadError, ConnectionError):
                        pass
                    return
                yield await self.reader.readexactly(size)
                await self.reader.readexactly(2)
        elif self.header("content-length"):
            left = int(self.header("content-length"))
            while left > 0:
                data = await self.reader.read(min(left, 65536))
                if not data:
                    return
                left -= len(data)
                yield data
        else:
            while data := await self.reader.read(65536):
                yield data

    async def read(self) -> bytes:
        return b"".join([c async for c in self.chunks()])

    async def json(self):
        raw = await self.read()
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None

    async def lines(self) -> AsyncIterator[str]:
        buf = b""
        async for chunk in self.chunks():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line.rstrip(b"\r").decode("utf-8", "replace")
        if buf:
            yield buf.decode("utf-8", "replace")

    async def events(self) -> AsyncIterator[tuple[str, str]]:
        """Server-Sent Events as (event name or "", data)."""
        event, data = "", []
        async for line in self.lines():
            if not line:
                if data:
                    yield event, "\n".join(data)
                event, data = "", []
            elif line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            yield event, "\n".join(data)

    def close(self) -> None:
        try:
            self.writer.close()
        except Exception:
            pass


async def engine_request(host: str, port: int, method: str, path: str, body: bytes | None = None,
                         headers: list[tuple[str, str]] | None = None) -> EngineResponse:
    """Send one request to the engine and return once the response head arrived."""
    reader, writer = await asyncio.open_connection(host, port, limit=MAX_HEAD)
    out = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}"]
    out += [f"{k}: {v}" for k, v in (headers or []) if k.lower() not in HOP_HEADERS]
    if body is not None:
        if not any(k.lower() == "content-type" for k, _ in headers or []):
            out.append("Content-Type: application/json")
        out.append(f"Content-Length: {len(body)}")
    out += ["Connection: close", "", ""]
    writer.write("\r\n".join(out).encode("latin-1") + (body or b""))
    await writer.drain()
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError):
        status = 502
    hdrs = []
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdrs.append((k.strip(), v.strip()))
    return EngineResponse(status, hdrs, [l for l in lines if l], reader, writer)


def error_message(raw: bytes) -> str:
    """Human message from an engine error body (OpenAI / llama.cpp / plain text)."""
    try:
        d = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw.decode("utf-8", "replace").strip()[:500] or "engine error"
    err = d.get("error", d) if isinstance(d, dict) else d
    if isinstance(err, dict):
        return str(err.get("message") or err)[:500]
    return str(err)[:500]
