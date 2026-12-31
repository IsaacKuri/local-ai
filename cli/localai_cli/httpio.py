"""Small async HTTP/1.1 helpers for the model provider (stdlib only).

The provider speaks to clients and to the engines with these: request parsing
(Expect: 100-continue, chunked bodies), canned responses, close-delimited
streams (NDJSON / SSE) and an engine client that decodes Content-Length,
chunked and close-delimited bodies and parses Server-Sent Events.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import threading
import os
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

from .platforms import HOST

MAX_HEAD = 1 << 20                  # an engine's response head
MAX_REQUEST_HEAD = 64 << 10         # a client's request head
MAX_BODY = int(os.environ.get("IK_MAX_BODY_MB") or 128) << 20    # images arrive as base64 in the body
HEAD_TIMEOUT = 15                   # seconds for a client to send the request head
BODY_TIMEOUT = 60                   # seconds a client may pause while sending the body
REASONS = {200: "OK", 201: "Created", 204: "No Content", 400: "Bad Request", 401: "Unauthorized",
           403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict",
           413: "Payload Too Large", 431: "Request Header Fields Too Large", 500: "Internal Server Error", 501: "Not Implemented",
           502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout"}
HOP_HEADERS = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
               "content-length", "host", "expect"}
# The client's credentials and browser context are for the provider; engines never see them.
PRIVATE_HEADERS = {"authorization", "x-api-key", "api-key", "x-ik-internal", "cookie", "origin", "referer"}
# Browsers may only call the provider from local pages (like Ollama's default
# OLLAMA_ORIGINS): any website could otherwise drive the local models. "null" is
# not local: every website can send it from a sandboxed frame.
_LOCAL_ORIGIN = re.compile(r"(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?|app://[^\s]*|file://[^\s]*)", re.I)


class BadRequest(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def local_origin(origin: str) -> bool:
    return bool(_LOCAL_ORIGIN.fullmatch(origin))


def local_host(host: str) -> bool:
    """Is this Host header one that DNS rebinding can't produce? A rebinding page is reached by a domain
    name its owner controls, so addresses and reserved names are fine and other names are not."""
    name = host.strip().lower()
    name = name[1:].split("]", 1)[0] if name.startswith("[") else name.rsplit(":", 1)[0] if ":" in name else name
    if name in ("", "localhost", "host.docker.internal") or name.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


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
    answered: bool = field(default=False, repr=False)   # a response was started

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
                except (ValueError, UnicodeDecodeError, RecursionError):
                    self._json = None
        return self._json

    def cors(self) -> list[str]:
        origin = self.header("origin")
        if not origin or not local_origin(origin):
            return []
        return [f"Access-Control-Allow-Origin: {origin}", "Vary: Origin",
                "Access-Control-Allow-Credentials: true"]


def parse_head(head: bytes) -> Request | None:
    """The request line and headers; None when it isn't HTTP. Stray line breaks are refused: copied into
    another request or response they would become extra headers."""
    text = head.decode("latin-1").removesuffix("\r\n\r\n")
    lines = text.split("\r\n")
    parts = lines[0].split()
    if len(parts) != 3 or any(c in ln for ln in lines for c in "\r\n\0"):
        return None
    headers = [(k.strip(), v.strip()) for k, sep, v in (ln.partition(":") for ln in lines[1:]) if sep]
    return Request(parts[0].upper(), parts[1], headers, b"")


async def read_head(reader: asyncio.StreamReader) -> Request | None:
    """Everything before the body, so a request can be refused before its body is read."""
    try:
        return parse_head(await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), HEAD_TIMEOUT))
    except asyncio.LimitOverrunError:
        raise BadRequest(431, "the request headers are too large") from None
    except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError):
        return None


async def read_body(req: Request, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Fill req.body, up to MAX_BODY."""
    too_big = BadRequest(413, f"the request body is larger than {MAX_BODY >> 20} MiB (IK_MAX_BODY_MB)")
    chunked = "chunked" in req.header("transfer-encoding").lower()
    length = req.header("content-length") or "0"
    if not chunked and not re.fullmatch(r"[0-9]{1,18}", length):
        raise BadRequest(400, "invalid Content-Length")
    if not chunked and int(length) > MAX_BODY:
        raise too_big
    if req.header("expect").lower() == "100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        await writer.drain()
    body = bytearray()

    async def take(n: int) -> None:
        while n:
            data = await asyncio.wait_for(reader.read(min(n, 1 << 20)), BODY_TIMEOUT)
            if not data:
                raise asyncio.IncompleteReadError(bytes(), n)
            body.extend(data)
            n -= len(data)

    if not chunked:
        await take(int(length))
    else:
        while True:
            line = await asyncio.wait_for(reader.readuntil(b"\r\n"), BODY_TIMEOUT)
            size = line.split(b";")[0].strip()
            if not re.fullmatch(rb"[0-9a-fA-F]{1,15}", size):
                raise BadRequest(400, "invalid chunk size")
            n = int(size, 16)
            if len(body) + n > MAX_BODY:
                raise too_big
            if n:
                await take(n)
            if await asyncio.wait_for(reader.readuntil(b"\r\n"), BODY_TIMEOUT) != b"\r\n" and n:
                raise BadRequest(400, "invalid chunk")
            if not n:
                break
    req.body = bytes(body)


async def linger(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """After refusing a request early: take in a little of its body. Closing with unread data resets the
    connection, and the client would see that instead of the answer."""
    async def rest() -> None:
        left = 4 << 20
        while left > 0 and (data := await reader.read(65536)):
            left -= len(data)
    try:
        await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
        await asyncio.wait_for(rest(), 2)
    except (asyncio.TimeoutError, ConnectionError, OSError):
        pass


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
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# the last event of a complete stream: OpenAI, Anthropic, Responses. Quotes inside a reply's text are escaped, so
# the text can't look like this.
STREAM_END = re.compile(rb'^data: ?\[DONE\]|"finish_reason": ?"|"type": ?"(?:message_stop|error|response\.(?:completed|incomplete|failed))"', re.M)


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
        """The decoded body, piece by piece. IncompleteReadError when the engine ends it early."""
        try:
            async for c in self._chunks():
                yield c
        except ConnectionError as exc:      # the engine's side; a client that left must stay a ConnectionError
            raise asyncio.IncompleteReadError(b"", None) from exc

    async def _chunks(self) -> AsyncIterator[bytes]:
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
                    raise asyncio.IncompleteReadError(b"", left)
                left -= len(data)
                yield data
        else:
            # the body ends when the connection does, so an engine that died looks finished: a stream has to say it is
            ended, tail = not self.is_sse, b""
            while data := await self.reader.read(65536):
                ended = ended or bool(STREAM_END.search(tail + data))
                tail = (tail + data)[-64:]
                yield data
            if not ended:
                raise asyncio.IncompleteReadError(b"", None)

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
    out += [f"{k}: {v}" for k, v in (headers or []) if k.lower() not in HOP_HEADERS | PRIVATE_HEADERS]
    if body is not None:
        if not any(k.lower() == "content-type" for k, _ in headers or []):
            out.append("Content-Type: application/json")
        out.append(f"Content-Length: {len(body)}")
    out += ["Connection: close", "", ""]
    try:
        writer.write("\r\n".join(out).encode("latin-1") + (body or b""))
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
    except BaseException:                   # also when the client left: the engine stops working on it
        writer.close()
        raise
    lines = head.decode("latin-1").split("\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError):
        status = 502
    hdrs = []
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            if method != "HEAD" or k.strip().lower() != "content-length":     # that length has no body
                hdrs.append((k.strip(), v.strip()))
    return EngineResponse(status, hdrs, [l for l in lines if l], reader, writer)


async def fetch(host: str, port: int, path: str, timeout: float = 5) -> bytes | None:
    """GET from the engine; None when it doesn't answer in time."""
    try:
        async with asyncio.timeout(timeout):
            resp = await engine_request(host, port, "GET", path)
            try:
                return await resp.read()
            finally:
                resp.close()
    except (OSError, asyncio.IncompleteReadError, ValueError):       # TimeoutError is an OSError
        return None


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


class LoopServer:
    """A TCP server with its own event loop in a daemon thread. Subclasses implement _handle(reader, writer)."""

    def __init__(self, host: str, port: int, limit: int = 2**16) -> None:
        self.host, self.port, self._limit = host, port, limit
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.base_events.Server | None = None
        self._thread: threading.Thread | None = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raise NotImplementedError

    def start(self) -> str | None:
        """Bind and serve. Returns an error or None."""
        started = threading.Event()
        err: list[str] = []

        def run() -> None:
            loop = self._loop = asyncio.new_event_loop()
            try:
                self._server = loop.run_until_complete(
                    asyncio.start_server(self._handle, self.host, self.port, reuse_address=HOST.reuse_address, limit=self._limit))
            except OSError as exc:
                err.append(f"cannot listen on {self.host}:{self.port}: {exc.strerror or exc}")
                started.set()
                loop.close()
                return
            started.set()
            try:
                loop.run_forever()
            finally:
                loop.close()
        self._thread = threading.Thread(target=run, name=type(self).__name__, daemon=True)
        self._thread.start()
        started.wait(10)
        return err[0] if err else None

    def stop(self) -> None:
        loop, srv = self._loop, self._server
        if not loop or loop.is_closed():
            return

        async def close() -> None:
            if srv:
                srv.close()
            for t in asyncio.all_tasks():
                if t is not asyncio.current_task():
                    t.cancel()
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(close(), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        if self._thread:
            self._thread.join(5)
        self._server = self._loop = None
