"""Idle auto-unload: settings, and the wake-on-request proxy.

When the GUI starts a server it puts a small TCP proxy on the public port
(the one clients such as Hermes use) and runs the engine on PORT+1 behind it.
After `idle_unload_minutes` without requests the engine is stopped (VRAM is
freed) while the proxy keeps the port open; the next real request starts the
engine again, waits until it is ready and is then forwarded unchanged. Health
and metrics polls are answered with 503 while unloaded and never wake it.

The proxy reads the request head, refuses other websites' pages (Origin, Host) and requests
without a key when this computer needs one, then pipes bytes, so streaming (SSE) works
as-is. One request per connection: a second one would pass unchecked.
It only exists while the GUI runs (the server is bound to the GUI anyway).
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Callable

from .config import CONFIG_DIR
from .httpio import Request, local_host, local_origin, parse_head

SETTINGS_FILE = CONFIG_DIR / "settings.json"

DEFAULT_IDLE_MINUTES = 30
IDLE_CHOICES: list[tuple[int, str]] = [(0, "Off"), (15, "15 min"), (30, "30 min"), (60, "60 min"), (120, "2 hours")]
MAX_IDLE_MINUTES = 7 * 24 * 60
# Requests that only ask about the server: they never count as use and never wake it.
PASSIVE_PATHS = {"/health", "/metrics"}


def fmt_minutes(m: int) -> str:
    if m <= 0:
        return "Off"
    if m <= 60:
        return f"{m} min"
    if m % 60 == 0:
        return f"{m // 60} hours"
    return f"{m // 60}h{m % 60:02d}m"


def parse_minutes(text: str) -> int | None:
    """'45', '45m', '90 min', '2h', '1h30m', '1.5h', 'off' -> minutes (0 = off). None if invalid."""
    s = text.strip().lower().replace(" ", "")
    if s in ("off", "never", "none", "0", "0m"):
        return 0
    if re.fullmatch(r"\d+(\.\d+)?", s):
        val = float(s)
    else:
        m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h(?:ours?|rs?)?)?(?:(\d+)m(?:in(?:utes?)?)?)?", s)
        if not m or not any(m.groups()):
            return None
        val = float(m.group(1) or 0) * 60 + int(m.group(2) or 0)
    minutes = int(round(val))
    return minutes if 0 < minutes <= MAX_IDLE_MINUTES else None


OLDER = ("safeguards", "headroom", "reply_checks")      # replaced by `guards` after 0.1.0-beta.3


def _migrated(data: dict) -> dict:
    if not any(k in data for k in OLDER):
        return {}
    from . import safeguards
    from .config import load_gpus
    from .headroom import mem_gib
    gpus, selected = load_gpus()
    gpu = next((g for g in gpus if g.id == selected), None)
    return safeguards.migrate(data, gpu.vram_gib if gpu else 0, mem_gib()[1])


@dataclass
class Settings:
    idle_unload_minutes: int = DEFAULT_IDLE_MINUTES
    last_preset: str = ""
    guards: dict = field(default_factory=dict)       # safeguards.py: {"all": {}, "engines": {}, "models": {}}
    downloads_hidden: list = field(default_factory=list)   # Downloads entries the user hid (engine:model:bytes)
    lan_enabled: bool = False             # provider reachable from the local network (through Windows, keys required)
    lan_port: int = 18748                 # the port devices use (the gateway in WSL listens on lan_port + 1)
    lan_allow: str = "LocalSubnet"        # Windows firewall remote addresses for the LAN port
    require_key_local: bool = False       # also require an API key on this computer (127.0.0.1)
    patches_off: dict = field(default_factory=dict)    # build patches the user turned off: {engine id: [patch id]}
    older: dict = field(default_factory=dict)          # settings of 0.1.0-beta.3, kept as they were for a rollback

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(SETTINGS_FILE.read_text())
            m = int(data.get("idle_unload_minutes", DEFAULT_IDLE_MINUTES))
            guards = data.get("guards")
            if not isinstance(guards, dict):
                guards = _migrated(data)
            return cls(idle_unload_minutes=m if 0 <= m <= MAX_IDLE_MINUTES else DEFAULT_IDLE_MINUTES,
                       last_preset=str(data.get("last_preset", "")), guards=guards,
                       downloads_hidden=[str(x) for x in data.get("downloads_hidden", []) if isinstance(x, str)],
                       lan_enabled=bool(data.get("lan_enabled", False)),
                       lan_port=int(data.get("lan_port", 18748)) if 1024 <= int(data.get("lan_port", 18748)) < 65535 else 18748,
                       lan_allow=str(data.get("lan_allow", "LocalSubnet")) or "LocalSubnet",
                       require_key_local=bool(data.get("require_key_local", False)),
                       patches_off={str(k): [str(x) for x in v] for k, v in (data.get("patches_off") or {}).items() if isinstance(v, list)},
                       older={k: data[k] for k in OLDER if k in data})
        except (OSError, ValueError, TypeError, AttributeError):
            return cls()

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"idle_unload_minutes": self.idle_unload_minutes,
                                   "last_preset": self.last_preset, "guards": self.guards,
                                   "downloads_hidden": self.downloads_hidden, "lan_enabled": self.lan_enabled,
                                   "lan_port": self.lan_port, "lan_allow": self.lan_allow,
                                   "require_key_local": self.require_key_local, "patches_off": self.patches_off,
                                   **self.older}, indent=2) + "\n")
        tmp.replace(SETTINGS_FILE)


def _http_response(status: str, body: dict) -> bytes:
    raw = json.dumps(body).encode()
    return (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n").encode() + raw


class WakeProxy:
    """TCP proxy on host:port -> host:backend_port that can wake the backend.

    is_ready()      -> True when the backend accepts requests
    wake()          -> blocking; loads the backend; returns an error string or None
    on_activity()   -> called whenever a real (non-passive) request moves bytes
    """

    def __init__(self, host: str, port: int, backend_port: int, is_ready: Callable[[], bool],
                 wake: Callable[[], str | None], on_activity: Callable[[], None],
                 key_ok: Callable[[Request], bool] = lambda req: True) -> None:
        self.host, self.port, self.backend_port = host, port, backend_port
        self.is_ready, self.wake, self.on_activity = is_ready, wake, on_activity
        self.key_ok = key_ok        # may this request pass without / with the key it carries?
        self.connections = 0
        self.waiting = 0            # requests held while the model loads
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.base_events.Server | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ lifecycle --
    def start(self) -> str | None:
        """Bind and serve in a background thread. Returns an error string or None."""
        started = threading.Event()
        err: list[str] = []

        def run() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            try:
                self._server = loop.run_until_complete(
                    asyncio.start_server(self._handle, self.host, self.port, reuse_address=True))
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

        self._thread = threading.Thread(target=run, name="wake-proxy", daemon=True)
        self._thread.start()
        started.wait(10)
        return err[0] if err else None

    def stop(self) -> None:
        loop, srv = self._loop, self._server
        if not loop or loop.is_closed():
            return

        async def _close() -> None:
            if srv:
                srv.close()
            for t in asyncio.all_tasks():
                if t is not asyncio.current_task():
                    t.cancel()
        try:
            asyncio.run_coroutine_threadsafe(_close(), loop).result(5)
        except Exception:
            pass
        loop.call_soon_threadsafe(loop.stop)
        if self._thread:
            self._thread.join(5)
        self._server = self._loop = None

    # -------------------------------------------------------------- serving --
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        backend_w: asyncio.StreamWriter | None = None
        try:
            try:
                req = parse_head(await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60))
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
                return
            if not req:
                return
            path = req.target.split("?", 1)[0]
            passive = path in PASSIVE_PATHS or path.startswith("/metrics")
            origin = req.header("origin")
            if (origin and not local_origin(origin)) or not local_host(req.header("host")):
                writer.write(_http_response("403 Forbidden", {"error": {
                    "message": "local-ai: only this computer's own pages and programs may use the engine port",
                    "type": "permission_error"}}))
                await writer.drain()
                return
            if not passive and req.method != "OPTIONS" and not self.key_ok(req):
                writer.write(_http_response("401 Unauthorized", {"error": {
                    "message": "local-ai: this computer requires an API key (Authorization: Bearer <key>)",
                    "type": "authentication_error"}}))
                await writer.drain()
                return
            head = "\r\n".join([f"{req.method} {req.target} HTTP/1.1",
                                *(f"{k}: {v}" for k, v in req.headers if k.lower() not in ("connection", "keep-alive")),
                                "Connection: close", "", ""]).encode("latin-1")
            if not passive:
                self.on_activity()
            if not self.is_ready():
                if passive:
                    writer.write(_http_response("503 Service Unavailable",
                                                {"status": "unloaded", "detail": "model unloaded; next request loads it"}))
                    await writer.drain()
                    return
                self.waiting += 1
                try:
                    error = await asyncio.get_running_loop().run_in_executor(None, self.wake)
                finally:
                    self.waiting -= 1
                if error:
                    writer.write(_http_response("503 Service Unavailable",
                                                {"error": {"message": f"local-ai: could not load the model: {error}",
                                                           "type": "server_unavailable"}}))
                    await writer.drain()
                    return
                self.on_activity()
            try:
                backend_r, backend_w = await asyncio.open_connection(self.host, self.backend_port)
            except OSError as exc:
                writer.write(_http_response("502 Bad Gateway", {"error": {"message": f"local-ai: backend: {exc}"}}))
                await writer.drain()
                return
            backend_w.write(head)
            await asyncio.gather(self._pipe(reader, backend_w, passive), self._pipe(backend_r, writer, passive))
        except asyncio.CancelledError:
            pass
        finally:
            self.connections -= 1
            for w in (backend_w, writer):
                if w is not None:
                    w.close()

    async def _pipe(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, passive: bool) -> None:
        try:
            while data := await r.read(65536):
                if not passive:
                    self.on_activity()
                w.write(data)
                await w.drain()
            if w.can_write_eof():
                w.write_eof()           # half-close: let the other side finish its response
        except (ConnectionError, OSError):
            w.close()
