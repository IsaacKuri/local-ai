"""Model provider: one local endpoint for every ready preset.

ik-local-ai-cli (the UI or --headless) listens on 127.0.0.1:<provider port>
(default 18740, `[provider] port` in config.toml) and acts as a model router.
Every preset of an installed engine whose model is downloaded is one model;
a request naming a model loads it on demand (one GPU, one model: the loaded
one is swapped out once its running requests finish; others wait in line).

Three API dialects are served, so agents and tools written for OpenAI (and Anthropic's Messages),
Ollama or LM Studio work unchanged: api_openai.py, api_ollama.py and api_lmstudio.py. The endpoints are
listed in cli/README.md (Model provider). `/health` and `/status` tell the provider's state and never load.

Responses report the model id the client asked for, not the engine's name.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import threading
import time
from typing import Callable

from . import __version__, api_lmstudio, api_ollama, api_openai, replies, safeguards, security, selftest
from .api_common import oai_error
from .config import Context, Engine
from .controller import DRAIN_TIMEOUT
from .entries import EFFORT_OFF, OWNER, ModelEntry, catalog, dig, resolve
from .health import DAMAGED, Watch
from .httpio import (MAX_REQUEST_HEAD, BadRequest, LoopServer, Request, fetch, linger, local_host, read_body, read_head,
                     response, stream_head)
from .idle import Settings
from .platforms import HOST
from .stats import parse_prometheus

RECOVER_GRACE_S = 10
CATALOG_TTL = 15.0

LAN_PENDING_MAX = 64             # network connections that haven't shown a valid key yet
LAN_REFUSE_DELAY_S = 0.3         # before a 401 to the network: slows down guessing
TRACE_FILE = os.environ.get("IK_PROVIDER_TRACE", "")     # append one JSON line per request (debugging)


def _printable(s: str, limit: int = 80) -> str:
    """Client text for messages and the UI: no control characters (terminal escapes), limited length."""
    return "".join(c if c.isprintable() else "?" for c in s[:limit])


# ================================================================== router ==
SELF_ID = secrets.token_urlsafe(24)   # this process's own callers (benchmark page) skip the key check
INTERNAL_HEADER = "X-IK-Internal"


class ProviderRouter(LoopServer):
    def __init__(self, host: str, port: int, *, entries: Callable[[], list[ModelEntry]],
                 current: Callable[[], tuple[str | None, str, str, int]], ensure: Callable[[str, int], str | None],
                 default_id: Callable[[], str | None], on_activity: Callable[[], None],
                 unload: Callable[[], str | None] | None = None,
                 idle_expiry: Callable[[], float | None] | None = None) -> None:
        super().__init__(host, port, limit=MAX_REQUEST_HEAD)
        self.entries, self.current, self.ensure = entries, current, ensure
        self.default_id, self.on_activity = default_id, on_activity
        self._unload = unload
        self.idle_expiry = idle_expiry or (lambda: None)
        # reply checks (health.py): settings, which engine run is loaded, and what ends a broken run
        self.watch: Callable[[], Watch] = Watch
        self.engine_run: Callable[[], float] = lambda: 0.0
        self.recover: Callable[[str, float], bool] = lambda reason, run: False
        self.lost: Callable[[], None] = lambda: None      # the engine stopped answering
        self.engine: Callable[[], Engine | None] = lambda: None
        self.shared: Callable[[], float | None] = lambda: None     # shared GPU memory in bytes, where known
        self.vram: Callable[[], float | None] = lambda: None       # VRAM in use in bytes, where known
        self.tape = replies.Tape()                                  # the last replies, for the Live output view
        self.test: selftest.SelfTest | None = None                  # of the engine run it names
        self._testing = asyncio.Lock()
        self.recoveries = 0
        self.inflight = 0              # requests being answered by the loaded model
        self.waiting = 0               # requests waiting for a load / switch
        self._swapping = False
        self._work: asyncio.Future | None = None        # the load, switch or unload that runs in a thread (_blocking)
        self.requests = 0
        self.switches = 0
        self.last_error = ""
        self.last_model = ""
        self.live_efforts: dict[str, list[str]] = {}   # preset id -> efforts reported by the running engine
        self.live_default: dict[str, str] = {}         # preset id -> the engine's default effort
        self.served_name: dict[str, str] = {}          # preset id -> the model name the engine insists on
        self.responses: dict = {}                       # LM Studio stateful chats (api_lmstudio)
        self._lock = asyncio.Lock()
        # security (ui/headless set these from Settings): keys always on the LAN gateway, optional here
        self.require_key_local = False
        self._recovering = 0.0            # the engine run being replaced
        self._recovery: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self.stops: Callable[[], int] = lambda: 0      # how often the server was stopped by hand
        self._lan_server = None
        self.lan_port = 0                 # gateway port in WSL while LAN access is open, else 0
        self._lan_pending = 0

    @property
    def swapping(self) -> bool:
        return self._swapping or (self._work is not None and not self._work.done())

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    # ------------------------------------------------------------ lifecycle --
    def open_lan(self, port: int) -> str | None:
        """Open the LAN gateway: a second listener on 127.0.0.1:<port> where every request needs a key
        (Windows forwards the LAN port to it, see lanwin.py). Returns an error or None."""
        if self._lan_server and self.lan_port == port:
            return None
        self.close_lan()
        if not self._loop or self._loop.is_closed():
            return "the model provider is not running"
        if not security.store().keys:
            return "create an API key first: the network needs one"

        async def _open():
            return await asyncio.start_server(lambda r, w: self._handle(r, w, lan=True), "127.0.0.1", port,
                                              reuse_address=HOST.reuse_address, limit=MAX_REQUEST_HEAD)
        try:
            self._lan_server = asyncio.run_coroutine_threadsafe(_open(), self._loop).result(10)
        except OSError as exc:
            return f"cannot listen on 127.0.0.1:{port}: {exc.strerror or exc}"
        except Exception as exc:  # timeout or a closed loop: report, don't crash the UI
            return f"cannot open the LAN gateway: {exc}"
        self.lan_port = port
        return None

    def close_lan(self) -> None:
        srv, loop = self._lan_server, self._loop
        self._lan_server, self.lan_port = None, 0
        if srv and loop and not loop.is_closed():
            loop.call_soon_threadsafe(srv.close)

    def stop(self) -> None:
        self.close_lan()
        security.store().flush()
        super().stop()

    # ------------------------------------------------- state for the APIs --
    async def catalog(self) -> list[ModelEntry]:
        return await asyncio.get_running_loop().run_in_executor(None, self.entries)

    def find(self, model, entries: list[ModelEntry]) -> ModelEntry | None:
        return resolve(model if isinstance(model, str) else None, entries, self.current()[0], self.default_id())

    def is_loaded(self, e: ModelEntry) -> bool:
        cur, phase, _, _ = self.current()
        return cur == e.preset.id and phase == "ready"

    def state_of(self, e: ModelEntry) -> str:
        cur, phase, _, _ = self.current()
        if cur != e.preset.id:
            return "available"
        return {"ready": "loaded", "starting": "loading", "unloaded": "unloaded (idle)"}.get(phase, phase)

    def engine_addr(self) -> tuple[str, int]:
        _, _, host, port = self.current()
        return host, port

    def efforts(self, e: ModelEntry) -> list[str]:
        return self.live_efforts.get(e.preset.id) or e.engine.reasoning_efforts

    def thinking_default_off(self, e: ModelEntry) -> bool:
        """The model doesn't reason unless asked (engine report once loaded, else the manifest)."""
        live = self.live_default.get(e.preset.id)
        if live is not None:
            return live.lower() in EFFORT_OFF
        return bool(e.manifest and e.manifest.thinking == "off-by-default")

    def reasoning_by_default(self, e: ModelEntry) -> bool:
        """The preset asks for reasoning (REASONING=on) but the model only reasons when a request asks."""
        return e.reasoning and not e.thinking_always and e.preset.env.get("REASONING", "") == "on" \
            and self.thinking_default_off(e)

    async def lease(self, e: ModelEntry) -> tuple[str | None, float]:
        """Wait until `e` is loaded and ready; count the caller as in flight.
        Returns (error, seconds spent loading). Call release() when done."""
        self.requests += 1
        self.last_model = e.id
        self.on_activity()
        t0 = time.time()
        loaded_before = self.is_loaded(e)
        while True:
            err = await self._acquire(e.preset.id)
            if err:
                self.last_error = err
                return err, 0.0
            try:
                await self._learn(e)
                intact = await self._intact(e)
            except BaseException:             # the client left meanwhile
                self.release()
                raise
            if intact:
                return None, (0.0 if loaded_before else time.time() - t0)
            self.release()                    # damaged: it is being replaced, then this request goes to the fresh one
            loaded_before = False
            if self._recovery:
                await asyncio.shield(self._recovery)

    async def _learn(self, e: ModelEntry) -> None:
        """What only the running engine can say."""
        if e.engine.live_caps and e.preset.id not in self.live_efforts:
            await self._fetch_live_caps(e)
        if e.engine.served_model and e.preset.id not in self.served_name:
            await self._fetch_served_name(e)

    async def _intact(self, e: ModelEntry) -> bool:
        """Self-test (selftest.py): once per load to learn what the model answers, then only with a reason.
        False = the model is damaged and its engine is being restarted."""
        if not self.watch().selftest:
            self.test = None              # switched off while the model runs: forget what it answered
            return True
        async with self._testing:
            run = self.engine_run()
            if self._recovering == run and self._recovery and not self._recovery.done():
                return False                 # the request before this one found it damaged
            t = self.test
            fresh = t is None or t.run != run
            if fresh:
                t = self.test = selftest.SelfTest(run)
                why, which = "after loading", list(selftest.QUESTIONS)
            else:
                why, which = t.reason(self.shared(), self.vram()), t.passed
                if not why or not which:
                    return True
            rec = self.tape.start(e.id, "self-test", f"({why})")
            show = lambda q, a, ok: self.tape.write(rec, [("note", f"{q}\n"), ("text", a + "\n"), ("note", "right\n" if ok else "wrong\n")])
            try:
                right = await selftest.ask(self, e, which, show)
            except asyncio.CancelledError:
                if fresh:
                    self.test = None         # nothing learned: the next request asks
                raise
            finally:
                self.tape.end(rec)
            if right is None:                 # no answer: the request itself will show what is wrong
                return True
            t.done(self.shared(), self.vram())
            if fresh:
                t.passed = right
                return True
            if not selftest.failed(which, right):
                return True
            self.tape.end(rec, f"{DAMAGED} ({why})")
            rec.note = f"{DAMAGED} ({why}); the engine is restarted"
            self.sick(f"{DAMAGED} ({why}; {len(which) - len(right)} of {len(which)} self-test answers wrong)", run)
            return False

    def suspect(self, run: float) -> str:
        """A reply looks like garbage: test before the next request. Returns a reason to stop it at once."""
        t = self.test
        if t is None or t.run != run or not t.passed:
            return ""
        t.odd = True
        return f"{DAMAGED} (GPU memory was moved to RAM and the reply is garbage)" if self.memory_moved() else ""

    def memory_moved(self) -> bool:
        """Since the last self-test of the running engine. The UI and headless mode ask every second: a peak
        between two requests would be missed otherwise."""
        t = self.test
        return t is not None and t.run == self.engine_run() and t.moved(self.shared(), self.vram())

    def check_thin(self, rec: replies.Reply | None, tokens: int, run: float) -> None:
        """Far more tokens than text: the reply went silent on the way, so test before the next request."""
        if rec and tokens >= selftest.THIN_TOKENS and rec.chars < tokens:
            rec.odd = True
            self.suspect(run)

    async def _fetch_served_name(self, e: ModelEntry) -> None:
        """Engines that reject any other model name (Strata) get the one their /v1/models lists."""
        with contextlib.suppress(ValueError, AttributeError, IndexError, KeyError, TypeError):
            self.served_name[e.preset.id] = str(json.loads(await fetch(*self.engine_addr(), "/v1/models") or b"")["data"][0]["id"])

    def release(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self.on_activity()

    async def unload(self, e: ModelEntry | None = None) -> str | None:
        """Unload the loaded model (if `e` is given, only when it is the loaded one),
        after its running requests finish."""
        if not self._unload:
            return "unloading is not available here"
        async with self._lock:
            await self._settled()
            cur, phase, _, _ = self.current()
            if phase != "ready" or (e is not None and cur != e.preset.id):
                return None
            t0 = time.time()
            self._swapping = True
            try:
                while self.inflight > 0 and time.time() - t0 < DRAIN_TIMEOUT:
                    await asyncio.sleep(0.2)
                return await self._blocking(self._unload)
            finally:
                self._swapping = False

    def unload_soon(self, e: ModelEntry) -> None:
        """The same without making the caller wait."""
        task = asyncio.get_running_loop().create_task(self.unload(e))
        self._tasks.add(task)                 # the loop itself keeps only a weak reference
        task.add_done_callback(self._tasks.discard)

    async def live_tokens(self) -> float | None:
        """Tokens the engine generated so far; None if it doesn't say or answers several requests."""
        eng = self.engine()
        names = eng.metric_names if eng else {}
        if not names.get("live_tokens") or self.inflight != 1:
            return None
        raw = await fetch(*self.engine_addr(), eng.metrics_path, 3)
        return parse_prometheus(raw.decode(errors="replace")).get(names["live_tokens"]) if raw else None

    def damaged(self, status: int, text: str) -> bool:
        """The engine's error reply means its loaded model is damaged (engine.toml `broken_errors`)."""
        eng = self.engine()
        return status >= 500 and eng is not None and any(x in text for x in eng.broken_errors)

    def sick(self, reason: str, run: float) -> None:
        """A reply showed that engine run `run` is broken: unload it once its other requests ended
        (they get a few seconds: their replies come from the same broken engine)."""
        self.last_error = f"{reason}; the engine is restarted"
        if self._recovering != run:
            self._recovering = run
            self._recovery = asyncio.get_running_loop().create_task(self._recover(reason, run))

    async def _recover(self, reason: str, run: float) -> None:
        async with self._lock:                 # new requests wait here and then load a fresh engine
            self._swapping = True
            try:
                t0 = time.time()
                while self.inflight > 0 and time.time() - t0 < RECOVER_GRACE_S:
                    await asyncio.sleep(0.1)
                if await self._blocking(self.recover, reason, run):
                    self.recoveries += 1
            finally:
                self._swapping = False

    async def _fetch_live_caps(self, e: ModelEntry) -> None:
        try:
            data = json.loads(await fetch(*self.engine_addr(), e.engine.live_caps) or b"")
        except ValueError:
            return
        default = dig(data, e.engine.live_default) if e.engine.live_default else None
        if isinstance(default, str):
            self.live_default[e.preset.id] = default
        levels = dig(data, e.engine.live_efforts) if e.engine.live_efforts else None
        if isinstance(levels, list) and levels:
            live = [str(x) for x in levels]
            off = [x for x in e.engine.reasoning_efforts if x in EFFORT_OFF]
            self.live_efforts[e.preset.id] = ([] if any(x in EFFORT_OFF for x in live) else off) + live

    async def _status(self) -> dict:
        cur, phase, _, _ = self.current()
        entries = await self.catalog()
        loaded = next((e.id for e in entries if e.preset.id == cur), cur)
        return {"status": "ok", "provider": OWNER, "version": __version__, "url": self.url,
                "loaded": loaded, "loaded_preset": cur, "phase": phase,
                "models": [e.id for e in entries], "inflight": self.inflight, "waiting": self.waiting,
                "switching": self.swapping, "requests": self.requests, "switches": self.switches,
                "last_model": self.last_model, "last_error": self.last_error, "recoveries": self.recoveries,
                "apis": {"openai": "/v1", "ollama": "/api", "lmstudio": "/api/v1 (and /api/v0)"}}

    async def _settled(self) -> None:
        """Wait for the work of a request whose client has left."""
        if self._work and not self._work.done():
            await asyncio.wait({self._work})

    async def _blocking(self, fn, *args):
        """Run a load, switch or unload in a thread; the caller holds self._lock. When its client leaves, the work goes on
        and `swapping` stays on: nobody may use the engine it is about to stop, and nobody spends another thread on
        waiting for it."""
        await self._settled()
        self._work = work = asyncio.get_running_loop().run_in_executor(None, fn, *args)
        await asyncio.wait({work})
        return work.result()

    async def _acquire(self, pid: str) -> str | None:
        """Wait until `pid` is the loaded, ready model; count the request as in flight."""
        stops = self.stops()                  # as the request arrives: a Stop ends the wait of everyone in the queue
        self.waiting += 1
        try:
            while True:
                cur, phase, _, _ = self.current()
                if cur == pid and phase == "ready" and not self.swapping:
                    self.inflight += 1
                    return None
                async with self._lock:           # one load/switch at a time, FIFO
                    await self._settled()
                    cur, phase, _, _ = self.current()
                    if cur == pid and phase == "ready":
                        continue
                    self._swapping = True
                    try:
                        t0 = time.time()
                        while self.inflight > 0:   # let running requests on the old model finish
                            if time.time() - t0 > DRAIN_TIMEOUT:
                                return f"timed out waiting for running requests on '{cur}' to finish"
                            await asyncio.sleep(0.2)
                        err = await self._blocking(self.ensure, pid, stops)
                        if cur and cur != pid and not err:
                            self.switches += 1
                            self.live_efforts.pop(cur, None)
                            self.live_default.pop(cur, None)
                    finally:
                        self._swapping = False
                    if err:
                        return err
        finally:
            self.waiting -= 1

    # -------------------------------------------------------------- serving --
    def reply(self, req: Request, writer, code: int, body: object = b"", ctype: str | None = None,
              extra: list[str] | None = None) -> None:
        req.answered = True
        if code >= 400 and isinstance(body, dict):
            body = _in_dialect(req.path, code, body)
        writer.write(response(code, body, ctype, (extra or []) + req.cors(), head_only=req.method == "HEAD"))

    def start_stream(self, req: Request, writer, ctype: str, code: int = 200) -> None:
        req.answered = True
        writer.write(stream_head(code, ctype, req.cors()))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, lan: bool = False) -> None:
        pending = False
        req = None
        try:
            if lan:
                if self._lan_pending >= LAN_PENDING_MAX:
                    return
                self._lan_pending += 1
                pending = True
            try:
                req = await read_head(reader)
                if not req:
                    return
                if refused := self._gate(req, lan):          # before the body: strangers can't fill the memory
                    code, body, extra = refused
                    if lan:
                        await asyncio.sleep(LAN_REFUSE_DELAY_S)
                    self.reply(req, writer, code, body, extra=extra)
                    await linger(reader, writer)
                    return
                if pending:
                    self._lan_pending -= 1
                    pending = False
                if req.method != "OPTIONS":
                    await read_body(req, reader, writer)
            except BadRequest as exc:
                req = req or Request("GET", "/", [], b"")
                self.reply(req, writer, exc.code, oai_error(exc.message))
                await linger(reader, writer)
                return
            try:
                await self._while_connected(reader, self._dispatch(req, writer))
            except (RecursionError, TypeError, AttributeError, KeyError) as exc:
                # a field of the wrong type, or nested too deeply
                if req.answered:
                    raise
                self.reply(req, writer, 400, oai_error(f"malformed request ({type(exc).__name__})"))
        except asyncio.CancelledError:
            pass
        except (ConnectionError, OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ValueError):
            pass
        finally:
            if pending:
                self._lan_pending -= 1
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                pass
            writer.close()

    async def _while_connected(self, reader: asyncio.StreamReader, work) -> None:
        """Run `work`, and cancel it when the client closes the connection: an abandoned request would keep the GPU
        busy and hold up a model switch."""
        task, gone = asyncio.ensure_future(work), asyncio.ensure_future(reader.read(1))
        try:
            await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not task.done() and (gone.exception() or not gone.result()):
                task.cancel()
            await task
        finally:
            for t in (task, gone):
                t.cancel()
            await asyncio.gather(task, gone, return_exceptions=True)

    def _gate(self, req: Request, lan: bool) -> tuple[int, dict, list[str]] | None:
        """None when the request may pass, else the refusal: a browser page from elsewhere, no valid key
        (always needed from the network), or a foreign host name (DNS rebinding) without one."""
        origin = req.header("origin")
        if origin and not req.cors():
            return 403, oai_error(f"origin {_printable(origin)} is not allowed (local pages only)", "permission_error"), []
        if req.method == "OPTIONS":
            return None
        if err := self._auth(req, lan):
            return 401, oai_error(err, "authentication_error", "invalid_api_key"), ['WWW-Authenticate: Bearer realm="ik-local-ai"']
        if not lan and not self.require_key_local and not local_host(req.header("host")):
            ks = security.store()
            if not ks.check(ks.presented(req.header)):
                return 403, oai_error(f"host name {_printable(req.header('host'))} is not allowed without an API key; "
                                      "use 127.0.0.1 or localhost", "permission_error"), []
        return None

    def _auth(self, req: Request, lan: bool) -> str | None:
        """None when the request may pass. Keys: always from the network, here only when required."""
        if not lan and not self.require_key_local:
            return None
        if not lan and secrets.compare_digest(req.header(INTERNAL_HEADER.lower()).encode(), SELF_ID.encode()):
            return None
        ks = security.store()
        if ks.check(ks.presented(req.header)):
            return None
        ks.failures += 1
        ks.last_failure = (f"{time.strftime('%H:%M:%S')} {'network' if lan else 'this computer'} "
                           f"{_printable(req.method, 10)} {_printable(req.path)}")
        if not ks.keys:
            return "this provider requires an API key, and none exists yet (ik-local-ai-cli provider key new NAME)"
        return ("missing or invalid API key: send it as 'Authorization: Bearer <key>' "
                "(or 'x-api-key: <key>' for Anthropic clients)")

    def _trace(self, req: Request) -> None:
        data = req.json() if req.body else None
        rec = {"t": round(time.time(), 3), "method": req.method, "path": req.path,
               "ua": req.header("user-agent")[:60]}
        if isinstance(data, dict):
            rec["model"] = data.get("model")
            rec["keys"] = sorted(data)
            for k in ("reasoning_effort", "reasoning", "think", "stream", "max_tokens", "keep_alive"):
                if k in data:
                    rec[k] = data[k]
        try:
            with open(TRACE_FILE, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    async def _dispatch(self, req: Request, writer) -> None:
        method, path = req.method, req.path
        if TRACE_FILE:
            self._trace(req)
        if method == "OPTIONS":
            allow = req.header("access-control-request-headers") or "Authorization, Content-Type"
            self.reply(req, writer, 204, extra=["Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS, HEAD",
                                                f"Access-Control-Allow-Headers: {allow}",
                                                "Access-Control-Max-Age: 86400"])
            return
        if method in ("GET", "HEAD") and path == "/":
            self.reply(req, writer, 200, f"{OWNER} is running (OpenAI /v1, Ollama /api, LM Studio /api/v1)")
            return
        if path.startswith(("/api/v0/", "/api/v1/")):
            if await api_lmstudio.handle(self, req, writer):
                return
        elif path.startswith("/api/"):
            if await api_ollama.handle(self, req, writer):
                return
        if method in ("GET", "HEAD") and path in ("/health", "/v1/health", "/status", "/v1/status"):
            self.reply(req, writer, 200, await self._status())
            return
        if not await api_openai.handle(self, req, writer):
            self.reply(req, writer, 404, oai_error(f"unknown endpoint {method} {path}", code="unknown_endpoint"))


ANTHROPIC_ERRORS = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 413: "request_too_large"}


def _in_dialect(path: str, code: int, body: dict) -> dict:
    """An OpenAI-style error in the shape of the API that was called."""
    err = body.get("error")
    if not isinstance(err, dict):
        return body
    if path.startswith("/v1/messages") and "type" not in body:
        kind = ANTHROPIC_ERRORS.get(code, "api_error" if code >= 500 else "invalid_request_error")
        return {"type": "error", "error": {"type": kind, "message": err.get("message", "")}}
    if path.startswith("/api/") and not path.startswith(("/api/v0/", "/api/v1/")):
        return {"error": err.get("message", "")}
    return body


# ============================================================ owner helper ==
def make_router(ctx: Context, mgr, ensure: Callable[[str, int], str | None], default_id: Callable[[], str | None],
                on_activity: Callable[[], None], unload: Callable[[], str | None] | None = None,
                idle_minutes: Callable[[], int] | None = None) -> tuple[ProviderRouter, Callable[[], None]]:
    """Router bound to a ServerManager, with a cached catalog. Returns (router, invalidate)."""
    cache: dict = {"t": 0.0, "v": []}
    lock = threading.Lock()

    def entries() -> list[ModelEntry]:
        with lock:
            if time.time() - cache["t"] > CATALOG_TTL:
                cache["v"] = catalog(ctx)
                cache["t"] = time.time()
            return cache["v"]

    def invalidate() -> None:
        cache["t"] = 0.0

    def current() -> tuple[str | None, str, str, int]:
        st = mgr.state
        pid = st.preset.id if (st.owned and st.preset) else None
        return pid, "crashed" if mgr.died() else st.phase, st.host, st.port

    def idle_expiry() -> float | None:
        minutes = idle_minutes() if idle_minutes else 0
        if not minutes:
            return None
        return time.time() + max(0.0, minutes * 60 - mgr.idle_seconds())

    router = ProviderRouter("127.0.0.1", ctx.cfg.provider_port, entries=entries, current=current, ensure=ensure,
                            default_id=default_id, on_activity=on_activity, unload=unload, idle_expiry=idle_expiry)
    router.engine_run = lambda: mgr.state.started_at
    router.recover = mgr.recover
    router.stops = lambda: mgr.stops
    router.lost = lambda: setattr(mgr, "lost_at", time.time())
    router.engine = lambda: mgr.state.engine
    router.watch = lambda: safeguards.watch(Settings.load(), ctx, mgr.state.preset)
    router.shared = lambda: getattr(mgr.sampler, "shared_bytes", None)
    router.vram = lambda: getattr(mgr.sampler, "vram_bytes", None) if router.shared() is not None else None     # the same counters
    return router, invalidate
