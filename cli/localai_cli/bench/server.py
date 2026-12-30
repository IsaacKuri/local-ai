"""Benchmark web page: a small HTTP server bound to the terminal UI's lifetime.

Serves static/index.html + static/app.js and a JSON API on 127.0.0.1. It runs
in daemon threads of the UI process, so it ends with the UI; it also stops
from the page's Close button, from the UI, and after IDLE_CLOSE_S without page
requests while no run is in progress.

Model replies are untrusted: the page shows text with textContent. Generated
SVG/HTML is served from /artifact with a CSP sandbox (opaque origin, inline
scripts allowed, no network) and shown in sandboxed iframes. The API accepts
only JSON POSTs from the page's own origin.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import scoring
from .runner import Runner

STATIC = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/charts.js": ("charts.js", "text/javascript; charset=utf-8")}
DEFAULT_PORT = 18745
IDLE_CLOSE_S = 30 * 60


class BenchServer:
    def __init__(self, provider_url: str, store: Path, on_event=lambda msg: None, memory=lambda engine, preset, context: None,
                 meter=None, sessions=lambda: []) -> None:
        self.provider_url = provider_url
        self.memory = memory                 # (engine id, preset id, context) -> memory map as a dict, or None
        self.sessions = sessions             # -> the energy of past sessions, newest first
        self.on_event = on_event
        self.runner = Runner(provider_url, store, on_event=on_event, meter=meter)
        self.httpd: ThreadingHTTPServer | None = None
        self.port = 0
        self.last_request = time.time()
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self.httpd is not None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/" if self.port else ""

    def start(self, port: int = DEFAULT_PORT) -> str | None:
        if self.httpd:
            return None
        handler = type("Handler", (_Handler,), {"bench": self})
        for p in (port, 0):              # the default port, else any free one
            try:
                self.httpd = ThreadingHTTPServer(("127.0.0.1", p), handler)
                break
            except OSError as exc:
                err = str(exc)
        else:
            return f"could not open the benchmark server: {err}"
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.last_request = time.time()
        self._stop.clear()
        threading.Thread(target=self.httpd.serve_forever, name="bench-http", daemon=True).start()
        threading.Thread(target=self._idle_watch, name="bench-idle", daemon=True).start()
        return None

    def stop(self, reason: str = "") -> None:
        """Stop serving and cancel a run in progress. Safe to call twice and from any thread."""
        httpd, self.httpd = self.httpd, None
        if not httpd:
            return
        self._stop.set()
        self.runner.cancel()
        threading.Thread(target=lambda: (httpd.shutdown(), httpd.server_close()), daemon=True).start()
        self.port = 0
        self.on_event(f"Benchmark server closed{': ' + reason if reason else ''}")

    def _idle_watch(self) -> None:
        while not self._stop.wait(30):
            if not self.runner.busy and time.time() - self.last_request > IDLE_CLOSE_S:
                self.stop(f"no page activity for {IDLE_CLOSE_S // 60} min")
                return

    def status_text(self) -> str:
        if not self.running:
            return "closed"
        r = self.runner.run
        if r and r["state"] == "running":
            return f"open · run {r['id']}: {self.runner.progress()} done"
        return "open · idle"


class _Handler(BaseHTTPRequestHandler):
    bench: BenchServer
    server_version = "ik-local-ai-bench"

    def log_message(self, fmt, *args) -> None:      # keep the terminal UI clean
        pass

    # ---------------------------------------------------------------- helpers --
    def _local(self) -> bool:
        """Only our own origin: blocks DNS rebinding (Host) and cross-site requests (Origin)."""
        port = self.bench.port
        ok_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in ok_hosts:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{h}" for h in ok_hosts}

    def _send(self, code: int, body, ctype: str = "application/json") -> None:
        raw = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if ctype.startswith("text/html"):
            # the page itself runs only our script; model output lives in sandboxed srcdoc iframes
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "frame-src 'self'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(raw)

    def _json_body(self) -> dict | None:
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return None
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            return None
        try:
            v = json.loads(self.rfile.read(n) or b"{}")
            return v if isinstance(v, dict) else None
        except ValueError:
            return None

    # ----------------------------------------------------------------- routes --
    def do_GET(self) -> None:
        b = self.bench
        b.last_request = time.time()
        if not self._local():
            return self._send(403, {"error": "local page only"})
        u = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in FILES:
            name, ctype = FILES[u.path]
            return self._send(200, (STATIC / name).read_bytes(), ctype)
        try:
            if u.path == "/api/info":
                try:
                    models, merr = b.runner.models(), None
                except Exception as exc:
                    models, merr = [], f"the model provider at {b.provider_url} did not answer: {exc}"
                return self._send(200, {"provider": b.provider_url, "models": models, "models_error": merr,
                                        "prompts": list(b.runner.prompts.values()), "formula": scoring.FORMULA,
                                        "suites": scoring.SUITES, "busy": b.runner.busy,
                                        "run": b.runner.run["id"] if b.runner.run else None})
            if u.path == "/api/runs":
                return self._send(200, {"runs": b.runner.runs()})
            if u.path == "/api/run":
                run = b.runner.load_run(q["id"]) if q.get("id") else b.runner.run
                return self._send(200, b.runner.snapshot(run)) if run else self._send(404, {"error": "no such run"})
            if u.path == "/artifact":
                return self._artifact(q)
            if u.path == "/api/leaderboard":
                return self._send(200, {"rows": b.runner.leaderboard(q.get("run", ""))})
            if u.path == "/api/memory":
                m = b.memory(q.get("engine", ""), q.get("preset", ""), int(q.get("context") or 0))
                return self._send(200, m) if m else self._send(404, {"error": "no memory data for this profile"})
            if u.path == "/api/sessions":
                return self._send(200, {"sessions": b.sessions()})
            if u.path == "/api/votes":
                return self._send(200, {"votes": b.runner.votes()})
        except Exception as exc:
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
        self._send(404, {"error": "not found"})

    def _artifact(self, q: dict) -> None:
        run = self.bench.runner.load_run(q.get("run", ""))
        try:
            it = run["items"][int(q.get("i", -1))] if run else None
        except (ValueError, IndexError):
            it = None
        if not it or not it.get("artifact"):
            return self._send(404, b"no rendered output for this item", "text/plain")
        p = self.bench.runner.prompts.get(it["prompt"], {})
        ctype = "image/svg+xml" if p.get("render") == "svg" else "text/html; charset=utf-8"
        raw = it["artifact"].encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        # opaque origin, its own inline code only, no network: generated code can't reach this API or the internet
        self.send_header("Content-Security-Policy", "sandbox allow-scripts; default-src 'none'; "
                         "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:")
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        b = self.bench
        b.last_request = time.time()
        if not self._local():
            return self._send(403, {"error": "local page only"})
        data = self._json_body()
        if data is None:
            return self._send(415, {"error": "send a JSON object with Content-Type: application/json"})
        path = urlsplit(self.path).path
        try:
            if path == "/api/run":
                opts = data.get("options") if isinstance(data.get("options"), dict) else {}
                run = b.runner.start([str(m) for m in data.get("models", [])],
                                     [str(p) for p in data.get("prompts", [])], opts)
                return self._send(200, {"id": run["id"]})
            if path == "/api/cancel":
                b.runner.cancel()
                return self._send(200, {"ok": True})
            if path == "/api/verdict":
                ok = b.runner.set_verdict(str(data.get("run", "")), int(data.get("index", -1)),
                                          str(data.get("verdict", "")))
                return self._send(200 if ok else 400, {"ok": ok})
            if path == "/api/vote":
                rec = {k: str(data.get(k, "")) for k in ("prompt", "a", "b", "winner", "run_a", "run_b")}
                if rec["winner"] not in ("a", "b", "tie") or not rec["a"] or not rec["b"]:
                    return self._send(400, {"error": "winner must be a, b or tie"})
                b.runner.vote(rec)
                return self._send(200, {"ok": True})
            if path == "/api/close":
                self._send(200, {"ok": True})
                b.stop("closed from the page")
                return
        except (RuntimeError, ValueError) as exc:
            return self._send(409, {"error": str(exc)})
        except Exception as exc:
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
        self._send(404, {"error": "not found"})
