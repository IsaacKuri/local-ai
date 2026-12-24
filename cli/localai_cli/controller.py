"""Makes a preset the loaded one, for the provider and the wake proxy. The same in the UI and in headless mode."""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from typing import Callable

from .config import Context, Preset
from .stats import scrape

DRAIN_TIMEOUT = 30 * 60          # max wait for running requests before a model switch
LOAD_TIMEOUT = 15 * 60


class MainThreadQueue:
    """Run callables on the main thread (headless loop). Popen must happen there (PDEATHSIG)."""

    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False

    def call(self, fn, *args, timeout: float = 120):
        fut: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("ik-local-ai is shutting down")
            self.q.put((fn, args, fut))
        return fut.result(timeout)

    def close(self) -> None:
        """No more calls: those waiting fail at once instead of holding up the exit."""
        with self._lock:
            self._closed = True
        while not self.q.empty():
            self.q.get_nowait()[2].set_exception(RuntimeError("ik-local-ai is shutting down"))

    def run_pending(self) -> None:
        while True:
            try:
                fn, args, fut = self.q.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn(*args))
            except Exception as exc:     # report to the waiting thread
                fut.set_exception(exc)


class Controller:
    """Make a preset the loaded one (blocking; runs in router worker threads)."""

    def __init__(self, ctx: Context, mgr, start_on_main: Callable[[Preset], str | None],
                 say: Callable[[str], None], quitting: Callable[[], bool] = lambda: False) -> None:
        self.ctx, self.mgr, self.start_on_main, self.say, self.quitting = ctx, mgr, start_on_main, say, quitting
        self._lock = threading.Lock()
        mgr.wake_cb = lambda: self.ensure(mgr.state.preset.id) if mgr.state.preset else "no model selected"

    def _backend_busy(self) -> bool:
        """Requests running on the engine that did not come through the provider
        (e.g. clients using the engine's own port)."""
        st = self.mgr.state
        return st.phase == "ready" and bool((scrape(st) or {}).get("running"))

    def ensure(self, pid: str, stops: int | None = None) -> str | None:
        """Load `pid` unless it is loaded. `stops`: mgr.stops when the request arrived (default: now)."""
        stops = self.mgr.stops if stops is None else stops
        with self._lock:
            return self._ensure(pid, stops)

    def hold(self) -> threading.Lock:
        """Held while the owner starts a preset itself: requests that arrive meanwhile wait for that load."""
        return self._lock

    def unload(self) -> str | None:
        """Free the GPU now (the next request for the model loads it again)."""
        with self._lock:
            st = self.mgr.state
            if not st.owned or st.phase != "ready":
                return None
            waited = time.time()
            while self._backend_busy() and time.time() - waited < DRAIN_TIMEOUT:
                time.sleep(1)
            self.say(f"unloading '{st.preset.id if st.preset else '?'}' (API request)")
            return None if self.mgr.unload() else "the model could not be unloaded"

    def _ensure(self, pid: str, stops: int) -> str | None:
        found = self.ctx.find_preset(pid)
        if not found:
            return f"unknown model '{pid}'"
        eng, _, p = found
        attempted = False
        deadline = time.time() + LOAD_TIMEOUT
        while time.time() < deadline:
            if self.quitting():
                return "ik-local-ai is shutting down"
            if self.mgr.stops != stops:           # someone pressed Stop: don't fill the GPU again right away
                return "the server was stopped while the request waited"
            st = self.mgr.state
            same = st.owned and st.preset is not None and st.preset.id == pid
            if st.phase == "external":
                who = st.engine.name if st.engine else "a server"
                return (f"{who} was started outside ik-local-ai-cli (pid {st.pid}) and holds the GPU; "
                        "stop it so the provider can load models")
            if self.mgr.died():
                time.sleep(0.25)
                continue
            if same and st.phase == "ready":
                return None
            if st.phase in ("starting", "stopping") and (same or not st.owned):
                attempted = attempted or (same and st.phase == "starting")
                time.sleep(0.25)
                continue
            if st.owned and not same and st.phase in ("starting", "ready", "unloaded"):
                if err := self.mgr.limiter.blocked(pid) or self.mgr.hopeless(p):
                    return err                    # the running model stays
                waited = time.time()
                while self._backend_busy() and time.time() - waited < DRAIN_TIMEOUT:
                    time.sleep(1)
                self.say(f"switching model: {st.preset.id if st.preset else '?'} -> {pid}")
                self.mgr.stop(switching=True)
                continue
            if attempted and st.phase == "crashed":
                return f"{eng.name} {st.crash_text} (while loading '{pid}')"
            if attempted and st.phase == "stopped":
                return "the server was stopped while the model was loading"
            if st.phase in ("stopped", "crashed") or (same and st.phase == "unloaded"):
                if blocked := self.mgr.limiter.blocked(pid):
                    return blocked
                if self.mgr.limiter.wait_s(pid) > 0:
                    time.sleep(0.25)
                    continue
                load = st.reload_preset if same and st.phase != "stopped" else p
                self.mgr.await_vram(load)
                if self.quitting():
                    continue
                self.say(f"loading '{pid}' ({eng.name}) for a request")
                try:
                    err = self.start_on_main(load)
                except Exception as exc:
                    err = str(exc)
                attempted = True
                if err:
                    return err
            time.sleep(0.25)
        return f"timed out after {LOAD_TIMEOUT // 60} min waiting for '{pid}' to load"
