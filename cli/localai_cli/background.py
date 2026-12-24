"""Slow work of the UI (network, engine scripts) in threads that don't hold up quitting.

Textual's thread workers are waited for when the program ends, so a request that hangs would keep the
terminal busy. Work that must finish, such as stopping an engine or deleting files, stays a worker.
"""
from __future__ import annotations

import functools
import threading


class UIClosed(RuntimeError):
    """The UI ended while a thread still had something to show."""


def spawn(app, fn, *args, **kwargs) -> None:
    """Run fn in a daemon thread. An error in it is shown and doesn't close the UI."""
    def run() -> None:
        try:
            try:
                fn(*args, **kwargs)
            except UIClosed:
                raise
            except Exception as exc:
                app._on_ui(app.notify, f"{type(exc).__name__}: {exc}", severity="error", timeout=12)
        except RuntimeError:                # the UI is closed: nobody to tell
            pass
    threading.Thread(target=run, daemon=True).start()


def background(method):
    """Decorator for methods of the App: every call runs in its own daemon thread."""
    @functools.wraps(method)
    def start(self, *args, **kwargs) -> None:
        spawn(self, method, self, *args, **kwargs)
    return start
