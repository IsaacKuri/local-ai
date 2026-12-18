"""Background jobs: engine builds, model downloads/verification.

A job runs in a thread, writes everything to a log file (shown in the Logs
view) and exposes status/progress for the UI. One job per engine at a time, so
a build and a download of the same engine never race.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import activity


@dataclass
class Job:
    id: int
    engine: str
    title: str
    log_file: Path
    status: str = "running"          # running | ok | failed | cancelled
    message: str = ""
    started: float = field(default_factory=time.time)
    ended: float = 0.0
    done_bytes: int = 0
    total_bytes: int = 0
    lines: deque = field(default_factory=lambda: deque(maxlen=200))
    cancel: threading.Event = field(default_factory=threading.Event)
    proc: subprocess.Popen | None = None
    fn: Callable | None = None           # the work, kept so the job can be retried
    retry_of: int = 0                    # id of the job this one retries
    samples: deque = field(default_factory=lambda: deque(maxlen=30))   # (time, done_bytes) for the speed

    @property
    def kind(self) -> str:
        return self.title.split(" ", 1)[0]          # download | verify | build | uninstall

    @property
    def target(self) -> str:
        return self.title.split(" ", 1)[1] if " " in self.title else self.engine

    def sample(self) -> None:
        self.samples.append((time.time(), self.done_bytes))

    @property
    def speed(self) -> float:
        """Bytes per second over the last ~10 s (0 when unknown)."""
        now = time.time()
        pts = [(t, b) for t, b in self.samples if now - t <= 10]
        if len(pts) < 2 or pts[-1][0] == pts[0][0]:
            return 0.0
        return max(0.0, (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]))

    @property
    def eta(self) -> float | None:
        s = self.speed
        return (self.total_bytes - self.done_bytes) / s if s and self.total_bytes > self.done_bytes else None

    def stop(self) -> None:
        """Ask the job to stop: downloads stop at the next chunk (the file is kept and resumes)."""
        self.cancel.set()
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)    # helpers run in their own session
            except OSError:
                self.proc.terminate()

    def log(self, text: str) -> None:
        line = text.rstrip("\n")
        self.lines.append(line)
        with open(self.log_file, "a", errors="replace") as fh:
            fh.write(line + "\n")

    @property
    def progress(self) -> float | None:
        return self.done_bytes / self.total_bytes if self.total_bytes else None

    def run_cmd(self, args: list[str], env: dict[str, str], cwd: Path | None = None) -> int:
        """Run a command, streaming its output into the job log. Returns the exit code."""
        self.log("$ " + " ".join(args))
        self.proc = subprocess.Popen(args, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                                     start_new_session=True)
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.log(line)
            if self.cancel.is_set():
                self.proc.terminate()
        rc = self.proc.wait()
        self.proc = None
        return rc


class JobRunner:
    def __init__(self) -> None:
        self.jobs: list[Job] = []
        self._next = 1
        self._lock = threading.Lock()
        self.on_change: Callable[[Job], None] = lambda job: None
        self.source = "ui"                   # who runs the jobs, for the activity log (ui | cli)

    def active(self, engine: str | None = None) -> list[Job]:
        return [j for j in self.jobs if j.status == "running" and (engine is None or j.engine == engine)]

    def start(self, engine: str, title: str, log_file: Path, fn: Callable[[Job], str | None]) -> Job | str:
        """fn(job) does the work and returns an error string or None. Returns the Job, or an error."""
        with self._lock:
            busy = self.active(engine)
            if busy:
                return f"{engine} is busy: {busy[0].title}"
            job = Job(id=self._next, engine=engine, title=title, log_file=log_file, fn=fn)
            self._next += 1
            self.jobs.append(job)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        job.log(f"=== {time.strftime('%F %T')}  {title}")

        def run() -> None:
            try:
                err = fn(job)
            except Exception as exc:  # a job must never take the app down
                err = f"{type(exc).__name__}: {exc}"
            job.ended = time.time()
            if job.cancel.is_set():
                job.status, job.message = "cancelled", "cancelled"
            elif err:
                job.status, job.message = "failed", err
            else:
                job.status = "ok"
            job.log(f"=== {job.status.upper()}{': ' + job.message if job.message else ''}")
            action, _, what = job.title.partition(" ")
            activity.record(action, what or job.engine, engine=job.engine, size=job.total_bytes or None,
                            result=job.status, detail=job.message, source=self.source)
            self.on_change(job)

        threading.Thread(target=run, name=f"job-{job.id}", daemon=True).start()
        self.on_change(job)
        return job

    def retry(self, job: Job) -> Job | str:
        """Run a finished job's work again (downloads resume where they stopped)."""
        if job.status == "running":
            return f"{job.title} is still running"
        if not job.fn:
            return f"{job.title} can't be retried"
        new = self.start(job.engine, job.title, job.log_file, job.fn)
        if isinstance(new, Job):
            new.retry_of = job.id
        return new

    def cancel_all(self) -> None:
        for j in self.active():
            j.stop()
