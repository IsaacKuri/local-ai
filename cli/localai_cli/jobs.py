"""Background jobs: engine builds, model downloads/verification.

A job runs in a thread, writes everything to a log file (shown in the Logs
view) and exposes status/progress for the UI. One job per engine at a time, so
a build and a download of the same engine never race. Downloads and checks wait
for their turn ("queued"); other jobs are refused while one runs.
"""
from __future__ import annotations

import contextlib
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import activity, enginelog
from .config import helper_argv
from .platforms import HOST

KILL_AFTER_S = 15        # how long a stopped command may take to end by itself


@dataclass
class Job:
    id: int
    engine: str
    title: str
    log_file: Path
    status: str = "running"          # queued | running | ok | failed | cancelled
    message: str = ""
    started: float = field(default_factory=time.time)
    ended: float = 0.0
    done_bytes: int = 0
    total_bytes: int = 0
    stage: str = ""                      # what it does after the download ("layer 3 of 52"); "" = still counting bytes
    stage_done: float | None = None      # 0..1
    stage_left: float | None = None      # seconds
    lines: deque = field(default_factory=lambda: deque(maxlen=200))
    cancel: threading.Event = field(default_factory=threading.Event)
    proc: subprocess.Popen | None = None
    fn: Callable | None = None           # the work, kept so the job can be retried
    retry_of: int = 0                    # id of the job this one retries
    queue: bool = False                  # waits while the engine has another job, instead of being refused
    samples: deque = field(default_factory=lambda: deque(maxlen=30))   # (time, done_bytes) for the speed
    elog: enginelog.RotatingLog | None = None     # the engine's persistent engine.log (None: not an engine job)
    _file: enginelog.RotatingLog | None = None    # this job's log file, capped like the engine log

    @property
    def kind(self) -> str:
        return self.title.split(" ", 1)[0]          # download | verify | build | uninstall

    @property
    def log_started(self) -> bool:
        """False for a job that was taken out of the queue before it ran."""
        return self._file is not None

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
        if self.stage:
            return self.stage_left
        s = self.speed
        return (self.total_bytes - self.done_bytes) / s if s and self.total_bytes > self.done_bytes else None

    def stop(self) -> None:
        """Ask the job to stop: downloads stop at the next chunk (the file is kept and resumes)."""
        self.cancel.set()
        if proc := self.proc:                   # run_cmd() clears it when the command ends
            self._end(proc)
            timer = threading.Timer(KILL_AFTER_S, self._end, (proc, True))
            timer.daemon = True
            timer.start()

    @staticmethod
    def _end(proc: subprocess.Popen, kill: bool = False) -> None:
        if proc.poll() is None:
            with contextlib.suppress(OSError):  # it ended just now
                HOST.end_group(proc.pid, kill=kill)

    def log(self, text: str, lvl: str | None = None) -> None:
        line = text.rstrip("\n")
        self.lines.append(line)
        if self._file is None:
            self._file = enginelog.RotatingLog(self.log_file, keep=2, stamp=False)
        self._file.write(self.kind, line)
        if self.elog:
            self.elog.write(self.kind, line, lvl)

    @property
    def cause(self) -> str:
        """The most telling error line of this job's output ("" if none)."""
        return enginelog.last_error(list(self.lines))

    @property
    def progress(self) -> float | None:
        if self.stage:
            return self.stage_done
        return self.done_bytes / self.total_bytes if self.total_bytes else None

    def report(self, line: str) -> bool:
        """A helper says how far it is: "status TEXT" or "progress 0.42 left SECONDS". True = that's all the line was."""
        word, _, rest = line.strip().partition(" ")
        if word == "status" and rest:
            self.stage = rest
        elif word == "progress" and (m := re.fullmatch(r"([01](?:\.\d+)?)(?: left (\d+))?", rest)):
            self.stage, self.stage_done = self.stage or "working", float(m[1])
            self.stage_left = float(m[2]) if m[2] else None
            return True
        return False

    def run_cmd(self, args: list[str], env: dict[str, str], cwd: Path | None = None, show: str = "") -> int:
        """Run a command, streaming its output into the job log. Returns the exit code."""
        argv = helper_argv(args)
        if argv[:1] == ["bash"]:
            self.log(f"warning: {args[0]} is not executable; running it with bash (fix: chmod 755 it)")
        self.log("$ " + (show or " ".join(args)))
        try:
            self.proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                                     **HOST.spawn(group=True))
        except OSError as exc:              # missing helper, bad interpreter, …: a failed job, not a crash
            self.log(f"error: cannot run {args[0]}: {exc}", "E")
            return 127
        if self.cancel.is_set():            # stopped before stop() could see the process
            self.stop()
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if not self.report(line):
                self.log(line)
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

    def active(self, engine: str | None = None, queued: bool = False) -> list[Job]:
        """The running jobs, with `queued` also the ones that wait."""
        return [j for j in self.jobs if (j.status == "running" or queued and j.status == "queued") and engine in (None, j.engine)]

    def start(self, engine: str, title: str, log_file: Path, fn: Callable[[Job], str | None], queue: bool = False) -> Job | str:
        """fn(job) does the work and returns an error string or None. Returns the Job, or an error.
        With `queue` the job waits its turn when the engine has another one."""
        with self._lock:
            busy = self.active(engine)
            if same := next((j for j in self.active(engine, queued=True) if j.title == title), None):
                return f"{title} is already {same.status}"
            if busy and not queue:
                return f"{engine} is busy: {busy[0].title}"
            job = Job(id=self._next, engine=engine, title=title, log_file=log_file, fn=fn, queue=queue,
                      status="queued" if busy else "running")
            self._next += 1
            self.jobs.append(job)
        if job.status == "queued":
            self.on_change(job)
        else:
            self._launch(job)
        return job

    def _launch(self, job: Job) -> None:
        if job.log_file.parent.name == "logs":              # engines/<id>/logs/: also into its engine.log
            job.elog = enginelog.for_dir(job.log_file.parent)
        job.log(f"=== {time.strftime('%F %T')}  {job.title}")
        threading.Thread(target=self._run, args=(job,), name=f"job-{job.id}", daemon=True).start()
        self.on_change(job)

    def _run(self, job: Job) -> None:
        try:
            err = job.fn(job)
        except Exception as exc:  # a job must never take the app down
            err = f"{type(exc).__name__}: {exc}"
            import traceback
            for ln in traceback.format_exc().splitlines():
                job.log(ln, "E")
        job.ended = time.time()
        status = "cancelled" if job.cancel.is_set() else "failed" if err else "ok"
        if status == "failed":
            cause = job.cause
            if cause and cause not in err:
                err = f"{err.rstrip()} Cause: {cause}"
        job.message = {"cancelled": "cancelled", "failed": err}.get(status, "")
        with self._lock:                                    # nothing may start between this job and the next in line
            job.status = status
            following = next((j for j in self.jobs if j.status == "queued" and j.engine == job.engine), None)
            if following:
                following.status, following.started = "running", time.time()
        try:
            job.log(f"=== {job.status.upper()}{': ' + job.message if job.message else ''}", "E" if job.status == "failed" else "I")
            action, _, what = job.title.partition(" ")
            activity.record(action, what or job.engine, engine=job.engine, size=job.total_bytes or None,
                            result=job.status, detail=job.message, source=self.source)
            self.on_change(job)
        finally:
            if following:
                self._launch(following)

    def stop(self, job: Job) -> None:
        """Stop a running job, or take a waiting one out of the queue."""
        with self._lock:
            waiting = job.status == "queued"
            if waiting:
                job.status, job.message, job.ended = "cancelled", "taken out of the queue", time.time()
        if waiting:
            self.on_change(job)
        else:
            job.stop()

    def retry(self, job: Job) -> Job | str:
        """Run a finished job's work again (downloads resume where they stopped)."""
        if job.status in ("running", "queued"):
            return f"{job.title} is still {job.status}"
        if not job.fn:
            return f"{job.title} can't be retried"
        new = self.start(job.engine, job.title, job.log_file, job.fn, job.queue)
        if isinstance(new, Job):
            new.retry_of = job.id
        return new

    def cancel_all(self) -> None:
        with self._lock:
            for j in self.jobs:                 # first the waiting ones: they would start as the running ones end
                if j.status == "queued":
                    j.status, j.message, j.ended = "cancelled", "taken out of the queue", time.time()
        for j in self.active():
            j.stop()
