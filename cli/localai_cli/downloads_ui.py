"""Downloads view: what is downloading now (progress, speed, time left), what finished this session,
and model files left half-downloaded on disk — with Stop, Retry/Resume and the log as menu entries.

Deleting files is not done here: that is Models & storage.
"""
from __future__ import annotations

import time

from rich.text import Text

from . import models as mdl
from .background import spawn
from .idle import Settings
from .screens import ConfirmScreen
from .views import MenuPane

KINDS = ("download", "verify")
ICON = {"running": ("⇣", "yellow"), "ok": ("✓", "green"), "failed": ("✖", "red"), "cancelled": ("■", "grey62")}


def _bar(p: float | None, width: int = 30) -> str:
    if p is None:
        return "░" * width
    n = int(round(max(0.0, min(1.0, p)) * width))
    return "█" * n + "░" * (width - n)


def _dur(s: float | None) -> str:
    if s is None:
        return "—"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


class DownloadsMixin:
    """Mixed into the App: #dl-menu and #dl-detail."""

    def download_jobs(self) -> list:
        return [j for j in self.jobs.jobs if j.kind in KINDS]

    def partial_models(self) -> list:
        """Models with some files on disk but not complete, that no job is working on now."""
        busy = {(j.engine, j.target) for j in self.jobs.active()}
        out = []
        for e in self.ctx.engines.values():
            for m in e.models.values():
                if (e.id, m.id) in busy:
                    continue
                try:
                    s = mdl.status(m, self.ctx.cfg.models_dir)
                except OSError:
                    continue
                if s.size and not s.present and "shared" not in s.note:
                    own = mdl.own_size(self.ctx, m)
                    if own and f"{e.id}:{m.id}:{own}" not in self._dl_hidden():
                        out.append((e, m, s, own))   # files of its own, not only another model's
        return out

    def _dl_hidden(self) -> set[str]:
        """Entries the user hid (engine:model:bytes: they come back if the files change)."""
        return set(Settings.load().downloads_hidden)

    def _dl_name(self, eng_id: str, mid: str) -> str:
        e = self.ctx.engines.get(eng_id)
        m = e.models.get(mid) if e else None
        return m.name if m else mid

    def downloads_view(self) -> MenuPane:
        # rebuilt when the view opens: that looks for half-downloaded models
        return MenuPane("downloads", "dl", 46, key=self.downloads_key, build=self.build_downloads_menu,
                        detail=self.downloads_detail, act=self.downloads_action, opened=self.rebuild_menus)

    def downloads_key(self) -> tuple:
        return tuple((j.id, j.status, int((j.progress or 0) * 100)) for j in self.download_jobs())

    def build_downloads_menu(self) -> list:
        from textual.widgets.option_list import Option
        jobs = self.download_jobs()
        running = [j for j in jobs if j.status == "running"]
        done = [j for j in reversed(jobs) if j.status != "running"]
        opts: list = [Option(Text(f"Now ({len(running)})", style="bold"), id="dl:hdr:now", disabled=True)]
        for j in running:
            p = f"{j.progress * 100:4.0f}%" if j.progress is not None else "  …  "
            opts.append(Option(Text.assemble(("  ⇣ ", "yellow"), (p + " ", "bold"), self._dl_name(j.engine, j.target)[:30]),
                               id=f"dl:job:{j.id}"))
        if not running:
            opts.append(Option(Text("  nothing downloading", style="dim"), id="dl:none", disabled=True))
        partial = self.partial_models()
        if partial:
            opts += [None, Option(Text(f"Not finished on disk ({len(partial)})", style="bold"), id="dl:hdr:part", disabled=True)]
            for e, m, s, own in partial:
                opts.append(Option(Text.assemble(("  ◐ ", "yellow"), m.name[:34], (f"  {mdl.fmt_size(own)}", "dim")),
                                   id=f"dl:part:{e.id}:{m.id}"))
        if done:
            opts += [None, Option(Text("This session", style="bold"), id="dl:hdr:done", disabled=True)]
            for j in done[:20]:
                icon, style = ICON.get(j.status, ("·", ""))
                opts.append(Option(Text.assemble((f"  {icon} ", style), (f"{j.kind} " if j.kind != "download" else "", "dim"),
                                                 self._dl_name(j.engine, j.target)[:34]), id=f"dl:job:{j.id}"))
        return opts

    def _job(self, oid: str):
        if oid.startswith("dl:job:"):
            jid = int(oid.rsplit(":", 1)[1])
            return next((j for j in self.jobs.jobs if j.id == jid), None)
        return None

    def downloads_detail(self, oid: str | None) -> Text:
        oid = oid or ""
        j = self._job(oid)
        t = Text()
        if j:
            icon, style = ICON.get(j.status, ("·", ""))
            t.append(f"{self._dl_name(j.engine, j.target)}\n", style="bold")
            t.append(f"{j.engine} · {j.kind} · ", style="dim")
            t.append(f"{icon} {j.status}\n\n", style=style)
            if j.stage and j.status == "running":
                t.append(f"{_bar(j.progress)}" + (f"  {j.progress * 100:.1f}%" if j.progress is not None else "") + f"\n{j.stage}")
                t.append(f"   ·   {_dur(j.eta)} left" if j.eta else "")
            elif j.total_bytes:
                t.append(f"{_bar(j.progress)}  {j.progress * 100:.1f}%\n" if j.progress is not None else "")
                t.append(f"{mdl.fmt_size(j.done_bytes)} of {mdl.fmt_size(j.total_bytes)}")
            if j.status == "running" and not j.stage:
                sp = j.speed
                t.append(f"   ·   {mdl.fmt_size(sp)}/s   ·   {_dur(j.eta)} left" if sp else "   ·   measuring speed…")
            t.append(f"\nstarted {time.strftime('%H:%M:%S', time.localtime(j.started))}, "
                     f"{'running for' if j.status == 'running' else 'took'} "
                     f"{_dur((j.ended or time.time()) - j.started)}" + (f" · retry of #{j.retry_of}" if j.retry_of else "") + "\n",
                     style="dim")
            if j.message:
                t.append(f"\n{j.message}\n", style="red" if j.status == "failed" else "")
            lines = [ln for ln in list(j.lines)[-10:] if ln.strip()]
            if lines:
                t.append("\n" + "\n".join("  " + ln[:110] for ln in lines) + "\n", style="dim")
            t.append(f"\nlog: {j.log_file}\n", style="dim")
            t.append({"running": "Enter: Stop (the files stay; Retry resumes), or Stop and clear.",
                      "failed": "Enter: Retry (resumes where it stopped).",
                      "cancelled": "Enter: Retry (resumes where it stopped).",
                      "ok": "Enter: download or check it again."}.get(j.status, ""), style="dim")
        elif oid.startswith("dl:part:"):
            _, _, eid, mid = oid.split(":", 3)
            e = self.ctx.engines.get(eid)
            m = e.models.get(mid) if e else None
            if m:
                s = mdl.status(m, self.ctx.cfg.models_dir)
                own = mdl.own_size(self.ctx, m)
                t.append(f"{m.name}\n", style="bold")
                t.append(f"{e.name} · {s.note}\n\n")
                if m.size_gib:
                    t.append(f"{_bar(s.size / (m.size_gib * 2**30))}  {mdl.fmt_size(s.size)} of ~{m.size_gib:.1f} GiB\n")
                if own < s.size:
                    t.append(f"{mdl.fmt_size(s.size - own)} of that is shared with models you have; "
                             f"{mdl.fmt_size(own)} is its own.\n", style="dim")
                t.append("\nA download that didn't finish. Enter: Resume, Clear (delete its own unfinished files;\n"
                         "files other models use stay) or Hide from this list.", style="dim")
        else:
            t.append("Downloads\n\n", style="bold")
            t.append("Model downloads and checks: progress, speed and time left. Enter on one to stop it,\n"
                     "or to retry one that failed or was stopped (it resumes). You get a notification when a\n"
                     "download finishes. Deleting files is in Models & storage.", style="dim")
        return t

    def downloads_action(self, oid: str) -> None:
        j = self._job(oid)
        if j:
            name = self._dl_name(j.engine, j.target)
            if j.status == "running":
                choices = [("stop", "■ Stop (keep the files to resume later)", "bold"),
                           ("stopclear", "✖ Stop and clear (delete what it downloaded)", "bold red"),
                           ("log", "Open the log", ""), ("back", "Back", "")]
            else:
                again = "↻ Retry (resume)" if j.status in ("failed", "cancelled") else f"↻ {j.kind.title()} again"
                choices = [("retry", again, "bold green")]
                e = self.ctx.engines.get(j.engine)
                m = e.models.get(j.target) if e else None
                if j.status in ("failed", "cancelled") and m and not mdl.status(m, self.ctx.cfg.models_dir).present \
                        and mdl.own_size(self.ctx, m):
                    choices.append(("clear", "✖ Clear: delete what it downloaded", "bold red"))
                choices += [("log", "Open the log", ""), ("back", "Back", "")]
            self.push_screen(ConfirmScreen(f"{j.kind.title()}: {name}", self.downloads_detail(oid), choices, wide=True),
                             lambda r: self._downloads_do(j, r))
        elif oid.startswith("dl:part:"):
            _, _, eid, mid = oid.split(":", 3)
            e = self.ctx.engines.get(eid)
            if e and mid in e.models:
                m = e.models[mid]
                own = mdl.fmt_size(mdl.own_size(self.ctx, m))
                self.push_screen(ConfirmScreen(m.name, self.downloads_detail(oid),
                                               [("resume", "↻ Resume download", "bold green"),
                                                ("clear", f"✖ Clear: delete its unfinished files ({own})", "bold red"),
                                                ("hide", "Hide from this list (keep the files)", ""),
                                                ("back", "Back", "")], wide=True),
                                 lambda r: self._partial_do(e, m, r))

    def _partial_do(self, e, m, r: str | None) -> None:
        if r == "resume":
            self._model_action(e, m, "download")
        elif r == "clear":
            self._clear_files(e, m)
        elif r == "hide":
            st = Settings.load()
            st.downloads_hidden = sorted(set(st.downloads_hidden) | {f"{e.id}:{m.id}:{mdl.own_size(self.ctx, m)}"})
            st.save()
            self.notify(f"{m.name} hidden from Downloads (it comes back if its files change)")
        self.rebuild_menus()

    def _clear_files(self, e, m) -> None:
        """Delete a not-finished model's files (models.delete keeps files another present model uses)."""
        if self.in_use(e, m):               # an old entry of a download that was started again
            return
        try:
            removed = mdl.delete(self.ctx, e, m, source="ui")
        except Exception as exc:
            self.notify(f"Clear failed: {exc}", severity="error")
            return
        left = mdl.status(m, self.ctx.cfg.models_dir).size
        self.notify(f"{m.name}: cleared {len(removed)} file{'s' if len(removed) != 1 else ''}"
                    + (f" ({mdl.fmt_size(left)} shared with other models kept)" if left else ""))
        self.rebuild_menus()
        self.disk_changed()

    def _clear_after_stop(self, j, e, m) -> None:
        def wait() -> None:                     # the download closes its files when it stops
            for _ in range(300):
                if j.status != "running":
                    break
                time.sleep(0.1)
            self._on_ui(self._clear_files, e, m)
        spawn(self, wait)

    def _downloads_do(self, j, r: str | None) -> None:
        if r in ("stop", "stopclear"):
            e = self.ctx.engines.get(j.engine)
            m = e.models.get(j.target) if e else None
            if j.status == "running":
                j.stop()
            if r == "stopclear" and m:
                self.notify(f"Stopping {m.name} and deleting what it downloaded…")
                self._clear_after_stop(j, e, m)
            else:
                self.notify(f"Stopping {self._dl_name(j.engine, j.target)}… the files stay; Retry resumes it")
        elif r == "retry":
            res = self.jobs.retry(j)
            if isinstance(res, str):
                self.notify(res, severity="error")
            else:
                self.notify(f"{j.kind.title()} restarted: {self._dl_name(j.engine, j.target)}")
        elif r == "clear":
            e = self.ctx.engines.get(j.engine)
            if e and j.target in e.models:
                self._clear_files(e, e.models[j.target])
        elif r == "log":
            from .screens import LogScreen
            self.push_screen(LogScreen([(f"{j.engine} {j.kind}", j.log_file)]))
        self.rebuild_menus()
