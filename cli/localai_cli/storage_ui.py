"""Models & storage view: sizes, what is downloaded, and delete / verify from the table.

Enter on a row opens its actions (download, verify, delete, mark for a batch delete, show or hide
models that aren't downloaded; for a model you added also make a profile and remove). The keys d / Delete, Space and a are shortcuts for the same actions.
"""
from __future__ import annotations

import time
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import DataTable, Static

from . import activity, diskspace
from . import models as mdl
from . import modelsetup as ms
from .background import background
from .screens import ConfirmScreen
from .views import View
from .storage import StorageItem, collect, delete_other, human

RESCAN_S = 30
KIND_ORDER = {"model": 0, "other": 1, "engine": 2}


def _added(it: StorageItem) -> bool:
    """A model the user added with Model setup."""
    return bool(it.model and it.model.origin == "user")


class StorageTable(DataTable):
    BINDINGS = [
        Binding("d", "delete", "Delete"),
        Binding("delete", "delete", "Delete", show=False),
        Binding("space", "mark", "Mark"),
        Binding("a", "toggle_all", "All / downloaded"),
        Binding("v", "verify", "Verify", show=False),
        Binding("w", "wsl_disk", "WSL disk", show=False),
    ]

    def action_wsl_disk(self) -> None:
        self.app.show_wsl_disk()

    def action_delete(self) -> None:
        self.app.storage_delete()

    def action_mark(self) -> None:
        self.app.storage_mark()

    def action_toggle_all(self) -> None:
        self.app.storage_toggle_all()

    def action_verify(self) -> None:
        self.app.storage_verify()


class StorageView(View, Vertical):
    DEFAULT_CSS = """
    #storage-summary { height: auto; padding: 0 1 1 1; }
    #storage-table { height: auto; max-height: 50%; }
    #storage-files-wrap { padding: 1 1; border-top: solid $primary-darken-3; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="storage-summary")
        yield StorageTable(id="storage-table", cursor_type="row", zebra_stripes=True)
        with VerticalScroll(id="storage-files-wrap"):
            yield Static(id="storage-files")

    def on_mount(self) -> None:
        self.query_one(StorageTable).add_columns(" ", "Size", "Status", "Name", "Kind", "Path")

    def opened(self) -> None:
        self.app.refresh_storage()

    def rescan(self) -> None:
        self.app.refresh_storage(force=True)


class StorageMixin:
    """Mixed into the app; needs self.ctx, self.manager, self.jobs, self.storage, self.screen."""

    storage_show_all = False
    storage = None                         # storage.collect's report, None = scan again
    _storage_busy = _storage_again = False

    def _storage_init(self) -> None:
        self.storage_marked: set[str] = set()
        self.storage_rows: list[StorageItem] = []
        self._storage_at = 0.0
        self._wsl_told = 0                 # bytes of unused space in WSL's disk the user was last told about

    # ------------------------------------------------------------- scan --
    def refresh_storage(self, force: bool = False) -> None:
        # a scan older than RESCAN_S is redone when the view opens: files may have changed outside the UI
        stale = time.time() - self._storage_at > RESCAN_S
        if self._storage_busy:
            self._storage_again |= force or self.storage is None        # files changed while it scans
            return
        if self.storage is not None and not force and not stale:
            return
        self._storage_busy = True
        scr = self.main_screen
        if scr:
            scr.query_one("#storage-summary", Static).update(Text("Scanning model folders…", style="yellow"))
        self._scan_storage()

    @background
    def _scan_storage(self) -> None:
        try:
            rep = collect(self.ctx)
        finally:
            self._storage_busy = False
        self._on_ui(self._show_storage, rep)

    def _visible(self, rep) -> list[StorageItem]:
        rows = [i for i in rep.items if self.storage_show_all or i.kind != "model" or i.size or _added(i)]
        rows = [i for i in rows if i.kind != "engine" or i.present or self.storage_show_all]
        return sorted(rows, key=lambda i: (KIND_ORDER[i.kind], -(i.size or 0), i.label))

    def _show_storage(self, rep) -> None:
        if self._storage_again:
            self._storage_again = False
            self.refresh_storage(force=True)
            return
        self.storage = rep
        self._storage_at = time.time()
        scr = self.main_screen
        if not scr:
            return
        keys = {i.key for i in rep.items}
        self.storage_marked &= keys
        engines = sum(i.size or 0 for i in rep.items if i.kind == "engine")
        n_models = sum(1 for i in rep.items if i.kind == "model" and i.size)
        hidden = sum(1 for i in rep.items if i.kind == "model" and not i.size and not _added(i))
        s = Text()
        s.append("Models folder: ", style="bold")
        s.append(f"{rep.root}")
        s.append("   (change: models_dir in ~/.config/ik-local-ai/config.toml)\n", style="dim")
        s.append(f"{n_models} models use {human(rep.unique_model_bytes)}")
        if rep.other_bytes:
            s.append(f"   ·   other files {human(rep.other_bytes)}", style="yellow")
        s.append(f"   ·   engines {human(engines)}\n")
        for m, (tot, used, free) in rep.disks.items():
            s.append(f"Disk {m}: {human(free)} free of {human(tot)} ({used / tot * 100:.0f}% used)\n", style="dim")
        if rep.wsl and rep.wsl.excessive:
            s.append(f"⚠ {rep.wsl.summary}. ", style="yellow")
            s.append("w", style="bold")
            s.append(" how to\n", style="dim")
        s.append("Enter", style="bold")
        s.append(" actions · ", style="dim")
        s.append("d", style="bold")
        s.append(" delete · ", style="dim")
        s.append("Space", style="bold")
        s.append(" mark several · ", style="dim")
        s.append("a", style="bold")
        s.append(f" {'hide' if self.storage_show_all else 'show'} not downloaded"
                 f"{'' if self.storage_show_all or not hidden else f' ({hidden})'} · ", style="dim")
        s.append("r", style="bold")
        s.append(" rescan", style="dim")
        last = activity.tail(1)
        if last:
            s.append("\nLast change: ", style="dim")
            s.append(" ".join(last[0].split()[:2]) + "  " + "  ".join(x for x in last[0].split("  ")[2:] if x.strip())[:110])
            s.append("   (all changes: Logs → Activity)", style="dim")
        scr.query_one("#storage-summary", Static).update(s)
        self._fill_storage_table()

    def _fill_storage_table(self, keep_key: str | None = None) -> None:
        scr = self.main_screen
        if not scr or not self.storage:
            return
        t = scr.query_one("#storage-table", DataTable)
        if keep_key is None and self.storage_rows and 0 <= t.cursor_row < len(self.storage_rows):
            keep_key = self.storage_rows[t.cursor_row].key
        self.storage_rows = self._visible(self.storage)
        t.clear()
        running = self._running_model()
        for it in self.storage_rows:
            mark = Text("●", style="bold magenta") if it.key in self.storage_marked else Text(" ")
            size = Text(human(it.size) if it.size else "—", style="bold" if it.size else "dim")
            if it.kind == "model":
                if it.model and it.model.id == running:
                    status = Text("● in use", style="green")
                elif it.present:
                    status = Text("✓ downloaded", style="green")
                elif it.size:
                    status = Text("◐ partial", style="yellow")
                else:
                    status = Text("not downloaded", style="dim")
                kind = "model"
            elif it.kind == "other":
                status, kind = Text("? unused", style="yellow"), "other files"
            else:
                status = Text("installed" if it.present else "not installed", style="cyan" if it.present else "dim")
                kind = "engine"
            name = Text(it.label, style="" if it.size or it.kind != "model" else "dim")
            t.add_row(mark, size, status, name, f"{it.engine} {kind}" if it.kind != "other" else kind,
                      str(it.path).replace(str(Path.home()), "~"), key=it.key)
        row = next((i for i, it in enumerate(self.storage_rows) if it.key == keep_key), 0)
        if self.storage_rows:
            t.move_cursor(row=row)
        self._show_files(row)

    def _running_model(self) -> str:
        st = self.manager.state
        return st.preset.model if st.preset and st.phase in ("starting", "ready", "unloaded", "external") else ""

    # name-based handlers: Textual only registers @on handlers declared on its own classes, not mixins
    def on_data_table_row_highlighted(self, ev: DataTable.RowHighlighted) -> None:
        if ev.data_table.id == "storage-table":
            self._show_files(ev.cursor_row)

    def _show_files(self, row: int) -> None:
        scr = self.main_screen
        if not scr or row >= len(self.storage_rows):
            if scr:
                scr.query_one("#storage-files", Static).update("")
            return
        it = self.storage_rows[row]
        t = Text(f"{it.label}\n", style="bold")
        t.append(f"{it.path}\n", style="dim")
        if it.kind == "engine":
            t.append("\nEngine source + build. Enter → Uninstall (models are kept).", style="dim")
        elif it.kind == "other":
            t.append("\nNot used by any model manifest: a leftover, a partial download or another tool's files.\n"
                     "d deletes it.\n\n", style="yellow")
        else:
            t.append_text(self._about(it))
            if not it.files:
                t.append("\n(no files)  Enter → Download",
                         style="dim")
            else:
                t.append("\n")
        for name, size in it.files:
            t.append(f"  {human(size):>10}  {name}\n")
        scr.query_one("#storage-files", Static).update(t)

    @staticmethod
    def _about(it: StorageItem) -> Text:
        t = Text(f"{it.note}\n", style="dim")
        if it.presets:
            t.append(f"Used by presets: {', '.join(it.presets)}\n")
        if _added(it):
            t.append(f"Added with Model setup: {it.model.file}\n")
            for src in it.model.sources:
                t.append(f"  hf.co/{src.repo}{'@' + src.revision if src.revision else ''} → {src.dest}\n")
        return t

    # ---------------------------------------------------------- actions --
    def _cursor_item(self) -> StorageItem | None:
        scr = self.main_screen
        if not scr or not self.storage_rows:
            return None
        r = scr.query_one("#storage-table", DataTable).cursor_row
        return self.storage_rows[r] if 0 <= r < len(self.storage_rows) else None

    def storage_mark(self) -> None:
        it = self._cursor_item()
        if not it:
            return
        if it.kind == "engine":
            self.notify("Engines are removed one at a time: Enter → Uninstall", severity="warning")
            return
        if not it.size:
            return
        self.storage_marked ^= {it.key}
        scr = self.main_screen
        t = scr.query_one("#storage-table", DataTable)
        r = t.cursor_row
        self._fill_storage_table(keep_key=it.key)
        if r + 1 < len(self.storage_rows):
            t.move_cursor(row=r + 1)

    def storage_toggle_all(self) -> None:
        self.storage_show_all = not self.storage_show_all
        if self.storage:
            self._show_storage(self.storage)

    def on_data_table_row_selected(self, ev: DataTable.RowSelected) -> None:
        if ev.data_table.id != "storage-table":
            return
        it = self._cursor_item()
        if not it:
            return
        if it.kind == "engine":
            if it.eng:
                self.act_uninstall(it.eng)
            return
        if it.kind == "other":
            choices = [("delete", f"Delete ({human(it.size)})", "red"), *self._batch_choices(it), ("cancel", "Cancel", "")]
            self.push_screen(ConfirmScreen(it.label, Text(f"{it.path}\n{it.note}\n"), choices, default=len(choices) - 1),
                             lambda r: self._storage_action(it, r))
            return
        choices = []
        if _added(it):
            choices.append(("params", "Make a profile (settings)…", "bold green"))
        if not it.present:
            choices.append(("download", "Resume download" if it.size else "Download", "bold green"))
        elif _added(it):
            choices.append(("download", "Download again / repair", ""))
        if it.size:
            choices.append(("verify", "Verify (size + sha256)", ""))
        if left := sum(p.stat().st_size for p in mdl.source_files(self.ctx, it.model)):
            choices.append(("originals", f"Delete the originals it was converted from ({human(left)})…", ""))
        if _added(it):
            choices.append(("remove", "Remove…", "red"))
        elif it.size:
            choices.append(("delete", f"Delete ({human(it.size)})", "red"))
        choices += self._batch_choices(it)
        choices.append(("cancel", "Cancel", ""))
        body = Text(f"{it.path}\n").append_text(self._about(it))
        self.push_screen(ConfirmScreen(it.label, body, choices, wide=_added(it)),
                         lambda r: self._storage_action(it, r))

    def _batch_choices(self, it: StorageItem) -> list[tuple[str, str, str]]:
        """The batch actions, so they are reachable with arrows + Enter (keys are shortcuts)."""
        out = []
        if it.size:
            out.append(("mark", "Unmark" if it.key in self.storage_marked else "Mark for a batch delete  (Space)", ""))
        marked = [i for i in self.storage_rows if i.key in self.storage_marked]
        if marked:
            out.append(("delete_marked", f"Delete the {len(marked)} marked ({human(sum(i.size or 0 for i in marked))})  (d)",
                        "red"))
        out.append(("toggle_all", ("Hide" if self.storage_show_all else "Show") + " models that aren't downloaded  (a)", ""))
        if self.storage and self.storage.wsl and self.storage.wsl.excessive:
            out.append(("wsl_disk", f"Give {human(self.storage.wsl.slack)} back to Windows: how to…  (w)", "yellow"))
        return out

    # ------------------------------------------------- WSL's disk file --
    @background
    def check_wsl_disk(self) -> None:
        """Tell the user when WSL's disk file holds much more than it needs; again only when it grew further."""
        d = diskspace.wsl_disk()
        if not d or not d.excessive:
            self._wsl_told = 0
        elif d.slack > self._wsl_told + 25 * diskspace.GIB:
            self._wsl_told = d.slack
            self._on_ui(self.notify, f"{d.summary}. How to: Models & storage → w", title="WSL disk", severity="warning",
                        timeout=20)

    def show_wsl_disk(self) -> None:
        d = diskspace.wsl_disk()
        if not d:
            self.notify("This isn't WSL, or its disk file can't be read from here: nothing to shrink")
            return

        def done(r: str | None) -> None:
            if r == "copy":
                self.copy_to_clipboard(d.commands)
                self.notify("Commands copied. Quit this program, then paste them in PowerShell", timeout=12)
        self.push_screen(ConfirmScreen("Give disk space back to Windows", diskspace.shrink_help(d),
                                       [("close", "Close", "bold"), ("copy", "Copy the commands", "")], wide=True), done)

    def _storage_action(self, it: StorageItem, action: str | None) -> None:
        if action == "mark":
            self.storage_mark()
        elif action == "delete_marked":
            self.storage_delete()
        elif action == "toggle_all":
            self.storage_toggle_all()
        elif action == "wsl_disk":
            self.show_wsl_disk()
        elif action == "delete":
            self._confirm_delete([it])
        elif it.eng and it.model:
            self._setup_model_do(it.eng, it.model, action)

    def storage_verify(self) -> None:
        it = self._cursor_item()
        if it and it.kind == "model" and it.size and it.eng and it.model:
            self._model_action(it.eng, it.model, "verify")

    def storage_delete(self) -> None:
        sel = [i for i in self.storage_rows if i.key in self.storage_marked]
        if not sel:
            it = self._cursor_item()
            if not it:
                return
            if it.kind == "engine":          # never one keypress away: engines go through Enter → Uninstall
                self.notify(f"{it.label}: Enter → Uninstall (d only deletes models and files)", severity="warning")
                return
            if not it.size:
                self.notify("Nothing on disk to delete", severity="warning")
                return
            sel = [it]
        self._confirm_delete(sel)

    def _confirm_delete(self, sel: list[StorageItem]) -> None:
        def blocked() -> bool:
            return any(i.eng and i.model and self.in_use(i.eng, i.model) for i in sel)
        if blocked():
            return
        total = sum(i.size or 0 for i in sel)
        body = Text()
        for i in sel:
            body.append(f"  {human(i.size):>10}  ", style="bold")
            body.append(f"{i.label}\n")
            body.append(f"              {str(i.path).replace(str(Path.home()), '~')}\n", style="dim")
        added = [i for i in sel if _added(i)]
        if added:
            body.append(f"\n{', '.join(i.model.name for i in added)}: added with Model setup, so "
                        f"{'it leaves' if len(added) == 1 else 'they leave'} the model lists too, with your presets "
                        "that run them (add again in Model setup).", style="yellow")
        body.append(f"\nFrees about {human(total)}. ", style="bold")
        body.append("Files another downloaded model also uses are kept. This can't be undone; "
                    "models can be downloaded again from here (a shows them).", style="dim")
        title = f"Delete {sel[0].label}?" if len(sel) == 1 else f"Delete {len(sel)} items?"
        self.push_screen(ConfirmScreen(title, body, [("cancel", "Cancel", "bold"), ("delete", "Delete", "red")]),
                         lambda r: r == "delete" and not blocked() and self._delete_items(sel))

    @work(thread=True, group="models")
    def _delete_items(self, sel: list[StorageItem]) -> None:
        done, errors = 0, []
        for it in sel:
            try:
                if it.eng and _added(it):
                    ms.remove(self.ctx, it.eng, it.model, files=True)   # added by you: gone from every list too
                elif it.kind == "model" and it.eng and it.model:
                    mdl.delete(self.ctx, it.eng, it.model)
                elif it.kind == "other":
                    delete_other(self.ctx, it.path)
                done += 1
            except Exception as exc:          # report and go on with the rest
                errors.append(f"{it.label}: {exc}")
        self.storage_marked -= {i.key for i in sel}
        msg = f"Deleted {done} of {len(sel)}" + (f" · {errors[0]}" if errors else "")
        self._on_ui(self.notify, msg, severity="error" if errors else "information")
        if any(_added(i) for i in sel):
            self._on_ui(self.reload_context)
        self._on_ui(self.disk_changed)
