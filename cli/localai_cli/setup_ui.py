"""Model setup view: the guided setup (engine → model → quantization and options → download →
settings → preset for this card), the models you added, and settings export/import.

All the logic is in modelsetup.py / backup.py (shared with `ik-local-ai-cli model ...`); this file
only drives the screens. Every action is a menu entry; network work runs in worker threads and
updates the UI through `_on_ui`.
"""
from __future__ import annotations

import time
from pathlib import Path

from rich.text import Text
from textual import work

from . import backup, hf
from . import catalog as cat
from . import models as mdl
from . import modelsetup as ms
from . import recommend as rec
from .background import background
from .diskspace import free_bytes
from .config import Engine
from .screens import ConfirmScreen, InputScreen, ParamScreen, PickScreen
from .views import MenuPane

MODE_TEXT = {
    "catalog": "runs the checkpoints its build lists (its own catalog), plus the curated ones",
    "repos": "runs the checkpoints its build lists, and versions of them you find on Hugging Face",
    "gguf": "runs any GGUF: search Hugging Face, or pick a curated model",
    "manifests": "runs its curated models",
}


def _mode_text(e: Engine) -> str:
    return MODE_TEXT.get("repos" if e.setup_repos else e.setup_models, e.setup_models)


def _search_help(e: Engine) -> str:
    if e.setup_models == "gguf":
        return ("Type a name (gemma-4-E4B, qwen3, gpt-oss…). Repos come most-downloaded first; each\n"
                "quantization is checked against this GPU before you pick it. Companion files are\n"
                "offered as options: mmproj-*.gguf (vision), mtp-*.gguf (MTP drafter).")
    return (f"Type a name, or paste a repository (owner/name or its link). {e.name} doesn't run every\n"
            f"format: matching ones come first, and it checks a repository before you can add it.\n"
            "If it can't run one, you are told why.")


def _fit_line(r: rec.QuantResult | None, base: float) -> Text:
    if r is None:
        return Text("fit unknown (no GPU selected or no memory data)", style="dim")
    t = Text.assemble((f"{rec.FIT_ICON[r.fit]} {rec.FIT_LABEL[r.fit]}", rec.FIT_STYLE[r.fit]),
                      f"  ~{base:.1f} GiB VRAM before context")
    if r.host_gib:
        t.append(f" · {r.host_gib:.1f} GiB host RAM")
    if r.context:
        t.append(f" · up to {r.context // 1024}K context")
    if r.estimated:
        t.append("  (estimate)", style="dim")
    if r.note:
        t.append(f"\n  {r.note}", style="yellow" if r.fit != rec.GPU else "dim")
    return t


class SetupMixin:
    """Mixed into the App: the Model setup view (#setup-menu) and its wizard."""

    # ------------------------------------------------------------- menu --
    def setup_view(self) -> MenuPane:
        return MenuPane("setup", "setup", 46, key=self.setup_key, build=self.build_setup_menu, detail=self.setup_detail,
                        act=self.setup_action)

    def setup_key(self) -> tuple:
        return (tuple(sorted(f"{e.id}/{m.id}" for e in self.ctx.engines.values() for m in e.models.values() if m.origin == "user")),
                tuple((j.id, j.status) for j in self.jobs.jobs[-5:]))

    def build_setup_menu(self) -> list:
        from textual.widgets.option_list import Option
        added = [(e, m) for e in self.ctx.engines.values() for m in e.models.values() if m.origin == "user"]
        opts = [Option(Text("✚ Set up a model (guided)…", style="bold green"), id="setup:wizard")]
        for e in [e for e in self.ctx.engines.values() if e.takes_repos and not e.scaffold]:
            opts.append(Option(f"⌕ Search Hugging Face ({e.name})…", id=f"setup:search:{e.id}"))
        opts.append(None)
        opts.append(Option(Text(f"Models you added ({len(added)})", style="bold"), id="setup:hdr", disabled=True))
        for e, m in added:
            s = mdl.status(m, self.ctx.cfg.models_dir)
            opts.append(Option(Text.assemble(("  ✓ " if s.present else "  ○ ", "green" if s.present else ""),
                                             m.name[:40], (f"  {e.name}", "dim")), id=f"setup:m:{e.id}:{m.id}"))
        opts += [None, Option("↻ Refresh engine model lists", id="setup:catalogs")]
        return opts

    def setup_detail(self, oid: str | None) -> Text:
        t = Text()
        oid = oid or ""
        if oid == "setup:wizard":
            t.append("Guided model setup\n\n", style="bold")
            t.append("1. Engine — what runs the model on your GPU.\n"
                     "2. Model — curated models, the engine's own list, or a Hugging Face search.\n"
                     "3. Quantization — each shows whether it fits this machine (Recommended's fit).\n"
                     "4. Options — n-gram/engram table, vision projector, MTP drafter, when the model has them.\n"
                     "5. Download — resumable; follow it in Downloads or Logs.\n"
                     "6. Settings — context, parallel requests, KV cache, MTP, vision… with safe defaults for\n"
                     "   this machine and a live memory estimate.\n"
                     "7. Profile — saved for this card; it shows up in Model profiles and the provider.\n\n")
            t.append("Everything you add lives in ~/.config/ik-local-ai (kept by updates; Export saves it).\n"
                     "Agents: `ik-local-ai-cli model guide` runs the same steps from the command line.", style="dim")
            for e in self.ctx.engines.values():
                if not e.scaffold:
                    t.append(f"\n\n{e.name}", style="bold")
                    t.append(f" — {_mode_text(e)}", style="dim")
                    c = cat.load(e) if e.setup_models == "catalog" else None
                    if c:
                        t.append(f"\n  catalog: {len(c.models)} models from {c.engine_version} "
                                 f"({'your build' if c.live else 'shipped list'}, {c.generated})", style="dim")
        elif oid.startswith("setup:search:"):
            e = self.ctx.engines[oid.split(":", 2)[2]]
            t.append(f"Search Hugging Face for {e.name}\n\n", style="bold")
            t.append(_search_help(e))
        elif oid.startswith("setup:m:"):
            _, _, eid, mid = oid.split(":", 3)
            e = self.ctx.engines.get(eid)
            m = e.models.get(mid) if e else None
            if m:
                s = mdl.status(m, self.ctx.cfg.models_dir)
                t.append(f"{m.name}\n", style="bold")
                t.append(f"{e.name} · {m.description}\n\n", style="dim")
                t.append(f"On disk: {mdl.fmt_size(s.size)} · {s.note}\n")
                t.append(f"Manifest: {m.file}\n", style="dim")
                for src in m.sources:
                    t.append(f"  hf.co/{src.repo}{'@' + src.revision if src.revision else ''} → {src.dest}\n", style="dim")
                users = [p for prof in e.profiles for p in prof.presets if p.model == m.id]
                t.append("\nPresets: " + (", ".join(f"{p.id} ({p.name})" for p in users) if users else "none yet") + "\n")
                t.append("\nEnter: download, make a profile, or remove it from the list.", style="dim")
        elif oid == "setup:export":
            t.append("Export settings\n\n", style="bold")
            t.append("One zip with config.toml, gpus.toml, the UI settings, your presets, the models you\n"
                     "added (their manifests, not the weights), card headers, benchmark results and the\n"
                     "activity log. Keep it before an uninstall or an OS reinstall.")
        elif oid == "setup:import":
            t.append("Import settings\n\n", style="bold")
            t.append("Restores an export. The current settings are saved to the data folder's backups/ first.\n"
                     "On another machine, keep its own models folder and GPU list (the default choice).")
        elif oid == "setup:catalogs":
            t.append("Refresh engine model lists\n\n", style="bold")
            t.append("Asks each installed catalog engine for the models its build supports on this card.\n"
                     "Runs by itself after every engine install or update.")
            for e in self.ctx.engines.values():
                if e.setup_models == "catalog":
                    c = cat.load(e)
                    t.append(f"\n{e.name}: " + (f"{len(c.models)} models, {c.engine_version}, "
                                                f"{'your build' if c.live else 'shipped list'} ({c.generated})" if c else "none"),
                             style="dim")
        return t

    def setup_action(self, oid: str) -> None:
        if oid == "setup:wizard":
            self.setup_pick_engine()
        elif oid.startswith("setup:search:"):
            e = self.ctx.engines.get(oid.split(":", 2)[2])
            if e:
                self.setup_search(e)
        elif oid.startswith("setup:m:"):
            _, _, eid, mid = oid.split(":", 3)
            e = self.ctx.engines.get(eid)
            if e and mid in e.models:
                self.setup_model_menu(e, e.models[mid])
        elif oid == "setup:export":
            self.setup_export()
        elif oid == "setup:import":
            self.setup_import()
        elif oid == "setup:catalogs":
            self._setup_refresh_catalogs()

    # ---------------------------------------------------------- 1. engine --
    def setup_pick_engine(self) -> None:
        items = []
        for e in self.ctx.engines.values():
            if e.scaffold:
                continue
            sup = e.support_for(self.ctx.gpu).status
            items.append((e.id, Text.assemble((e.name, "bold"), f"   {e.setup_models}",
                                              (f"   {sup}", "green" if sup == "supported" else "yellow" if sup == "experimental" else "red")),
                           False))

        def detail(eid: str) -> Text:
            e = self.ctx.engines[eid]
            s = e.support_for(self.ctx.gpu)
            t = Text.assemble((f"{e.name}\n", "bold"), (e.summary + "\n\n", ""),
                              (f"Models: {_mode_text(e)}\n", ""),
                              (f"On this GPU: {s.status}. {s.notes}\n", "dim"))
            t.append(f"Settings it offers: {', '.join(p.label for p in e.setup_params) or 'context, slots'}\n", style="dim")
            info = self.engine_info.get(e.id)
            if info is not None and not info.version:
                t.append("\nNot installed yet: you can add models now and install it from Engine settings.\n", style="yellow")
            return t

        def picked(eid: str | None) -> None:
            if eid:
                e = self.ctx.engines[eid]
                if e.support_for(self.ctx.gpu).status == "unsupported":
                    self.notify(f"{e.name} is unsupported on {self.ctx.gpu.name if self.ctx.gpu else 'this GPU'}",
                                severity="warning")
                self.setup_pick_model(e)
        self.push_screen(PickScreen("Model setup — 1. Engine", items, detail), picked)

    # ----------------------------------------------------------- 2. model --
    def setup_pick_model(self, e: Engine) -> None:
        self.notify(f"Reading {e.name}'s models…", timeout=3)
        self._setup_load_candidates(e)

    @background
    def _setup_load_candidates(self, e: Engine) -> None:
        try:
            cands = ms.candidates(self.ctx, e)
            fits = {c.id: (ms.evaluate(self.ctx, e, c), ms.base_gib(c)) for c in cands}
        except Exception as exc:
            self._on_ui(self.notify, f"Could not read {e.name}'s models: {exc}", severity="error")
            return
        self._on_ui(self._setup_show_candidates, e, cands, fits, f"Model setup — 2. Model ({e.name})", True)

    def _setup_show_candidates(self, e: Engine, cands: list, fits: dict, title: str, offer_search: bool) -> None:
        by_id = {c.id: c for c in cands}
        items: list = []
        if offer_search and e.takes_repos:
            items.append(("search", Text("⌕ Search Hugging Face…", style="bold cyan"), False))
            items.append((None, Text(""), True))
        order = sorted(cands, key=lambda c: (c.origin not in ("added", "curated"), rec.FIT_RANK.get(
            fits[c.id][0].fit if fits[c.id][0] else rec.NONE, 3), c.family, c.file_gib))
        last = None
        for c in order:
            grp = "Yours and curated" if c.origin in ("added", "curated") else \
                ("From the engine's catalog" if c.origin == "catalog" else "Hugging Face")
            if grp != last:
                items.append((None, Text(grp, style="bold underline"), True))
                last = grp
            r = fits[c.id][0]
            fit = r.fit if r else rec.NONE
            have = c.manifest and mdl.status(c.manifest, self.ctx.cfg.models_dir).present
            items.append((c.id, Text.assemble((f"{rec.FIT_ICON[fit]} ", rec.FIT_STYLE[fit]), c.name[:58],
                                              (f"  {c.size_gib:.1f} GiB", "dim"), ("  ✓ downloaded" if have else "", "green"),
                                              (f"  {c.badge}" if c.badge else "", "cyan"),
                                              ("  converted here" if c.made and not have else "", "cyan")), False))
        if not cands:
            items.append((None, Text("No models listed", style="dim"), True))

        def detail(cid: str) -> Text:
            if cid == "search":
                return Text(_search_help(e))
            c = by_id[cid]
            r, base = fits[cid]
            t = Text.assemble((f"{c.name}\n", "bold"), (f"{c.description}\n\n" if c.description else "\n", "dim"))
            t.append_text(_fit_line(r, base))
            t.append(f"\n\nFiles: {c.size_gib:.1f} GiB" + (f" ({c.host_gib:.1f} in host RAM)" if c.host_gib else ""))
            if c.capabilities or c.features:
                t.append(f"\nCan do: {', '.join(c.capabilities + c.features)}")
            if c.license:
                t.append(f"\nLicence: {c.license}")
            for s in c.sources:
                t.append(f"\n  hf.co/{s.repo}{'@' + s.revision if s.revision else ''}", style="dim")
            for g in c.options:
                t.append(f"\nOption — {g.label}: " + " | ".join(ch.label for ch in g.choices), style="dim")
            for n in c.notes[:3]:
                t.append(f"\n· {n}", style="dim")
            return t

        def picked(cid: str | None) -> None:
            if cid == "search":
                self.setup_search(e)
            elif cid:
                self.setup_options(e, by_id[cid], {})
        self.push_screen(PickScreen(title, items, detail, hint="↑/↓ move · Enter pick · Esc back"), picked)

    def setup_search(self, e: Engine) -> None:
        self.push_screen(InputScreen(f"Search Hugging Face — models for {e.name}", "A model name, or a repository: owner/name",
                                     placeholder="model name or owner/name"),
                         lambda q: q and self._setup_search(e, q))

    @background
    def _setup_search(self, e: Engine, query: str) -> None:
        if repo := hf.repo_id(query):
            self._setup_open_repo(e, repo)
            return
        try:
            hits = hf.search(query, 25, e.setup_search)
        except Exception as exc:
            self._on_ui(self.notify, f"Hugging Face search failed: {exc}", severity="error")
            return
        self._on_ui(self._setup_show_hits, e, query, hits)

    def _setup_show_hits(self, e: Engine, query: str, hits: list) -> None:
        if not hits:
            self.notify(f"No repositories match '{query}'", severity="warning")
            return
        items = [(h.id, Text.assemble((h.id, "bold"), (f"   {h.kind}" if h.kind else "", "cyan"),
                                      (f"   {h.downloads:,} downloads · {h.likes} likes", "dim")), False)
                 for h in hits]

        def detail(rid: str) -> Text:
            h = next(x for x in hits if x.id == rid)
            return Text(f"{h.id}\n{h.downloads:,} downloads · {h.likes} likes · updated {h.updated or '?'}\n"
                        f"{h.pipeline or ''}\n\nEnter: see what {e.name} can run from it, checked against this GPU.")
        self.push_screen(PickScreen(f"Hugging Face: {query}", items, detail),
                         lambda rid: rid and self._setup_open_repo(e, rid))

    @background
    def _setup_open_repo(self, e: Engine, repo_id: str, revision: str = "main") -> None:
        self._on_ui(self.notify, f"Reading {repo_id} (file list and headers)…", timeout=4)
        try:
            cands = ms.repo_candidates(self.ctx, e, repo_id, revision)
            fits = {c.id: (ms.evaluate(self.ctx, e, c), ms.base_gib(c)) for c in cands}
        except ms.PickBranch as exc:
            self._on_ui(self._setup_pick_branch, e, repo_id, exc.branches)
            return
        except Exception as exc:
            self._on_ui(self.push_screen, ConfirmScreen(f"{e.name} can't run this", str(exc), [("ok", "Close", "bold")]))
            return
        self._on_ui(self._setup_show_candidates, e, cands, fits, f"{repo_id} — 3. Quantization", False)

    def _setup_pick_branch(self, e: Engine, repo_id: str, branches: list[dict]) -> None:
        items = [(b["name"], Text.assemble((b["name"], "bold"), (f"   {b['size_gib']} GiB", "dim")), False) for b in branches]
        self.push_screen(PickScreen(f"{repo_id} — size (branch)", items,
                                    lambda b: Text(f"{b}\n\nThis repository keeps each size on its own branch.\nEnter: check it for {e.name}.")),
                         lambda b: b and self._setup_open_repo(e, repo_id, b))

    # --------------------------------------------------------- 3. options --
    def setup_options(self, e: Engine, c: ms.Candidate, picks: dict[str, str]) -> None:
        pending = [g for g in c.options if g.id not in picks]
        if not pending:
            if c.manifest and mdl.status(c.manifest, self.ctx.cfg.models_dir).present:
                self.setup_confirm(e, c, picks, None)       # nothing to download
            else:
                self.notify("Checking the files on Hugging Face…", timeout=4)
                self._setup_check(e, c, picks)
            return
        g = pending[0]
        items = [(ch.id, Text.assemble((ch.label, "bold" if ch.default else ""), ("  (default)" if ch.default else "", "dim")),
                  False) for ch in g.choices]

        def detail(chid: str) -> Text:
            p = {**picks, g.id: chid}
            t = Text.assemble((f"{g.label}\n", "bold"), (f"{g.help}\n\n" if g.help else "\n", "dim"))
            t.append_text(_fit_line(ms.evaluate(self.ctx, e, c, p), ms.base_gib(c, p)))
            return t

        def picked(chid: str | None) -> None:
            if chid:
                self.setup_options(e, c, {**picks, g.id: chid})
        self.push_screen(PickScreen(f"{c.name} — option: {g.label}", items, detail,
                                    start=g.default().id), picked)

    @background
    def _setup_check(self, e: Engine, c: ms.Candidate, picks: dict[str, str]) -> None:
        try:
            c2, chk = ms.check_sources(c, picks, eng=e)
        except Exception as exc:
            c2, chk = c, ms.SourceCheck(False, [f"can't check the sources: {exc}"])
        self._on_ui(self.setup_confirm, e, c2, picks, chk)

    def setup_confirm(self, e: Engine, c: ms.Candidate, picks: dict[str, str], chk=None) -> None:
        srcs, _, gpu, host, _ = ms.resolve(c, picks)
        r = ms.evaluate(self.ctx, e, c, picks)
        present = bool(c.manifest and mdl.status(c.manifest, self.ctx.cfg.models_dir).present)
        free = free_bytes(self.ctx.cfg.models_dir) / 2**30
        t = Text.assemble((f"{c.name}\n", "bold"), (f"{c.description}\n\n" if c.description else "\n", "dim"))
        t.append_text(_fit_line(r, ms.base_gib(c, picks)))
        size = chk.remote_gib if chk and chk.remote_gib else gpu + host
        t.append(f"\n\nDownload: {size:.1f} GiB" + (" (as listed on Hugging Face)" if chk and chk.remote_gib else "")
                 + f" into {self.ctx.cfg.models_dir} ({free:.0f} GiB free)\n")
        made = 0 if present or not c.made else gpu
        if made:
            t.append(f"Then: converted on this machine, {made:.1f} GiB more. {c.made_note} You can stop it and go on later.\n"
                     "Afterwards you are asked whether to delete the originals.\n", style="yellow")
        for f in (chk.fixes if chk else []):
            t.append(f"✔ fixed: {f}\n", style="yellow")
        for p in (chk.problems if chk else []):
            t.append(f"✖ {p}\n", style="bold red")
        for w in (chk.warnings if chk else []):
            t.append(f"⚠ May not run here: {w}\n", style="bold yellow")
        for s in srcs:
            t.append(f"  hf.co/{s.repo}{'@' + s.revision if s.revision else ''}  [{', '.join(s.include[:4])}"
                     f"{'…' if len(s.include) > 4 else ''}] → {s.dest}\n", style="dim")
        for g in c.options:
            ch = next((x for x in g.choices if x.id == picks.get(g.id)), g.default())
            t.append(f"{g.label}: {ch.label}\n")
        if size + made > free:
            t.append("\n⚠ not enough free disk space for the download" + (" and the conversion" if made else "") + "\n", style="red")
        if r and r.fit == rec.NONE:
            t.append("\n⚠ it doesn't fit this machine; you can still add it (for another GPU, or to try)\n", style="yellow")
        if c.license:
            t.append(f"\nLicence: {c.license} — check it allows your use.\n", style="dim")
        if c.manifest:
            choices = ([("params", "Continue: settings and preset", "bold green")] if present else
                       [("download", "Download, then settings and preset", "bold green"),
                        ("params", "Settings and preset now (download later)", "")])
        else:
            choices = [("download", "Add, download, then settings and preset", "bold green"),
                       ("params", "Add, settings and preset now (download later)", ""),
                       ("add", "Add only", "")]
        if chk and not chk.ok:            # the files aren't the model: don't add or download it
            t.append("\nThe model's files aren't where its listing says, so it can't be set up. Pick another "
                     "model, or report it to the engine (its catalog entry is wrong).\n", style="red")
            choices = []
        choices.append(("cancel", "Cancel", ""))
        self.push_screen(ConfirmScreen(f"Model setup — {'add' if not c.manifest else 'use'} {c.name}?", t, choices,
                                       wide=True), lambda res: self._setup_do(e, c, picks, res))

    def _setup_do(self, e: Engine, c: ms.Candidate, picks: dict[str, str], res: str | None) -> None:
        if res in (None, "cancel"):
            return
        try:
            m = ms.add(self.ctx, e, c, picks)
        except Exception as exc:
            self.notify(f"Could not add {c.name}: {exc}", severity="error", timeout=15)
            return
        self.reload_context()
        e = self.ctx.engines[e.id]
        m = e.models[m.id]
        self.rebuild_menus()
        if res == "download":
            self._model_action(e, m, "download")
        if res == "add":
            self.notify(f"Added {m.name}: Model setup → Models you added", timeout=8)
            return
        self.setup_params(e, m)

    # ------------------------------------------------- 4. settings + preset --
    def setup_params(self, e: Engine, m) -> None:
        vals, why = ms.safe_values(self.ctx, e, m)
        ps = ms.params(e, m, self.ctx.cfg.models_dir)
        title = f"{m.name} on {self.ctx.gpu.name if self.ctx.gpu else 'no GPU'} — settings ({e.name})"
        self.push_screen(ParamScreen(title, ps, vals, lambda v: ms.estimate(self.ctx, e, m, v), why, vals),
                         lambda res: res is not None and self._setup_name(e, m, res))

    def _setup_name(self, e: Engine, m, values: dict[str, str]) -> None:
        try:
            suggested = ms.suggest_name(self.ctx, e, m, values)
        except Exception:
            suggested = "Custom"
        self.push_screen(InputScreen("Name the profile", "What it is for, e.g. Agents, Long context, Chat. Suggested from "
                                     "your settings and unique for this model; change it if you like. The title is "
                                     "generated from the model and settings.", value=suggested),
                         lambda name: name and self._setup_save(e, m, values, name))

    def _setup_save(self, e: Engine, m, values: dict[str, str], name: str) -> None:
        try:
            pid, path = ms.save_preset(self.ctx, e, m, values, name)
        except Exception as exc:
            self.notify(f"Could not save the preset: {exc}", severity="error", timeout=15)
            return
        self.reload_context()
        found = self.ctx.find_preset(pid)
        if found:
            self.selected = found[2]
        self.rebuild_menus()
        present = mdl.status(m, self.ctx.cfg.models_dir).present
        self.notify(f"Profile saved: {found[2].name if found else pid} — Model profiles"
                    + ("" if present else " (start it once the download finishes)"), timeout=12)

    # ------------------------------------------------------ models you added --
    def setup_model_menu(self, e: Engine, m) -> None:
        s = mdl.status(m, self.ctx.cfg.models_dir)
        choices = [("params", "Make a profile (settings)…", "bold green"),
                   ("download", "Resume download" if s.size and not s.present else
                    ("Download again / repair" if s.present else "Download"), ""),
                   ("verify", "Verify (size + sha256)", "")]
        if left := sum(p.stat().st_size for p in mdl.source_files(self.ctx, m)):
            choices.append(("originals", f"Delete the originals it was converted from ({mdl.fmt_size(left)})…", ""))
        choices += [
                   ("remove", "Remove…", "red"), ("cancel", "Cancel", "")]
        self.push_screen(ConfirmScreen(m.name, self.setup_detail(f"setup:m:{e.id}:{m.id}"), choices, wide=True),
                         lambda r: self._setup_model_do(e, m, r))

    def _setup_model_do(self, e: Engine, m, r: str | None) -> None:
        if r == "params":
            self.setup_params(e, m)
        elif r in ("download", "verify"):
            self._model_action(e, m, r)
        elif r == "originals":
            self.ask_originals(e, m)
        elif r == "remove":
            if self.in_use(e, m):
                return
            users = [p.id for prof in e.profiles for p in prof.presets if p.model == m.id]
            size = mdl.status(m, self.ctx.cfg.models_dir).size
            body = (f"Forgets {m.name} ({m.file.name})"
                    + (f" and deletes your presets that run it: {', '.join(users)}" if users else "") + ".\n\n"
                    + (f"Its files ({mdl.fmt_size(size)}) can go too; files another model uses stay."
                       if size else "Nothing of it is on disk."))
            choices = ([("files", f"Remove and delete its files ({mdl.fmt_size(size)})", "bold red")] if size else []) + \
                [("go", "Remove" + (", keep the files" if size else ""), "red"), ("cancel", "Cancel", "bold")]
            self.push_screen(ConfirmScreen(f"Remove {m.name}?", body, choices, default=len(choices) - 1),
                             lambda x: x in ("go", "files") and not self.in_use(e, m) and self._setup_remove(e, m, x == "files"))

    def ask_originals(self, e: Engine, m) -> None:
        """A converted model is done: the files it was made from are usually no longer wanted."""
        size = sum(p.stat().st_size for p in mdl.source_files(self.ctx, m))
        if not size:
            return
        self.push_screen(ConfirmScreen(
            f"{m.name} is ready. Delete the originals?",
            f"The files it was converted from take {mdl.fmt_size(size)} and aren't needed to run it. Converting it again, or with "
            "another size, would download them again.",
            [("delete", f"Delete the originals ({mdl.fmt_size(size)})", "bold"), ("keep", "Keep them", "")]),
            lambda r: r == "delete" and self._delete_originals(e, m))

    @background
    def _delete_originals(self, e: Engine, m) -> None:
        try:
            freed = mdl.delete_sources(self.ctx, e, m)
        except OSError as exc:
            self._on_ui(self.notify, f"Delete failed: {exc}", severity="error")
            return
        self._on_ui(self.notify, f"Deleted the originals of {m.name} ({mdl.fmt_size(freed)})")
        self._on_ui(self.disk_changed)

    @work(thread=True, group="setup")
    def _setup_remove(self, e: Engine, m, files: bool = False) -> None:
        try:
            gone = ms.remove(self.ctx, e, m, files=files)
        except Exception as exc:
            self._on_ui(self.notify, str(exc), severity="error")
            return
        self._on_ui(self._setup_removed, m, gone, files)

    def _setup_removed(self, m, gone: list[str], files: bool) -> None:
        self.reload_context()
        self.rebuild_menus()
        self.notify(f"Removed {m.name}" + (" and its files" if files else "")
                    + (f"; presets removed: {', '.join(gone)}" if gone else ""))
        self.disk_changed()

    # ------------------------------------------------------ export / import --
    def setup_export(self) -> None:
        default = str(Path.home() / backup.default_name())
        self.push_screen(InputScreen("Export settings", "Where to write the zip (a folder or a .zip path):", value=default),
                         lambda p: p and self._setup_export(p))

    @work(thread=True, group="setup")
    def _setup_export(self, path: str) -> None:
        try:
            dest, n = backup.export(Path(path))
            self._on_ui(self.notify, f"Saved {n} files to {dest}", timeout=12)
        except Exception as exc:
            self._on_ui(self.notify, f"Export failed: {exc}", severity="error", timeout=15)

    def setup_import(self) -> None:
        def ok(p: str) -> str | None:
            try:
                backup.inspect(Path(p))
            except Exception as exc:
                return str(exc)
            return None
        self.push_screen(InputScreen("Import settings", "Path of an ik-local-ai settings export (.zip):",
                                     placeholder="~/ik-local-ai-settings-….zip", validate=ok),
                         lambda p: p and self._setup_import_confirm(p))

    def _setup_import_confirm(self, path: str) -> None:
        info = backup.inspect(Path(path))
        files = info.get("files", [])
        t = Text.assemble((f"{Path(path).name}\n", "bold"),
                          f"made {info.get('created')} on {info.get('machine')} ({info.get('platform', '')[:60]})\n"
                          f"ik-local-ai-cli {info.get('cli_version')} · {len(files)} files\n\n")
        for f in files[:20]:
            t.append(f"  {f}\n", style="dim")
        t.append("\nYour current settings are saved to backups/ first.", style="dim")
        self.push_screen(ConfirmScreen("Import settings?", t, [
            ("keep", "Restore presets, added models and settings (keep this machine's paths and GPUs)", "bold green"),
            ("all", "Restore everything, also config.toml and gpus.toml (same machine / reinstall)", ""),
            ("cancel", "Cancel", "")], wide=True), lambda r: r in ("keep", "all") and self._setup_import(path, r == "all"))

    @work(thread=True, group="setup")
    def _setup_import(self, path: str, paths: bool) -> None:
        try:
            res = backup.import_(Path(path), paths=paths)
        except Exception as exc:
            self._on_ui(self.notify, f"Import failed: {exc}", severity="error", timeout=15)
            return
        self._on_ui(self.reload_context)
        self.rebuild_menus()
        self._on_ui(self.notify, f"Restored {len(res.restored)} files"
                    + (f", merged presets {', '.join(res.merged_presets)}" if res.merged_presets else "")
                    + f". Previous settings: {res.backup}", timeout=15)

    @background
    def _setup_refresh_catalogs(self) -> None:
        done = []
        for e in list(self.ctx.engines.values()):
            if e.setup_models != "catalog":
                continue
            t0 = time.time()
            err = cat.refresh(self.ctx, e, log=lambda s: None)
            done.append(f"{e.name}: {err}" if err else f"{e.name}: {len(cat.load(e).models)} models ({time.time() - t0:.0f}s)")
        self.rebuild_menus()
        self._on_ui(self.notify, "; ".join(done) or "No catalog engines", timeout=12)
