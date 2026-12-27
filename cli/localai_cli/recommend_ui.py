"""Recommended view: which models fit this machine, from recommend.py."""
from __future__ import annotations

from rich.text import Text
from textual.widgets.option_list import Option

from . import membench, memmap
from . import recommend as rec
from .background import background
from .views import MenuPane

WIDTH = 46                  # columns of the list


class RecommendMixin:
    """Part of LocalAIApp."""

    recs: tuple | None = None                # (system info, entries, installed engines)
    _rec_maps: dict = {}                     # entry key -> memory map of its best quantization
    _recs_busy = _recs_failed = False
    _recs_sig: tuple = ()

    def recommend_view(self) -> MenuPane:
        return MenuPane("recommend", "rec", WIDTH, key=self.rec_key, build=self.build_rec_menu, detail=self.rec_detail,
                        act=self.rec_action, opened=self.refresh_recommendations, rescan=self.refresh_recommendations)

    def refresh_recommendations(self) -> None:
        if not self._recs_busy:
            self._recs_busy = True
            self._recs_failed = False
            self._compute_recs()

    @background
    def _compute_recs(self) -> None:
        try:
            installed = {e: bool(i.version) for e, i in self.engine_info.items()}
            self._recs_sig = tuple(sorted(installed.items()))
            si = rec.system_info(self.ctx)
            result = (si, rec.entries(self.ctx, si, installed), installed)
            self._rec_maps = {e.key: self._rec_map(e) for e in result[1]}
        except Exception as exc:
            result = None
            self._recs_failed = True       # don't retry on every tick; r retries
            self._on_ui(self.notify, f"Recommendations failed: {exc}", severity="error")
        finally:
            self._recs_busy = False
        self._on_ui(self._set_recs, result)

    def _rec_map(self, e) -> memmap.MemoryMap | None:
        b = e.best()
        try:
            return memmap.recommended(self.ctx, e.engine, b) if b else None
        except Exception:                     # a damaged model file: its numbers are still in the table
            return None

    def _set_recs(self, result) -> None:
        self.recs = result
        self.tick()

    def rec_key(self) -> int | None:
        if self.recs is None:
            if not self._recs_busy and not self._recs_failed:
                self.refresh_recommendations()
            return None                                # keep the old list meanwhile
        if self._recs_sig != tuple(sorted((e, bool(i.version)) for e, i in self.engine_info.items())) \
                and not self._recs_busy:
            self.refresh_recommendations()    # engine checks finished or changed since the last pass
        return id(self.recs)

    def build_rec_menu(self) -> list:
        ents = self.recs[1]
        opts: list = [Option(Text("⌂  This machine", style="bold"), id="rec:sys")]
        for eng_id in dict.fromkeys(e.engine.id for e in ents):
            group = [e for e in ents if e.engine.id == eng_id]
            opts += [None, Option(Text(group[0].engine.name, style="bold underline"), disabled=True)]
            for fit in (rec.GPU, rec.PARTIAL, rec.NONE):
                rows = [e for e in group if e.fit == fit]
                if not rows:
                    continue
                opts.append(Option(Text(f" {rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]}", style=f"bold {rec.FIT_STYLE[fit]}"),
                                   disabled=True))
                for e in rows:
                    b = e.best()
                    line = Text(f"    {e.family}")
                    if b:
                        tail = f" · {b.context // 1024}K" if b.context else ""
                        room = max(4, 36 - len(e.family) - len(tail))
                        q = b.quant.name if len(b.quant.name) <= room else b.quant.name[:room - 1] + "…"
                        line.append(f"  {q}{tail}", style="dim")
                    opts.append(Option(line, id=f"rec:m:{e.key}"))
        return opts

    def _find_entry(self, oid: str):
        if not self.recs or not oid.startswith("rec:m:"):
            return None
        return next((e for e in self.recs[1] if e.key == oid[6:]), None)

    def rec_detail(self, oid: str | None) -> Text:
        if self.recs is None:
            return Text("Recommendations failed: r to retry" if self._recs_failed else "Looking at this machine…", style="yellow")
        si, _, installed = self.recs
        t = Text()
        e = self._find_entry(oid or "")
        if e is None:
            t.append("This machine\n", style="bold")
            t.append(f"  platform  {si.platform} · {si.arch}\n  CPU       {si.cpu} · {si.cores} threads\n"
                     f"            features: {si.cpu_features()}\n  RAM       {si.ram_gib:.0f} GiB visible"
                     + (" to WSL (.wslconfig sets it)" if si.platform == "wsl" else "") + "\n")
            for g in si.gpus:
                t.append(f"  GPU {g.id}  {g.name} · {g.vendor}/{g.arch} · {g.vram_gib:.0f} GiB\n")
            if not si.gpus:
                t.append("  no GPUs registered: Engine settings → GPU → Detect\n", style="yellow")
            t.append("\nHow fit is decided\n", style="bold")
            t.append(f"Each quantization of each model is checked on every GPU with the memory data in its "
                     f"manifest: VRAM before any context, plus the KV cache per token, plus host-RAM tables. "
                     f"Models may plan {rec.COMFORT:.0%} of a GPU's VRAM (the rest is for the driver, display and "
                     f"other apps) and the host RAM minus {rec.RAM_RESERVE_GIB:.0f} GiB.\n\n", style="dim")
            for fit, what in ((rec.GPU, f"weights and at least {rec.MIN_CONTEXT // 1024}K tokens of context fit in VRAM"),
                              (rec.PARTIAL, "only with part of the weights in host RAM (slower), or only a short context"),
                              (rec.NONE, "not even that, with any quantization")):
                t.append(f"  {rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]:<15}", style=rec.FIT_STYLE[fit])
                t.append(f" {what}\n")
            t.append("\nThe list is grouped by engine. Highlight a model for its uses and the largest recommended "
                     "context per quantization; Enter selects its best preset. r = refresh.", style="dim")
        else:
            self._rec_entry_detail(t, e, si, installed)
        return t

    def _rec_entry_detail(self, t: Text, e, si, installed) -> None:
        fit = e.fit
        t.append(f"{e.family}\n", style="bold")
        t.append(f"  {e.engine.name} · ", style="dim")
        t.append(f"{rec.FIT_ICON[fit]} {rec.FIT_LABEL[fit]}\n", style=f"bold {rec.FIT_STYLE[fit]}")
        b = e.best()
        m0 = e.engine.models.get(b.manifest) if b and b.manifest else None
        m0 = m0 or e.manifests[0]
        if m0.params or m0.arch:
            t.append(f"  {m0.params} parameters · {m0.arch}\n", style="dim")
        if (mm := self._rec_maps.get(e.key)) and mm.parts:
            t.append("\n").append_text(memmap.render(mm, max(32, min(60, self.size.width - WIDTH - 38)), layers=False))
        t.append("\nGood for\n", style="bold")
        for u in e.uses:
            t.append(f"  • {rec.USES[u]}", style="")
            t.append(f" — {rec.use_reason(u, e)}\n", style="dim")
        for b in dict.fromkeys(e.blockers):
            t.append(f"  {b}\n", style="red")
        multi = len({r.gpu.id for r in e.results}) > 1
        cur_gpu = None
        if e.results:
            t.append("\nQuantizations\n", style="bold")
            t.append(f"    {'quantization':<22} {'max ctx':>7} {'GPU GiB':>8} {'RAM GiB':>8}\n", style="dim")
        for r in e.results:
            if multi and r.gpu.id != cur_gpu:
                cur_gpu = r.gpu.id
                t.append(f"  on {r.gpu.name} ({r.gpu.id})\n", style="bold dim")
            t.append(f"  {rec.FIT_ICON[r.fit]} ", style=rec.FIT_STYLE[r.fit])
            name = r.quant.name if len(r.quant.name) <= 22 else r.quant.name[:21] + "…"
            t.append(f"{name:<22}", style="bold" if r.manifest else "")
            t.append(f" {(str(r.context // 1024) + 'K') if r.context else '—':>7}", style="bold" if r.context else "dim")
            t.append(f" {r.vram_gib:8.1f} {r.host_gib:8.1f}", style="dim")
            t.append(("  est." if r.estimated else "") + ("" if r.manifest else " · not packaged") + "\n", style="dim")
            if r.note:
                t.append(f"      {r.note}\n", style="yellow" if r.fit == rec.PARTIAL else "dim")
        if e.results:
            t.append("  max ctx: the largest context that keeps the model within the plan (GPU and RAM are the "
                     "memory at that context). est. = estimated from file sizes; the rest is measured on this "
                     "engine. Not packaged = published, but no manifest here yet.\n", style="dim")
        b = e.best()
        if b and b.fit != rec.NONE:
            s = membench.load(b.gpu)
            lim = rec.speed_limit(b, s)
            t.append("\nSpeed  ", style="bold")
            if lim:
                t.append(f"{b.quant.name}: memory speed allows about {lim:,.0f} tok/s for one chat without drafting"
                         f"{' (MoE: expect well below it)' if b.read_share < 0.5 else ''}\n")
            else:
                t.append("no estimate for this model\n" if s else
                         "not known yet: Benchmarks → Measure memory speed (10 s)\n", style="dim")
        if b:
            t.append("\nNext  ", style="bold")
            step = rec.next_step(e, b, installed, self.ctx.cfg.models_dir)
            t.append(f"{b.quant.name}: {step}\n", style="green" if step.startswith("ready") else "yellow")
        if e.presets:
            t.append("\nPresets\n", style="bold")
            for gpu, p in e.presets:
                mark = "●" if self.selected and p.id == self.selected.id else " "
                ctxp = p.env.get(e.engine.context_env, "") if e.engine.context_env else ""
                t.append(f"  {mark} {p.name}", style="bold" if mark == "●" else "")
                t.append(f"  ({p.id}" + (f", {int(ctxp) // 1024}K" if ctxp.isdigit() else "") +
                         (f", {gpu.id}" if multi else "") + ")", style="dim")
                lim = max((r.context for r in e.results if r.gpu.id == gpu.id and r.manifest == p.model), default=0)
                if ctxp.isdigit() and lim and int(ctxp) > lim:
                    if p.vram_gib and p.vram_gib <= gpu.vram_gib * rec.COMFORT:
                        pass          # its own settings (e.g. a smaller KV type) keep it within the plan: measured
                    elif p.vram_gib:
                        t.append(f"  measured {p.vram_gib:.1f} GiB: little VRAM headroom", style="yellow")
                    else:
                        t.append("  longer than the comfortable context at the default KV type (not measured)",
                                 style="yellow")
                t.append("\n")
        if m0.description:
            t.append("\n" + m0.description + "\n", style="dim")

    def rec_action(self, oid: str) -> None:
        e = self._find_entry(oid)
        if not e:
            return
        b = e.best()
        gpu_id = self.ctx.gpu.id if self.ctx.gpu else None
        # the preset of the best packaged quant on the active GPU, else any preset of the model there
        cands = [p for g, p in e.presets if g.id == gpu_id] if gpu_id else [p for _, p in e.presets]
        pick = next((p for p in cands if b and p.model == b.manifest), None) or (cands[0] if cands else None)
        if not pick:
            self.notify(f"No preset for {e.family} on this GPU yet" +
                        (f". {rec.next_step(e, b, self.recs[2], self.ctx.cfg.models_dir)}" if b else ""),
                        severity="warning", timeout=10)
            return
        self.select_profile(pick, say=False)
        self.notify(f"Selected {pick.name}. Start it in Model profiles, or request it through the provider.", timeout=10)
