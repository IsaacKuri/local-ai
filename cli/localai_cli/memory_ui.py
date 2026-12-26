"""Memory map view: where the model of each profile goes (VRAM, host RAM, disk). The numbers come from memmap.py."""
from __future__ import annotations

from rich.text import Text
from textual.widgets.option_list import Option

from . import memmap
from .background import background
from .config import Engine, Preset, quant_label
from .profiles_ui import fit
from .screens import SideScreen
from .views import MenuPane

WIDTH = 36                  # columns of the list; the map needs the rest, also on a terminal of 120 columns


class MemoryMixin:
    """Part of LocalAIApp: #memory-menu and #memory-detail."""

    _maps: dict = {}        # (profile id, menus_changed) -> its map, None while the files are read

    def memory_view(self) -> MenuPane:
        return MenuPane("memory", "memory", WIDTH, key=self.profiles_key, build=self.build_memory_menu, detail=self.memory_detail,
                        act=self.memory_action, start=lambda: f"map:{self.selected.id}" if self.selected else "")

    def build_memory_menu(self) -> list:
        ready, opts, last = self._ready_models(), [], None
        rows = sorted(((e, p) for e, _, p in self.ctx.presets()),       # downloaded models first
                      key=lambda x: (not ready.get((x[0].id, x[1].model), True), x[0].id, x[1].model))
        for e, p in rows:
            have = ready.get((e.id, p.model), True)
            if (e.id, p.model) != last:
                last, m = (e.id, p.model), e.models.get(p.model)
                head = fit(f"{m.base_model} · {quant_label(m)}" if m else p.model, WIDTH - 4)
                opts += ([None] if opts else []) + [Option(Text(head, style="bold" if have else "dim"), disabled=True)]
            opts.append(Option(Text(f"  {fit(self._purpose(p), 22):<22} {memmap.ctx_label(p.context):>5}", style="" if have else "dim"),
                               id=f"map:{p.id}"))
        return opts or [Option(Text("No profiles for this GPU yet", style="yellow"), disabled=True)]

    def memory_detail(self, oid: str | None) -> Text:
        found = self.ctx.find_preset((oid or "").removeprefix("map:"))
        if not found:
            return Text("Pick a profile.", style="dim")
        eng, _, p = found
        key = (p.id, self.menus_changed)
        if key not in self._maps:
            self._maps = {k: v for k, v in self._maps.items() if k[1] == self.menus_changed} | {key: None}
            self._read_map(key, eng, p)
        if not self._maps[key]:
            return Text("Reading the model's files…", style="dim")
        t = Text("Enter: other context lengths\n\n", style="dim")
        return t.append_text(memmap.render(self._maps[key], max(40, min(72, self.size.width - WIDTH - 38))))

    @background
    def _read_map(self, key: tuple, eng: Engine, p: Preset) -> None:
        self._maps[key] = memmap.build(self.ctx, eng, p)
        self._on_ui(self.tick)

    def memory_action(self, oid: str) -> None:
        if found := self.ctx.find_preset(oid.removeprefix("map:")):
            self.memory_map(found[0], found[2])

    @background
    def memory_map(self, eng: Engine, p: Preset) -> None:
        """The map for every context length. Reads the headers of the model's files, so not on the UI thread."""
        maps = {p.context: memmap.build(self.ctx, eng, p)}
        maps |= {c.context: memmap.build(self.ctx, eng, p, c.context) for c in maps[p.context].contexts if c.context != p.context}

        def row(c: int) -> Text:
            t = Text(f"{memmap.ctx_label(c):>5}", style="bold" if c == p.context else "")
            return t.append(f"  {maps[c].vram_gib:5.1f} GiB" if maps[c].vram_gib else "", style="dim")
        items = [(str(c), row(c), False) for c in sorted(maps)]
        self._on_ui(self.push_screen, SideScreen(f"Memory map · {self._purpose(p)}", items, lambda c: memmap.render(maps[int(c)], 64),
                                                 hint="↑/↓ context length · PgUp/PgDn scroll · Esc back", start=str(p.context)))
