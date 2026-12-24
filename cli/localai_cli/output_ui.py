"""Live output view: the text the engine is writing, so a model that writes garbage is visible at once."""
from __future__ import annotations

import time

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from .views import View

LIVE_CHARS = 8000            # shown while a reply runs; a finished one is shown whole (replies.MAX_CHARS)
STYLE = {"reasoning": "italic grey62", "tool": "cyan", "text": "", "note": "yellow"}
HELP = ("Nothing yet. Replies of requests through the model provider appear here while they are written.\n\n"
        "Kept in memory only: the last 20 replies, 64K characters each. They are never saved. "
        "Requests sent straight to the engine's own port aren't shown.")


def printable(text: str) -> str:
    """Control characters become a visible mark: a model must not send escape codes to the terminal."""
    return "".join(c if c in "\n\t" or (c >= " " and not "\x7f" <= c <= "\x9f") else "" if c == "\r" else "\ufffd" for c in text)


class OutputView(View, Horizontal):
    """Reads router.tape (replies.py)."""

    DEFAULT_CSS = """
    #out-pane { border-left: solid $primary-darken-3; }
    #out-head { height: auto; padding: 0 1; border-bottom: solid $primary-darken-3; }
    #out-text-wrap { padding: 0 1; }
    """

    def __init__(self) -> None:
        super().__init__(id="output")
        self._menu_for: tuple | None = None
        self._shown: tuple = ()
        self._pick = 0                      # reply number, 0 = always the newest

    def compose(self) -> ComposeResult:
        yield OptionList(id="out-menu")
        with Vertical(id="out-pane"):
            yield Static(id="out-head")
            with VerticalScroll(id="out-text-wrap"):
                yield Static(id="out-text")

    def on_mount(self) -> None:
        self.set_interval(0.25, lambda: self.display and self.sync())

    def sync(self) -> None:
        router = self.app.router
        replies = router.tape.list() if router else []
        menu = self.query_one("#out-menu", OptionList)
        key = tuple((r.n, r.running, r.note, r.odd) for r in replies), self.app.manager.state.phase
        if key != self._menu_for:
            self._menu_for = key
            keep = menu.highlighted_option.id if menu.highlighted is not None and menu.highlighted_option else None
            menu.clear_options()
            menu.add_option(Option(Text("▼  Follow the newest", style="bold"), id="out:new"))
            menu.add_option(Option(Text("⟳  Reload the model", style="bold"), id="out:restart",
                                   disabled=self.app.manager.state.phase != "ready"))
            menu.add_option(None)
            for r in reversed(replies):
                mark, style = (("▶", "green") if r.running else ("✖", "red") if r.note else ("?", "yellow") if r.odd else ("✓", "dim"))
                t = Text(no_wrap=True, overflow="ellipsis")
                t.append(f"{mark} {time.strftime('%H:%M:%S', time.localtime(r.t0))}  ", style=style)
                t.append(("self-test: " if r.path == "self-test" else "") + (r.asked or r.model)[:60])
                t.truncate((menu.size.width or 40) - 4, overflow="ellipsis")
                menu.add_option(Option(t, id=f"out:{r.n}"))
            ids = [o.id for o in menu.options]
            menu.highlighted = ids.index(keep) if keep in ids else 0
        r = next((x for x in replies if x.n == self._pick), None) or (replies[-1] if replies else None)
        self._show(r)

    def _show(self, r) -> None:
        head, body = self.query_one("#out-head", Static), self.query_one("#out-text", Static)
        if r is None:
            if self._shown != ("empty",):
                self._shown = ("empty",)
                head.update("")
                body.update(Text(HELP, style="dim"))
            return
        t = Text.assemble((r.model, "bold"), ("  following the newest" if not self._pick else "", "dim"), "\n")
        secs = (r.t_end or time.time()) - r.t0
        t.append(f"{'running' if r.running else 'ended'} · {secs:.0f} s · {r.chars:,} characters")
        if r.running and not r.t_first:
            tps = self.app.stats.snap.gen_tps
            t.append(f"\nGenerating {tps:.0f} tok/s but no text yet: some engines hold a tool call back until it is whole"
                     if tps else "\nReading the prompt…", style="yellow")
        if r.odd:
            t.append("\nThis looks like garbage", style="bold yellow")
            t.append(" (little text or few different characters). If other answers are wrong too, reload the model. "
                     "With Self-test on (Safeguards), it is tested before the next request.", style="yellow")
        if r.note:
            t.append(f"\n{printable(r.note)}", style="red")
        head.update(t)
        shown = (r.n, r.version)
        if shown == self._shown:
            return
        wrap = self.query_one("#out-text-wrap", VerticalScroll)
        same = self._shown[:1] == shown[:1]
        follow = not same or wrap.max_scroll_y - wrap.scroll_y <= 2         # scrolled up: leave it there
        self._shown = shown
        limit = LIVE_CHARS if r.running else 1 << 20
        text, last = Text(), ""
        if r.asked:
            text.append(f"› {printable(r.asked)}\n\n", style="dim")
        parts = self.app.router.tape.text(r, limit) if self.app.router else []
        if sum(len(x) for _, x in parts) < r.chars:
            text.append("… earlier text not shown\n", style="dim")
        for kind, s in parts:
            if last and kind != last:
                text.append("\n\n")
            last = kind
            text.append(printable(s), style=STYLE.get(kind, ""))
        body.update(text)
        if follow:
            wrap.scroll_end(animate=False)

    def on_option_list_option_selected(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.act(ev.option.id)

    def act(self, oid: str) -> None:
        if oid == "out:restart":
            self.app.notify("Reloading the model…")
            self.app.stop_then_start(self.app.manager.state.reload_preset)
        else:
            self._pick = 0 if oid == "out:new" else int(oid.split(":")[1])
            self._shown = ()
            self.sync()
            self.query_one("#out-text-wrap", VerticalScroll).focus()
