"""The views of the main menu. Each feature module makes its own; app.py only lists them."""
from __future__ import annotations

from collections.abc import Callable

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import OptionList, Static

CSS = """
MenuPane > OptionList { border: none; }
MenuPane > VerticalScroll { padding: 0 2; border-left: solid $primary-darken-3; }
"""


class View:
    """What app.py calls on the view that is shown."""

    def sync(self) -> None:
        """Show the current state. Runs every second and after every action."""

    def opened(self) -> None:
        """The user moved to this view."""

    def rescan(self) -> None:
        """The r key."""


class MenuPane(View, Horizontal):
    """A list of entries and, next to it, the text about the highlighted one."""

    def __init__(self, view: str, prefix: str, width: int, *, key: Callable[[], object], build: Callable[[], list],
                 detail: Callable[[str | None], Text], act: Callable[[str], object], start: Callable[[], str] = lambda: "",
                 opened: Callable[[], object] = lambda: None, rescan: Callable[[], object] = lambda: None) -> None:
        """key: the list is rebuilt when it changes (None = keep the list as it is). start: the entry to highlight
        when the highlighted one is gone. The widgets are #<prefix>-menu and #<prefix>-detail."""
        super().__init__(id=view)
        self.prefix, self.menu_width = prefix, width
        self.key, self.build, self.detail, self.act, self.start = key, build, detail, act, start
        self._opened, self._rescan = opened, rescan
        self._built: object = None

    def compose(self) -> ComposeResult:
        menu = OptionList(id=f"{self.prefix}-menu")
        menu.styles.width = self.menu_width
        yield menu
        with VerticalScroll():
            yield Static(id=f"{self.prefix}-detail")

    @property
    def highlighted(self) -> str | None:
        opt = self.query_one(OptionList).highlighted_option
        return opt.id if opt else None

    def sync(self) -> None:
        key = self.key()
        if key is not None and (self.app.menus_changed, key) != self._built:
            self._built = (self.app.menus_changed, key)
            menu, keep = self.query_one(OptionList), self.highlighted
            menu.clear_options()
            menu.add_options(self.build())
            ids = [o.id for o in menu.options]
            usable = [i for i, o in enumerate(menu.options) if o.id and not o.disabled]
            menu.highlighted = next((ids.index(x) for x in (keep, self.start()) if x and x in ids), usable[0] if usable else None)
        self._show()

    def _show(self) -> None:
        self.query_one(f"#{self.prefix}-detail", Static).update(self.detail(self.highlighted))

    def opened(self) -> None:
        self._opened()

    def rescan(self) -> None:
        self._rescan()

    def on_option_list_option_highlighted(self, ev: OptionList.OptionHighlighted) -> None:
        self._show()

    def on_option_list_option_selected(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.act(ev.option.id)
            self.app.tick()
