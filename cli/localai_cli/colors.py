"""Colours that can be read on the dark background and on the highlighted row.

"green", "red", "blue" and "magenta" are drawn as their CSS colours, which are nearly as dark as the highlight. They are
replaced in the finished lines, so every view can go on using the plain names.
"""
from __future__ import annotations

from functools import lru_cache

from rich.color import Color as RichColor
from rich.segment import Segment
from rich.style import Style
from textual.color import Color
from textual.filter import LineFilter

LIGHTER = {(0, 128, 0): "#7ee787", (255, 0, 0): "#ffa198", (0, 0, 255): "#a5c8ff", (255, 0, 255): "#f0a6ff"}
HIGHLIGHT = "#0b4a80"       # the highlighted row of the list that has the focus


@lru_cache(4096)
def _lighter(style: Style) -> Style:
    if not style.color or style.color.is_default:
        return style
    new = LIGHTER.get(tuple(style.color.get_truecolor()))
    back = style.bgcolor.get_truecolor() if style.bgcolor and not style.bgcolor.is_default else (0, 0, 0)
    if not new or Color(*back).brightness > 0.5:        # on a light theme the dark colours are the readable ones
        return style
    return style + Style.from_color(RichColor.parse(new), style.bgcolor)


class ReadableColors(LineFilter):
    def apply(self, segments: list[Segment], background: Color) -> list[Segment]:
        return [Segment(text, _lighter(style), control) if style else Segment(text, style, control) for text, style, control in segments]
