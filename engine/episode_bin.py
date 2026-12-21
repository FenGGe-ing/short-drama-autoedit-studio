"""Resolve an episode identity without changing a timeline's display name."""
from __future__ import annotations

import re
import unicodedata


# The workbench now prefixes each result. Earlier score copies appended a
# label. Both styles can carry a numeric collision suffix, e.g. 1_配乐音效_02.
_OPERATION = r'(?:字幕|尾帧|配乐音效|配乐|音效)'
_NUMBERED = re.compile(
    rf'(?:{_OPERATION}_)*([0-9]{{1,5}})(?:-[0-9]{{1,5}})?'
    rf'(?:_(?:{_OPERATION}|[0-9]{{1,5}}))*'
)
_MARKER = re.compile(
    r'(?:第\s*)?([零〇一二两三四五六七八九十百千\d]{1,8})\s*[集话]|'
    r'(?<![a-z0-9])(?:EPISODE|EP|E)[ #._-]*([0-9]{1,5})(?![0-9])',
    re.I,
)
_RANGE = re.compile(r'[0-9]\s*[-~～至到]\s*\d+\s*[集话]')


def episode_number(name: str | None) -> int | None:
    """Return the episode, never a take or copy number. Refuse ambiguous labels."""
    text = unicodedata.normalize('NFKC', str(name or '')).strip()
    fixed = _NUMBERED.fullmatch(text)
    if fixed:
        return int(fixed[1]) or None
    if _RANGE.search(text):
        return None
    matches = _MARKER.findall(text)
    if len(matches) != 1:
        return None
    value = ''.join(matches[0])
    if value.isdecimal():
        return int(value) or None
    # Use the same Chinese number rules as the script parser. Avoid loading
    # the planning stack for ordinary numeric timeline names.
    if __package__:
        from .planner import number
    else:
        from planner import number
    return number(value) or None
