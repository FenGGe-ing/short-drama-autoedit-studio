"""Text-only corroboration of independently recognized supplemental dialogue."""

from __future__ import annotations

from collections.abc import Sequence

from .chinese_lexicon import tag_words
from .linebreak_engine import clean_subtitle_text
from .script_parser import _CLAUSE_BOUNDARY


def _anchor(script: str, primary: str, offset: int, *, left: bool) -> tuple[int, int] | None:
    """Locate the exact, unique suffix/prefix touching this ASR split."""
    available = offset if left else len(primary) - offset
    for width in range(min(16, available), 3, -1):
        phrase = primary[offset - width:offset] if left else primary[offset:offset + width]
        start = script.find(phrase)
        if start == -1:
            continue
        if (len(set(phrase)) < 3 or start != script.rfind(phrase)
                or primary.find(phrase) != primary.rfind(phrase)):
            return None
        return (start + width if left else start), width
    return None


def corroborate_gap(lines: Sequence[str], primary: str, offset: int, candidate: str) -> bool:
    """Confirm only the supplied ASR words. Never return or infer missing script text.

    The caller supplies independent, time-aligned recognition without punctuation.
    Multiple clips can be checked against the same unchanged primary transcript.
    """
    if (not lines or isinstance(lines, str) or type(offset) is not int or not 0 < offset < len(primary)
            or not candidate or len(candidate) < 3 or len(set(candidate)) < 3
            or candidate in (candidate + candidate)[1:-1]
            or candidate in primary or clean_subtitle_text(candidate) != candidate):
        return False
    if candidate in getattr(lines, "hotwords", ()) or candidate in getattr(lines, "speakers", ()):
        return False

    parts = []
    edges = {0}
    rows = {0}
    length = 0
    for line in lines:
        for clause in _CLAUSE_BOUNDARY.split(line):
            words = clean_subtitle_text(clause)
            if words:
                parts.append(words)
                length += len(words)
                edges.add(length)
        rows.add(length)
    script = "".join(parts)
    start = script.find(candidate)
    end = start + len(candidate)
    if start < 0 or start != script.rfind(candidate):
        return False
    # Require the whole utterance, not an isolated word inside a longer line.
    # A multi-line omission may still be filled one independently heard line at a time.
    if start not in edges or end not in edges:
        return False
    left = _anchor(script, primary, offset, left=True)
    right = _anchor(script, primary, offset, left=False)
    if left is None or right is None:
        return False
    lo, lsize = left
    hi, rsize = right
    if not lo <= start < end <= hi or lsize + rsize < 10:
        return False
    if len(candidate) <= 5:
        # A very short insertion must be a stand-alone line in the script.
        # A name or other isolated clause in a longer line cannot prove a turn.
        if min(lsize, rsize) < 5 or start not in rows or end not in rows:
            return False
        # Reuse the bundled subtitle lexicon. Require a verb, idiom or fixed
        # expression instead of accepting an isolated noun, amount or name.
        if not any(word.tag.startswith("v") or word.tag in {"i", "l"} for word in tag_words(candidate)):
            return False
    return True
