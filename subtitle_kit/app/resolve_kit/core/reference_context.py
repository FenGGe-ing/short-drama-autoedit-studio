"""Resolve script context only where the recognized words locate a passage."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from itertools import accumulate
import re

from .linebreak_engine import clean_subtitle_text
from .script_parser import (
    _CLAUSE_BOUNDARY, _anchored_gaps, _row_gap_shifts, _script_reference, episode_hotwords, workspace_dialogue,
)


class ScriptLines(list[str]):
    """A normal dialogue list to callers that do not use speaker or episode context."""

    def __init__(self, lines=(), speakers=(), hotwords=()):
        super().__init__(lines)
        self.speakers = tuple(speakers) if len(speakers) == len(self) else ("",) * len(self)
        self.hotwords = list(hotwords)
        self.previous: ScriptLines | None = None
        self.following: ScriptLines | None = None
        self.selection = (0, 0)
        self.resolved: ScriptLines | None = None
        self.same_line_commas: set[int] = set()

    def selected(self, before: int, after: int) -> ScriptLines:
        """Persist only two line counts. The job's immutable snapshot owns the words."""
        left = self.previous or ScriptLines()
        right = self.following or ScriptLines()
        if not (type(before) is int and 0 <= before <= len(left)
                and type(after) is int and 0 <= after <= len(right)):
            before = after = 0
        first = len(left) - before
        result = ScriptLines(
            left[first:] + self + right[:after],
            left.speakers[first:] + self.speakers + right.speakers[:after],
            self.hotwords,
        )
        result.selection = before, after
        return result


def episode_lines(
    episodes: Mapping[str, Sequence[str]], key: str | int | None,
    speakers: Mapping[str, Sequence[str]] | None = None, hotwords: Sequence[str] = (),
    *, selection: Sequence[int] | None = None,
) -> ScriptLines:
    """Bind one explicitly mapped episode. Neighboring lines remain dormant until ASR."""
    key = str(key)
    roles = speakers or {}
    current = ScriptLines(episodes.get(key, ()), roles.get(key, ()), hotwords)
    if not current or not key.isdecimal() or len(key) > 6 or int(key) < 1:
        return current
    previous, following = str(int(key) - 1), str(int(key) + 1)
    if int(key) > 1 and episodes.get(previous):
        current.previous = ScriptLines(episodes[previous], roles.get(previous, ()))
    if episodes.get(following):
        current.following = ScriptLines(episodes[following], roles.get(following, ()))
    if selection is not None:
        if not isinstance(selection, (list, tuple)) or len(selection) != 2:
            selection = (0, 0)
        return current.selected(*selection)
    return current


def _unique_anchor(anchor: str, script: str, recognized: str) -> bool:
    return len(anchor) >= 8 and len(set(anchor)) >= 5 and all(
        text.find(anchor) == text.rfind(anchor) for text in (script, recognized)
    )


def _shared_edge(neighbor: Sequence[str] | None, heard: str, boundary: int, *, before: bool) -> int:
    """Count mapped characters also aligned to a contiguous neighbouring utterance.

    A competing match must cross the mapped boundary, not just contain the
    same word elsewhere. With a separate repetition it stops at the seam.
    This is negative evidence, independent of the threshold for adding rows.
    """
    if not neighbor or not 0 < boundary < len(heard):
        return 0
    script = _script_reference(neighbor)[0]
    start = max(0, boundary - len(script))
    window = heard[start:boundary + len(script)]
    for a, b, size in SequenceMatcher(None, window, script, autojunk=False).get_matching_blocks():
        left, right = start + a, start + a + size
        if left < boundary < right:
            if before and b + size == len(script):
                return right - boundary
            if not before and b == 0:
                return boundary - left
    return 0


def _neighbor_count(
    lines: Sequence[str] | None, fragment: str, recognized: str, current: str,
    other: Sequence[str] | None, *, before: bool,
) -> int:
    """Only a unique contiguous suffix/head can extend the mapped episode."""
    if not lines or len(fragment) < 12:
        return 0
    row_sizes = [len(clean_subtitle_text(row)) for row in lines]
    script = _script_reference(lines)[0]
    blocks = [b for b in SequenceMatcher(None, fragment, script, autojunk=False).get_matching_blocks()
              if b.size >= 3]
    if not blocks:
        return 0
    first, last = blocks[0], blocks[-1]
    end = last.b + last.size
    if first.a > 3 or len(fragment) - last.a - last.size > 3:
        return 0
    if (len(script) - end if before else first.b) > 3:
        return 0
    # A recap or two matching phrases separated by unperformed lines are not a bridge.
    if any(max(b.a - a.a - a.size, b.b - a.b - a.size) > 5 for a, b in zip(blocks, blocks[1:])):
        return 0
    covered = sum(b.size for b in blocks)
    if covered < max(12, .8 * len(fragment), .8 * (end - first.b)):
        return 0
    best = max(blocks, key=lambda block: block.size)
    anchor = fragment[best.a:best.a + best.size]
    if not _unique_anchor(anchor, script, recognized):
        return 0
    if anchor in current or (other and anchor in _script_reference(other)[0]):
        return 0
    ends = list(accumulate(row_sizes))
    start_row, stop_row = bisect_right(ends, first.b), bisect_left(ends, end) + 1
    if (before and stop_row != len(lines)) or (not before and start_row):
        return 0
    # A short intervening unspoken reply can fit within the allowed ASR mismatch
    # budget. It still cannot serve as a reference for someone else's words.
    cursor = 0
    for row in range(start_row, stop_row):
        start = ends[row - 1] if row else 0
        while cursor < len(blocks) and blocks[cursor].b + blocks[cursor].size <= start:
            cursor += 1
        if cursor == len(blocks) or blocks[cursor].b >= ends[row]:
            return 0
    return stop_row - start_row


def _select(lines: ScriptLines, recognized: str) -> ScriptLines:
    if not (lines.previous or lines.following):
        result = ScriptLines(lines, lines.speakers, lines.hotwords)
        result.selection = lines.selection
        return result
    current = _script_reference(lines)[0]
    matches = SequenceMatcher(None, recognized, current, autojunk=False).get_matching_blocks()[:-1]
    if not matches:
        return lines.selected(0, 0)
    head, tail = matches[0], matches[-1]
    shared_head = shared_tail = 0
    if head.b == 0:
        shared_head = min(head.size, _shared_edge(lines.previous, recognized, head.a, before=True))
    if tail.b + tail.size == len(current):
        shared_tail = min(tail.size, _shared_edge(lines.following, recognized, tail.a + tail.size, before=False))

    blocks = [b for b in matches if b.size >= 4]
    before = after = 0
    # Confirm the mapped episode independently before trying either neighboring edge.
    if sum(b.size for b in blocks) >= 12:
        best = max(blocks, key=lambda block: block.size)
        anchor = recognized[best.a:best.a + best.size]
        independent = _unique_anchor(anchor, current, recognized) and not any(
            neighbour and anchor in _script_reference(neighbour)[0]
            for neighbour in (lines.previous, lines.following))
        first, last = blocks[0], blocks[-1]
        # An ASR mismatch allowance may cover part of a word, not an entire
        # missing first/last reply of the mapped episode.
        if (independent and not shared_head and first.b <= 5 and first.a > first.b
                and first.b < len(clean_subtitle_text(lines[0]))):
            before = _neighbor_count(
                lines.previous, recognized[:first.a - first.b], recognized,
                current, lines.following, before=True,
            )
        remaining = len(current) - last.b - last.size
        if independent and not shared_tail and remaining <= 5 and remaining < len(clean_subtitle_text(lines[-1])):
            after = _neighbor_count(
                lines.following, recognized[last.a + last.size + remaining:], recognized,
                current, lines.previous, before=False,
            )
    selected = lines.selected(before, after)
    if shared_head or shared_tail:
        # Suppress only rows without any independent spoken part. Keep real
        # turns inside the rest of the mapped episode and the original snapshot.
        roles = list(selected.speakers)
        start = 0
        for i, row in enumerate(lines, before):
            end = start + len(clean_subtitle_text(row))
            if end <= shared_head or start >= len(current) - shared_tail:
                roles[i] = ""
            start = end
        selected.speakers = tuple(roles)
    return selected


def _project_edges(
    lines: ScriptLines, revised: str, breaks: Sequence[int],
) -> tuple[set[int], set[int]]:
    """Separate turn changes and terminal punctuation from ordinary clause breaks."""
    speakers, strong, commas = set(), set(), set()
    script, clauses, _ = _script_reference(lines)
    offset = 0
    for i, line in enumerate(lines):
        if i and lines.speakers[i - 1] and lines.speakers[i] and lines.speakers[i - 1] != lines.speakers[i]:
            speakers.add(offset)
        line_start, start = offset, 0
        for mark in _CLAUSE_BOUNDARY.finditer(line):
            offset += len(clean_subtitle_text(line[start:mark.start()]))
            if re.search(r"[。！？!?；;…]|\.\.", mark[0]):
                strong.add(offset)
            elif lines.speakers[i] and offset > line_start and mark[0] in {",", "，"}:
                commas.add(offset)
            start = mark.end()
        offset += len(clean_subtitle_text(line[start:]))
        commas.discard(offset)
    projected, sentences = set(), set()
    alignment = SequenceMatcher(None, revised, script, autojunk=False)
    ops = alignment.get_opcodes()
    rows = set(accumulate(len(clean_subtitle_text(line)) for line in lines))
    # A common prefix may have been assigned to an entirely absent reply.
    # Even if that reply is too uncertain for a review hint (third speaker),
    # the alternative exact match still invalidates a forced change of speaker.
    ambiguous = set()
    for i, (tag, a, _, _, _) in enumerate(ops):
        if tag == "insert" and (steps := _row_gap_shifts(script, rows, ops, i, flank=1)):
            # Every offset within the shared span can move to a different
            # speaker, including intermediate boundaries of multi-row repeats.
            ambiguous.update(range(a + min(0, *steps), a + max(0, *steps) + 1))
    for gap in _anchored_gaps(lines, revised, script, clauses, ops).values():
        if gap.spoken_edge is not None:
            projected.add(gap.spoken_edge)
            if gap.script_edge in strong:
                sentences.add(gap.spoken_edge)
    for a, b, size in alignment.get_matching_blocks():
        if size < 4:
            continue
        span = revised[a:a + size]
        if script.find(span) != script.rfind(span) or revised.find(span) != revised.rfind(span):
            continue
        for edge in breaks[bisect_left(breaks, a + 2):bisect_right(breaks, a + size - 2)]:
            if edge - a + b in speakers:
                projected.add(edge)
            if edge - a + b in strong:
                sentences.add(edge)
            elif edge - a + b in commas:
                lines.same_line_commas.add(edge)
        # The legacy projector needs two letters on either side. A one-character
        # response at a cut is safe only when the complete clause and its partner
        # share one long, unique match. Never split off a trailing syllable.
        if size >= 8:
            for edge, complete in (
                (b + 1, a == 0 and (b == 0 or b in clauses)),
                (b + size - 1, a + size == len(revised) and b + size in clauses),
            ):
                if complete and edge in speakers:
                    projected.add(a + edge - b)
                    if edge in strong:
                        sentences.add(a + edge - b)
    return projected - ambiguous, sentences


def resolve_reference(
    script_lines: Sequence[str], recognized: str, hotwords: Sequence[str],
) -> tuple[ScriptLines, list[str], str, list[int], bool, set[int], set[int]]:
    """Return the effective reference and character offsets in the punctuation-free ASR."""
    text = clean_subtitle_text(recognized)
    context = script_lines if isinstance(script_lines, ScriptLines) else ScriptLines(script_lines)
    effective = _select(context, text)
    terms = episode_hotwords(effective, context.hotwords or hotwords)
    effective.hotwords = terms
    revised, breaks, supported = workspace_dialogue(effective, text, terms)
    speaker, sentence = _project_edges(effective, revised, breaks) if supported else (set(), set())
    if speaker:
        breaks = sorted(set(breaks) | speaker)
    context.resolved = effective
    return effective, terms, revised, breaks, supported, speaker, sentence
