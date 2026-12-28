"""Length-changing display edits anchored inside one performed script clause."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import accumulate

from .chinese_lexicon import tag_words
from .linebreak_engine import clean_subtitle_text
from .reference_context import ScriptLines, _project_edges
from .script_parser import _ROLE_TAG, _adjacent_matches, _pinyin, _script_reference

# Names, negation, quantities, speakers and polarity have a high cost if guessed.
_SENSITIVE = re.compile(
    r"[^\u3400-\u9fff]|[零〇一二两三四五六七八九十百千万亿几俩仨壹贰叁肆伍陆柒捌玖拾佰仟萬億]"
    r"|[不没无未非别莫否勿甭休禁拒免难错假真是有敢要肯能许才只都全总谁咱我你您他她它俺们]"
    r"|[岁元块钱斤吨倍次年月日点时分男女爸妈父母夫妻哥姐弟妹爷奶叔婶伯姨姓]"
)
# Literal children and family relationships are not pronunciation variants.
_CHILD = re.compile(r"[女男幼婴孤胎少小爱亲宠孩干养孙侄外患新生]儿|儿[子女童孙科媳时歌郎婿辈戏]")
_INITIAL = re.compile(r"zh|ch|sh|[bpmfdtnlgkhjqxrzcswy]")


def map_offset(pos: int, changes: Sequence[dict], *, reverse: bool = False) -> int:
    """Map a character edge. A suffix and its original punctuation stay on the left."""
    src, dst = ("new", "old") if reverse else ("old", "new")
    shift = 0
    for change in changes:
        a, b = change[src + "_start"], change[src + "_end"]
        if pos < a:
            break
        c, d = change[dst + "_start"], change[dst + "_end"]
        if pos < b:
            return c + math.ceil((pos - a) * (d - c) / (b - a))
        shift = d - b
    return pos + shift


def original_slice(text: str, start: int, end: int, changes: Sequence[dict]) -> str:
    """Return the original ASR evidence for half-open display coordinates."""
    return text[map_offset(start, changes, reverse=True):map_offset(end, changes, reverse=True)]


def _clock(tokens):
    spans, marks = [], {}
    for token in tokens:
        n = len(token["text"])
        if not n:
            continue
        start, end = float(token["start_sec"]), float(token["end_sec"])
        for key, gap in token.get("sentence_breaks", {}).items():
            marks[len(spans) + int(key)] = gap
        step = (end - start) / n
        spans.extend((start + j * step, start + (j + 1) * step) for j in range(n))
    return spans, marks


def _has_time(spans, start, end, *, replacement):
    # A collapsed recognized syllable still has textual evidence. A new syllable
    # may never borrow from an empty clock or span a pause.
    clocks = spans[start:end]
    if not clocks or any(not (math.isfinite(s) and s >= 0 and 0 <= e - s <= .90) for s, e in clocks):
        return False
    if any(not -.04 <= t - e <= .24 for (_, e), (t, _) in zip(clocks, clocks[1:])):
        return False
    if not replacement and any(e <= s for s, e in clocks):
        return False
    return sum(e - s for s, e in clocks) >= .075


def _same_onset(before, after):
    first, second = _pinyin(before), _pinyin(after[0])
    a, b = _INITIAL.match(first), _INITIAL.match(second)
    return bool(first and (first == second or (a and b and a[0] == b[0])))


def _distinct(prefix, suffix, text, script):
    # Count possible placements even if two speakers used different names or
    # different numbers of characters in otherwise identical lines.
    context = re.compile("(?=" + re.escape(prefix) + ".{0,2}" + re.escape(suffix) + ")")
    return all(len(context.findall(value)) == 1 for value in (script, text))


def _word_supported(phrase, start, end):
    """Avoid introducing an independent assertion from a gap in the script match."""
    if phrase[start:end] in {"的", "地", "得", "了", "着", "过", "个"}:
        return True
    return any(
        word.start <= start and end <= word.end and word.end - word.start >= 2
        and not word.tag.startswith(("nr", "ns", "nt", "nz", "m"))
        for word in tag_words(phrase)
    )


@dataclass(frozen=True)
class _Evidence:
    text: str
    original: str
    script: str
    ends: list[int]
    line_edges: list[int]
    turns: list[int]
    names: set[str]
    guards: set[int]
    marks: dict[int, int]
    spans: list[tuple[float, float]]

    def context_size(self, a, b, c, d, left, right):
        """Only the same speaking turn and same script line can support a short phrase."""
        row = bisect_right(self.line_edges, c)
        turn = bisect_right(self.turns, a)
        before = min(left, c - self.line_edges[row - 1], a - self.turns[turn - 1])
        after = min(right, self.line_edges[row] - d, self.turns[turn] - b)
        return before + after


def _match(ops, index, evidence):
    tag, a, b, c, d = ops[index]
    if tag == "equal" or b - a == d - c:
        return None
    text, original = evidence.text, evidence.original
    script, ends = evidence.script, evidence.ends
    left, right = _adjacent_matches(ops, index)
    # An extra performed passage after a complete phrase can absorb a written
    # rhotic suffix into one large replace opcode. Preserve every extra word.
    if script[c:d] == "儿" and b - a > 2 and a in evidence.marks and d in ends:
        b = a
    old, new = text[a:b], script[c:d]
    rhotic = (old, new) in {("", "儿"), ("儿", "")}
    replacement = len(old) == 1 and len(new) == 2
    insertion = not old and len(new) == 1
    if not (rhotic or replacement or insertion):
        return None
    clause = bisect_left(ends, c) if not new else bisect_right(ends, c)
    if clause >= len(ends):
        return None
    start = ends[clause - 1] if clause else 0
    end = ends[clause]
    before, after = c - start, end - d
    if before <= 0 or after < 0 or left < before or right < after:
        return None
    lo, hi = a - before, b + after
    if any(lo < mark < hi for mark in evidence.guards):
        return None
    prefix, suffix = script[start:c], script[d:end]
    if _SENSITIVE.search(old + new + original[a:b]):
        return None
    if any((name in script[start:end]) != (name in text[lo:hi]) for name in evidence.names):
        return None
    # Do not count other speculative spellings as independent support.
    read = original[lo:a] + original[b:hi]
    matches = sum(x == y for x, y in zip(read, prefix + suffix))
    if matches < max(3, len(read) - 1) or len(set(read)) < 3:
        return None
    if rhotic:
        if _CHILD.search(prefix[-1:] + "儿" + suffix[:1]):
            return None
        if (not after and matches < 4) or (matches == 3 and evidence.context_size(a, b, c, d, left, right) < 6):
            return None
    elif replacement:
        if not after or not _same_onset(original[a:b], new):
            return None
        if matches < 6 and not (new.endswith("儿") and before >= 2
                                and evidence.context_size(a, b, c, d, left, right) >= 6):
            return None
    elif min(before, after) < 2 or matches < 6:
        return None
    if not rhotic:
        if not _word_supported(script[start:end], before, before + len(new)):
            return None
        # A complete spoken word straddling the proposed insertion is competing
        # evidence: adding a syllable could turn it into a different word.
        if insertion and any(word.start < before < word.end for word in tag_words(text[lo:hi])):
            return None
    if not _distinct(prefix, suffix, text, script):
        return None
    if not _has_time(evidence.spans, a - 1, min(hi, b + 1), replacement=replacement):
        return None
    return a, b, new, lo, hi


def _render(tokens, revised, changes, marks, spans):
    """Keep original token intervals. A dropped 儿 belongs to the preceding syllable."""
    # Split a multi-character timed token only at the edited syllable. Keeping
    # the same interval for a longer token would shift all its other characters.
    cuts = set()
    for change in changes:
        start, end = change["old_start"], change["old_end"]
        cuts.update((start, end))
        if not change["before"] or not change["script_text"]:
            cuts.add(start - 1)
    result = []
    old = 0
    for token in tokens:
        nxt = old + len(token["text"])
        bounds = [old, *(i for i in range(old + 1, nxt) if i in cuts), nxt]
        for a, b in zip(bounds, bounds[1:]):
            lo, hi = map_offset(a, changes), map_offset(b, changes)
            if lo == hi and token["text"] and result:
                result[-1]["end_sec"] = max(result[-1]["end_sec"], spans[b - 1][1])
                continue
            row = {**token, "text": revised[lo:hi]}
            if a > old:
                row["start_sec"] = spans[a][0]
            if b < nxt:
                row["end_sec"] = spans[b - 1][1]
            row.pop("sentence_breaks", None)
            result.append(row)
        old = nxt
    # Moving punctuation separately handles a removed, separately timed suffix.
    offset = 0
    for row in result:
        end = offset + len(row["text"])
        local = {i - offset: marks[i] for i in range(offset + 1, end + 1) if i in marks}
        if local:
            row["sentence_breaks"] = local
        offset = end
    return result


def recover_display(tokens, lines, breaks, speaker_breaks, sentence_ends, original_reading):
    """Return corrected tokens, three remapped boundary collections and an audit trail.

    All character coordinates are half-open offsets into cleaned, concatenated
    text. The source ASR and its existing timed tokens are never modified.
    """
    unchanged = (tokens, breaks, speaker_breaks, sentence_ends, [])
    text = "".join(token["text"] for token in tokens)
    if not text or not lines or len(text) != len(original_reading):
        return unchanged
    script, ends, _ = _script_reference(lines)
    if not script or text == script:
        return unchanged
    alignment = SequenceMatcher(None, text, script, autojunk=False)
    if alignment.ratio() < .45:
        return unchanged
    ops = alignment.get_opcodes()
    if all(b - a == d - c for _, a, b, c, d in ops):
        return unchanged
    spans, marks = _clock(tokens)
    names = {_ROLE_TAG.sub("", value or "").strip() for value in getattr(lines, "speakers", ())}
    names.update(word for word in getattr(lines, "hotwords", ()) if len(word) > 1)
    names -= {"", "旁白", "OS", "VO"}
    guards = set(breaks).union(speaker_breaks, sentence_ends, marks)
    line_edges = [0, *accumulate(len(clean_subtitle_text(line)) for line in lines)]
    turns = sorted({0, len(text), *speaker_breaks})
    evidence = _Evidence(text, original_reading, script, ends, line_edges, turns, names, guards, marks, spans)
    revised, changes, edges = [], [], set(breaks)
    prev = shift = 0
    for index in range(len(ops)):
        match = _match(ops, index, evidence)
        if not match:
            continue
        a, b, new, lo, hi = match
        changes.append(dict(old_start=a, old_end=b, new_start=a + shift, new_end=a + shift + len(new),
                            asr_text=original_reading[a:b], before=text[a:b], script_text=new))
        revised.extend((text[prev:a], new))
        prev = b
        shift += len(new) - (b - a)
        edges.update(p for p in (lo, hi) if 0 < p < len(text))
    if not changes:
        return unchanged
    revised.append(text[prev:])
    mapped_marks = {map_offset(pos, changes): gap for pos, gap in marks.items()}
    display = "".join(revised)
    result = _render(tokens, display, changes, mapped_marks, spans)
    boundaries = sorted({map_offset(p, changes) for p in edges})
    context = lines if isinstance(lines, ScriptLines) else ScriptLines(lines, getattr(lines, "speakers", ()))
    speakers, sentences = _project_edges(context, display, boundaries)
    speakers.update(map_offset(p, changes) for p in speaker_breaks)
    sentences.update(map_offset(p, changes) for p in sentence_ends)
    return result, sorted(set(boundaries) | speakers), speakers, sentences, changes
