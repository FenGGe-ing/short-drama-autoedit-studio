"""Recover a small number of unsupported word clocks without changing the transcript.

The full-timeline recognizer can put several consecutive syllables on the same
instant or attach a word to a later sound. An ASR phrase boundary alone is not
a clock. Restrict retries to a gap between trusted neighbours, and accept only
corroborated, ordered readings from the existing local speech model.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
import re
from typing import Sequence

from .linebreak_engine import clean_subtitle_text
from .script_parser import _pinyin

_RATE = 16_000
_MAX_PROBES = 32
_MAX_GAPS = 4
_HAN = re.compile(r"[\u3400-\u9fff]")
_EPSILON = 1e-5


@dataclass(frozen=True)
class _Burst:
    start: float
    end: float
    peak: float


def _bursts(islands, left: float, right: float) -> list[_Burst]:
    spans = []
    for island in islands:
        onset = max(left, island["start_sec"])
        tail = min(right, island["end_sec"])
        if tail <= onset:
            continue
        peak = island["peak_db"]
        if spans and onset - spans[-1].end <= 0.10 + _EPSILON:
            last = spans.pop()
            spans.append(_Burst(last.start, tail, max(last.peak, peak)))
        else:
            spans.append(_Burst(onset, tail, peak))
    limit = max(-43.0, max((part.peak for part in spans), default=-90.0) - 13)
    return [part for part in spans if part.peak >= limit and part.end - part.start >= 0.15]


class _LocalReads:
    """A hard per-episode limit on extra, unprompted recognition. No model load of our own."""

    def __init__(self, pool, pcm, language):
        self.call = getattr(pool, "transcribe_segments", None)
        self.pcm, self.language = pcm, language
        self.remaining = _MAX_PROBES

    def read(self, windows: list[tuple[float, float]]) -> list[str]:
        if not windows or len(windows) > self.remaining or not callable(self.call):
            return []
        self.remaining -= len(windows)
        chunks = [self.pcm[round(start * _RATE):round(end * _RATE)] for start, end in windows]
        try:
            raw = self.call(chunks, language=self.language, context="")
            if len(raw) == len(windows):
                return [clean_subtitle_text(part.get("asr_text") or "") for part in raw]
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, OSError):
            # Repeating a failed optional batch is especially expensive on CPU.
            self.remaining = 0
        return []


def _clock(tokens, first, last, onset, tail):
    """Interpolate *inside* one corroborated continuous reading, never across a rest."""
    count = sum(len(token["text"]) for token in tokens[first:last])
    pos = 0
    for i in range(first, last):
        token = tokens[i]
        end = pos + len(token["text"])
        tokens[i] = {**token,
                     "start_sec": onset + (tail - onset) * pos / count,
                     "end_sec": onset + (tail - onset) * end / count}
        pos = end


def _evidence_chain(parts, readings, variants):
    """Tile one unknown stretch exactly. Do not use singlets without another matching window."""
    # Every row is a non-overlapping sequence of independently recognized phrases.
    size = len(variants[0])
    paths = {(0, 0, 0): (0, [])}
    for i in range(len(parts) - 2):
        word = readings.get((i, i + 1))
        longer = readings.get((i, i + 3))
        if (word and word == readings.get((i + 1, i + 2)) and longer in variants
                and longer == readings.get((i+1, i+3)) and longer.startswith(word)):
            return []
    for first in range(len(parts)):
        for (index, offset, origin), (score, path) in list(paths.items()):
            if index != first:
                continue
            for end in range(first + 1, min(first + 3, len(parts)) + 1):
                value = readings.get((first, end))
                if not value or not any(v.startswith(value, offset) for v in variants):
                    continue
                if end > first + 1 and (
                    readings.get((first + 1, end)) == value or readings.get((first, end - 1)) == value
                    or any(parts[i].start - parts[i-1].end > .20 for i in range(first+1, end))
                ):
                    continue
                seconds = parts[end - 1].end - parts[first].start
                if not 0.055 * len(value) <= seconds <= min(4.8, 0.55 * len(value) + 0.55):
                    continue
                stop = offset + len(value)
                candidate = score + 5 + min(5, len(value)) - (end - first - 1)
                key = end, stop, origin
                if candidate > paths.get(key, (-1,))[0]:
                    paths[key] = candidate, [*path, (first, end, offset, stop)]
        # Permit skipping leading effects. Do not jump over part of a matching spoken phrase.
        paths[(first + 1, 0, first + 1)] = (0, [])
    best = []
    for (_, length, _), (score, path) in paths.items():
        if length != size or len(path) < 2:
            continue
        # Adjacent probes must also recover the combined transcript on at least one wider window.
        certified = set()
        for i, (left, _, a, _) in enumerate(path):
            for j, (_, right, _, b) in enumerate(path[i + 1:], i + 1):
                combined = readings.get((left, right))
                if combined and any(v[a:b] == combined for v in variants):
                    certified.update(range(i, j + 1))
        if len(certified) != len(path):
            continue
        elapsed = parts[path[-1][1] - 1].end - parts[path[0][0]].start
        if elapsed < size * .055 or elapsed > size * .49 + .65:
            continue
        best.append((score, path))
    if not best:
        return []
    best.sort(reverse=True)
    first = best[0][1]
    if any((other[0][0], other[-1][1]) != (first[0][0], first[-1][1]) for _, other in best[1:]):
        return []  # Same words twice in the search range.
    return first


def _exact_bursts(reads, tokens, offsets, original, first, last, left, right, islands):
    parts = _bursts(islands, left, right)
    size = offsets[last] - offsets[first]
    if not 2 <= len(parts) <= 9 or not 4 <= size <= 22:
        return False
    variants = ("".join(item["text"] for item in tokens[first:last]), original[offsets[first]:offsets[last]])
    if len(set(variants[0])) < 3:
        return False
    windows = {}
    for span in (1, 2, 3):
        for a in range(len(parts) - span + 1):
            b = a + span
            start = max(left, parts[a].start - 0.09, parts[a - 1].end if a else left)
            end = min(right, parts[b-1].end + 0.08, parts[b].start if b < len(parts) else right)
            if end - start > 4.8 or any(
                parts[i].start - parts[i-1].end > .52 for i in range(a + 1, b)
            ):
                continue
            windows[a, b] = (start, end)
    readings = dict(zip(windows, reads.read(list(windows.values()))))
    chain = _evidence_chain(parts, readings, variants)
    if not chain:
        return False
    indexes = {offsets[i] - offsets[first]: i for i in range(first, last + 1)}
    if any(a not in indexes or b not in indexes for _, _, a, b in chain):
        return False
    # A loud impact can extend the last island. Find two successive truncations
    # which still contain the complete last phrase. Keep a syllable of release.
    a, b, start, stop = chain[-1]
    onset, end = parts[a].start, parts[b-1].end
    if end - onset > max(1.0, (stop - start) * 0.28):
        first_probe = max(onset + (stop - start) * 0.10, end - 1.04)
        times = [first_probe + i * .115 for i in range(10) if first_probe + i * .115 < end]
        probe_start = windows[a, b][0]
        tests = reads.read([(probe_start, time) for time in times])
        target = readings[a, b]
        for i in range(1, len(tests)):
            if tests[i - 1] == tests[i] == target and any(
                len(piece) >= 1 and target.startswith(piece) and piece != target for piece in tests[:i - 1]
            ):
                end = min(end, times[i - 1] + .15)
                break
    for a, b, start, stop in chain:
        _clock(tokens, indexes[start], indexes[stop], parts[a].start,
               end if indexes[stop] == last else parts[b-1].end)
    return True


def _lost_tail(reads, tokens, offsets, original, first, last, left, right, islands):
    """A clause-final syllable landed in a later noise or speaker's onset."""
    label = tokens[last - 1]
    anchor = tokens[last - 2]["end_sec"]
    if label["start_sec"] - anchor < .44 or len(label["text"]) > 2:
        return False
    # Find the end of the same voiced stretch, not the next transient.
    match = [p for p in islands if p["start_sec"] <= anchor + .035
             and anchor - .13 <= p["end_sec"] <= min(anchor + .38, label["start_sec"] - .12)
             and p["end_sec"] - p["start_sec"] >= .16 and p["peak_db"] > -42]
    if not match:
        return False
    tail = match[-1]["end_sec"]
    first = max(first, last - 9)
    if last - first < 3 or offsets[last] - offsets[first] < 4:
        return False
    start = max(left, tokens[first]["start_sec"] - .12)
    stop = min(right, tail + .18, label["start_sec"] - .08)
    if not .39 < stop - start < 3.6:
        return False
    texts = ("".join(t["text"] for t in tokens[first:last]), original[offsets[first]:offsets[last]])
    answers = reads.read([(start, stop), (max(left, start - .16), min(stop + .11, label["start_sec"] - .025))])
    def terminal(answer):
        for ref in texts:
            suffix = ref[-4:]
            if len(set(suffix)) < 3 or suffix not in answer or answer.find(suffix) != answer.rfind(suffix):
                continue
            after = answer.partition(suffix)[2]
            if not after or len(after) == 1 and after in "啊呀哈哦哎嗯":
                return True
        return False

    if not answers or not all(map(terminal, answers)):
        return False
    # Retain the old, credible prefix. Only share its last vowel if the final
    # word had no time of its own. Never borrow from the following speaker.
    if tail - tokens[last - 2]["start_sec"] < .10:
        return False
    split = min(anchor, tail - .07)
    tokens[last - 2] = {**tokens[last - 2], "end_sec": split}
    tokens[last - 1] = {**label, "start_sec": split, "end_sec": tail}
    # The same failure may strand the initial syllable on the preceding
    # voice. Only move it if two crops *after* the pause both retain the
    # complete beginning and ending. A long vowel alone is not a signal.
    head, second = tokens[first:first + 2]
    if (head["end_sec"] - head["start_sec"] <= .12
            and .35 <= second["start_sec"] - head["end_sec"] <= .85):
        cuts = [q["start_sec"] for p, q in zip(islands, islands[1:])
                if head["start_sec"] < p["end_sec"] <= head["end_sec"] + .18
                and .14 <= q["start_sec"] - p["end_sec"] <= .50
                and .07 <= second["start_sec"] - q["start_sec"] <= .36
                and q["end_sec"] - q["start_sec"] >= .30]
        if len(cuts) == 1:
            onset = cuts[0]
            probes = reads.read([(max(left, onset - .10), stop), (max(left, onset - .04), stop - .06)])
            if probes and all(any(answer.startswith(ref) for ref in texts) for answer in probes):
                tokens[first] = {**head, "start_sec": onset, "end_sec": second["start_sec"]}
    return True


def _confirmed_right_clock(answers, original, displayed, lines):
    """Allow one nasal-final disagreement to confirm timing only, never a text edit."""
    roles = getattr(lines, "speakers", ())
    if not roles or len(roles) != len(lines) or original != displayed or len(answers) != 6:
        return False
    alternative = answers[-1]
    if (len(original) < 7 or len(alternative) != len(original)
            or answers[0] != answers[1] or answers[0] != answers[2]):
        return False
    differences = [i for i, (a, b) in enumerate(zip(original, alternative)) if a != b]
    if len(differences) != 1 or not 1 <= differences[0] < len(original) - 3:
        return False
    i = differences[0]
    a, b = original[i], alternative[i]
    if (not _HAN.fullmatch(a) or not _HAN.fullmatch(b)
            or any(ch in "零〇一二两三四五六七八九十百千万亿几不没无别未非否莫勿谁我你他她它您们儿" for ch in (a, b))):
        return False
    shorter, longer = sorted((_pinyin(a), _pinyin(b)), key=len)
    if len(shorter) < 2 or longer not in (shorter + "n", shorter + "ng"):
        return False
    for name in (*roles, *getattr(lines, "hotwords", ())):
        if name and any(text.startswith(name, pos) for text in (original, alternative)
                        for pos in range(max(0, i - len(name) + 1), i + 1)):
            return False
    # The independent leading crops and the entire original right clause
    # must identify one named row without a competing script reading.
    anchor = answers[0].replace("儿", "")[2:]
    if len(anchor) < 4 or len(set(anchor)) < 3:
        return False
    rows = [clean_subtitle_text(line).replace("儿", "") for line in lines]
    return (sum(row.count(original) for row in rows) == 1 and not any(alternative in row for row in rows)
            and any(role and anchor + original in row for role, row in zip(roles, rows)))


def _paired_clauses(reads, tokens, offsets, original, first, split, last, left, right, islands, script_lines):
    """A chain of zero-length words straddles a nearby, independently audible clause gap."""
    start, junction, tail = (tokens[first]["start_sec"], tokens[split]["start_sec"],
                             tokens[last-1]["end_sec"])
    if (not .07 <= (junction - start) / (offsets[split] - offsets[first]) <= .36
            or not .07 <= (tail - junction) / (offsets[last] - offsets[split]) <= .36
            or not left <= start < junction < tail <= right or tail - start > 6.5
            or abs(tokens[split - 1]["end_sec"] - junction) > .07):
        return False
    gaps = [
        (p["end_sec"], q["start_sec"]) for p, q in zip(islands, islands[1:])
        if .071 <= q["start_sec"] - p["end_sec"] < .28
        and max(abs(time - junction) for time in (p["end_sec"], q["start_sec"])) <= .32
        and p["end_sec"] - p["start_sec"] >= .38 and q["end_sec"] - q["start_sec"] >= .38
        and min(p["peak_db"], q["peak_db"]) > -39
    ]
    if len(gaps) != 1:
        return False
    out, onset = gaps[0]
    if min(out - start, tail - onset) < .65:
        return False
    left_text, right_text = original[offsets[first]:offsets[split]], original[offsets[split]:offsets[last]]
    cut = (out + onset) / 2
    leading = [start + shift for shift in (0, .16, .29, .41, .53)]
    if cut - leading[-1] < .45:
        return False
    answers = reads.read([(t, cut) for t in leading] + [(cut, tail)])
    right_variants = (right_text, "".join(t["text"] for t in tokens[split:last]))
    if not answers:
        return False
    verified_right = answers[-1]
    if verified_right not in right_variants:
        if not _confirmed_right_clock(answers, *right_variants, script_lines):
            return False
        verified_right = right_text
    left_variants = (left_text, "".join(t["text"] for t in tokens[first:split]))
    def begins(answer):
        if answer in left_variants:
            return True
        if not script_lines or len(left_text) < 5 or len(answer) - len(left_text) not in (0, 1):
            return False
        # Verify an uncertain interior syllable against the same line of the
        # reference. Neutralise a single erhua suffix only for this comparison.
        short = answer
        if len(short) > len(left_text):
            if short.count("儿") != 1 or not 2 < short.index("儿") < len(short)-1:
                return False
            short = short.replace("儿", "")
        if not any(
            len(short) == len(ref) and short.startswith(ref[:2]) and short.endswith(ref[-1])
            and sum(a != b for a, b in zip(short, ref)) == 1 for ref in left_variants
        ):
            return False
        context = short[2:] + verified_right[:4].replace("儿", "")
        return sum(clean_subtitle_text(line).replace("儿", "").count(context) for line in script_lines) == 1

    if not all(map(begins, answers[:2])):
        return False
    if answers[0].replace("儿", "")[2:] != answers[1].replace("儿", "")[2:]:
        return False
    if first and tokens[first-1]["end_sec"] == tokens[first-1]["start_sec"] == start:
        # Move a pinned exchange only when trimming actually loses the first
        # sound, and no later crop in the same sweep brings it back.
        for i in range(2, len(leading)):
            if (all(begins(s) for s in answers[:i]) and not any(begins(s) for s in answers[i:-1])
                    and answers[i].startswith((left_text[1:3], left_text[2:4]))):
                break
        else:
            i = 0
        if i:
            start = min(start + .32, leading[i-1], out - .52)
            tokens[first-1] = {**tokens[first-1], "end_sec": start}
    _clock(tokens, first, split, start, out)
    # A run pinned to the very last instant can leave the final vowel
    # undisplayed while speech continues directly into the next turn.
    if (last < len(tokens) and .06 <= right - tail <= .25
            and abs(tokens[last]["start_sec"] - right) < _EPSILON
            and tokens[last]["end_sec"] - right >= .055
            and all(t["start_sec"] == t["end_sec"] == tail for t in tokens[last-2:last])
            and any(island["start_sec"] <= tail - .08 and island["end_sec"] >= right + .04
                    for island in islands)):
        tail = right
    _clock(tokens, split, last, onset, tail)
    return True


def _suspects(tokens, edges, turns=()):
    """Group multi-syllable collapses, leaving ordinary pauses and held vowels alone."""
    def duration(i):
        return tokens[i]["end_sec"] - tokens[i]["start_sec"]

    def collapsed(i):
        return duration(i) < .035

    candidates = []
    for i, token in enumerate(tokens):
        gap = token["start_sec"] - tokens[i-1]["end_sec"] if i and i not in edges else 0
        if max(duration(i), gap) < 1.25:
            continue
        a, b = max(0, i - 6), min(len(tokens), i + 7)
        if sum(collapsed(j) for j in range(a, b)) < 3:
            continue
        start = edges[bisect_right(edges, i) - 1]
        end = edges[bisect_right(edges, i)]
        if start and start not in turns and start - edges[bisect_left(edges, start) - 1] == 1:
            start -= 1
        # Alignment failures propagate past punctuation. Include tightly
        # adjacent collapsed words up to the next trustworthy clock or role.
        while end < len(tokens) and end not in turns and end - start < 18:
            nxt = edges[bisect_right(edges, end)]
            if (tokens[end]["start_sec"] - tokens[end-1]["end_sec"] > .55 or nxt - end > 8
                    or 2 * sum(collapsed(j) for j in range(end, nxt)) < nxt - end):
                break
            end = nxt
        if candidates and (start < candidates[-1][1] or start == candidates[-1][1] and start not in turns):
            candidates[-1] = candidates[-1][0], max(candidates[-1][1], end)
        else:
            candidates.append((start, end))
    return candidates


def recover_clocks(pool, pcm, tokens: list[dict], original: str, wave: dict, free, fps: float,
                   language: str, punctuation: dict, sentence_ends: Sequence[int], speaker_breaks: Sequence[int],
                   script_lines: Sequence[str] = ()):
    """Return the same text and token order, with confirmed clock fixes and review-only notes."""
    offsets = list(accumulate((len(item["text"]) for item in tokens), initial=0))
    islands = wave.get("speech_islands") or []
    if (len(tokens) < 3 or not islands or offsets[-1] != len(original) or not free
            or (language or "").lower() not in {"chinese", "zh", "zh-cn", "中文"} or not _HAN.search(original)):
        return tokens, [], []
    ends = {*speaker_breaks, *sentence_ends, *punctuation}
    edges = sorted({0, len(tokens), *(i for i, offset in enumerate(offsets) if offset in ends)})
    reads = _LocalReads(pool, pcm, language)
    result = list(tokens)
    fixed = []
    notes = []
    occupied = set()
    bounds = [(a / fps, b / fps) for a, b in free]

    def try_range(first, last, repair):
        before, after = tokens[first]["start_sec"], tokens[last-1]["end_sec"]
        if not _HAN.search(original[offsets[first]:offsets[last]]):
            return False
        inside = next(((a, b) for a, b in bounds if a <= before and after <= b), None)
        if not inside:
            return False
        left = max(inside[0], before - .60, result[first-1]["end_sec"] if first else 0.0)
        right = min(inside[1], after + .28, result[last]["start_sec"] if last < len(tokens) else inside[1])
        if left >= right or right - left > 14:
            return False
        pending = result.copy()
        if not repair(reads, pending, offsets, original, first, last, left, right, islands):
            return False
        changed = [i for i in range(max(0, first - 1), last) if result[i] is not pending[i]]
        for i in changed:
            start, end = pending[i]["start_sec"], pending[i]["end_sec"]
            if (not inside[0] <= start < end <= inside[1] + _EPSILON
                    or (i and pending[i-1]["end_sec"] > start + _EPSILON)
                    or (i+1 < len(pending) and end > pending[i+1]["start_sec"] + _EPSILON)):
                return False
        result[:] = pending
        fixed.append({"kind": repair.__name__.lstrip("_"), "start": offsets[first], "end": offsets[last],
                      "affected_start": offsets[min(changed, default=first)],
                      "before": [before, after], "after": [result[first]["start_sec"], result[last-1]["end_sec"]]})
        return True

    def note(a, b):
        notes.append({"start": offsets[a], "end": offsets[b],
                      "detail": "逐字时间与语音停顿不一致，局部核对不足以确定时码，请回听这一句。"})

    def stretched(a, b):
        return (4 <= offsets[b] - offsets[a] <= 11
                and any(tokens[j]["start_sec"] - tokens[j-1]["end_sec"] >= .76 for j in range(a+1, b))
                and sum(t["end_sec"] - t["start_sec"] < .035 for t in tokens[a:b]) >= 2)

    turns = {i for i, offset in enumerate(offsets) if offset in speaker_breaks}
    for first, last in _suspects(tokens, edges, turns)[:_MAX_GAPS]:
        if any(stretched(a, b) and stretched(b, c) and a < last and c > first
               for a, b, c in zip(edges, edges[1:], edges[2:])):
            continue
        if not try_range(first, last, _exact_bursts):
            note(first, last)
        occupied.update(range(first, last))
    for first, split, last in zip(edges, edges[1:], edges[2:]):
        if not stretched(first, split) or not stretched(split, last) or first in occupied:
            continue
        def verify(reads, target, offsets, text, a, b, left, right, islands):
            return _paired_clauses(reads, target, offsets, text, a, split, b, left, right, islands, script_lines)
        if try_range(first, last, verify):
            fixed[-1].update(kind="paired_clauses", boundary=[result[split-1]["end_sec"], result[split]["start_sec"]])
        else:
            note(first, last)
        occupied.update(range(first, last))
    retries = 0
    for first, last in zip(edges, edges[1:]):
        if last - first < 3 or last - 1 in occupied:
            continue
        if tokens[last-1]["start_sec"] - tokens[last-2]["end_sec"] < .44:
            continue
        retries += 1
        if retries <= _MAX_GAPS and try_range(first, last, _lost_tail):
            continue
        if tokens[last-1]["start_sec"] - tokens[last-2]["end_sec"] > .78:
            note(last-1, last)
    return result, fixed, notes
