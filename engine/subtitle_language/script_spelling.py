"""Offline script spelling and local review from Resolve Short Drama Kit 0.1.13."""

from __future__ import annotations

import ctypes
import re
import threading
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from functools import cache, cached_property
from typing import Any

from .linebreak_engine import _windows_icu, clean_subtitle_text, visual_char_len

_TONE_MARKS = {"\u0300", "\u0301", "\u0304", "\u030c"}
_CLAUSE_BOUNDARY = re.compile(r"[。！？!?，,；;：:…\r\n]+|\.{2,}")
_SHORT_HAN_NAME = re.compile(r"[\u3400-\u9fff]{2,3}")
_ORGANIZATION_NAME_SUFFIX = r"(?:集团|(?:有限)?公司|工作室|研究院|总部)"
_ORGANIZATION_SUFFIX = re.compile(rf"(?:副?总裁|董事长|{_ORGANIZATION_NAME_SUFFIX})$")
_REPORT_FOR_DUTY = re.compile(
    r"(?:来|去|到|赴)([\u3400-\u9fff]{0,6}(?:部|科|处|室|组|公司|总部|单位))报[到道]$"
)
_NEWS_LOCATION = re.compile(r"新闻|媒体|采访|记者|现场|宣传|编辑|广播|电视|报社")
SPELLING_CONTEXT_CHARS = 8


@cache
def _pinyin_reader():
    try:
        from pypinyin import Style, lazy_pinyin

        return lambda char: "".join(lazy_pinyin(char, style=Style.NORMAL))
    except ImportError:
        pass
    library = _windows_icu()
    if library is None:
        return str
    try:
        uchar = ctypes.c_uint16
        index = ctypes.c_int32
        open_translator = library.utrans_openU
        open_translator.argtypes = [ctypes.POINTER(uchar), index, ctypes.c_int, ctypes.POINTER(uchar), index, ctypes.c_void_p, ctypes.POINTER(index)]
        open_translator.restype = ctypes.c_void_p
        transliterate = library.utrans_transUChars
        transliterate.argtypes = [ctypes.c_void_p, ctypes.POINTER(uchar), ctypes.POINTER(index), index, index, ctypes.POINTER(index), ctypes.POINTER(index)]
        transliterate.restype = None
        rule = "Han-Latin".encode("utf-16-le")
        rule_text = (uchar * (len(rule) // 2)).from_buffer_copy(rule)
        error = index(0)
        handle = open_translator(rule_text, len(rule_text), 0, None, 0, None, ctypes.byref(error))
        if error.value > 0 or not handle:
            return str
    except (AttributeError, OSError):
        return str
    lock = threading.Lock()

    def read(char: str) -> str:
        utf16 = char.encode("utf-16-le")
        buffer = (uchar * 32)()
        ctypes.memmove(buffer, utf16, len(utf16))
        length = index(len(utf16) // 2)
        limit = index(length.value)
        status = index(0)
        with lock:
            transliterate(handle, buffer, ctypes.byref(length), len(buffer), 0, ctypes.byref(limit), ctypes.byref(status))
        if status.value > 0:
            return char
        latin = bytes(buffer)[: length.value * 2].decode("utf-16-le")
        without_tone = "".join(mark for mark in unicodedata.normalize("NFD", latin) if mark not in _TONE_MARKS)
        return unicodedata.normalize("NFC", without_tone).replace("ü", "v")

    return read


def _is_han(char: str) -> bool:
    return "CJK UNIFIED IDEOGRAPH" in unicodedata.name(char, "")


@cache
def _pinyin(char: str) -> str:
    if not _is_han(char):
        return char.casefold()
    return _pinyin_reader()(char).casefold()


def _same_spelling_sound(actual: str, expected: str) -> bool:
    return all(
        left.casefold() == right.casefold()
        or (_is_han(left) and _is_han(right) and _pinyin(left) == _pinyin(right))
        for left, right in zip(actual, expected, strict=True)
    )


def _hotword_ranges(text: str, hotwords: Iterable[str]) -> list[tuple[int, int]]:
    ranges = []
    for word in hotwords:
        if len(word) > 1:
            ranges.extend((item.start(), item.end()) for item in re.finditer(re.escape(word), text, re.IGNORECASE))
    return ranges


def _organization_stems(terms: Iterable[str]) -> set[str]:
    return {stem for term in terms if 2 <= len(stem := _ORGANIZATION_SUFFIX.sub("", term)) < len(term)}


def organization_references(text: str, hotwords: Iterable[str]) -> tuple[str, ...]:
    """Find names spoken in short form or with a different registered suffix."""
    names = {
        match[0]
        for stem in _organization_stems(clean_subtitle_text(word) for word in hotwords)
        for match in re.finditer(re.escape(stem) + _ORGANIZATION_NAME_SUFFIX + "?", text)
    }
    return tuple(sorted(names, key=lambda name: (-len(name), name)))


def _inferred_hotwords(terms: set[str]) -> set[str]:
    inferred = _organization_stems(terms)
    for term in terms:
        if _SHORT_HAN_NAME.fullmatch(term):
            last = term[-1]
            inferred.update({last * 2, "小" + last, "老" + last, "阿" + last})
    return inferred


def _script_reference(script_lines: Iterable[str]) -> tuple[str, list[int], dict[int, str]]:
    phrases = []
    ends = []
    spelling_positions = {}
    length = 0
    for line in script_lines:
        for clause in _CLAUSE_BOUNDARY.split(line):
            phrase = clean_subtitle_text(clause)
            if not phrase:
                continue
            # Arrival at an office takes 报到 even when the submitted script uses 报道.
            check_in = _REPORT_FOR_DUTY.search(phrase)
            if check_in and not _NEWS_LOCATION.search(check_in[1]):
                spelling_positions[length + len(phrase) - 1] = phrase[-1]
                phrase = phrase[:-1] + "到"
            length += len(phrase)
            phrases.append(phrase)
            ends.append(length)
    return "".join(phrases), ends, spelling_positions


class SpellingReference:
    """The episode's possible spellings, shared across its selected source cuts."""

    def __init__(self, text: str) -> None:
        self.text = text

    @classmethod
    def from_lines(cls, script_lines: Iterable[str]) -> SpellingReference:
        text, _, _ = _script_reference(script_lines)
        return cls(text)

    @cached_property
    def _readings(self) -> tuple[str, ...]:
        return tuple(map(_pinyin, self.text))

    def has_competing_spelling(self, phrase: str, start: int, end: int) -> bool:
        readings = self._readings
        pronunciation = tuple(map(_pinyin, phrase))
        width = len(pronunciation)
        expected = phrase[start:end].casefold()
        return any(
            readings[candidate] == pronunciation[0]
            and readings[candidate:candidate + width] == pronunciation
            and self.text[candidate + start:candidate + end].casefold() != expected
            for candidate in range(len(readings) - width + 1)
        )


def _adjacent_matches(opcodes: Sequence[tuple[str, int, int, int, int]], index: int) -> tuple[int, int]:
    left = opcodes[index - 1] if index else None
    right = opcodes[index + 1] if index + 1 < len(opcodes) else None
    return (
        left[4] - left[3] if left and left[0] == "equal" else 0,
        right[4] - right[3] if right and right[0] == "equal" else 0,
    )


def _has_local_phrase(
    opcodes: Sequence[tuple[str, int, int, int, int]], index: int, phrase_ends: Sequence[int]
) -> bool:
    """Require exact context on both sides of an inferred term."""
    _, _, _, start, end = opcodes[index]
    phrase_index = bisect_right(phrase_ends, start)
    phrase_start = phrase_ends[phrase_index - 1] if phrase_index else 0
    phrase_end = phrase_ends[phrase_index]
    left_match, right_match = _adjacent_matches(opcodes, index)
    return (
        phrase_start <= start < end <= phrase_end
        and left_match >= start - phrase_start
        and right_match >= phrase_end - end
        and (max(left_match, right_match) >= 4 or min(left_match, right_match) >= 2)
    )


def _review_clause(
    phrase_ends: Sequence[int], opcodes: Sequence[tuple[str, int, int, int, int]], index: int,
) -> tuple[int, int] | None:
    """Find a spoken clause that actually shares nearby exact text with a difference."""
    tag, a, b, start, end = opcodes[index]
    phrase_index = bisect_right(phrase_ends, start)
    if phrase_index == len(phrase_ends) or end > phrase_ends[phrase_index]:
        return None
    phrase_start = phrase_ends[phrase_index - 1] if phrase_index else 0
    phrase_end = phrase_ends[phrase_index]
    left_match, right_match = _adjacent_matches(opcodes, index)
    before = min(start - phrase_start, left_match)
    after = min(phrase_end - end, right_match)
    if tag != "replace" and min(before, after) < 2:
        return None
    enough_context = max(before, after) >= 4 or min(before, after) >= 2
    if not enough_context or before + after < max(b - a, end - start):
        return None
    return phrase_start, phrase_end


def _cue_script_spans(cue_ends: Sequence[int], opcodes: Sequence[tuple]) -> list[tuple[int, int]]:
    """Project cue edges using the aligned *spoken* characters on each side of a cut."""
    spoken = [op for op in opcodes if op[1] < op[2]]
    block_ends = [op[2] for op in spoken]

    def edge(char: int, after: bool) -> int:
        _, a, b, c, d = spoken[bisect_right(block_ends, char)]
        if b - a == d - c:
            return c + char - a + int(after)
        # A deletion has c == d. An unequal replacement has no reliable internal
        # character alignment, so keep it with its first spoken character.
        return c if char == a and not after else d

    return [
        (edge(a, False), edge(b - 1, True)) if a < b else (0, 0)
        for a, b in zip((0, *cue_ends), cue_ends)
    ]


def _cue_differences(
    difference: dict, opcode: tuple, clause: tuple[int, int], script: str,
    cue_ends: Sequence[int], cue_spans: Sequence[tuple[int, int]],
) -> Iterable[dict]:
    tag, a, b, c, d = opcode
    boundary = tag == "insert" and a in cue_ends
    if boundary:
        # _review_clause already required exact evidence on both sides within
        # this one clause. Report the missing words once, at the preceding cue.
        first = last = bisect_left(cue_ends, a)
    else:
        first = bisect_right(cue_ends, a)
        last = bisect_right(cue_ends, max(a, b - 1))
    unaligned = tag == "replace" and first != last and d - c != b - a
    for row in range(first, last + 1):
        cue_start = 0 if row == 0 else cue_ends[row - 1]
        if cue_start == cue_ends[row]:
            continue
        script_left, script_right = cue_spans[row]
        if boundary:
            script_right = d
        left, right = max(clause[0], script_left), min(clause[1], script_right)
        if unaligned:
            if row != first:
                continue
            # Only the unmatched block can be attributed, and only as a whole.
            yield {**difference, "script_reference": script[c:d], "cue_idx": row, "across_cues": True}
            continue
        reference_start, reference_end = max(left, c - 10), min(right, d + 10)
        reference = script[reference_start:reference_end]
        if reference:
            reference = ("…" if reference_start > left else "") + reference + ("…" if reference_end < right else "")
        yield {
            **difference,
            "asr_start": max(a, cue_start), "asr_end": min(b, cue_ends[row]),
            "asr_text": difference["asr_text"][max(0, cue_start - a):cue_ends[row] - a],
            "script_text": script[max(c, left):min(d, right)],
            "script_reference": reference, "cue_idx": row,
            **({"between_cues": True} if boundary else {}),
        }


def _compare_dialogue(
    script_lines: Iterable[str], asr_text: str, hotwords: Iterable[str], *, correct: bool,
    cue_ends: Sequence[int] = (), episode_reference: SpellingReference | None = None,
    spoken_context: tuple[str, str] = ("", ""),
) -> dict[str, Any]:
    original = clean_subtitle_text(asr_text)
    script, phrase_ends, spelling_positions = _script_reference(script_lines)
    if not script:
        return {"text": original, "differences": []}
    # Match SequenceMatcher's per-character case folding, including multi-codepoint
    # folds. A fully matching passage has no substitution or cue review to locate.
    if len(original) == len(script) and all(a.casefold() == b.casefold() for a, b in zip(original, script)):
        return {"text": original, "differences": []}
    matcher = SequenceMatcher(
        None, [ch.casefold() for ch in original], [ch.casefold() for ch in script], autojunk=False
    )
    opcodes = matcher.get_opcodes()
    cue_spans = _cue_script_spans(cue_ends, opcodes) if cue_ends else []
    terms = {clean_subtitle_text(term) for term in hotwords}
    inferred_terms = _inferred_hotwords(terms) - terms
    script_ranges = _hotword_ranges(script, terms)
    inferred_ranges = _hotword_ranges(script, inferred_terms)
    asr_ranges = _hotword_ranges(original, terms | inferred_terms) if correct else []
    context_chars = len(spoken_context[0]) + len(spoken_context[1])
    matched_chars = sum(b - a for tag, a, b, _, _ in opcodes if tag == "equal")
    shared_context = correct and 2 * (matched_chars + context_chars) >= 0.45 * (
        len(original) + len(script) + 2 * context_chars
    )
    reference = (episode_reference or SpellingReference(script)) if shared_context else None
    output = []
    differences = []
    for index, (tag, a, b, c, d) in enumerate(opcodes):
        actual, expected = original[a:b], script[c:d]
        if tag == "equal":
            output.append(actual)
            continue
        is_script_term = any(start <= c < d <= end for start, end in script_ranges)
        is_inferred_term = any(start <= c < d <= end for start, end in inferred_ranges)
        is_attendance_spelling = (
            d - c == 1 and c in spelling_positions and actual == "道"
            and (index + 1 == len(opcodes) or opcodes[index + 1][0] == "equal")
        )
        if (
            reference is not None
            and tag == "replace"
            and len(actual) == len(expected)
            and not any(start < b and a < end for start, end in asr_ranges)
            and (is_attendance_spelling or _same_spelling_sound(actual, expected))
        ):
            trusted_term = is_script_term or (
                (is_inferred_term or is_attendance_spelling) and _has_local_phrase(opcodes, index, phrase_ends)
            )
            if _unambiguous_spelling(
                original, script, phrase_ends, opcodes, index, trusted_term, reference, spoken_context
            ):
                output.append(expected)
                continue
        output.append(actual)
        difference = {
            "code": "SCRIPT_DIFF",
            "asr_start": a,
            "asr_end": b,
            "asr_text": actual,
            "script_text": expected,
            "reason": {
                "insert": "剧本有额外台词",
                "delete": "仅识别稿中出现",
                "replace": "剧本与识别稿专名用字不同" if is_script_term or is_inferred_term else "剧本与识别稿用字不同",
            }[tag],
        }
        if correct:
            if spelling_positions:
                difference["script_text"] = "".join(spelling_positions.get(i, script[i]) for i in range(c, d))
            differences.append(difference)
        elif (clause := _review_clause(phrase_ends, opcodes, index)) is not None:
            differences.extend(_cue_differences(difference, opcodes[index], clause, script, cue_ends, cue_spans))
    return {"text": "".join(output), "differences": differences}


def _unambiguous_spelling(
    original: str, script: str, phrase_ends: Sequence[int],
    opcodes: Sequence[tuple[str, int, int, int, int]], index: int, trusted_term: bool,
    episode_reference: SpellingReference, spoken_context: tuple[str, str],
) -> bool:
    """Require continuous spoken evidence and a unique spelling in the episode."""
    _, asr_start, asr_end, start, end = opcodes[index]
    before, after = _adjacent_matches(opcodes, index)
    limit = SPELLING_CONTEXT_CHARS
    left, right = start - min(before, limit), end + min(after, limit)
    prefix, suffix = "", ""
    if start == before == asr_start and start < limit:
        prefix = spoken_context[0][-(limit - start):]
    remaining = len(script) - end
    if remaining == after == len(original) - asr_end and remaining < limit:
        suffix = spoken_context[1][:limit - remaining]
    if not trusted_term:
        first_phrase = bisect_right(phrase_ends, start)
        clause_start = phrase_ends[first_phrase - 1] if first_phrase else 0
        clause_end = phrase_ends[bisect_left(phrase_ends, end)]
        offset = asr_start - start + clause_start
        size = clause_end - clause_start
        if offset < 0 or offset + size > len(original):
            return False
        spoken = original[offset:offset + size]
        phrase = script[clause_start:clause_end]
        if not _same_spelling_sound(spoken, phrase):
            return False
        matched = sum(a.casefold() == b.casefold() for a, b in zip(spoken, phrase))
        left, right = min(left, clause_start), max(right, clause_end)
        contextual = matched + right - left - size + len(prefix) + len(suffix)
        if matched < max(4, size / 2) and contextual < max(6, size / 2):
            return False

    phrase = prefix + script[left:right] + suffix
    relative = len(prefix) + start - left
    return not episode_reference.has_competing_spelling(phrase, relative, relative + end - start)


def correct_episode_text(
    script_lines: Iterable[str], asr_text: str, hotwords: Iterable[str] = (), *,
    episode_reference: SpellingReference | None = None, spoken_context: tuple[str, str] = ("", ""),
) -> dict[str, Any]:
    """Use context and pronunciation to correct unambiguous script spellings."""
    return _compare_dialogue(
        script_lines, asr_text, hotwords, correct=True,
        episode_reference=episode_reference, spoken_context=spoken_context,
    )


def script_diff(
    cues: Sequence[Mapping[str, Any]], script_lines: Iterable[str], hotwords: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Attach only locally supported script references to the cues they affect."""
    ends = []
    texts = []
    size = 0
    for cue in cues:
        value = clean_subtitle_text(str(cue.get("text", "")))
        texts.append(value)
        size += len(value)
        ends.append(size)
    if not size:
        return []
    return _compare_dialogue(script_lines, "".join(texts), hotwords, correct=False, cue_ends=ends)["differences"]
