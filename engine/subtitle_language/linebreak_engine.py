"""Offline line breaking and speech snapping from Resolve Short Drama Kit 0.1.11."""

from __future__ import annotations

import ctypes
import math
import os
import re
import string
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import accumulate
from typing import Any

from .chinese_lexicon import tag_words

PUNCT_RE = re.compile(
    r"[\s\u3000,.!?;:，。！？；：、\"\"''「」『』《》〈〉（）()【】\[\]—…·~～\-]"
)

_MARKER = re.compile(r"\|{1,2}\s*\[(PAUSE|GAP)(?:\s+(\d+)f)?\]\s*\|{1,2}", re.I)
_ASCII_WORD = re.compile(r"[A-Za-z0-9]+(?:['’_\-][A-Za-z0-9]+)*")
_MIXED_TITLE = re.compile(r"[A-Z0-9]{2,}(?:主管|经理|总监|导演|老师|医生|先生|小姐|女士|总裁|同事|部门|集团)")
_LATIN_POSSESSIVE = re.compile(r"[我你他她它](?:们)?家?的(?=[A-Za-z0-9])")
_DEMONSTRATIVE = re.compile(r"[这那哪][个间栋辆件所只家]")
_CLAUSE_END_NOUN = re.compile(_DEMONSTRATIVE.pattern + r"([\u3400-\u9fff]{2,4}?)[了嘛吧呢啊呀吗]?$")
_PARTICLES = frozenset("的地得把被向给跟和与在将从对让比")
_SUFFIXES = (
    "一个", "那个", "这个", "有个", "这种", "那种", "某个",
    "可是", "但是", "不过", "因为", "所以", "如果", "虽然", "既然", "而且",
)
_ORPHANS = frozenset("的地得了吗吧呢啊呀着过")
_SENTENCE_MARKS = frozenset("。！？；，、.!?;,")
_SENTENCE_ENDS = frozenset("。！？!?")
_CLAUSE_MARKS = frozenset("，,；;")
_HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
_ASPECT = {"了", "着", "过"}
_COMPLEMENTS = set("好完到住见懂清开上下来去回出进起掉")
_DEGREE = {"很", "更", "最", "颇", "太", "极", "非常", "相当", "十分", "特别"}
_MODALS = {"能", "能否", "能够", "会", "得", "要", "应", "应该", "该", "可以", "必须", "愿", "愿意", "敢", "想", "请"}
_NOMINAL = {"noun", "person", "dual", "adjective", "place", "english", "idiom"}
_PREDICATIVE = {"verb", "dual", "auxiliary"}
_TOTAL_ADVERBS = {"一共", "总共", "统共", "合计", "总计", "共计", "累计", "到底", "究竟"}
_EACH_SUBJECT = re.compile(r"每一[\u3400-\u9fff](?=[都均也])")
_SPOKEN_ID = re.compile(r"(?:号码|电话|手机号|尾号|编号|账号|验证码)(?:是|为)?([零〇一二三四五六七八九幺0-9０-９]{3,})\Z")


@dataclass(frozen=True)
class _Character:
    text: str
    start: float
    end: float
    token_start: bool = True


@dataclass(frozen=True, slots=True)
class _BreakPlan:
    cost: float
    end: int
    following: _BreakPlan | None


@dataclass(frozen=True, slots=True)
class _Word:
    text: str
    start: int
    end: int
    kind: str


def _display_character(char: str) -> bool:
    category = unicodedata.category(char)
    normal = unicodedata.normalize("NFKC", char) if "\uff01" <= char <= "\uff5e" else char
    return not (char.isspace() or normal in string.punctuation or category.startswith("P") or category in {"Cc", "Cf"})


def clean_subtitle_text(text: str) -> str:
    """Remove subtitle punctuation, whitespace, and waveform marker syntax."""
    return "".join(char for char in _MARKER.sub("", text) if _display_character(char))


def sentence_punctuation_offsets(text: str) -> dict[int, int]:
    """Find clause boundaries and their required timing gaps in cleaned text."""
    offsets = {}
    count = 0
    for char in _MARKER.sub("", text):
        if _display_character(char):
            count += 1
        elif char in _SENTENCE_ENDS and count:
            offsets[count] = 2
        elif char in _CLAUSE_MARKS and count:
            offsets.setdefault(count, 3)
    return offsets


def _visual_char_len(text):
    cleaned = PUNCT_RE.sub("", text)
    if not cleaned:
        return 0
    total = sum(1.0 if ord(ch) > 127 else 0.5 for ch in cleaned)
    return max(1, int(math.floor(total)))


def visual_char_len(text: str) -> int:
    """Use the same floored visual width as the subtitle auditor."""
    return _visual_char_len(clean_subtitle_text(text))


def _expand_tokens(tokens: Iterable[Mapping[str, Any]]):
    chars: list[_Character] = []
    protected: set[int] = set()
    punctuation: set[int] = set()
    markers: dict[int, tuple[str, int]] = {}
    prev_ascii_word = ""
    for token in tokens:
        raw = str(token.get("text") or "")
        if not raw:
            continue
        offset = len(chars)
        for marker in _MARKER.finditer(raw):
            position = offset + len(clean_subtitle_text(raw[: marker.start()]))
            markers[position] = marker.group(1).lower(), int(marker.group(2) or 0)
        raw = _MARKER.sub("", raw)
        displayed = [i for i, char in enumerate(raw) if _display_character(char)]
        if not displayed:
            if any(char in _SENTENCE_MARKS for char in raw):
                punctuation.add(len(chars))
            if raw:
                prev_ascii_word = ""
            continue
        start = float(token["start_sec"])
        end = float(token["end_sec"])
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("字幕字级时间戳必须是有限数字。")
        start = max(0.0, start, chars[-1].start if chars else 0.0)
        end = max(start, end)
        duration = (end - start) / len(displayed)
        match_text = "".join(unicodedata.normalize("NFKC", char) if ord(char) <= 127 or "\uff01" <= char <= "\uff5e" else char for char in raw)
        for match in _ASCII_WORD.finditer(match_text):
            pos = offset + sum(index < match.start() for index in displayed)
            count = sum(match.start() <= index < match.end() for index in displayed)
            protected.update(range(pos + 1, pos + count))
        for index, char in enumerate(raw):
            if char in _SENTENCE_MARKS:
                punctuation.add(offset + sum(position < index for position in displayed))
        ascii_word = match_text if _ASCII_WORD.fullmatch(match_text) else ""
        if prev_ascii_word and ascii_word and len(prev_ascii_word) == len(ascii_word) == 1 and offset not in markers:
            protected.add(offset)
        prev_ascii_word = ascii_word
        for index, position in enumerate(displayed):
            chars.append(_Character(raw[position], start + duration * index, start + duration * (index + 1),
                                    token_start=index == 0))
    return chars, protected, punctuation, markers


def _term_boundaries(text: str, hotwords: Iterable[str]) -> set[int]:
    protected: set[int] = set()
    for word in hotwords:
        word = clean_subtitle_text(word)
        if len(word) > 1:
            for match in re.finditer(f"(?=({re.escape(word)}))", text, re.IGNORECASE):
                protected.update(range(match.start() + 1, match.start() + len(word)))
    for match in _MIXED_TITLE.finditer(text):
        protected.update(range(match.start() + 1, match.end()))
    return protected


@cache
def _windows_icu():
    if os.name != "nt":
        return None
    try:
        return ctypes.CDLL("icu.dll", winmode=0x00000800)  # System32
    except OSError:
        return None


@cache
def _han_word_breaker():
    library = _windows_icu()
    if library is None:
        return None
    try:
        opening, advance, closing = library.ubrk_open, library.ubrk_next, library.ubrk_close
    except AttributeError:
        return None
    int32 = ctypes.c_int32
    wchar = ctypes.c_uint16
    opening.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(wchar), int32, ctypes.POINTER(int32)]
    opening.restype = ctypes.c_void_p
    advance.argtypes = [ctypes.c_void_p]
    advance.restype = int32
    closing.argtypes = [ctypes.c_void_p]
    closing.restype = None

    def break_words(han: str):
        buffer = (wchar * len(han)).from_buffer_copy(han.encode("utf-16-le"))
        error = int32(0)
        iterator = opening(1, b"zh", buffer, len(han), ctypes.byref(error))  # UBRK_WORD
        if not iterator:
            return
        try:
            if error.value <= 0:
                start = 0
                while (end := advance(iterator)) >= 0:
                    yield start, end
                    start = end
        finally:
            closing(iterator)

    return break_words


def _dictionary_boundaries(text: str, protected: set[int], pauses: set[int], max_width: int) -> set[int]:
    break_words = _han_word_breaker()
    result: set[int] = set()
    if break_words is None:
        return result
    for match in _HAN_RUN.finditer(text):
        for start, end in break_words(match.group()):
            if not 1 < end - start <= max_width:
                continue
            start, end = start + match.start(), end + match.start()
            positions = set(range(start + 1, end))
            if start not in protected and end not in protected and not positions.intersection(pauses):
                result.update(positions)
    return result


def _word_kind(text: str, tag: str) -> str:
    """Reduce dictionary tags to the roles needed for cue boundaries."""
    if text == "的":
        return "relative"
    if text in _ASPECT:
        return "aspect"
    if len(text) == 2 and text[0] in "上下进出回过起" and text[1] in "来去":
        return "verb"
    if text in _MODALS:
        return "auxiliary"
    if text in _DEGREE or text in {"正在", "一起", "一同", "一并"}:
        return "adverb"
    if text in {"这", "那", "哪", "这些", "那些", "哪些"}:
        return "demonstrative"
    if tag.startswith("d") and text.endswith("性"):
        return "adjective"
    if len(text) == 2 and text[0] in "超极特较更最" and tag_words(text[1])[0].tag.startswith("a"):
        return "adjective"
    if tag in {"vn", "vd"}:
        return "dual"
    if tag.startswith("nr"):
        return "person"
    if tag.startswith("n") or tag in {"j", "g"}:
        return "noun"
    if tag.startswith("a") or tag in {"b", "z"}:
        return "adjective"
    if tag.startswith("v"):
        return "verb"
    if tag.startswith("m"):
        return "number"
    return {
        "q": "classifier", "f": "location", "s": "place", "t": "time", "r": "pronoun", "c": "conjunction",
        "d": "adverb", "p": "preposition", "y": "particle", "eng": "english", "i": "idiom", "l": "idiom",
    }.get(tag, "unknown")


def _clause_starts(words: list[_Word]) -> set[int]:
    """Recognize a new subject or sequential action after a completed predicate."""
    starts = set()
    for i in range(1, len(words) - 1):
        word, previous = words[i], words[i - 1]
        if word.kind not in {"pronoun", "person"} and word.text not in {"再", "随后", "接着", "然后"}:
            continue
        if previous.kind == "english" and word.kind == "person":
            continue
        closed = previous.kind in {"aspect", "particle"} or (
            previous.kind in _NOMINAL and any(w.kind in _PREDICATIVE for w in words[max(0, i - 5):i - 1])
        )
        if not closed:
            continue
        following = words[i + 1:i + 5]
        predicate = next((w for w in following if w.kind not in {"time", "adverb"}), None)
        if predicate and predicate.kind in _PREDICATIVE and not any(w.kind == "relative" for w in following):
            starts.add(i)
    return starts


def _phrase_end(words: list[_Word], index: int, max_width: int, clause_starts: set[int]) -> int:
    """Find a local constituent's last token without crossing another clause or exceeding cue width."""
    end = index
    width = 0
    while end < len(words):
        word = words[end]
        if end > index:
            if end in clause_starts or word.kind == "conjunction":
                break
            if index not in clause_starts and word.kind in {"preposition", "auxiliary"}:
                break
            if index not in clause_starts and word.kind in {"pronoun", "demonstrative", "time"} and end > index + 1:
                break
            if word.kind in {"adverb", "number"} and words[end - 1].kind in _NOMINAL and end > index + 1:
                break
            if word.kind == "aspect" and words[end - 1].kind in _PREDICATIVE:
                break
        width += sum(1 if ord(c) <= 127 else 2 for c in word.text)
        if max(1, width // 2) > max_width:
            break
        end += 1
    return end


def _clause_phrases(
    words: list[_Word], max_width: int, phrases: dict[int, tuple[int, float]], joins: dict[int, float],
    particles: set[int] | None,
) -> None:
    """Score complete constructions and their internal joins using neighboring parts of speech."""
    clause_starts = _clause_starts(words)
    for index in range(1, len(words)):
        left, right = words[index - 1], words[index]
        previous = words[index - 2].kind if index >= 2 else ""
        # Several Chinese classifiers also have a dictionary verb reading. A number
        # followed by a one-character word and a nominal head licenses that reading.
        classifier = left.kind == "number" and len(right.text) == 1 and (
            right.kind == "classifier" or (
                right.kind == "verb" and index + 1 < len(words) and words[index + 1].kind in _NOMINAL
            )
        )
        complement = right.text in _COMPLEMENTS and left.kind in _PREDICATIVE
        abbreviation = left.kind == "english" and left.text.isupper() and right.kind in _NOMINAL | {"verb", "unknown"}
        recipient = left.kind in _PREDICATIVE and left.text.endswith("给") and right.kind in _NOMINAL | {"pronoun"}
        # With an omitted 一, the bare classifier in 买个 / 有位 belongs to
        # the preceding predicate. Don't reward it as the start of an object.
        if particles is not None and left.kind in _PREDICATIVE and right.kind == "classifier" and len(right.text) == 1:
            particles.add(right.start)
            continue
        if classifier or complement or abbreviation or recipient or right.kind in {"relative", "aspect"} or left.kind == "relative":
            joins[right.start] = 1.45
            continue
        if left.kind in {"number", "classifier", "demonstrative"} or (
            left.kind == "adjective" and right.kind in _NOMINAL
        ):
            joins[right.start] = 1.3
        elif left.kind in {"adverb", "auxiliary"} or left.kind in _NOMINAL and right.kind in _NOMINAL:
            joins[right.start] = 0.8

        end = _phrase_end(words, index, max_width, clause_starts)
        if end < index + 2:
            continue
        phrase = words[index:end]
        if index in clause_starts:
            phrases[right.start] = (phrase[-1].end, 13.0)
            continue
        relative = any(word.kind == "relative" for word in phrase[:-1])
        quantified = right.kind == "number" or right.kind == "demonstrative" and phrase[1].kind == "number"
        head = phrase[-2] if phrase[-1].kind in {"aspect", "particle"} else phrase[-1]
        # A counted object or the head of a relative/attributive construction can
        # have a verb or untagged morpheme as its dictionary's dominant reading.
        noun_role = (relative or quantified or right.kind in _NOMINAL) and head.kind in {"verb", "unknown"}
        if head.kind not in _NOMINAL and not noun_role:
            continue
        left_complement = left.text in _COMPLEMENTS and previous in _PREDICATIVE
        inferred_predicate = left.kind in _NOMINAL and previous in {"adverb", "auxiliary", "pronoun"}
        if (
            left.kind == "adverb" and len(left.text) > 1 and left.text not in _DEGREE
            and previous in _NOMINAL | {"adverb", "pronoun"} and (quantified or right.kind == "adjective")
        ):
            inferred_predicate = True
        predicate = left.kind in _PREDICATIVE or inferred_predicate
        if right.kind in _PREDICATIVE and right.text.endswith("给") and phrase[1].kind in _NOMINAL | {"pronoun"}:
            strength = 11
        elif left.kind == "aspect" or left_complement:
            # Keep the second verb with its object in a sequence such as
            # "remember to [close the door]", including its result complement.
            embedded = left_complement and index >= 3 and words[index - 3].kind in _PREDICATIVE
            strength = 6 if embedded else 12
        elif left.kind == "auxiliary" and right.kind in _PREDICATIVE:
            strength = 11
        elif left.kind == "pronoun" and previous in _PREDICATIVE and right.kind in _PREDICATIVE:
            # A pronoun between two verbs can introduce the embedded action.
            strength = 11
        elif quantified and predicate:
            strength = 11
        elif relative and predicate:
            strength = 11
        elif inferred_predicate and right.kind in _NOMINAL:
            strength = 10
        elif predicate and right.kind in _NOMINAL | {"adverb", "pronoun", "verb"}:
            strength = 8
        elif left.kind in {"time", "location"} and right.kind in _PREDICATIVE:
            strength = 5
        else:
            continue
        # Prefer the complete argument when multiple nested analyses are possible.
        # This reward is used only when both adjacent timed cues are viable.
        strength += min(3, end - index - 1) * 0.6
        phrases[right.start] = (phrase[-1].end, strength)


def _clause_words(
    text: str, first: int, last: int, protected: set[int], max_width: int,
) -> tuple[list[_Word], set[int]]:
    words = []
    interiors = set()
    unknown_spans = []
    for token in tag_words(text[first:last], max_han_chars=max_width):
        start, end = first + token.start, first + token.end
        value = text[start:end]
        words.append(_Word(value, start, end, _word_kind(value, token.tag)))
        if token.tag == "x" and _HAN_RUN.fullmatch(value):
            if unknown_spans and unknown_spans[-1][1] == start:
                unknown_spans[-1] = (unknown_spans[-1][0], end)
            else:
                unknown_spans.append((start, end))
        # The aligner supplies Latin word boundaries even when displayed without spaces.
        elif start not in protected and end not in protected and _HAN_RUN.fullmatch(value):
            interiors.update(range(start + 1, end))
    # Keep Windows' dictionary as a fallback for unknown runs or a missing POS resource.
    for start, end in unknown_spans:
        if end - start > 1:
            local = {i - start for i in protected if start <= i <= end}
            interiors.update(start + i for i in _dictionary_boundaries(text[start:end], local, set(), max_width))
    return words, interiors


def _total_boundary(words: list[_Word]) -> int | None:
    """A nominalized action can end in 的 before a complete quantity predicate."""
    for i in range(1, len(words) - 2):
        if words[i].kind != "relative" or words[i + 1].text not in _TOTAL_ADVERBS:
            continue
        if not any(w.kind in _PREDICATIVE for w in words[max(0, i - 4):i]):
            continue
        for j in range(i + 2, min(i + 5, len(words))):
            word = words[j]
            if word.kind == "number":
                # A column label such as 总计三栏 is also a plausible noun phrase.
                if j == i + 2 and words[i + 1].text in {"合计", "总计", "累计"}:
                    break
                if (re.search(r"[\d零〇一二两三四五六七八九十百千万亿几多]", word.text)
                        and all(w.kind in _NOMINAL | {"number", "classifier", "particle", "unknown"}
                                for w in words[j + 1:])):
                    return words[i].end
                break
            if word.kind not in _PREDICATIVE | {"aspect"}:
                break
    return None


def _lexical_phrases(
    text: str, stops: set[int], protected: set[int], max_width: int, *, editorial: bool = False,
    totals: dict[tuple[int, int], int] | None = None,
) -> tuple[set[int], dict[int, tuple[int, float]], dict[int, float], set[int]]:
    interiors = set()
    phrases = {}
    joins = {}
    particles = set()
    first = 0
    for last in sorted({len(text), *(i for i in stops if 0 < i < len(text))}):
        words, positions = _clause_words(text, first, last, protected, max_width)
        interiors.update(positions)
        particles.update(
            word.start for word in words if len(word.text) == 1 and word.text in _PARTICLES | _ORPHANS
            and word.start not in positions and word.end not in positions
        )
        _clause_phrases(words, max_width, phrases, joins, None if editorial else particles)
        if totals is not None and "的" in text[first:last]:
            edge = _total_boundary(words)
            if edge is not None:
                totals[first, last] = edge
        first = last
    return interiors, phrases, joins, particles


def is_inside_word(text: str, offset: int, hotwords: Iterable[str], max_width: int) -> bool:
    """Check a possible timing discontinuity against the same word rules as segmentation."""
    protected = _term_boundaries(text, hotwords)
    if offset in protected:
        return True
    _, interiors = _clause_words(text, 0, len(text), protected, max_width)
    return offset in interiors


def _protect_grammatical_terms(
    text: str, protected: set[int], boundaries: set[int], max_width: int, name_aliases: Iterable[str],
) -> None:
    spans = [match.span() for name in name_aliases if name for match in re.finditer(re.escape(name), text)]
    for match in _LATIN_POSSESSIVE.finditer(text):
        end = match.end() + 1
        while end in protected:
            end += 1
        spans.append((match.start(), end))
    for end in boundaries | {len(text)}:
        first = max(0, end - 7)
        match = _CLAUSE_END_NOUN.search(text[first:end])
        if match:
            spans.append((first + match.start(1), first + match.end(1)))
    for start, end in spans:
        while start in protected:
            start -= 1
        while end in protected:
            end += 1
        positions = set(range(start + 1, end))
        if positions.isdisjoint(boundaries) and visual_char_len(text[start:end]) <= max_width:
            protected.update(positions)


def _sorted_islands(islands: Iterable[Sequence[float] | Mapping[str, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    intervals = []
    for island in islands:
        if isinstance(island, Mapping):
            start, end = island["start_sec"], island["end_sec"]
        else:
            start, end = island[:2]
        if math.isfinite(start) and math.isfinite(end) and end > start:
            intervals.append((max(0.0, start), end))
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        elif end > start:
            result.append((start, end))
    return result


def _island_assignments(chars: list[_Character], islands: list[tuple[float, float]]) -> list[int]:
    ends = [end for _, end in islands]
    result = []
    for char in chars:
        first = bisect_right(ends, char.start - 0.08)
        best = -1
        best_overlap = -0.081
        for index in range(first, len(islands)):
            start, end = islands[index]
            if start > char.end + 0.08:
                break
            overlap = min(char.end, end) - max(char.start, start)
            if overlap > best_overlap:
                best = index
                best_overlap = overlap
        result.append(best)
    return result


def _boundary_gaps(
    chars: list[_Character], islands: list[tuple[float, float]], assignments: list[int], fps: float,
    markers: dict[int, tuple[str, int]], gap_snap_sec: float,
) -> tuple[list[float], set[int]]:
    gaps = [math.inf] * (len(chars) + 1)
    pauses = set()
    for index in range(1, len(chars)):
        gap = max(0.0, chars[index].start - chars[index - 1].end)
        prev_island, next_island = assignments[index - 1 : index + 1]
        if 0 <= prev_island < next_island:
            gap = max(gap, islands[next_island][0] - islands[prev_island][1])
        mark, marked_frames = markers.get(index, ("", 0))
        gap = max(gap, marked_frames / fps)
        gaps[index] = gap * fps
        if mark == "pause" or gap >= gap_snap_sec - 1e-9:
            pauses.add(index)
    return gaps, pauses


def _distinct_word_times(chars: list[_Character], index: int) -> bool:
    left, right = chars[index - 1], chars[index]
    return left.end > left.start and right.end > right.start and right.start >= left.end - 1e-9


def _optimal_ranges(
    text: str, gaps: list[float], pauses: set[int], protected: set[int], punctuation: set[int],
    preferred: set[int], sentence_breaks: dict[int, int], start_frames: list[float], max_visual_chars: int, min_frames: int,
    phrases: Mapping[int, tuple[int, float]], joins: Mapping[int, float], particles: set[int],
    *, gap_tolerance: float = 1e-9, script_breaks: frozenset[int] = frozenset(),
) -> list[tuple[int, int]]:
    size = len(text)
    widths = [0]
    for char in text:
        widths.append(widths[-1] + (1 if ord(char) <= 127 else 2))
    best: list[_BreakPlan | None] = [None] * size + [_BreakPlan(0.0, size, None)]
    whole_phrases: dict[int, _BreakPlan] = {}
    for start in range(size - 1, -1, -1):
        if start in protected:
            continue
        for end in range(start + 1, size + 1):
            if end > start + 1 and end - 1 in pauses and end - 1 not in protected:
                break
            width = max(1, (widths[end] - widths[start]) // 2)
            if width > max_visual_chars:
                break
            following = best[end]
            if end in protected or following is None:
                continue
            available = start_frames[end] - start_frames[start]
            value = following.cost
            # Score the two adjacent cues together. The ordinary path remains available
            # if either cue is too short or the entire modifier and head won't fit.
            whole = whole_phrases.get(end)
            if whole is not None and available >= min_frames and whole.cost - phrases[end][1] < value:
                value = whole.cost - phrases[end][1]
                following = whole
            value = value + 18 + (max_visual_chars - width) * 0.1
            value += max(0, min_frames - available) * 1.6
            if available >= min_frames and (width > 2 or min(gaps[start], gaps[end]) >= 5):
                value -= sentence_breaks.get(start, 0) + sentence_breaks.get(end, 0)
            if width <= 2 and min(gaps[start], gaps[end]) < 5:
                value += 30
            if end < size and end not in pauses:
                # One frame of reading time outweighs any individual soft word join.
                value += joins.get(end, 0.0)
                penalty = 28 if gaps[end] < 5 else 14
                dangling = end - 1 in particles and text[end - 1] in _PARTICLES
                if end not in script_breaks and (dangling or text[start:end].endswith(_SUFFIXES)):
                    value += penalty
                if end not in script_breaks and end in particles:
                    value += penalty
                if gaps[end] < 4 and _DEMONSTRATIVE.match(text, end):
                    value += 8
                # Source seconds become local frame fractions after clipping.
                # An exact four-frame breath must not become 3.99999999999998.
                if 4 - gap_tolerance <= gaps[end] <= 12 + gap_tolerance:
                    value -= 5
                if end in punctuation:
                    value -= 3
                if end in preferred:
                    value -= 5
            if best[start] is None or value <= best[start].cost:
                best[start] = _BreakPlan(value, end, following)
            if start in phrases and end >= phrases[start][0] and available >= min_frames:
                previous = whole_phrases.get(start)
                if previous is None or value <= previous.cost:
                    whole_phrases[start] = _BreakPlan(value, end, following)
    if best[0] is None:
        atomic = [0] + [index for index in range(1, size) if index not in protected] + [size]
        word = next((text[a:b] for a, b in zip(atomic, atomic[1:]) if visual_char_len(text[a:b]) > max_visual_chars), "")
        raise ValueError(f"不可拆分词组「{word}」超过 {max_visual_chars} 个视觉字，请调整热词或字数上限。")
    ranges = []
    start = 0
    plan = best[0]
    while plan.following is not None:
        ranges.append((start, plan.end))
        start, plan = plan.end, plan.following
    return ranges


def _fit_frames(
    chars: list[_Character], ranges: list[tuple[int, int]], islands: list[tuple[float, float]],
    assignments: list[int], pauses: set[int], fps: float, timeline_frames: int | None,
    min_frames: int, gap_snap_sec: float, inward_snap_frames: int | None,
) -> list[dict[str, Any]]:
    speech_starts = []
    speech_ends = []
    for start, end in ranges:
        start_sec, end_sec = chars[start].start, chars[end - 1].end
        first, last = assignments[start], assignments[end - 1]
        shares_first = start > 0 and first == assignments[start - 1]
        shares_last = end < len(chars) and last == assignments[end]
        inward = math.inf if inward_snap_frames is None else inward_snap_frames / fps
        if first >= 0 and not shares_first and abs(islands[first][0] - start_sec) <= 0.20:
            start_sec = min(islands[first][0], start_sec + inward)
        if last >= 0 and not shares_last and abs(islands[last][1] - end_sec) <= 0.24:
            end_sec = max(islands[last][1], end_sec - inward)
        speech_starts.append(max(0, math.floor(start_sec * fps + 1e-9)))
        speech_ends.append(math.ceil(end_sec * fps - 1e-9))

    limit = math.ceil(chars[-1].end * fps) + min_frames if timeline_frames is None else timeline_frames
    if len(ranges) > limit or speech_starts[-1] >= limit:
        raise ValueError("字幕字级时间戳超出可用时间线范围，无法安排字幕。")
    starts = speech_starts.copy()
    for index in range(len(starts) - 1, -1, -1):
        next_start = starts[index + 1] if index + 1 < len(starts) else limit
        starts[index] = min(starts[index], next_start - 1)
    for index in range(len(starts)):
        starts[index] = max(starts[index], starts[index - 1] + 1 if index else 0)

    for index in range(len(starts) - 1, -1, -1):
        upper = starts[index + 1] if index + 1 < len(starts) else limit
        floor = max(starts[index - 1] + 1, speech_ends[index - 1]) if index else 0
        shortage = max(0, min_frames - (upper - starts[index]))
        starts[index] -= min(shortage, max(0, starts[index] - floor), 5)

    cues = []
    for index, (start, end) in enumerate(ranges):
        start_frame = starts[index]
        has_next = index + 1 < len(starts)
        upper = starts[index + 1] if has_next else limit
        end_frame = min(upper, max(start_frame + min_frames, speech_ends[index]))
        if has_next and end not in pauses and (upper - end_frame) / fps < gap_snap_sec:
            end_frame = upper
        cues.append({"text": "".join(char.text for char in chars[start:end]), "start_frame": start_frame, "end_frame": end_frame})
    return cues


def _reading_groups(ranges, cues, common_ends, min_frames):
    first = 0
    shortage = 0
    for i, ((_, end), cue) in enumerate(zip(ranges, cues)):
        shortage += max(0, min_frames - (cue["end_frame"] - cue["start_frame"]))
        if end in common_ends:
            yield shortage, ranges[first:i + 1]
            first = i + 1
            shortage = 0


def _restore_sentence_breaks(cues, fit, text, chars, marks, supported, fps, min_frames):
    """Recover a real sentence pause hidden inside a single display cue."""
    # Only two independent word clocks and a real breath justify another cue.
    pauses = {i for i in supported if marks[i] == 2 and chars[i].token_start
              and chars[i].start - chars[i - 1].end >= 0.20 - 1e-9}
    if not pauses:
        return cues
    offsets = list(accumulate((len(c["text"]) for c in cues), initial=0))
    ranges = list(zip(offsets, offsets[1:]))
    for i in reversed(range(len(ranges))):
        a, b = ranges[i]
        # Don't turn the tail of a longer clause into its own subtitle.
        if (a and a not in marks) or (b < len(text) and b not in marks):
            continue
        row = cues[i]
        if row["end_frame"] - row["start_frame"] < 2 * min_frames:
            continue
        cuts = [k for k in range(a + 1, b) if k in pauses]
        if len(cuts) != 1:
            continue
        k, = cuts
        # A short enumeration marker has a breath on each side. Don't
        # isolate arbitrary one- or two-character fragments.
        ordinal = (b in supported and chars[b].token_start
                   and re.fullmatch(r"第[一二三四五六七八九十1-9]", text[k:b])
                   and chars[b].start - chars[b - 1].end >= 0.20 - 1e-9)
        if visual_char_len(text[a:k]) < 3 or (visual_char_len(text[k:b]) < 3 and not ordinal):
            continue
        trial = ranges[:i] + [(a, k), (k, b)] + ranges[i + 1:]
        try:
            fitted = fit(trial)
        except ValueError:
            continue  # An optional display split must not invalidate the original layout.
        left, right = fitted[i:i + 2]
        if (left["start_frame"] != row["start_frame"] or right["end_frame"] != row["end_frame"]
                or fitted[:i] != cues[:i] or fitted[i + 2:] != cues[i + 1:]):
            continue
        # Frame rounding may leave the first clause one frame short. Borrow
        # only from an adjacent cue and never lag the next word by over a frame.
        if (left["end_frame"] - left["start_frame"] == min_frames - 1
                and left["end_frame"] == right["start_frame"]
                and right["start_frame"] <= chars[k].start * fps + 1e-9):
            left["end_frame"] += 1
            right["start_frame"] += 1
        if (abs(right["start_frame"] - math.floor(chars[k].start * fps + 1e-9)) <= 1
                and left["end_frame"] >= math.ceil(chars[k - 1].end * fps - 1e-9) - 1
                and all(c["end_frame"] - c["start_frame"] >= min_frames for c in (left, right))):
            cues, ranges = fitted, trial
    return cues


def segment_timed_tokens(
    tokens: Iterable[Mapping[str, Any]], fps: float, *, hotwords: Iterable[str] = (),
    name_aliases: Iterable[str] = (),
    speech_islands: Iterable[Sequence[float] | Mapping[str, float]] = (), timeline_frames: int | None = None,
    max_visual_chars: int = 9, min_frames: int = 13, gap_snap_sec: float = 0.5,
    preferred_breaks: Iterable[int] = (), sentence_breaks: Mapping[int, int] | None = None,
    atomic_boundaries: Iterable[int] = (), inward_snap_frames: int | None = None,
    editorial: bool = False, script_layout: bool = False,
) -> list[dict[str, Any]]:
    """Break aligned text into relative, end-exclusive subtitle frame ranges."""
    if not math.isfinite(fps) or fps <= 0 or max_visual_chars < 1 or min_frames < 1 or not math.isfinite(gap_snap_sec) or gap_snap_sec <= 0:
        raise ValueError("字幕帧率、字数上限、最短帧数及气口秒数必须为正数。")
    chars, protected, punctuation, markers = _expand_tokens(tokens)
    if not chars:
        return []
    text = "".join(char.text for char in chars)
    protected.update(_term_boundaries(text, hotwords))
    islands = _sorted_islands(speech_islands)
    assignments = _island_assignments(chars, islands)
    gaps, pauses = _boundary_gaps(chars, islands, assignments, fps, markers, gap_snap_sec)
    # A clause mark corroborated by a real word-time pause should survive
    # reflow to a narrower template. Leave rushed speech and protected spans free.
    confirmed_breaks = {
        index: 12 if minimum_gap == 2 or (
            not editorial and chars[index].start - chars[index - 1].end >= 0.28 - 1e-9) else 8
        for index, minimum_gap in (sentence_breaks or {}).items()
        if 0 < index < len(chars) and gaps[index] >= minimum_gap - 1e-9
        and _distinct_word_times(chars, index)
    }
    if script_layout and not editorial:
        # A written boundary also separates lexical phrases at rapid delivery.
        # Soft bonuses favour it when a split is needed. Without a real pause
        # the bonus on both sides stays below the cost of creating a new cue.
        for index, strength in (sentence_breaks or {}).items():
            if 0 < index < len(chars) and _distinct_word_times(chars, index):
                confirmed_breaks.setdefault(index, 6 if strength == 2 else 5)
    phrase_stops = pauses | confirmed_breaks.keys() | punctuation | {
        index for index in range(1, len(chars)) if gaps[index] >= 0.28 * fps - 1e-9
    }
    acoustic = {index for index in atomic_boundaries if 0 < index < len(chars)}
    # Decisions use the established speech grouping even if display typography
    # changes. The timed characters and hard acoustic ties are shared.
    if editorial:
        protected.update(acoustic)
    totals = {} if not editorial and "的" in text else None
    interiors, phrases, joins, particles = _lexical_phrases(
        text, phrase_stops, protected, max_visual_chars, editorial=editorial, totals=totals)
    # An acoustic tie can also bridge two entire words. If the combined
    # span cannot fit, recover the original boundary choices, keeping the tie.
    if acoustic and not editorial:
        blocked = acoustic | interiors | protected
        edges = [0, *(i for i in range(1, len(chars)) if i not in blocked), len(chars)]
        if any(b - a > max_visual_chars and visual_char_len(text[a:b]) > max_visual_chars
               for a, b in zip(edges, edges[1:])):
            interiors, phrases, joins, particles = _lexical_phrases(
                text, phrase_stops, protected | acoustic, max_visual_chars)
    phrases = {index: value for index, value in phrases.items() if _distinct_word_times(chars, index)}
    protected.update(interiors)
    # A shared acoustic interval is not a competing word. Applying these ties
    # before tokenization can unprotect the preceding word, e.g. 这|儿有.
    protected.update(acoustic)
    _protect_grammatical_terms(text, protected, pauses | confirmed_breaks.keys(), max_visual_chars, name_aliases)
    supported_breaks = {
        index: bonus for index, bonus in confirmed_breaks.items() if index not in protected and index not in pauses
    }
    start_frames = [char.start * fps for char in chars]
    start_frames.append(math.inf if timeline_frames is None else float(timeline_frames))
    sentence_pauses = {
        index for index, minimum_gap in (sentence_breaks or {}).items()
        if index in supported_breaks and minimum_gap == 2 and chars[index].start - chars[index - 1].end >= 0.28 - 1e-9
    }
    preferred = set(preferred_breaks)
    # A clause may legitimately end in 的 or begin with 从. The particle
    # heuristic is only a fallback for text without a written boundary.
    script_breaks = frozenset(supported_breaks) if script_layout and not editorial else frozenset()

    def optimize(phrase_scores, join_scores):
        return _optimal_ranges(
            text, gaps, pauses, protected, punctuation, preferred, supported_breaks,
            start_frames, max_visual_chars, min_frames, phrase_scores, join_scores, particles,
            gap_tolerance=0.0 if editorial else 1e-9, script_breaks=script_breaks,
        )

    def fit(ranges):
        return _fit_frames(chars, ranges, islands, assignments, pauses | sentence_pauses, fps,
                           timeline_frames, min_frames, gap_snap_sec, inward_snap_frames)

    cues = _best_reading(optimize, fit, phrases, joins, min_frames)
    if script_breaks:
        cues = _restore_sentence_breaks(cues, fit, text, chars, sentence_breaks, script_breaks, fps, min_frames)
    # Standard amounts and digits are already locked by script_display. A
    # dictated ID with the spoken variant 幺 may instead be tagged as a name.
    dictated = not editorial and "幺" in text
    each = script_layout and not editorial and "每一" in text
    if not totals and not dictated and not each:
        return cues
    # Only a complete clause occupying two contiguous cues may exchange words.
    # Preserve the outer frames, count, peak width and any stronger break evidence.
    offsets = list(accumulate((len(c["text"]) for c in cues), initial=0))
    stops = phrase_stops | preferred | markers.keys() | (sentence_breaks or {}).keys()
    for i, (left, right) in enumerate(zip(cues, cues[1:])):
        first, old, last = offsets[i:i + 3]
        edge = totals.get((first, last)) if totals else None
        if (each and edge is None and (first == 0 or first in phrase_stops)
                and (last == len(text) or last in phrase_stops)):
            subject = _EACH_SUBJECT.search(text, max(first, old - 2), last)
            if (subject and subject.start() < old < subject.end()
                    and all(chars[k].token_start and _distinct_word_times(chars, k)
                            for k in range(subject.start() + 1, subject.end()))):
                edge = subject.end()
        if (dictated and edge is None and (first == 0 or first in phrase_stops)
                and (last == len(text) or last in phrase_stops)):
            number = _SPOKEN_ID.search(text, first, last)
            if number and "幺" in number[1] and number.start(1) < old:
                edge = number.start(1)
        if edge is None or edge == old or edge in protected:
            continue
        if any(k in stops or gaps[k] >= 4 - 1e-9 for k in range(first + 1, last)):
            continue
        if (not chars[edge].token_start or not _distinct_word_times(chars, edge)
                or assignments[edge - 1] != assignments[edge]):
            continue
        if left["end_frame"] != right["start_frame"]:
            continue
        frame = math.floor(start_frames[edge] + 1e-9)
        if frame - left["start_frame"] < min_frames or right["end_frame"] - frame < min_frames:
            continue
        before, after = text[first:edge], text[edge:last]
        peak = max(visual_char_len(left["text"]), visual_char_len(right["text"]))
        if not all(3 <= visual_char_len(s) <= peak for s in (before, after)):
            continue
        left.update(text=before, end_frame=frame)
        right.update(text=after, start_frame=frame)
    return cues


def _best_reading(optimize, fit, phrases, joins, min_frames):
    ranges = optimize(phrases, joins)
    try:
        cues = fit(ranges)
    except ValueError:
        if not (phrases or joins):
            raise
        return fit(optimize({}, {}))
    if not (phrases or joins) or all(c["end_frame"] - c["start_frame"] >= min_frames for c in cues):
        return cues

    # Rounding, overlapping syllables and nearby pauses can shorten the fitted
    # display even when both candidate cues passed the preliminary timing score.
    # Compare within shared cuts so one rushed line does not rebreak the episode.
    neutral = optimize({}, {})
    if neutral == ranges:
        return cues
    try:
        neutral_cues = fit(neutral)
    except ValueError:
        return cues
    common = {end for _, end in ranges}.intersection(end for _, end in neutral)
    revised = []
    for (missing, current), (alternative_missing, alternative) in zip(
        _reading_groups(ranges, cues, common, min_frames), _reading_groups(neutral, neutral_cues, common, min_frames),
    ):
        revised.extend(alternative if alternative_missing < missing else current)
    if revised == ranges:
        return cues
    if revised == neutral:
        return neutral_cues
    options = [cues, neutral_cues]
    try:
        options.insert(0, fit(revised))
    except ValueError:
        pass
    return min(options, key=lambda rows: sum(
        max(0, min_frames - (c["end_frame"] - c["start_frame"])) for c in rows
    ))
