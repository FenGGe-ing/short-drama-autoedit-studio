"""Deterministic subtitle segmentation, speech snapping, and optional text correction."""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import string
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cache
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..config import LLMSettings
from ..engines.subtitle_waveform_tool import _visual_char_len
from .chinese_lexicon import tag_words

_MARKER = re.compile(r"\|{1,2}\s*\[(PAUSE|GAP)(?:\s+(\d+)f)?\]\s*\|{1,2}", re.I)
_ASCII_WORD = re.compile(r"[A-Za-z0-9]+(?:['’_\-][A-Za-z0-9]+)*")
_MIXED_TITLE = re.compile(r"[A-Z0-9]{2,}(?:主管|经理|总监|导演|老师|医生|先生|小姐|女士|总裁|同事|部门|集团)")
_LATIN_POSSESSIVE = re.compile(r"[我你他她它](?:们)?家?的(?=[A-Za-z0-9])")
_DEMONSTRATIVE = re.compile(r"[这那哪][个间栋辆件所只家]")
_CLAUSE_END_NOUN = re.compile(_DEMONSTRATIVE.pattern + r"([\u3400-\u9fff]{2,4}?)[了嘛吧呢啊呀吗]?$")
_PARTICLES = frozenset("的地得把被向给跟和与在将从对让比替")
_SUFFIXES = (
    "一个", "那个", "这个", "有个", "这种", "那种", "某个",
    "可是", "但是", "不过", "因为", "所以", "如果", "虽然", "既然", "而且",
)
_ORPHANS = frozenset("的地得了吗吧呢啊呀着过啦呗嘛喽哇哩")
_SENTENCE_MARKS = frozenset("。！？；，、.!?;,")
_SENTENCE_ENDS = frozenset("。！？!?")
_CLAUSE_MARKS = frozenset("，,；;")
_HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
_NUMBER = re.compile(r"第?[零〇一二两三四五六七八九十百千万亿几0-9０-９]+(?:点[零〇一二三四五六七八九0-9０-９]+)?")
# Some units are tagged as nouns, verbs or numerals rather than classifiers.
_UNIT = re.compile(
    r"个(?:小时|星期|月)|号楼|层楼|年级|块钱|分钟|秒钟|点钟|小时|星期|季度|周岁|公斤|公里|千克|人民币"
    r"|[楼层座栋室排号次回趟局步场遍集部页章行段节名位个人口岁年月周日天时点分秒元角块米斤克吨度]"
    r"|[件条支只辆张份台箱套本册把种双杯瓶笔封班组站轮队期届关卷季]"
    r"|(?:kg|mg|km|cm|mm|ml|m|g|l)(?![a-z])", re.IGNORECASE,
)
_ASPECT = {"了", "着", "过"}
_COMPLEMENTS = set("好完到住见懂清开上下来去回出进起掉")
_DIRECTIONAL = re.compile(r"[上下进出回过起][来去]")
_FINAL_PARTICLE = frozenset("了吗吧呢啊呀啦呗嘛喽哇哩")
_CALLS = frozenset("啊呀哎哟喂唉哇哦嗯哼诶")
_DEGREE = {"很", "更", "最", "颇", "太", "极", "非常", "相当", "十分", "特别"}
_MODALS = {"能", "能否", "能够", "会", "得", "要", "应", "应该", "该", "可以", "必须", "愿", "愿意", "敢", "想", "请"}
_NOMINAL = {"noun", "person", "dual", "adjective", "place", "english", "idiom"}
_PREDICATIVE = {"verb", "dual", "auxiliary"}


@dataclass(frozen=True)
class _Character:
    text: str
    start: float
    end: float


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


def visual_char_len(text: str) -> int:
    """Use the same floored visual width as the subtitle auditor."""
    return _visual_char_len(clean_subtitle_text(text))


def alignment_text(text: str, baseline_tokens: Iterable[Mapping[str, Any]]) -> str:
    """Restore Latin word separators for Qwen while preserving the edited subtitle characters."""
    words = [clean_subtitle_text(str(token.get("text") or "")) for token in baseline_tokens]
    words = [word for word in words if word]
    offsets = []
    position = 0
    for left, right in zip(words, words[1:]):
        position += len(left)
        if (
            (len(left) > 1 or len(right) > 1)
            and left[-1].isascii() and left[-1].isalnum()
            and right[0].isascii() and right[0].isalnum()
        ):
            offsets.append(position)
    if not offsets:
        return text
    original = "".join(words)
    blocks = SequenceMatcher(None, original, text, autojunk=False).get_matching_blocks()
    block_index = 0
    separators = []
    for offset in offsets:
        while blocks[block_index].a + blocks[block_index].size <= offset and block_index + 1 < len(blocks):
            block_index += 1
        block = blocks[block_index]
        if block.a < offset < block.a + block.size:
            separators.append(block.b + offset - block.a)
    pieces = []
    previous = 0
    for index in separators:
        pieces.append(text[previous:index])
        previous = index
    return " ".join([*pieces, text[previous:]])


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
            chars.append(_Character(raw[position], start + duration * index, start + duration * (index + 1)))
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
    if _DIRECTIONAL.fullmatch(text):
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
            # Stop before a new transitive action. Otherwise a location
            # plus the next verb can be rewarded without its object.
            if (
                word.kind == "verb" and words[end - 1].kind in _NOMINAL
                and end + 1 < len(words) and words[end + 1].kind in {"pronoun", "classifier"}
            ):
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
        next_kind = words[index + 1].kind if index + 1 < len(words) else ""
        if left.text in {"不", "没", "别", "可"} or right.kind == "classifier" and right.text == "个":
            joins[right.start] = 5.0
            continue
        if right.kind == "conjunction" or (
            right.text in {"都", "就", "也", "还"} and left.kind in _NOMINAL and next_kind
        ):
            joins[right.start] = -2.0
            continue
        if left.kind == "verb" and _DIRECTIONAL.fullmatch(right.text):
            joins[right.start] = 4.0
            continue
        # A short transitive verb after a subject or classifier usually
        # belongs with the object. Do not reward the noun phrase alone.
        if (
            left.kind == "verb" and (len(left.text) == 1 or left.text.endswith("着") and next_kind == "adverb")
            and previous in _NOMINAL | {"classifier", "pronoun"} and (
                right.kind in {"noun", "classifier", "place", "person"}
                or right.kind == "pronoun" and next_kind in _NOMINAL
            )
        ):
            joins[right.start] = 7.0
            continue
        if classifier or complement or abbreviation or recipient or right.kind in {"relative", "aspect"} or left.kind == "relative":
            joins[right.start] = 1.45
            continue
        if left.kind == "preposition" and right.kind == "number":
            joins[right.start] = 1.45
        elif left.kind in {"number", "classifier", "demonstrative"} or (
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


def _protect_quantities(
    text: str, first: int, last: int, words: list[_Word], max_width: int, protected: set[int], interiors: set[int],
) -> None:
    """Bind a numeral to its counter inside one utterance, without joining overlapping words."""
    classifiers = {word.start: word.end for word in words if word.kind == "classifier"}
    for number in _NUMBER.finditer(text, first, last):
        start, end = number.span()
        if start in protected or start in interiors:
            continue
        unit = _UNIT.match(text, end, last)
        extended = max(classifiers.get(end, end), unit.end() if unit else end)
        # Retain the ordinal or number alone if the unit would exceed the line
        # or consume part of another word (e.g. 周三 / 楼下).
        for stop in (extended, end):
            if stop in protected or stop in interiors or stop - start < 2:
                continue
            if visual_char_len(text[start:stop]) <= max_width:
                interiors.update(range(start + 1, stop))
                break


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
    _protect_quantities(text, first, last, words, max_width, protected, interiors)
    return words, interiors


def _lexical_phrases(
    text: str, pauses: set[int], phrase_stops: set[int], protected: set[int], max_width: int,
) -> tuple[set[int], dict[int, tuple[int, float]], dict[int, float], set[int], set[int]]:
    interiors = set()
    phrases = {}
    joins = {}
    orphan_starts = set()
    dangling_ends = set()
    first = 0
    # ASR punctuation and short timing gaps can occur inside a single word.
    # Tokenize across those hints, then use them at actual word boundaries.
    for last in sorted({len(text), *(i for i in pauses if 0 < i < len(text))}):
        words, positions = _clause_words(text, first, last, protected, max_width)
        interiors.update(positions)
        group = 0
        for index, word in enumerate(words):
            if index and word.start in phrase_stops and word.start not in protected and word.start not in positions:
                _clause_phrases(words[group:index], max_width, phrases, joins)
                group = index
        _clause_phrases(words[group:], max_width, phrases, joins)
        for index, word in enumerate(words):
            if len(word.text) != 1 or word.start in positions or word.end in positions:
                continue
            if word.text in _ORPHANS:
                orphan_starts.add(word.start)
            if word.text in _PARTICLES or word.kind == "classifier" and word.text == "个":
                # A nominalized 的 followed by a new adverbial predicate,
                # or a time expression followed by a verb, can close a cue.
                if word.text == "的" and index and index + 1 < len(words) and (
                    words[index + 1].kind == "adverb" and words[index + 1].text not in _DEGREE
                    or words[index - 1].kind == "time" and words[index + 1].kind in _PREDICATIVE
                ):
                    joins[word.end] = -5.0
                else:
                    dangling_ends.add(word.end)
        first = last
    return interiors, phrases, joins, orphan_starts, dangling_ends


def is_inside_word(text: str, offset: int, hotwords: Iterable[str], max_width: int) -> bool:
    """Check a possible timing discontinuity against the same word rules as segmentation."""
    protected = _term_boundaries(text, hotwords)
    if offset in protected:
        return True
    _, interiors = _clause_words(text, 0, len(text), protected, max_width)
    return offset in interiors


def _protect_grammatical_terms(
    text: str, protected: set[int], boundaries: set[int], max_width: int,
    name_aliases: Iterable[str], pauses: set[int],
) -> None:
    spans = [
        (*match.span(), pauses)
        for name in name_aliases if name for match in re.finditer(re.escape(name), text)
    ]
    for match in _LATIN_POSSESSIVE.finditer(text):
        end = match.end() + 1
        while end in protected:
            end += 1
        spans.append((match.start(), end, boundaries))
    for end in boundaries | {len(text)}:
        first = max(0, end - 7)
        match = _CLAUSE_END_NOUN.search(text[first:end])
        if match:
            spans.append((first + match.start(1), first + match.end(1), boundaries))
    for start, end, stops in spans:
        while start in protected:
            start -= 1
        while end in protected:
            end += 1
        positions = set(range(start + 1, end))
        if positions.isdisjoint(stops) and visual_char_len(text[start:end]) <= max_width:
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
        left, right = chars[index - 1], chars[index]
        gap = max(0.0, right.start - left.end)
        prev_island, next_island = assignments[index - 1 : index + 1]
        if 0 <= prev_island <= next_island:
            # A zero-length aligned syllable can leave a large apparent
            # hole over continuous speech. Check the longest actual silence,
            # including any intermediate voiced islands, before forcing a cut.
            silence = max(
                (islands[i][0] - islands[i - 1][1] for i in range(prev_island + 1, next_island + 1)
                 if islands[i][0] <= right.start + 0.08 and islands[i - 1][1] >= left.end - 0.08),
                default=0.0,
            )
            collapsed = left.end <= left.start or right.end <= right.start
            if not collapsed and prev_island == next_island and gap >= gap_snap_sec:
                # A run of points can also shift the two neighboring
                # timed syllables to opposite ends of a single island.
                collapsed = any(
                    chars[i].end <= chars[i].start for i in (index - 2, index + 1) if 0 <= i < len(chars)
                )
            if gap >= gap_snap_sec - 1e-9 and collapsed:
                gap = silence
            else:
                gap = max(gap, silence)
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
    preferred: set[int], sentence_breaks: dict[int, int], sentence_ends: set[int], sustained_calls: set[int],
    start_frames: list[float], max_visual_chars: int, min_frames: int,
    phrases: Mapping[int, tuple[int, float]], joins: Mapping[int, float],
    orphan_starts: set[int], dangling_ends: set[int],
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
            # The frame fitter can start a cue up to five frames earlier
            # in the preceding silence. Do not disqualify a sentence break
            # for this small shortfall before the fitted comparison.
            readable = available + (min(5, gaps[start]) if start and width > 2 and start not in sustained_calls else 0.0)
            short = width <= 2 and min(gaps[start], gaps[end]) < 5 and end not in sustained_calls
            if readable >= min_frames and not short:
                value -= sentence_breaks.get(start, 0) + sentence_breaks.get(end, 0)
            if short:
                value += 30
            if end < size and end not in pauses:
                value += joins.get(end, 0.0)
                penalty = 28 if gaps[end] < 5 else 14
                if end not in sentence_ends:
                    if end in dangling_ends or text[start:end].endswith(_SUFFIXES):
                        value += penalty
                    if end in orphan_starts:
                        value += penalty
                    # Don't shave a leading pronoun or a trailing particle off
                    # a verified sentence just to fill the neighboring cue.
                    if end - 1 in sentence_ends or end + 1 in sentence_ends:
                        value += 18
                    elif end - 2 in sentence_ends or end + 2 in sentence_ends:
                        value += 8
                if gaps[end] < 4 and _DEMONSTRATIVE.match(text, end):
                    value += 8
                if 4 <= gaps[end] <= 12:
                    value -= 5
                if end in punctuation:
                    value -= 3
                if end in preferred:
                    value -= 5
            if best[start] is None or value <= best[start].cost + 1e-9:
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
    min_frames: int, gap_snap_sec: float,
) -> list[dict[str, Any]]:
    speech_starts = []
    speech_ends = []
    for start, end in ranges:
        start_sec, end_sec = chars[start].start, chars[end - 1].end
        first, last = assignments[start], assignments[end - 1]
        shares_first = start > 0 and first == assignments[start - 1]
        shares_last = end < len(chars) and last == assignments[end]
        if first >= 0 and not shares_first and abs(islands[first][0] - start_sec) <= 0.20:
            start_sec = islands[first][0]
        if last >= 0 and not shares_last and abs(islands[last][1] - end_sec) <= 0.24:
            end_sec = islands[last][1]
        speech_starts.append(max(0, math.floor(start_sec * fps + 1e-9)))
        speech_ends.append(math.ceil(end_sec * fps - 1e-9))

    limit = math.ceil(chars[-1].end * fps) + min_frames if timeline_frames is None else timeline_frames
    tail_at_limit = abs(chars[-1].end * fps - limit) < 1e-8 and chars[-1].start == chars[-1].end
    if len(ranges) > limit or (speech_starts[-1] >= limit and not tail_at_limit):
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
        # A final point timestamp exactly on the exclusive timeline edge
        # has no following display room. Use available preceding silence.
        allowance = min_frames if tail_at_limit and index + 1 == len(starts) else 5
        starts[index] -= min(shortage, max(0, starts[index] - floor), allowance)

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


def _share_reading_time(cues, stops: set[int], min_frames: int) -> None:
    """Resolve a residual 1–3 frame shortage only inside continuous speech."""
    end = 0
    for i, row in enumerate(cues):
        start = end
        end += len(row["text"])
        missing = min_frames - (row["end_frame"] - row["start_frame"])
        if not 0 < missing <= 3:
            continue
        before = cues[i - 1] if i and start not in stops else None
        after = cues[i + 1] if i + 1 < len(cues) and end not in stops else None
        # Earlier fitting already used any available leading silence. Prefer
        # delaying the next onset to moving this cue even farther forward.
        right = left = 0
        if after and after["start_frame"] == row["end_frame"]:
            right = min(missing, max(0, after["end_frame"] - after["start_frame"] - min_frames))
        if before and before["end_frame"] == row["start_frame"]:
            left = min(missing - right, max(0, before["end_frame"] - before["start_frame"] - min_frames))
        if right + left != missing:
            continue
        if right:
            row["end_frame"] += right
            after["start_frame"] += right
        if left:
            row["start_frame"] -= left
            before["end_frame"] -= left


def segment_timed_tokens(
    tokens: Iterable[Mapping[str, Any]], fps: float, *, hotwords: Iterable[str] = (),
    name_aliases: Iterable[str] = (),
    speech_islands: Iterable[Sequence[float] | Mapping[str, float]] = (), timeline_frames: int | None = None,
    max_visual_chars: int = 9, min_frames: int = 13, gap_snap_sec: float = 0.5,
    preferred_breaks: Iterable[int] = (), sentence_breaks: Mapping[int, int] | None = None,
    script_breaks: Iterable[int] = (), speaker_breaks: Iterable[int] = (), sentence_ends: Iterable[int] = (),
) -> list[dict[str, Any]]:
    """Break aligned text into relative, end-exclusive subtitle frame ranges.

    script_breaks are verified dialogue boundaries in cleaned character offsets.
    They disambiguate words at a change of line, without forcing a new cue.
    speaker_breaks are verified speaker changes and always split the cue.
    sentence_ends are reliable sentence endings, allowing very short replies
    by the same speaker to share a cue. All offsets count cleaned characters.
    """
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
    speakers = {i for i in speaker_breaks if type(i) is int and 0 < i < len(chars)}
    pauses.update(speakers)
    protected.difference_update(speakers)
    endings = {i for i in sentence_ends if type(i) is int and 0 < i < len(chars) and i not in protected}
    endings.difference_update(pauses)
    confirmed_breaks = {
        index: 12 if minimum_gap == 2 else 8
        for index, minimum_gap in (sentence_breaks or {}).items()
        if 0 < index < len(chars) and gaps[index] >= minimum_gap - 1e-9
        and _distinct_word_times(chars, index)
    }
    dialogue = {i for i in script_breaks if 0 < i < len(chars) and i not in protected}
    for i in dialogue:
        matched_mark = (sentence_breaks or {}).get(i)
        if _distinct_word_times(chars, i) or (matched_mark and gaps[i] >= matched_mark - 1e-9):
            confirmed_breaks[i] = 12
    for i in endings:
        confirmed_breaks[i] = 15
    # A small hole in the alignment can exceed the snap threshold even
    # though the waveform is voiced throughout. Keep the pause between
    # words, but let the lexicon veto a cut inside a word in that case.
    lexical_pauses = {
        i for i in pauses
        if i in speakers or i in markers or gaps[i] >= 2 * gap_snap_sec * fps - 1e-9
        or assignments[i] < 0 or assignments[i] != assignments[i - 1]
    }
    phrase_stops = pauses | confirmed_breaks.keys() | punctuation | {
        index for index in range(1, len(chars)) if gaps[index] >= 0.28 * fps - 1e-9
    }
    interiors, phrases, joins, orphan_starts, dangling_ends = _lexical_phrases(
        text, lexical_pauses | dialogue | endings, phrase_stops, protected, max_visual_chars,
    )
    phrases = {index: value for index, value in phrases.items() if _distinct_word_times(chars, index)}
    protected.update(interiors)
    _protect_grammatical_terms(
        text, protected, pauses | confirmed_breaks.keys(), max_visual_chars, name_aliases, lexical_pauses | endings,
    )
    # Require corroboration for raw punctuation. Only score these once
    # complete words and names are protected. A collapsed first/last
    # syllable by itself must not erase an otherwise clear sentence edge.
    for i, minimum_gap in (sentence_breaks or {}).items():
        if minimum_gap != 2 or not 0 < i < len(chars) or i in protected or i in pauses:
            continue
        if (
            i in dialogue or chars[i].start - chars[i - 1].end >= gap_snap_sec
            or text[i - 1] in _FINAL_PARTICLE and text[i] in "你我他她它您咱谁这那"
        ):
            endings.add(i)
            confirmed_breaks[i] = 15
    # A fully voiced call followed by punctuation and a separate onset
    # deserves a cue of its own. A rapid interjection still flows into the
    # sentence, and the following address should not become a flash cue.
    sustained_calls = {
        i for i in confirmed_breaks
        if i not in protected and i not in pauses and (i == 1 or i - 1 in pauses)
        and text[i - 1] in _CALLS and gaps[i] >= 0.12 * fps - 1e-9
        and (chars[i - 1].end - chars[i - 1].start) * fps >= min_frames - 1e-9
    }
    for i in sustained_calls:
        confirmed_breaks[i] = 17
    endings.update(sustained_calls)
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

    def optimize(phrase_scores, join_scores):
        return _optimal_ranges(
            text, gaps, pauses, protected, punctuation, preferred, supported_breaks, endings, sustained_calls,
            start_frames, max_visual_chars, min_frames, phrase_scores, join_scores, orphan_starts, dangling_ends,
        )

    def fit(ranges):
        return _fit_frames(chars, ranges, islands, assignments, pauses | sentence_pauses, fps,
                           timeline_frames, min_frames, gap_snap_sec)

    cues = _best_reading(optimize, fit, phrases, joins, min_frames)
    _share_reading_time(cues, pauses | sentence_pauses | endings, min_frames)
    return cues


def _best_reading(optimize, fit, phrases, joins, min_frames):
    """Try natural phrase boundaries, then reflow any rushed groups."""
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


def validate_llm_settings(settings: LLMSettings) -> str | None:
    """Resolve the configured OpenAI-compatible chat completions URL locally."""
    if not settings.enabled:
        return None
    base = urlsplit(settings.base_url.strip())
    if base.scheme not in {"http", "https"} or not base.hostname or base.username or base.password:
        raise ValueError("外部校对 API 地址必须为有效的 HTTP 或 HTTPS 地址。")
    if not settings.model.strip():
        raise ValueError("请填写外部校对模型名称。")
    if not math.isfinite(settings.timeout_sec) or settings.timeout_sec <= 0:
        raise ValueError("外部校对超时必须为正数。")
    path = base.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit((base.scheme, base.netloc, path, base.query, ""))


def request_llm_correction(
    settings: LLMSettings, asr_draft: str, script_lines: Iterable[str],
    hotwords: Iterable[str] = (), max_visual_chars: int = 9,
) -> dict[str, Any] | None:
    """Request one structured text-only correction and return candidate cut positions."""
    url = validate_llm_settings(settings)
    original = clean_subtitle_text(asr_draft)
    if not url or not original:
        return None

    import httpx

    instructions = (
        "你在校对短剧对白字幕。用剧本和热词修正明显识别错字，保留实说对白及顺序。"
        "想合并的短句优先合并；长停顿处断句；不要拆开专名、词组和完整英文词；"
        "不要把虚词挂在行首行尾或制造一两字碎块；优先在气口间断；移除标点和空格。"
        f"每条上限 {max_visual_chars} 个视觉字，半角字母数字每两个算一字。"
        '只输出 JSON 对象 {"lines":["字幕句一","字幕句二"]}，只含字幕文字。'
    )
    content = json.dumps({"asr_draft": asr_draft, "script_lines": list(script_lines), "hotwords": list(hotwords)}, ensure_ascii=False)
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    payload = {
        "model": settings.model.strip(),
        "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    with httpx.Client(timeout=settings.timeout_sec) as client:
        response = client.post(url, headers=headers, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ValueError(f"外部校对服务返回 HTTP {response.status_code}。") from exc
    try:
        obj = json.loads(response.json()["choices"][0]["message"]["content"])
        lines = obj["lines"]
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("外部校对响应缺少有效的字幕 JSON。") from exc
    if set(obj) != {"lines"} or not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
        raise ValueError("外部校对响应只能包含字幕文本列表。")
    cleaned = [clean_subtitle_text(line) for line in lines]
    if not cleaned or not all(cleaned):
        raise ValueError("外部校对响应包含空字幕。")
    text = "".join(cleaned)
    similarity = SequenceMatcher(None, original.casefold(), text.casefold(), autojunk=False).ratio()
    if len(text) > len(original) * 1.5 + 3 or (len(original) >= 12 and similarity < 0.5):
        raise ValueError("外部校对结果与识别稿差异过大，请人工复核。")
    preferred_breaks = []
    offset = 0
    for line in cleaned[:-1]:
        offset += len(line)
        preferred_breaks.append(offset)
    return {"text": text, "preferred_breaks": preferred_breaks}
