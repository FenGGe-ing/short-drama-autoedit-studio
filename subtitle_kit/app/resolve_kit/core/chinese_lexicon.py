"""Offline word and part-of-speech hints for the subtitle boundary scorer."""

from __future__ import annotations

import gzip
import logging
import math
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path


# Unmodified dictionary from the verified jieba 0.42.1 source distribution.
# The adjacent MIT license applies to this resource.
_DICTIONARY = Path(__file__).resolve().parents[1] / "lexicons" / "jieba-0.42.1.dict.gz"
_HAN = re.compile(r"[\u3400-\u9fff]+")
_RUNS = re.compile(r"(?P<han>[\u3400-\u9fff]+)|(?P<latin>[A-Za-z]+)|(?P<number>[0-9]+)|(?P<other>.)", re.S)
_OTHER_TAGS = {"latin": "eng", "number": "m"}
_MAX_WORD_CHARS = 16
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TaggedWord:
    start: int
    end: int
    tag: str


@cache
def _load_dictionary() -> tuple[dict[str, tuple[float, str]], float]:
    words = {}
    occurrences = 0
    try:
        with gzip.open(_DICTIONARY, "rt", encoding="utf-8") as source:
            for line in source:
                word, frequency, tag = line.split()
                if len(word) <= _MAX_WORD_CHARS and _HAN.fullmatch(word):
                    count = int(frequency)
                    words[word] = (math.log(count), sys.intern(tag))
                    occurrences += count
    except (OSError, EOFError, ValueError):
        _LOGGER.warning("无法读取字幕词性词典，将沿用基础词界。", exc_info=True)
        return {}, 0.0
    return words, math.log(max(1, occurrences))


def _tag_han(
    text: str, offset: int, words: dict[str, tuple[float, str]], normalizer: float, max_han_chars: int,
) -> list[TaggedWord]:
    """Choose the lowest-cost monotonic path through all dictionary words."""
    size = len(text)
    costs = [0.0] * (size + 1)
    edges = [0] * size
    tags = ["x"] * size
    unknown_cost = normalizer + 4
    for start in range(size - 1, -1, -1):
        edges[start] = start + 1
        costs[start] = unknown_cost + costs[start + 1]
        limit = min(size, start + max_han_chars)
        for end in range(start + 1, limit + 1):
            entry = words.get(text[start:end])
            if entry is None:
                continue
            log_frequency, tag = entry
            cost = normalizer - log_frequency + costs[end]
            if cost <= costs[start]:
                costs[start], edges[start], tags[start] = cost, end, tag

    result = []
    start = 0
    while start < size:
        end = edges[start]
        result.append(TaggedWord(offset + start, offset + end, tags[start]))
        start = end
    return result


def tag_words(text: str, *, max_han_chars: int = _MAX_WORD_CHARS) -> list[TaggedWord]:
    """Annotate exact character spans without normalizing or replacing any text."""
    max_han_chars = min(_MAX_WORD_CHARS, max(1, int(max_han_chars)))
    result = []
    for match in _RUNS.finditer(text):
        start, end = match.span()
        if match.lastgroup == "han":
            words, normalizer = _load_dictionary()
            result.extend(_tag_han(match[0], start, words, normalizer, max_han_chars))
        else:
            tag = _OTHER_TAGS.get(match.lastgroup, "x")
            result.append(TaggedWord(start, end, tag))
    return result
