"""Restore a very short spoken lead-in only when independent audio crops agree."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re

from .linebreak_engine import clean_subtitle_text, sentence_punctuation_offsets


_RATE = 16000
_MAX_GROUPS = 3
_BOUNDARY = re.compile(r"([，,；;：:。！？!?…\r\n]+|\.{2,})")
_END = re.compile(r"[。！？!?；;\r\n]")
_UNSAFE = re.compile(r"[零〇一二两三四五六七八九十百千万亿不没否无非未别勿莫甭休拒禁忌敢难]")
_LEAD = set(
    "哎 唉 欸 诶 哎呀 哎哟 哎呦 嗯 哦 啊 喂 嘿 哟 咦 哼 那 那么 但 但是 可 可是 然后 "
    "所以 而且 还有 其实 这样 于是 另外 总之 对了 请问 "
    "爸 妈 爹 娘 哥 姐 弟 妹 叔 婶 姨 舅 爷 奶 大哥 大姐 大叔 大妈 阿姨 "
    "师傅 师父 老师 先生 女士 同志 领导 老公 老婆 孩子 儿子 女儿".split()
)


@dataclass(frozen=True)
class _Probe:
    index: int
    offset: int
    word: str
    anchor: str
    start: float
    join: float
    stop: float
    onset: float


def _script(lines):
    """Track eligible clause starts separately from whole spoken sentences."""
    parts, heads = [], {}
    pos = 0
    for line in lines:
        pieces = _BOUNDARY.split(line)
        for i in range(0, len(pieces), 2):
            phrase = clean_subtitle_text(pieces[i])
            if not phrase:
                continue
            continues = i + 2 < len(pieces) and not _END.search(pieces[i + 1]) and bool(
                clean_subtitle_text(pieces[i + 2])
            )
            heads[pos] = phrase, continues
            parts.append(phrase)
            pos += len(phrase)
    return "".join(parts), heads


def _sites(tokens, lines):
    script, heads = _script(lines)
    names = set(getattr(lines, "speakers", ())) | set(getattr(lines, "hotwords", ()))
    text = "".join(token["text"] for token in tokens)
    indices, count = {}, 0
    for i, token in enumerate(tokens):
        indices[count] = i
        count += len(token["text"])
    ops = SequenceMatcher(None, text, script, autojunk=False).get_opcodes()
    for k, (kind, at, _, begin, end) in enumerate(ops):
        if kind != "insert" or not 1 <= end - begin <= 2 or begin not in heads or at not in indices:
            continue
        word = script[begin:end]
        phrase, continues = heads[begin]
        if not phrase.startswith(word) or (phrase == word and not continues):
            continue
        if not re.fullmatch(r"[\u3400-\u9fff]{1,2}", word) or _UNSAFE.search(word) or len(set(word)) < len(word):
            continue
        if word not in _LEAD and not (len(word) == 2 and phrase == word and word in names):
            continue
        if (text[at] == word[-1] or (at and text[at - 1] == word[0])
                or text.startswith(word, at) or text[:at].endswith(word)):
            continue
        # A stable, unique local match on both sides rules out an omitted line,
        # reordering and ambiguous repeated phrases. A missing opening has no left side.
        if at and (not k or ops[k - 1][0] != "equal" or at - ops[k - 1][1] < 3):
            continue
        if not at and begin:
            continue
        required = 4 if at else 6
        if k + 1 >= len(ops) or ops[k + 1][0] != "equal" or ops[k + 1][2] - at < required:
            continue
        anchor = text[max(0, at - 3):at + required]
        if text.find(anchor) != text.rfind(anchor):
            continue
        yield indices[at], at, word


def _probe(tokens, idx, offset, word, wave, free, fps, duration):
    right = tokens[idx]
    join, last = right["start_sec"], right["end_sec"]
    if not 0.06 <= last - join <= 0.8 or len(right["text"]) > 2:
        return None
    bounds = next(((a / fps, b / fps) for a, b in free if a / fps <= join and last <= b / fps), None)
    if bounds is None:
        return None
    lower, upper = bounds
    left = max(lower, tokens[idx - 1]["end_sec"] if idx else 0)
    if join - left < 0.14 * len(word):
        return None
    # An island may continue into the first recognised word of the new turn.
    # Require a separate onset and actual energy strictly before that word.
    islands = [
        island for island in wave["speech_islands"]
        if left - .02 <= island["start_sec"] < join and
        min(join, island["end_sec"]) - island["start_sec"] >= .08 * len(word)
    ]
    if len(islands) != 1:
        return None
    onset = islands[0]["start_sec"]
    start = max(left, onset - .10)
    if not .14 * len(word) <= join - start <= .70 * len(word):
        return None
    step = wave["step_ms"] / 1000
    levels = wave["speech_db"][math.ceil(onset / step):math.floor((join - .02) / step)]
    if max(levels, default=-90) < -40 or sum(v >= -44 for v in levels) * step < .05 * len(word):
        return None
    # Keep the neighbouring recognition target short, avoiding a truncated syllable.
    # Retain the natural release of a short word when a quiet break follows.
    release = next((island["end_sec"] + step for island in wave["speech_islands"]
                    if island["start_sec"] <= last <= island["end_sec"] <= last + .30), last + .12)
    stop = min(upper, duration, release)
    if idx + 1 < len(tokens):
        stop = min(stop, tokens[idx + 1]["start_sec"])
    if stop < last or stop - join < .10:
        return None
    return _Probe(idx, offset, word, right["text"], start, join, stop, onset)


def _read(result, expected, start, stop):
    if clean_subtitle_text(result["asr_text"]) != expected:
        return []
    timed = []
    for item in result["asr_tokens"]:
        label = clean_subtitle_text(item["text"])
        if not label:
            continue
        a, b = start + item["start_sec"], start + item["end_sec"]
        if not start <= a < b <= stop + .04 or b - a < .04 or timed and timed[-1][2] > a + .001:
            return []
        timed.append((label, a, b))
    return timed if "".join(t[0] for t in timed) == expected else []


def _verified(p, results):
    # The isolated gap must say the prefix. Adding the next word must retain it.
    # Removing the gap must leave exactly that next word and no copy of the prefix.
    alone = _read(results[0], p.word, p.start, p.join)
    both = _read(results[1], p.word + p.anchor, p.start, p.stop)
    control = _read(results[2], p.anchor, p.join, p.stop)
    n = len(p.word)
    if len(alone) != n or len(both) <= n or not control:
        return []
    if abs(both[n][1] - p.join) > .12 or abs(both[n][1] - control[0][1]) > .12:
        return []
    marks = sentence_punctuation_offsets(results[1]["asr_text"])
    added = []
    for i, (char, a, b) in enumerate(both[:n]):
        other, x, y = alone[i]
        if char != other or max(abs(a - x), abs(b - y)) > .12 or b > p.join + .04:
            return []
        a, b = max(a, p.onset), min(b, p.join)
        if b - a < .04 or (not i and abs(a - p.onset) > .14):
            return []
        item = {"text": char, "start_sec": a, "end_sec": b}
        if i + 1 in marks:
            item["sentence_breaks"] = {1: marks[i + 1]}
        added.append(item)
    return added


def recover_prefixes(tokens, lines, pcm, model_pool, wave_data, free, fps, language):
    """Return original tokens plus proven insertions, with offsets in the new text."""
    recognize = getattr(model_pool, "transcribe_segments", None)
    if (not tokens or not lines or not free or not callable(recognize) or not fps or fps < 0
            or not wave_data or pcm is None):
        return tokens, []
    if (language or "Chinese").lower() not in {"chinese", "zh", "zh-cn", "中文"}:
        return tokens, []
    if wave_data.get("sample_rate", _RATE) != _RATE or not wave_data.get("step_ms"):
        return tokens, []
    try:
        probes = []
        for index, offset, word in _sites(tokens, lines):
            probe = _probe(tokens, index, offset, word, wave_data, free, fps, len(pcm) / _RATE)
            if probe:
                probes.append(probe)
                if len(probes) == _MAX_GROUPS:
                    break
        if not probes:
            return tokens, []
        chunks = []
        for p in probes:
            a, b, c = (round(t * _RATE) for t in (p.start, p.join, p.stop))
            chunks.extend((pcm[a:b], pcm[a:c], pcm[b:c]))
        results = recognize(chunks, language=language, context="")
        if len(results) != len(chunks):
            return tokens, []
        updated, inserted, cursor, shift = [], [], 0, 0
        for i, probe in enumerate(probes):
            extra = _verified(probe, results[i * 3:i * 3 + 3])
            if extra:
                updated.extend(tokens[cursor:probe.index])
                updated.extend(extra)
                cursor = probe.index
                inserted.append({"text": probe.word, "offset": probe.offset + shift,
                                 "start_sec": extra[0]["start_sec"], "end_sec": extra[-1]["end_sec"]})
                shift += len(probe.word)
        return (updated + list(tokens[cursor:]), inserted) if inserted else (tokens, [])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, IndexError):
        # Optional local recognition can fail independently of the primary ASR.
        return tokens, []
