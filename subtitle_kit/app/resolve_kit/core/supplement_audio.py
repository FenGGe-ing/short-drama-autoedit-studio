"""Verify dialogue found on a linked sync clip over a hole in automatic A1.

Run the original track first. Independent short A2 reads cannot displace its
words. Never concatenate samples across the track change or write to media.
"""
from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
from typing import Callable, Sequence

from .linebreak_engine import clean_subtitle_text
from .supplement_match import corroborate_gap


_RATE = 16_000
_PADDING = round(.18 * _RATE)
_FILLERS = frozenset("嗯啊唉哎哦呀喂哟咦呃噢诶哼嘿哈呵嘻哇啧嘘呜哩啦哒哐砰咚嘭啪嗒")


def _decoded_speech(used, voice, begin, onset, stop, fps):
    """An ASR result from silence or a partly decoded cut is not evidence."""
    ranges = []
    for item in used:
        span = item.get("overlap") if isinstance(item, dict) else None
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or not all(type(edge) is int for edge in span) or span[1] <= span[0]):
            return False
        ranges.append(tuple(span))
    covered = onset * fps
    for start, end in sorted(ranges):
        if start <= covered + 1e-5:
            covered = max(covered, end)
    if covered + 1e-5 < stop * fps:
        return False
    start = max(0, round((onset - begin / fps) * _RATE))
    samples = voice[start:round((stop - begin / fps) * _RATE)]
    return len(samples) >= _RATE // 10 and float(samples.max() - samples.min()) >= .001


def read_windows(windows: Sequence[dict], primary: list[dict], reference, free, fps: float, language: str,
                 pool, decode: Callable, tokenize: Callable, *, separate: bool = False):
    """Return ordered additions only. Review PCM is changed by the caller after all checks pass."""
    import numpy as np

    recognize = getattr(pool, "transcribe_segments", None)
    if not (callable(recognize) and windows and primary and reference and free
            and language.lower() in {"zh", "chinese", "zh-cn", "中文"}):
        return [], 0
    starts = [word["start_sec"] for word in primary]
    covered_until = list(accumulate((word["end_sec"] for word in primary), max, initial=0.0))
    offsets = list(accumulate((len(t["text"]) for t in primary), initial=0))
    main_text = "".join(t["text"] for t in primary)
    failures = 0
    accepted = []
    # Bound the padded batch. Most timelines have no linked gaps.
    for i in range(0, len(windows), 4):
        pending = []
        batch = []
        for window in windows[i:i+4]:
            begin, end = window["start"], window["end"]
            if not any(a <= begin and end <= b for a, b in free):
                continue  # Do not touch a manually captioned region.
            if not .35 <= (end - begin) / fps <= 30 or not window["holes"]:
                continue
            try:
                raw, used, _ = decode(window)
                if not used or len(raw) < _RATE // 3 or not np.isfinite(raw).all():
                    continue
                voice = np.asarray(pool.separate(raw, sr=_RATE), dtype=np.float32) if separate else raw
                if voice.shape != raw.shape or not np.isfinite(voice).all():
                    failures += 1
                    continue
                pending.append((window, raw, voice, used))
                batch.extend((voice, np.pad(voice, _PADDING)))
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                failures += 1
        if not batch:
            continue
        try:
            results = recognize(batch, language=language, context="")
            if len(results) != len(batch):
                raise ValueError("同期声复核返回的片段数量不符。")
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            failures += len(pending)
            break
        for j, (window, raw, voice, used) in enumerate(pending):
            begin, end = window["start"], window["end"]
            try:
                text, timed = tokenize(results[2*j], len(voice) / _RATE, begin / fps)
                check = clean_subtitle_text(results[2*j+1].get("asr_text") or "")
            except (AttributeError, IndexError, KeyError, ValueError, TypeError):
                failures += 1
                continue
            if (not timed or text != check or len(text) < 3 or len(set(text)) < 3
                    or set(text) <= _FILLERS
                    or text != "".join(t["text"] for t in timed)):
                continue
            onset, stop = timed[0]["start_sec"], timed[-1]["end_sec"]
            if (not .055 * len(text) <= stop - onset <= .55 * len(text) + .5
                    or not _decoded_speech(used, voice, begin, onset, stop, fps)
                    or len({t["start_sec"] for t in timed if t["end_sec"] > t["start_sec"]}) < 2
                    or any(t["end_sec"] > stop + 1e-6 for t in timed)
                    or not any(min(stop, b/fps) - max(onset, a/fps) >= .14 for a, b in window["holes"])):
                continue
            pos = bisect_right(starts, onset)
            if not 0 < pos < len(primary):
                continue
            left, right = covered_until[pos], starts[pos]
            if not left <= onset < stop <= right:
                continue  # Never consume a previously audible word.
            if accepted and (accepted[-1]["stop"] > onset or any(
                item["pos"] == pos and item["text"] == text for item in accepted
            )):
                continue
            if not corroborate_gap(reference, main_text, offsets[pos], text):
                continue
            # A trailing syllable may continue into ambient sound on A1.
            # Respect both recognized A1 words, not just clip edges.
            first = max(round(begin / fps * _RATE), round(max(left, onset - .14) * _RATE))
            last = min(round(end / fps * _RATE), round(min(right, stop + .14) * _RATE))
            base = round(begin / fps * _RATE)
            if not base <= first < last <= base + len(raw) + 1:
                continue
            accepted.append(dict(pos=pos, text=text, tokens=timed, onset=onset, stop=stop, start=begin, end=end,
                                 base=base, first=first, last=min(last, base+len(raw)), raw=raw, voice=voice))
    return accepted, failures


def insert_verified(tokens, additions, audio, model_audio, fps, used):
    """Mix validated speech into the private review buffer only; never replace original audio."""
    import numpy as np

    result = []
    cursor = 0
    for item in additions:
        pos = item["pos"]
        result.extend(tokens[cursor:pos])
        result.extend(item["tokens"])
        cursor = pos
        first, last = item["first"], min(item["last"], len(audio))
        part = slice(first - item["base"], last - item["base"])
        audio[first:last] = np.clip(audio[first:last] + item["raw"][part], -1, 1)
        if model_audio is not audio:
            model_audio[first:last] = np.clip(model_audio[first:last] + item["voice"][part], -1, 1)
        used.append({"track": "A2", "overlap": [int(first * fps / _RATE), round(last * fps / _RATE)]})
    return result + tokens[cursor:]
