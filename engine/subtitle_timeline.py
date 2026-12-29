"""Build editable captions from words in the selected dialogue cuts."""

from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from dialogue_selection import TAKE_NUMBER
from dialogue_variants import replace_reading
from local_evidence import cache_path, cached_json, clean, file_state, save
from subtitle_alignment import SourceAligner, repair_word_ending
from subtitle_quantities import repeated_call
from subtitle_language.display_corrections import (
    collective_display, percentage_cues, percentage_readings, repeated_address,
    split_verb_object, stretched_final_word, sung_phrase, trailing_word,
)
from subtitle_language.linebreak_engine import segment_timed_tokens, visual_char_len
from subtitle_language.script_spelling import (
    SPELLING_CONTEXT_CHARS, SpellingReference, _pinyin, correct_episode_text, organization_references,
)


MAX_VISUAL_CHARS = 12
MIN_FRAMES = 13
GAP_SEC = 0.5
EPSILON = 1e-6
MAX_UNTIMED_NEIGHBOUR_SEC = 0.24
SENTENCE_ENDS = frozenset('。！？.!?')
CLAUSE_ENDS = frozenset('，,；;：:')


@dataclass(frozen=True)
class Character:
    text: str
    start: float
    end: float
    index: int
    script_pos: int | None


@dataclass(frozen=True)
class Utterance:
    line: int
    characters: tuple[Character, ...]
    punctuation: dict[int, int]
    atomic_boundaries: tuple[int, ...]
    display_text: tuple[str, ...]
    ending_release: float | None = None
    script_layout: bool = False

    @property
    def text(self):
        return ''.join(char.text for char in self.characters)

    @property
    def start(self):
        return min(char.start for char in self.characters)

    @property
    def end(self):
        return max(char.end for char in self.characters)


def _frame_floor(seconds, fps):
    return math.floor(seconds * fps + EPSILON)


def _frame_ceil(seconds, fps):
    return math.ceil(seconds * fps - EPSILON)


def _script_lines(lines):
    result = []
    offset = 0
    for line in lines:
        punctuation = {}
        length = 0
        for character in line['text']:
            if clean(character):
                length += 1
            elif length and character in SENTENCE_ENDS:
                punctuation[offset + length] = 2
            elif length and character in CLAUSE_ENDS:
                punctuation.setdefault(offset + length, 3)
        result.append((offset, punctuation))
        offset += length
    return result


def _source_transcription(row, percentages=None, *, readings=None):
    """Recover punctuation and Latin casing only when the whole ASR cache matches its timing cache."""
    if readings is not None:
        from subtitle_quantities import quantities
        readings[row['path']] = tuple(quantities(''.join(unit[0] for unit in row['units'])))
    cache = row.get('cache')
    if not cache:
        return {}, ()
    try:
        windows = json.loads((Path(cache) / 'asr_v1.json').read_text(encoding='utf-8'))
        raw = '\n'.join(window['text'] for window in windows)
    except (OSError, ValueError, TypeError, KeyError):
        return {}, ()
    letters = tuple(char for char in raw if clean(char))
    if ''.join(letters).lower() != ''.join(word[0] for word in row['units']):
        return {}, ()
    if readings is not None:
        readings[row['path']] = tuple(quantities(raw))
    if percentages is not None and ('百分之' in raw or '%' in raw or '％' in raw):
        percentages[row['path']] = percentage_readings(raw)
    marks = {}
    position = 0
    for char in raw:
        if clean(char):
            position += 1
        elif char in SENTENCE_ENDS:
            marks[position] = 2
        elif char in CLAUSE_ENDS:
            marks.setdefault(position, 3)
    return marks, letters


def _island_cache(job, row, wav, fps):
    """Bind the filtered speech envelope to the actual extracted PCM and gap rule."""
    if not job or not job.get('evidence_cache'):
        return None, None
    try:
        state = file_state(wav)
        with open(wav, 'rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if file_state(wav) == state:
            identity = [row.get('hash'), digest, max(1, round(200 / fps))]
            return cache_path(job, 'subtitle-speech-islands-v1', identity), state
    except OSError:
        pass
    return None, None


def _read_islands(path):
    try:
        data = cached_json(path)
        if not isinstance(data, dict) or data.get('key') != path.stem:
            return None
        regions = data['regions']
        if not isinstance(regions, list) or not regions:
            return None
        digest = hashlib.sha256(json.dumps(regions).encode()).hexdigest()
        if digest != data['sha256']:
            return None
        previous = 0
        for start, end in regions:
            if not (previous <= start < end and math.isfinite(end)):
                return None
            previous = end
        return [tuple(span) for span in regions]
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        return None


def _source_islands(row, fps, job=None):
    wav = row.get('wav')
    if not isinstance(wav, (str, Path)):
        return []
    cache, before = _island_cache(job, row, wav, fps)
    if cache:
        cached = _read_islands(cache)
        if cached is not None:
            return cached
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt
        from subtitle_language.speech_islands import _pcm_to_10ms_db, compute_thresholds, find_speech_islands

        pcm, rate = sf.read(wav, dtype='float32')
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        if len(pcm) > 32 and rate > 7000:
            speech_filter = butter(4, [250, 3500], btype='bandpass', fs=rate, output='sos')
            pcm = sosfiltfilt(speech_filter, pcm).astype(np.float32)
        levels = _pcm_to_10ms_db(pcm, rate, 10)
        thresholds = compute_thresholds(levels, [])
        regions = find_speech_islands(levels, [thresholds['speech_thresh_db']] * len(levels),
                                      [thresholds['silence_thresh_db']] * len(levels),
                                      0, len(levels), bridge_gap=max(1, round(200 / fps)))
        islands = [(start / 100, min(len(pcm) / rate, end / 100)) for start, end, _ in regions]
    except (ImportError, OSError, RuntimeError, ValueError):
        return []
    if cache and islands:
        try:
            if file_state(wav) == before:
                save(cache, {'key': cache.stem, 'regions': islands,
                             'sha256': hashlib.sha256(json.dumps(islands).encode()).hexdigest()})
        except OSError:
            pass  # An unavailable cache must not discard a valid measurement.
    return islands


def _script_spans(groups):
    spans = []
    for group in groups:
        line, start, end = (group[key] for key in ('line', 'script_start', 'script_end'))
        if spans and spans[-1][0] == line and spans[-1][2] == start:
            spans[-1] = (line, spans[-1][1], end)
        elif start < end:
            spans.append((line, start, end))
    return spans


def _eligible_extras(words, anchors, transcript_breaks):
    """Use extra ASR words from within a single anchored speaker passage."""
    allowed = set(anchors)
    for left, right in zip(anchors, anchors[1:]):
        if right == left + 1:
            continue
        extra = words[left + 1:right]
        head_gap = extra[0][1] - words[left][2]
        tail_gap = words[right][1] - extra[-1][2]
        is_short = len(extra) <= 3 and extra[-1][2] - extra[0][1] <= .66
        jointly_anchored = (
            len(extra) <= 8 and extra[-1][2] - extra[0][1] <= 1.2 and max(head_gap, tail_gap) <= .24
            and not any(transcript_breaks.get(index) == 2 for index in range(left + 1, right + 1))
            and all(next_word[1] - word[2] <= .28 for word, next_word in zip(extra, extra[1:]))
        )
        if jointly_anchored or (is_short and min(head_gap, tail_gap) <= .24):
            allowed.update(range(left + 1, right))
    return sorted(allowed)


def _timed_characters(words, accepted, positions, spelling, clip_start, clip_end, fps):
    timed = []
    for index in accepted:
        text, start, end = words[index][:3]
        if spelling:
            text = spelling[index]
        if (not (math.isfinite(start) and math.isfinite(end)) or end < start
                or start < clip_start - EPSILON or start >= clip_end or end > clip_end + 1 / fps + EPSILON):
            continue
        timed.append(Character(text, max(clip_start, start), min(clip_end, end), index, positions.get(index)))
    return timed


def _spoken_ending(chars, row, marks, letters, islands, script_text, script_marks, line_end):
    """A selected ASR point can complete a phrase without establishing a word clock."""
    if not chars or not letters or not islands or chars[-1].script_pos != line_end - 1:
        return None
    split = len(chars)
    while split and chars[split - 1].start == chars[split - 1].end:
        split -= 1
    # Selection can bind up to two adjacent points to a timed word.
    if not split or not 1 <= len(chars) - split <= 2:
        return None
    anchor, tail = chars[split - 1], chars[split:]
    if (anchor.script_pos != line_end - len(tail) - 1 or anchor.end <= anchor.start
            or row['map'].get(anchor.script_pos) != anchor.index):
        return None
    previous = anchor
    for c in tail:
        if (c.index != previous.index + 1 or c.index in marks or c.script_pos in script_marks
                or c.script_pos != previous.script_pos + 1
                or row.get('untimed', {}).get(c.script_pos) != c.index
                or c.text != letters[c.index] or c.text.lower() != script_text[c.script_pos]
                or c.text == previous.text or c.start < previous.end - EPSILON
                or c.start - anchor.end > MAX_UNTIMED_NEIGHBOUR_SEC + EPSILON):
            return None
        previous = c
    text = ''.join(c.text for c in tail)
    if ''.join(c.text for c in chars[:split]).endswith(text):
        return None  # A repeat needs its own timing evidence.
    after = tail[-1].index + 1
    if (after < len(letters) and after not in marks
            and row['units'][after][1] - tail[-1].end < MAX_UNTIMED_NEIGHBOUR_SEC):
        return None
    # The same voice region must reach the anchor's release. Never use a
    # later utterance to justify a detached point or move the audio cut.
    overlap = min(.04, (anchor.end - anchor.start) / 2)
    release = next((b for a, b in islands
                    if a <= anchor.end - overlap and b >= anchor.end - EPSILON), None)
    if release is None:
        return None
    return dict(text=text, source_indices=[c.index for c in tail], raw_points_s=[c.start for c in tail],
                anchor_index=anchor.index, source_seconds=[anchor.start, anchor.end], voice_end_s=release)


def _attach_untimed(chars, *, require_timed_end=False, attached_end=False):
    observed = [i for i, char in enumerate(chars) if char.end > char.start]
    result = []
    blocked = []
    dropped = []
    for i, char in enumerate(chars):
        if char.end > char.start:
            result.append(char)
            continue
        after = bisect_left(observed, i)
        if require_timed_end and after == len(observed):
            # An unverified tail has no independent timing. Keep it for review.
            dropped.append(char)
            continue
        neighbours = []
        if after:
            neighbours.append((abs(chars[observed[after - 1]].end - char.start),
                               chars[observed[after - 1]].end, True))
        if after < len(observed):
            neighbours.append((abs(chars[observed[after]].start - char.start),
                               chars[observed[after]].start, False))
        # Decimal ASR timestamps such as 4.24 - 4.00 may exceed .24 by
        # rounding alone. Only an independently verified tail gets more slack.
        tolerance = EPSILON if attached_end and after == len(observed) else 1e-9
        if not neighbours or min(neighbours)[0] > MAX_UNTIMED_NEIGHBOUR_SEC + tolerance:
            dropped.append(char)
            continue
        _, edge, is_previous = min(neighbours)
        blocked.append(len(result) + int(not is_previous))
        result.append(replace(char, start=edge, end=edge))
    blocked.extend(i for i in range(1, len(result)) if result[i - 1].end > result[i].start + EPSILON)
    return result, tuple(sorted(set(blocked))), dropped


def _trimmed_reference(raw, start, end):
    position = 0
    text = []
    for char in raw:
        if clean(char):
            if start <= position < end:
                text.append(char)
            position += 1
        elif start < position <= end:
            text.append(char)
    return ''.join(text)


def _punctuation(chars, script_marks, asr_marks):
    breaks = {}
    for i, (left, right) in enumerate(zip(chars, chars[1:]), 1):
        marks = []
        if right.index == left.index + 1 and right.index in asr_marks:
            marks.append(asr_marks[right.index])
        if left.script_pos is not None and right.script_pos == left.script_pos + 1 and right.script_pos in script_marks:
            marks.append(script_marks[right.script_pos])
        if marks:
            breaks[i] = min(marks)
    return breaks


def _take_key(row):
    path = Path(row['path'])
    candidate = TAKE_NUMBER.fullmatch(path.stem)
    if candidate:
        number = tuple(int(part) for part in re.split(r'[-－_]', candidate[1]))
        return str(path.parent).casefold(), number
    return None


def _near_syllables(before, after):
    actual = tuple(map(_pinyin, before))
    alternate = tuple(map(_pinyin, after))
    pairs = tuple(zip(actual, alternate, strict=True))
    if len(pairs) > 1 and not any(a == b for a, b in pairs):
        return False
    return all(a == b or (a.isascii() and b.isascii() and a[:1] == b[:1]
                          and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 2 / 3)
               for a, b in pairs)


def _take_differences(row, characters, heard, revised, peers):
    """Mark localized near-sound disagreements between timed readings of the same take number."""
    observed = set()
    for peer in peers:
        if peer is row or peer.get('hash') and peer.get('hash') == row.get('hash'):
            continue
        other = ''.join(unit[0] for unit in peer['units'])
        edits = SequenceMatcher(None, heard.casefold(), other.casefold(), autojunk=False).get_opcodes()
        for index, (op, a, b, c, d) in enumerate(edits[1:-1], 1):
            previous, following = edits[index - 1], edits[index + 1]
            if (op != 'replace' or not 1 <= b - a == d - c <= 3 or (a, b) in observed
                    or previous[0] != 'equal' or a - previous[1] < 3
                    or following[0] != 'equal' or following[2] - b < 3):
                continue
            if revised[a:b] != heard[a:b] or not _near_syllables(heard[a:b], other[c:d]):
                continue
            selected = characters[a - 2:b + 2]
            comparison = peer['units'][c - 2:d + 2]
            if (any(char.end <= char.start for char in selected) or any(end <= start for _, start, end in comparison)
                    or any(after.start - before.end >= .85 for before, after in zip(selected, selected[1:]))
                    or any(after[1] - before[2] >= .85 for before, after in zip(comparison, comparison[1:]))):
                continue
            observed.add((a, b))
            yield dict(asr_text=heard[a:b], alternate_text=other[c:d], alternate_source=peer['path'],
                       source_seconds=[characters[a].start, characters[b - 1].end],
                       alternate_seconds=[peer['units'][c][1], peer['units'][d - 1][2]])


def _adjacent_spoken_text(words, mapping, script, edge, direction, span, clip_bounds):
    """Collect consecutively matched words in a neighbouring selected script span."""
    if edge.script_pos is None:
        return ''
    lower, upper = span
    clip_start, clip_end = clip_bounds
    matched = []
    for distance in range(1, SPELLING_CONTEXT_CHARS + 1):
        position = edge.script_pos + direction * distance
        index = edge.index + direction * distance
        if not (lower <= position < upper and 0 <= index < len(words) and mapping.get(position) == index):
            break
        text, start, end = words[index][:3]
        if text.casefold() != script[position] or not clip_start - EPSILON <= start < end <= clip_end + EPSILON:
            break
        matched.append(text)
    return ''.join(matched[::direction])


def _review_script_differences(characters, differences, atomic_boundaries, *, project=True):
    """Project the selected script wording onto timed speech and keep the ASR evidence."""
    display = [char.text for char in characters]
    blocked = set(atomic_boundaries)
    reviews = []
    for difference in differences:
        start, end = difference['asr_start'], difference['asr_end']
        observed = characters[start:end]
        if observed:
            seconds = [min(char.start for char in observed), max(char.end for char in observed)]
        else:
            boundary = characters[start].start if start < len(characters) else characters[-1].end
            seconds = [boundary, boundary]
        review = {**difference, 'source_seconds': seconds}
        expected = difference['script_text']
        if project and observed and expected:
            if len(expected) == end - start:
                display[start:end] = expected
            else:
                # A length-changing phrase has only one observed speech span.
                display[start:end] = [expected] + [''] * (end - start - 1)
                blocked.update(range(start + 1, end))
            review['subtitle_text'] = expected
        reviews.append(review)
    return tuple(display), tuple(sorted(blocked)), reviews


def _utterances(run, cut, lines, script, terms, source, aligner, peers, report, fps, script_text, spelling_reference,
                *, readings=None, names=()):
    row = run['row']
    words = row['units']
    first = cut['source_in_s']
    last = min(cut['source_out_s'], first + cut['record_length_frames'] / fps)
    timed_map, untimed_map = row['map'], row.get('untimed', {})
    (asr_marks, asr_letters), islands = source
    spans = _script_spans(run['sub'])
    for span_index, (number, start, end) in enumerate(spans):
        positions = {}
        for position in range(start, end):
            index = timed_map.get(position, untimed_map.get(position))
            if index is not None:
                positions[index] = position
        key = {'line': number, 'source': row['path']}
        accepted = _eligible_extras(words, sorted(positions), asr_marks)
        if readings is not None:
            extras = {i for g in run['sub'] if g['line'] == number and start <= g['script_start'] < end
                      for i in g.get('speech_extra_indices', ())}
            if extras:
                accepted = sorted(set(accepted) | extras)
        repairs = [entry for entry in row.get('local_dialogue_repairs',()) if entry['line']==number
                   and start <= entry['script_span'][0] <= entry['script_span'][1] <= end
                   and all(index in positions for index in entry['source_anchors'])]
        if repairs:
            accepted = sorted(set(accepted).union(*(range(*entry['source_tokens']) for entry in repairs)))
        characters = _timed_characters(words, accepted, positions, asr_letters, first, last, fps)
        if islands and aligner is not None:
            try:
                characters, repair = repair_word_ending(characters, row, (first, last), islands, terms, aligner)
                if repair:
                    report['realignment'].append({**key, **repair})
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
                report['realignment'].append({**key, 'status': 'unavailable', 'reason': str(error)})
        collective = False
        if readings is not None and characters:
            from dialogue_selection import collective_reply
            reference = clean(lines[number-1]['text'])
            collective = (repeated_call(reference) and collective_reply(lines[number-1], reference)
                          and all(c.text == reference[0] for c in characters))
        line_begin, script_marks = script[number - 1]
        require_timed_end = readings is not None and not collective
        ending = None
        if require_timed_end and characters and not repairs and cut.get('has_audio', True):
            ending = _spoken_ending(characters, row, asr_marks, asr_letters, islands, script_text,
                                    script_marks, line_begin + len(reference))
            if ending:
                report.setdefault('attached_endings', []).append({**key, **ending})
        characters, atomic_boundaries, dropped = _attach_untimed(
            characters, require_timed_end=require_timed_end and not ending, attached_end=bool(ending))
        if collective and characters:
            # One positive syllable plus duplicate zero-time tokens is one event.
            # Keep each independently timed reply and the raw ASR audit.
            timed = [c for c in characters if c.end > c.start]
            if len(timed) < len(characters):
                report.setdefault('collective_replies', []).append(dict(
                    **key, raw=''.join(c.text for c in characters),
                    dropped_indices=[c.index for c in characters if c.end <= c.start],
                    source_seconds=[[c.start, c.end] for c in timed]))
                characters = timed
                atomic_boundaries = tuple(range(1, len(timed)))
        if dropped:
            report['untimed'].append({**key, 'text': ''.join(char.text for char in dropped),
                                      'source_seconds': [dropped[0].start, dropped[-1].end]})
        if not characters:
            reference = _trimmed_reference(lines[number - 1]['text'], start - line_begin, end - line_begin)
            report['unplaced'].append({**key, 'text': reference})
            continue
        reference = _trimmed_reference(lines[number - 1]['text'], start - line_begin, end - line_begin)
        heard = ''.join(char.text for char in characters)
        observed = {char.index:char.text for char in characters}
        repairs = [entry for entry in repairs if all(index in observed for index in entry['source_anchors'])
                   and clean(''.join(observed.get(index,'') for index in range(*entry['source_tokens'])))==entry['after']]
        for entry in sorted(repairs,key=lambda item:item['script_span'][0],reverse=True):
            a,b = entry['script_span']
            reference = replace_reading(reference,a-start,b-start,entry['after'])
        prefix = suffix = ''
        if span_index and spans[span_index - 1][2] == start:
            prefix = _adjacent_spoken_text(words, timed_map, script_text, characters[0], -1,
                                           (spans[span_index - 1][1], start), (first, last))
        if span_index + 1 < len(spans) and spans[span_index + 1][1] == end:
            suffix = _adjacent_spoken_text(words, timed_map, script_text, characters[-1], 1,
                                           (end, spans[span_index + 1][2]), (first, last))
        corrected = correct_episode_text(
            [reference], heard, terms, episode_reference=spelling_reference, spoken_context=(prefix, suffix),
        )
        revised = corrected['text']
        if readings is not None:
            from speech_evidence import protect_spelling
            revised = protect_spelling(heard, corrected, characters, script_text, spelling_reference, names,
                                       clean(reference), lines[number-1].get('speaker',''))
        if len(revised) == len(heard):
            report['take_differences'].extend(
                {**key, **diff} for diff in _take_differences(row, characters, heard, revised, peers)
                if not any(diff['alternate_source']==entry['other_source'] and diff['asr_text']==entry['after']
                           and diff['alternate_text']==entry['before'] for entry in repairs))
        if len(revised) == len(heard) and revised != heard:
            report['spelling'].append({**key, 'before': heard, 'after': revised,
                                       'source_seconds': [characters[0].start, characters[-1].end]})
            characters = [replace(char, text=text) for char, text in zip(characters, revised, strict=True)]
        display, atomic_boundaries, differences = _review_script_differences(
            characters, corrected['differences'], atomic_boundaries, project=readings is None,
        )
        if readings is not None:
            from speech_evidence import spoken_projection
            display, atomic_boundaries = spoken_projection(
                characters, differences, atomic_boundaries, readings, lines[number - 1]['text'],
                line_begin, start, end, key, report)
            if (len(characters) >= 3 and repeated_call(heard)
                    and characters[-1].end - characters[0].start < .06 * len(characters)):
                report.setdefault('dense_repeats', []).append(dict(
                    **key, raw=heard, raw_seconds=[characters[0].start, characters[-1].end]))
                display = (heard[0],) + ('',)*(len(characters)-1)
                atomic_boundaries = tuple(range(1, len(characters)))
        report['script_differences'].extend({**key, **diff} for diff in differences)
        # A short, continuous release may hold the display a little longer.
        # Never use an extended sound bed as a new speech or cut boundary.
        release = None
        if ending and ending['voice_end_s'] <= ending['raw_points_s'][-1] + MAX_UNTIMED_NEIGHBOUR_SEC:
            release = min(last, ending['voice_end_s'])
        yield Utterance(number, tuple(characters), _punctuation(characters, script_marks, asr_marks),
                        atomic_boundaries, display, release)


def _windows(utterances, cut, fps):
    start = cut['source_in_s']
    last_frame = cut['record_length_frames']
    previous = 0
    for i, utterance in enumerate(utterances):
        start_frame = min(last_frame - 1, _frame_floor(utterance.start - start, fps))
        end_frame = min(last_frame, _frame_ceil(utterance.end - start, fps))
        next_start = (_frame_floor(utterances[i + 1].start - start, fps) if i + 1 < len(utterances) else last_frame)
        left = max(previous, start_frame - 5)
        right = min(last_frame, max(left + 1, min(next_start, end_frame + 6)))
        if left >= right:
            yield utterance, None
            continue
        yield utterance, (left, right)
        previous = right


def _segment(utterance, window, cut, islands, fps, terms, max_chars, *, editorial=False):
    left, right = window
    source_start = cut['source_in_s'] + left / fps
    source_end = cut['source_in_s'] + right / fps
    record = round(cut['record_start_s'] * fps)
    tokens = [{'text': char.text, 'start_sec': max(0.0, min(source_end, char.start) - source_start),
               'end_sec': max(0.0, min(source_end, char.end) - source_start)} for char in utterance.characters]
    local_islands = [(max(source_start, start) - source_start, min(source_end, end) - source_start)
                     for start, end in islands if start < source_end and end > source_start]
    segments = segment_timed_tokens(tokens, fps, hotwords=terms, timeline_frames=right - left,
                                    name_aliases=organization_references(utterance.text, terms),
                                    speech_islands=local_islands, max_visual_chars=max_chars,
                                    min_frames=MIN_FRAMES, gap_snap_sec=GAP_SEC,
                                    preferred_breaks=utterance.punctuation,
                                    sentence_breaks=utterance.punctuation, atomic_boundaries=utterance.atomic_boundaries,
                                    inward_snap_frames=2, editorial=editorial, script_layout=utterance.script_layout)
    if ''.join(cue['text'] for cue in segments) != utterance.text:
        raise ValueError('字幕断句后的文字与选定原声不一致')
    cues = _attach_source(segments, utterance, cut, record + left, fps)
    if cues and not editorial and utterance.ending_release is not None:
        release_frame = _frame_ceil(utterance.ending_release - cut['source_in_s'], fps)
        end = (record + min(right, release_frame)) / fps
        cues[-1]['end_s'] = max(cues[-1]['end_s'], end)
    return cues


def _attach_source(segments, utterance, cut, record_offset, fps):
    result = []
    offset = 0
    record = round(cut['record_start_s'] * fps)
    for segment in segments:
        end = offset + len(segment['text'])
        selected = utterance.characters[offset:end]
        first, last = min(char.start for char in selected), max(char.end for char in selected)
        start_s, end_s = [(record_offset + segment[edge + '_frame']) / fps for edge in ('start', 'end')]
        text = ''.join(utterance.display_text[offset:end])
        result.append(dict(start_s=start_s, end_s=end_s, text=text, line=utterance.line,
                           source=cut['path'], source_seconds=[first, last],
                           speech_start_frame=record + _frame_floor(first - cut['source_in_s'], fps),
                           speech_end_frame=record + _frame_ceil(last - cut['source_in_s'], fps)))
        offset = end
    return result


def _initial_segments(utterance, window, cut, islands, fps, terms, report, *, editorial=False):
    try:
        return _segment(utterance, window, cut, islands, fps, terms, MAX_VISUAL_CHARS, editorial=editorial)
    except ValueError as error:
        report['timing_reviews'].append(dict(line=utterance.line, source=cut['path'], text=utterance.text,
                                             source_seconds=[utterance.start, utterance.end], reason=str(error)))
        width = max(MAX_VISUAL_CHARS, visual_char_len(utterance.text))
        try:
            return _segment(utterance, window, cut, islands, fps, terms, width, editorial=editorial)
        except ValueError:
            left, right = window
            first = max(left, _frame_floor(utterance.start - cut['source_in_s'], fps))
            first = min(first, right - 1)
            end = min(right, max(first + 1, _frame_ceil(utterance.end - cut['source_in_s'], fps)))
            return _attach_source([dict(text=utterance.text, start_frame=first, end_frame=end)], utterance, cut,
                                  round(cut['record_start_s'] * fps), fps)


def _layout(job, report, entries, fps, terms, *, editorial=False, measurements=None):
    from subtitle_width import read_widths
    selected = job.get('_selected_templates') or {}
    results = [entry[-1] for entry in entries]
    if not selected or not results:
        return results
    layout = {'width_method': 'Windows GDI glyph advances', 'resolve_render_verified': False,
              'checked': 0, 'over_canvas': 0, 'near_edge': 0, 'reflowed': 0, 'unresolved': 0, 'issues': []}
    report['subtitle_layout'] = layout
    try:
        texts = (cue['text'] for group in results for cue in group)
        if measurements and 'binding' in measurements:
            style, font, canvas, safe, widths = measurements['binding']
            missing = set(texts).difference(widths)
            if missing:
                widths.update(_widths_for(missing, style, font))
        else:
            binding = read_widths(selected, texts)
            style, font, canvas, safe, widths = binding
            if measurements is not None:
                measurements['binding'] = binding
        layout.update(style=style, font_sha256=font, canvas_width=canvas, safe_width=safe)
        # Each GDI call binds and hashes the entire selected font. Measure all
        # still-overwide lines at one width together, preserving per-line order.
        peaks = [max(widths[cue['text']]['bound_pixels'] for cue in cues) for cues in results]
        pending = [i for i, peak in enumerate(peaks) if peak > safe]
        for width in range(MAX_VISUAL_CHARS - 1, 0, -1):
            if not pending:
                break
            alternatives = {}
            for i in pending:
                utterance, window, cut, islands, _ = entries[i]
                try:
                    alternatives[i] = _segment(utterance, window, cut, islands, fps, terms, width, editorial=editorial)
                except ValueError:
                    continue  # A narrower limit cannot make a protected word fit.
            missing = {cue['text'] for group in alternatives.values() for cue in group if cue['text'] not in widths}
            if missing:
                widths.update(_widths_for(missing, style, font))
            pending = []
            for i, alternative in alternatives.items():
                peak = max(widths[cue['text']]['bound_pixels'] for cue in alternative)
                if peak < peaks[i]:
                    results[i] = alternative
                    peaks[i] = peak
                if peak > safe:
                    pending.append(i)
        layout['reflowed'] = sum(cues is not entry[-1] for cues, entry in zip(results, entries))
        layout['max_bound_pixels'] = 0
        for cues in results:
            for cue in cues:
                layout['checked'] += 1
                metric = widths[cue['text']]
                layout['max_bound_pixels'] = max(layout['max_bound_pixels'], metric['bound_pixels'])
                if metric['bound_pixels'] <= safe:
                    continue
                over = metric['minimum_pixels'] > canvas
                layout['over_canvas'] += int(over)
                layout['unresolved'] += int(over)
                layout['near_edge'] += int(not over)
                layout['issues'].append(dict(line=cue['line'], text=cue['text'], start_s=cue['start_s'], end_s=cue['end_s'],
                                             bound_pixels=metric['bound_pixels'], minimum_pixels=metric['minimum_pixels'],
                                             status='no_verified_split' if over else 'near_edge'))
        layout['status'] = 'pending' if layout['issues'] else 'measured'
        if layout['issues']:
            report['warnings'].append(f"字幕字宽估计：{layout['near_edge']} 条接近安全边距，{layout['unresolved']} 条需检查画布边缘。")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ParseError, BadZipFile, struct.error) as error:
        layout.update(status='unverified', reason=str(error))
        report['warnings'].append('字幕字形宽度待复核：' + str(error))
    return results


def _widths_for(texts, style, font):
    from resolve_components.scripts.subtitle_layout import windows_glyph_widths
    names = sorted(set(texts))
    return dict(zip(names, windows_glyph_widths(names, style, font, bind_installed_font=True), strict=True))


def _confirmed_speech(entries, cached, texts, script, fps, report):
    """Bind corroborated words and repeated calls before either layout is measured."""
    evidence = report['subtitle_evidence']
    counts = Counter(u.line for u, *_ in entries)
    disputed = {item['line'] for field in ('unplaced', 'untimed', 'timing_reviews', 'realignment', 'take_differences')
                for item in evidence[field]}
    result = []
    previous_end = 0.
    for u, window, cut, islands, cues in entries:
        if cues and islands and cut.get('has_audio', True) and counts[u.line] == 1 and u.line not in disputed:
            row, transcript, _ = cached[cut['path']]
            reference, first = texts[u.line-1], script[u.line-1][0]
            address = repeated_address(u, cues, row, transcript, islands, cut, report, previous_end, fps)
            if address:
                text = address['text']
                index = u.characters[0].index - len(text)
                chars = tuple(Character(c, *row['units'][i][1:3], i, None) for i, c in enumerate(text, index))
                prior = Utterance(u.line, chars, {}, tuple(range(1, len(chars))), tuple(text))
                origin = round(cut['record_start_s'] * fps)
                bounds = (address['speech_start_frame'] - origin, address['speech_end_frame'] - origin)
                result.append((prior, bounds, cut, islands, [address]))
                evidence.setdefault('confirmed_calls', []).append(dict(
                    line=u.line, source=cut['path'], text=text, raw=''.join(c[0] for c in row['units'][index:index+len(text)]),
                    source_seconds=address['source_seconds'], next_seconds=cues[0]['source_seconds']))
            # Check the retained post-word audio up to the next utterance or
            # 6 frames, independent of the subtitle renderer's preferred out-point.
            anchor = dict(cues[-1], end_s=cut['record_start_s'] + window[1]/fps)
            tail = trailing_word(u, anchor, reference, first, row, transcript, islands, cut, report, fps, entries, cached)
            if tail:
                # Retain the existing acoustic span. There is no separate reliable
                # word clock for this letter, so never introduce another hit point.
                u = replace(u, display_text=(*u.display_text[:-1], u.display_text[-1]+tail['text']))
                cues = [*cues[:-1], dict(cues[-1], text=cues[-1]['text']+tail['text'])]
                _record_recovered_tail(tail, report)
        if cues:
            previous_end = cues[-1]['speech_end_frame']/fps
        result.append((u, window, cut, islands, cues))
    return result


def _record_recovered_tail(review, report):
    report['subtitle_evidence']['realignment'].append(review)
    old = f"第{review['line']}句“{review['text']}”缺少可定位的源声证据，未生成这部分字幕"
    report['warnings'][:] = [msg for msg in report['warnings'] if msg != old]


def _display_changes(entries, display, cached, lines, texts, script, terms, fps, report, measurements, percentages):
    """Prepare isolated edits against this exact layout, leaving the speech input intact."""
    layout = report.get('subtitle_layout')
    if layout and (layout.get('status') != 'measured' or 'binding' not in measurements):
        return
    counts = Counter(u.line for u, *_ in entries)
    ambiguous = {item['line'] for key in ('unplaced', 'untimed', 'timing_reviews', 'realignment', 'take_differences')
                 for item in report['subtitle_evidence'][key]}
    changes = []
    offset = 0
    end = 0.
    for (u, window, cut, islands, _), cues in zip(entries, display, strict=True):
        start = offset
        offset += len(cues)
        previous_end = end
        if cues:
            end = cues[-1]['end_s']
        if not cues or counts[u.line] != 1 or u.line in ambiguous or not islands or not cut.get('has_audio', True):
            continue
        row, transcript, _ = cached[cut['path']]
        ref, first = texts[u.line - 1], script[u.line - 1][0]
        tail = chorus = address = None
        if 'speech_evidence' not in report:
            tail = trailing_word(u, cues[-1], ref, first, row, transcript, islands, cut, report, fps, entries, cached)
            chorus = collective_display(u, cues, lines[u.line - 1], ref, first, islands, report)
            address = repeated_address(u, cues, row, transcript, islands, cut, report, previous_end, fps)
        if tail:
            before = cues[-1:]
            after = [dict(cues[-1], text=cues[-1]['text'] + tail['text'])]
            kind = 'untimed_noun' if 'corroboration' in tail else 'untimed_particle'
            change = dict(index=offset - 1, kind=kind, review=tail)
        elif chorus:
            merged, duplicates = chorus
            before, after = cues, [merged]
            change = dict(index=start, kind='collective_reply', duplicate_zero_indices=duplicates)
        elif address:
            before, after = cues[:1], [address,cues[0]]
            change = dict(index=start, kind='repeated_address')
        elif percent := percentage_cues(u, cues, lines[u.line - 1]['text'], first,
                                        percentages.get(cut['path']), islands):
            j, after = percent
            before = cues[j:j + len(after)]
            change = dict(index=start + j, kind='percentage')
        elif release := stretched_final_word(u, cues[-1], lines[u.line - 1], ref, first,
                                             row, transcript, islands, cut, fps):
            # Only change the display out-point. Preserve the original ASR clock,
            # the speech input and a reading allowance of 5.5 Han characters/sec.
            cue = cues[-1]
            origin = round(cut['record_start_s'] * fps)
            voiced_end = origin + _frame_ceil(release['source_release_s'] - cut['source_in_s'] + .32, fps)
            read_end = round(cue['start_s'] * fps) + max(MIN_FRAMES, math.ceil(len(cue['text']) * fps / 5.5))
            end_s = max(voiced_end, read_end) / fps
            if cue['end_s'] - end_s < 1.0:
                continue
            before, after = [cue], [dict(cue, end_s=end_s)]
            change = dict(index=offset - 1, kind='stretched_final_word', evidence=release)
        elif boundary := split_verb_object(u, cues):
            j, pos = boundary
            before = cues[j:j + 2]
            left, right = before
            verb = u.characters[pos - 1]
            origin = round(cut['record_start_s'] * fps)
            frame = origin + _frame_floor(verb.start - cut['source_in_s'], fps)
            final_frame = origin + _frame_ceil(verb.start - cut['source_in_s'], fps)
            after = [dict(left, text=left['text'][:-1], end_s=frame / fps, speech_end_frame=final_frame,
                          source_seconds=[left['source_seconds'][0], verb.start]),
                     dict(right, text=verb.text + right['text'], start_s=frame / fps, speech_start_frame=frame,
                          source_seconds=[verb.start, right['source_seconds'][1]])]
            change = dict(index=start + j, kind='verb_object')
        elif len(cues) >= 3 and any(len(c['text']) == 1 for c in cues):
            phrase = sung_phrase(u, lines[u.line - 1].get('speaker'), ref, first, islands, GAP_SEC, MAX_VISUAL_CHARS)
            if not phrase:
                continue
            try:
                after = _segment(phrase, window, cut, islands, fps, terms, MAX_VISUAL_CHARS)
            except ValueError:
                continue
            if (not after or len(after) >= len(cues) or any(len(c['text']) < 2 for c in after)
                    or ''.join(c['text'] for c in after) != ''.join(c['text'] for c in cues)
                    or after[0]['start_s'] != cues[0]['start_s'] or after[-1]['end_s'] != cues[-1]['end_s']
                    or any(a['end_s'] != b['start_s'] for a, b in zip(after, after[1:]))):
                continue
            before = cues
            change = dict(index=start, kind='sustained_lyric')
        else:
            continue
        # The generic visual counter drops punctuation. Reserve space for each restored sign.
        if all(visual_char_len(c['text']) + c['text'].count('%') + c['text'].count('％') <= MAX_VISUAL_CHARS
               and round((c['end_s'] - c['start_s']) * fps) >= MIN_FRAMES for c in after):
            changes.append(dict(change, before=deepcopy(before), after=after))
    if not changes:
        return
    pending = dict(status='pending', original_count=offset)
    if layout:
        style, font, _, safe, widths = measurements['binding']
        missing = {c['text'] for change in changes for c in change['after']} - widths.keys()
        try:
            if missing:
                widths.update(_widths_for(missing, style, font))
            changes = [change for change in changes if all(
                widths[c['text']]['bound_pixels'] <= safe for c in change['after'])]
            if not changes:
                return  # Keep the old caption, including its review marker.
            affected = {i for item in changes for i in range(item['index'], item['index'] + len(item['before']))}
            retained = (c for group in display for c in group)
            names = {c['text'] for i, c in enumerate(retained) if i not in affected}
            names.update(c['text'] for item in changes for c in item['after'])
            pending['max_bound_pixels'] = max(widths[name]['bound_pixels'] for name in names)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, struct.error):
            return  # Optional display edits must never discard the verified original layout.
    report['subtitle_evidence']['display_corrections'] = dict(pending, changes=changes)


def finalize_display_cues(cues, report):
    """Apply verified display edits once, after all consumers of the selected speech have run."""
    result = _apply_display_edits(cues, report)
    # Margins, bridge edits and delayed display transactions can all move
    # a cue. Report its committed start, not a provisional frame number.
    points = report.get('subtitle_evidence', {}).get('display_points')
    if points:
        from subtitle_language.script_display import starts_with_point
        for point in points:
            point.pop('display_start_s', None)
            matches = [c for c in result if starts_with_point(c, point)]
            if len(matches) == 1:
                point['display_start_s'] = matches[0]['start_s']
    return result


def _apply_display_edits(cues, report):
    evidence = report.get('subtitle_evidence', {})
    pending = evidence.get('display_corrections')
    if not pending or pending['status'] != 'pending':
        return cues
    changes = pending['changes']
    if len(cues) != pending['original_count'] or any(
            ('remainder' in item and (item['index']+1 >= len(cues)
             or cues[item['index']+1]['start_s'] < item['after'][-1]['end_s']
             or cues[item['index']+1]['source'] != item['remainder']['source'])) or
            cues[item['index']:item['index'] + len(item['before'])] != item['before'] for item in changes):
        pending['status'] = 'layout_changed'
        return cues
    result = list(cues)
    for item in reversed(changes):
        i = item['index']
        result[i:i + len(item['before'])] = deepcopy(item['after'])
        if 'review' in item:
            _record_recovered_tail(item['review'], report)
        if 'remainder' in item:
            remaining = item['remainder']
            evidence['unplaced'].append(remaining)
            number = remaining['line']
            full = report['speech_evidence']['lines'][number-1]['script_text']
            old = f'第{number}句“{clean(full)}”缺少可定位的源声证据，未生成这部分字幕'
            report['warnings'][:] = [msg for msg in report['warnings'] if msg != old]
    if 'max_bound_pixels' in pending:
        report['subtitle_layout'].update(checked=len(result), max_bound_pixels=pending['max_bound_pixels'])
    pending.update(status='applied', display_count=len(result))
    return result


def _new_evidence():
    return {'timing_source': 'selected_source_words', 'waveform_sources': 0, 'spelling': [], 'untimed': [],
            'realignment': [], 'script_differences': [], 'take_differences': [], 'unplaced': [], 'timing_reviews': []}


def plan_cues(job, lines, sections, report, fps=25, *, alternate_rows=(), editorial_cues=None):
    """Return captions and optionally fill the stable grouping used by editorial models.

    When collecting editorial cues, call finalize_display_cues after the last
    speech consumer. The initial view must still match the selected words.
    """
    from cut_decisions import word_stops
    from subtitle_width import screenplay_terms

    semantic = 'speech_evidence' in report
    if semantic:
        from speech_evidence import finish_dialogue, script_rows
        editorial_lines = lines
        # finish_dialogue replaces the editor's list elements in-place. Keep
        # the original reference even when script_rows returns the same list.
        lines = list(script_rows(lines, report))
        sections = list(sections)
    texts = [clean(line['text']) for line in lines]
    vocabulary = screenplay_terms(job, lines, texts, word_stops)
    terms = tuple(vocabulary)
    names = {s for s, kind in vocabulary.items() if kind == 'character' and 2 <= len(s) <= 4} if semantic else ()
    script_text = ''.join(texts)
    spelling_reference = SpellingReference.from_lines(line['text'] for line in lines)
    script = _script_lines(lines)
    entries = []
    if editorial_cues is not None:
        editorial_cues.clear()
    cached = {}
    percentages = {}
    readings = {}
    by_take = {}
    for row in alternate_rows:
        key = _take_key(row)
        if key and row['units']:
            by_take.setdefault(key, []).append(row)
    aligner = SourceAligner(job)
    evidence = _new_evidence()
    report['subtitle_evidence'] = evidence
    for run, cut in sections:
        if not run['sub']:
            continue
        path = cut['path']
        if path not in cached:
            row = run['row']
            islands = _source_islands(row, fps, job)
            evidence['waveform_sources'] += int(bool(islands))
            transcript = (_source_transcription(row, readings=readings) if semantic
                          else _source_transcription(row, percentages))
            cached[path] = row, transcript, islands
        _, transcript, islands = cached[path]
        peers = by_take.get(_take_key(run['row']), ())
        utterances = list(_utterances(
            run, cut, lines, script, terms, (transcript, islands), aligner, peers, evidence, fps, script_text, spelling_reference,
            readings=readings.get(path), names=names,
        ))
        for utterance, window in _windows(utterances, cut, fps):
            if not window:
                evidence['unplaced'].append(dict(line=utterance.line, source=path, text=utterance.text,
                                                 source_seconds=[utterance.start, utterance.end]))
                continue
            cues = _initial_segments(utterance, window, cut, islands, fps, terms, evidence, editorial=semantic)
            entries.append((utterance, window, cut, islands, cues))
    if semantic:
        from subtitle_language.script_display import defer_wording, display_entries, reading_margins
        entries = _confirmed_speech(entries, cached, texts, script, fps, report)
        stable = [cue for *_, group in entries for cue in group]
        before = [line['text'] for line in editorial_lines]
        finish_dialogue(editorial_lines, entries, stable, report, sections, cached)
        if '_scene_context' in job and before != [line['text'] for line in editorial_lines]:
            # Keep the job's already scoped neighbouring episodes. Only rebuild
            # this episode's text snippets after a newly confirmed reading.
            from episode_context import attach_edit_context
            attach_edit_context(job, editorial_lines, stable, None)
        if editorial_cues is not None:
            editorial_cues.extend(stable)
        # No template width, font or display duration participates in a speech decision.
        projected = display_entries(entries, lines, script, report)
        entries = [(*args, _initial_segments(*args, fps, terms, evidence)) for *args, _ in projected]
    measurements = {}
    display = _layout(job, report, entries, fps, terms, measurements=measurements)
    if semantic:
        reading_margins(entries, display, fps, MIN_FRAMES, points=evidence.get('display_points', ()))
    output = [cue for group in display for cue in group]
    if editorial_cues is not None and not semantic:
        # Share the current corrected utterances, clip windows, speech envelope
        # and verified font binding. Only segmentation and reflow are independent.
        decision_report = {'timing_reviews': [], 'warnings': []}
        decision_entries = [
            (*args, _initial_segments(*args, fps, terms, decision_report, editorial=True))
            for *args, _ in entries
        ]
        decision = _layout(job, decision_report, decision_entries, fps, terms,
                           editorial=True, measurements=measurements)
        if (any(r.get('subtitle_layout', {}).get('status') == 'unverified' for r in (report, decision_report))
                or any(''.join(c['text'] for c in a) != ''.join(c['text'] for c in b)
                       for a, b in zip(display, decision, strict=True))):
            # Never manufacture a stable cache hit when layout or text disagrees.
            report['warnings'].append('剪辑对白分段无法独立核对，按本次显示字幕重新判断。')
            editorial_cues.extend(deepcopy(output))
        else:
            editorial_cues.extend(cue for group in decision for cue in group)
    if (any(row['script_text'] for row in evidence['script_differences']) or evidence['unplaced'] or evidence['untimed']
            or any(item['status'] != 'realigned' for item in evidence['realignment'])):
        report['warnings'].append('字幕发现剧本与所选原声的差异，逐条证据见 planner_report.json 的 subtitle_evidence。')
    _display_changes(entries, display, cached, lines, texts, script, terms, fps, report, measurements, percentages)
    if semantic:
        output = defer_wording(projected, display, evidence)
        from subtitle_language.retained_clause import stage_clauses
        stage_clauses(output, report, cached, sections, terms, fps, measurements)
    return output if editorial_cues is not None else finalize_display_cues(output, report)
