"""Narrow display-only repairs. No word, alignment or cut is edited here."""

from dataclasses import replace
import math
import re

from dialogue_selection import MAX_POINT_GAP
from local_evidence import clean
from .linebreak_engine import _clause_words
from .script_spelling import _pinyin


_SINGING = ('歌声', '歌词', '演唱', '合唱', '清唱', '哼唱', '独唱', '唱歌')
_FINAL_PARTICLES = frozenset('的了吧呢吗啊呀嘛啦哦哇')
_PERCENT = re.compile(r'(?<![\d.．+＋－-])(?<!\d[,，])(0|[1-9][0-9]{0,2})[ \t]*([%％])(?![%％\d])')
_READ_PERCENT = re.compile(r'百分之([零〇一二两三四五六七八九十百千万亿点0-9]+)|' + _PERCENT.pattern)


def percentage_readings(raw):
    """Index only explicit percentages in a transcript verified against its word cache."""
    readings = {}
    cursor = end = 0
    for match in _READ_PERCENT.finditer(raw):
        start = end + len(clean(raw[cursor:match.start()]))
        end = start + len(clean(match[0]))
        cursor = match.end()
        if (match[1] and raw[cursor:cursor + 1] in ('.', '．')
                and raw[cursor + 1:cursor + 2].isdigit()):
            continue  # Do not accept just the integer portion of a decimal.
        readings[end - 1] = (start, match[1] or match[2])
    return readings


def _spoken_integer(number):
    """Canonical Mandarin reading of an unsigned one-to-three-digit percentage."""
    digits = '零一二三四五六七八九'
    if number < 10:
        return digits[number]
    hundreds, rest = divmod(number, 100)
    tens, ones = divmod(rest, 10)
    prefix = digits[hundreds] + '百' if hundreds else ''
    if tens:
        prefix += ('' if tens == 1 and not hundreds else digits[tens]) + '十'
    elif hundreds and ones:
        prefix += '零'
    return prefix + (digits[ones] if ones else '')


def percentage_cues(utterance, cues, script, first, readings, islands):
    """Bind a script sign to the same displayed digits and the exact selected ASR span."""
    if not readings or ('%' not in script and '％' not in script):
        return None
    chars, display = utterance.characters, utterance.display_text
    if ''.join(c['text'] for c in cues).lower() != clean(script):
        return None
    positions = {c.script_pos: i for i, c in enumerate(chars) if c.script_pos is not None}
    inserts = {}
    for match in _PERCENT.finditer(script):
        digits, sign = match.groups()
        start = len(clean(script[:match.start()]))
        end = start + len(digits)
        last = positions.get(first + end - 1)
        if last is None or chars[last].index not in readings:
            continue
        index, spoken = readings[chars[last].index]
        left = last - (chars[last].index - index)
        if left < 0 or spoken not in (digits, _spoken_integer(int(digits))):
            continue
        span = chars[left:last + 1]
        if (span[0].index != index or any(c.start >= c.end for c in span)
                or any(c.script_pos is not None and not first + start <= c.script_pos < first + end for c in span)
                or any(b.index != a.index + 1 or not 0 <= b.start - a.end <= .24 for a, b in zip(span, span[1:]))
                or not any(a < span[0].end and b > span[-1].start for a, b in islands)
                or len(''.join(display[:left])) != start or ''.join(display[left:last + 1]) != digits):
            continue
        offset = 0
        for i, cue in enumerate(cues):
            text = cue['text']
            if offset <= start and end <= offset + len(text):
                lo, hi = cue['source_seconds']
                if (lo <= span[0].start and span[-1].end <= hi
                        and (start == offset or not text[start - offset - 1].isdigit())):
                    inserts.setdefault(i, []).append((end - offset, sign))
                break
            offset += len(text)
    if not inserts:
        return None
    lo, hi = min(inserts), max(inserts) + 1
    after = cues[lo:hi]
    for i, signs in inserts.items():
        text = cues[i]['text']
        for at, sign in reversed(signs):
            text = text[:at] + sign + text[at:]
        after[i - lo] = dict(cues[i], text=text)
    return lo, after


def _tail_decay(wav, onset, release, end):
    """Verify that the final syllable gives way to a quieter bed, not a held vowel."""
    if not wav:
        return None
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt
        with sf.SoundFile(wav) as stream:
            rate = stream.samplerate
            step = round(rate * .02)
            if rate <= 7000 or onset < .08:
                return None
            # Keep the next speaker's attack out of the measurement.
            length = math.floor((end - onset - .12) * rate / step)
            stream.seek(round(onset * rate) - 4 * step)
            pcm = stream.read((length + 4) * step, dtype='float32', always_2d=True).mean(axis=1)
        if len(pcm) != (length + 4) * step or not np.isfinite(pcm).all():
            return None
        stop = math.floor((release - onset) * rate / step)
        quiet = math.ceil((release - onset + .04) * rate / step)
        # Three successive 20 ms bins exclude single clicks. Include the low
        # fundamental as well as the speech and upper bands to protect long notes.
        drops = []
        for low, minimum, ceiling, contrast in ((80, -35, -24, 4), (250, -36, -32, 8), (600, -44, -42, 12)):
            band = butter(4, [low, 3500], btype='bandpass', fs=rate, output='sos')
            bins = sosfiltfilt(band, pcm).reshape(-1, step)[4:]
            levels = 10 * np.log10(np.mean(bins ** 2, axis=1) + 1e-12)
            sustained = np.minimum.reduce([levels[:-2], levels[1:-1], levels[2:]])
            voice, later = float(max(sustained[:stop - 2])), float(max(sustained[quiet:]))
            if (not math.isfinite(voice - later) or voice < minimum
                    or later > min(ceiling, voice - contrast)
                    or np.percentile(levels[quiet:quiet + 15], 90) > voice - contrast - 3):
                return None
            drops.append(round(voice - later, 2))
        return drops
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return None


def stretched_final_word(utterance, cue, line, reference, first, row, transcript, islands, cut, fps):
    """A short, timed articulation whose ASR end snapped to the next sentence."""
    last = utterance.characters[-1]
    if not 1.8 <= last.end - last.start <= 15 or not re.fullmatch(r'[\u3400-\u9fff]{4,}', cue['text']):
        return None
    if (any(tag in (line.get('speaker') or '') for tag in (*_SINGING, '唱', '长音', '拖长', '拉长', '嘶吼'))
            or re.search(r'(?:[…~～—]|\.{2,})[?!？！。\s”」]*$', line['text']) or len(set(cue['text'])) == 1
            or not reference.endswith(cue['text']) or cue['source_seconds'][1] != last.end
            or abs(cue['end_s'] - cut['record_start_s'] + cut['source_in_s'] - last.end) > .12
            or any(r['line'] == utterance.line for r in row.get('local_dialogue_repairs', ()))):
        return None
    marks, letters = transcript
    index = last.index + 1
    stop = first + len(reference)
    words = row['units']
    if (not letters or marks.get(index) != 2 or index >= len(words) or row['map'].get(stop) != index
            or not 0 <= words[index][1] - last.end <= .04 or words[index][2] <= words[index][1]
            or last.end + .08 > min(cut['source_out_s'], cut['source_in_s'] + cut['record_length_frames'] / fps)):
        return None
    span = utterance.characters[-len(cue['text']):]
    if (''.join(letters[index - len(span):index]) != cue['text']
            or cue['source_seconds'][0] != span[0].start
            or any(c.index != index - n or c.script_pos != stop - n or c.end <= c.start
                   for n, c in enumerate(reversed(span), 1))
            or any(a.end - a.start > .48 or not 0 <= b.start - a.end <= .24
                   for a, b in zip(span[-4:], span[-3:]))):
        return None
    # A second voice island anywhere in the alleged hold vetoes shortening.
    for (start, release), (next_start, next_end) in zip(islands, islands[1:]):
        if (start <= span[-2].start and .10 <= release - last.start <= .65
                and next_start - release >= 1.25 and abs(next_start - words[index][1]) <= .16
                and next_end > words[index][1] + .06):
            drops = _tail_decay(row.get('wav'), last.start, release, last.end)
            if drops:
                return dict(recognized_seconds=[last.start, last.end], source_release_s=release,
                            next_onset_s=next_start, decay_db=drops)
    return None


def _continuous_release(wav, edge):
    """Reject clicks bridged into a speech island by the normal short-gap filter."""
    if not wav:
        return False
    try:
        import numpy as np
        import soundfile as sf
        with sf.SoundFile(wav) as stream:
            step = round(stream.samplerate / 100)
            start = round(edge * stream.samplerate) - 4 * step
            if start < 0 or step < 1:
                return False
            stream.seek(start)
            pcm = stream.read(8 * step, dtype='float32', always_2d=True).mean(axis=1)
        if len(pcm) != 8 * step:
            return False
        levels = 10 * np.log10(np.mean(pcm.reshape(8, step) ** 2, axis=1) + 1e-12)
        # Require at least three voiced 10 ms bins immediately after the anchor,
        # within 12 dB of the preceding sound and above the silence floor.
        floor = max(-44., float(np.median(levels[:4])) - 12.)
        return np.count_nonzero(levels[4:] >= floor) >= 3
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _corroborated_reading(phrase, line, row, entries, cached):
    """Another *selected* recording can confirm spelling, never supply a timestamp."""
    for other, _, cut, _, _ in entries:
        source, (_, letters), _ = cached[cut['path']]
        if (other.line == line or not letters or not source.get('hash') or not row.get('hash')
                or source['hash'] == row['hash'] or source['path'] == row['path']
                or any(r['line'] == other.line for r in source.get('local_dialogue_repairs', ()))):
            continue
        for i in range(len(other.characters) - len(phrase) + 1):
            span = other.characters[i:i + len(phrase)]
            if (''.join(c.text for c in span) != phrase or any(c.script_pos is None or c.end <= c.start for c in span)
                    or any(b.index != a.index + 1 or b.script_pos != a.script_pos + 1
                           or not 0 <= b.start - a.end <= .12 for a, b in zip(span, span[1:]))
                    or ''.join(letters[span[0].index:span[-1].index + 1]) != phrase):
                continue
            return dict(source=source['path'], line=other.line, text=phrase, source_index=span[-1].index)
    return None


def _syllable_contrast(wav, edge, visible_end, point, clip_end):
    """Look for another sustained articulation inside the current caption, above the music bed."""
    if not wav or visible_end - edge < .16 or point + .20 >= clip_end:
        return None
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        with sf.SoundFile(wav) as stream:
            rate = stream.samplerate
            step = round(rate * .02)
            band = butter(4, [1000, 3500], btype='bandpass', fs=rate, output='sos')

            def levels(a, b):
                stream.seek(round(a * rate))
                length = round((b - a) * rate)
                pcm = stream.read(length, dtype='float32', always_2d=True).mean(axis=1)
                if len(pcm) != length:
                    raise ValueError('Truncated audio')
                sound = sosfiltfilt(band, pcm)
                bins = sound[:len(sound) // step * step].reshape(-1, step)
                return 10 * np.log10(np.mean(bins ** 2, axis=1) + 1e-12)

            local = levels(edge - .08, min(visible_end, edge + .30))
            delayed = levels(point - .20, point + .20)

        def sustained(values):
            return max(min(values[i:i + 3]) for i in range(len(values) - 2))

        # An isolated click cannot satisfy three consecutive 20 ms bins. The
        # burst must also decay *before* the existing display interval ends.
        before, after = np.median(local[:4]), np.median(local[-2:])
        peak, late = sustained(local[4:-2]), sustained(delayed)
        if np.isfinite([peak, before, after, late]).all() and peak >= max(-40., before + 8, after + 8, late + 8):
            return dict(previous=round(float(before), 2), extra=round(float(peak), 2),
                        release=round(float(after), 2), delayed=round(float(late), 2))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return None


def trailing_word(utterance, cue, reference, first, row, transcript, islands, cut, report, fps, entries, cached):
    """Require agreement of transcript, selection, script context and retained audio."""
    chars = utterance.characters
    if len(chars) < 3 or len(reference) < 4 or not islands:
        return None
    position = first + len(reference) - 1
    tail = chars[-3:]
    prev, last = tail[-2:]
    context, suffix = reference[-4:-1], reference[-1]
    if (last.script_pos != position - 1 or not cue['text'].endswith(context)
            or not utterance.text.endswith(context)
            or any(b.script_pos is None or a.script_pos != b.script_pos - 1 or a.index != b.index - 1
                   for a, b in zip(tail, tail[1:]))
            or not (prev.start < prev.end <= last.start <= last.end - .04 + 1e-6)
            or any(b.start - a.end > .24 for a, b in zip(tail, tail[1:]))):
        return None
    index = last.index + 1
    units = row['units']
    marks, letters = transcript
    if (index >= len(units) or row['map'].get(position) != index
            or not letters or marks.get(index + 1) != 2 or any(i in marks for i in range(index - 2, index + 1))
            or any(r['line'] == utterance.line for r in row.get('local_dialogue_repairs', ()))):
        return None
    raw = ''.join(letters)
    if raw.find(context + suffix) != index - 3 or raw.rfind(context + suffix) != index - 3:
        return None
    text, point, end = units[index][:3]
    clip_end = min(cut['source_out_s'], cut['source_in_s'] + cut['record_length_frames'] / fps)
    if (text != suffix or point != end or not last.end + MAX_POINT_GAP < point < clip_end
            or prev.start < cut['source_in_s'] or cue['source_seconds'][1] != last.end
            or (index + 1 < len(units) and units[index + 1][1] <= point + .24)):
        return None

    # The zero-duration point was actually retained in this cut but was not
    # assigned to any selected line. It is evidence of text, never a new time.
    selected = report.get('dialogue_selection', {})
    gaps = [g for line in selected.get('lines', ()) if line['line'] == utterance.line
            for g in line.get('gaps', ()) if g.get('reason') == 'no_timed_candidate']
    if (len(gaps) != 1 or gaps[0]['text'] != suffix or gaps[0]['script_start'] != position
            or gaps[0]['script_end'] != position + 1):
        return None
    retained = [r for r in report.get('dialogue_retained_unaligned', ())
                if r['source'] == cut['path'] and r['text'] == suffix
                and utterance.line in r.get('nearby_script_lines', ())]
    rate = cut.get('source_fps')
    if (not rate or len(retained) != 1 or retained[0].get('source_seconds') != [point, point]
            or retained[0].get('selected_source_frames') != [round(cut['source_in_s'] * rate),
                                                              round(cut['source_out_s'] * rate)]):
        return None

    visible_end = min(clip_end, cut['source_in_s'] + cue['end_s'] - cut['record_start_s'])
    island = next(((a, b) for a, b in islands if a <= last.start and b >= last.end + .04), None)
    if not island or any(island[1] < a < point - 1 / fps for a, _ in islands):
        return None
    review = dict(line=utterance.line, source=cut['path'], text=suffix, status='review',
                  source_seconds=[last.start, last.end], anchor_text=last.text, position_basis='previous_timed_word',
                  raw_point_s=point, source_index=index, speech_island=list(island))
    if suffix in _FINAL_PARTICLES:
        if island[1] <= min(visible_end + 1e-6, last.end + .24) and _continuous_release(row.get('wav'), last.end):
            return review
        return None

    # Music can keep the island open. For a single nominal head require a
    # complete ASR clause, three timed neighbours, and independent corroboration.
    if ((index > 3 and index - 3 not in marks) or island[1] < min(visible_end, last.end + .30)
            or last.end - .08 < cut['source_in_s']
            or any(c.end <= c.start for c in tail)
            or any(not 0 <= b.start - a.end <= .12 for a, b in zip(tail, tail[1:]))):
        return None
    words, _ = _clause_words(context + suffix, 0, len(context + suffix), set(), 12)
    if [w.kind for w in words[-2:]] != ['relative', 'noun'] or words[-1].text != suffix:
        return None
    reading = _corroborated_reading(reference[-3:], utterance.line, row, entries, cached)
    if not reading:
        return None
    contrast = _syllable_contrast(row.get('wav'), last.end, visible_end, point, clip_end)
    return dict(review, corroboration=reading, contrast_db=contrast) if contrast else None


def collective_display(utterance, cues, line, reference, first, islands, report):
    """Collapse only unassigned zero-time echoes of an already anchored group response."""
    chars = utterance.characters
    if not reference or len(set(reference)) != 1 or len(chars) <= len(reference):
        return None
    from dialogue_selection import collective_reply
    if (not collective_reply(line, reference) or set(utterance.text) != set(reference)
            or ''.join(c['text'] for c in cues) != utterance.text):
        return None
    timed = [c for c in chars if c.end > c.start]
    extra = [c for c in chars if c.end == c.start]
    if (not extra or any(c.script_pos is not None for c in extra)
            or [c.script_pos for c in timed] != list(range(first, first + len(reference)))
            or any(b.index != a.index + 1 for a, b in zip(chars, chars[1:]))
            or not any(a < timed[0].end and b >= timed[-1].end for a, b in islands)):
        return None
    bounds = [timed[0].start, timed[-1].end]
    anchors = report.get('dialogue_selection', {}).get('anchored_responses', ())
    if not any(r.get('line') == utterance.line and r.get('path') == cues[0]['source']
               and r.get('recognized') == reference and r.get('source_seconds') == bounds
               and isinstance(r.get('previous_onset'), (int, float)) and r['previous_onset'] > bounds[0]
               for r in anchors):
        return None
    # Preserve the exact onset already chosen by the picture branch. No extra
    # preroll, time shifts, or replacement of the editorial speech sequence.
    merged = dict(cues[0], text=''.join(c.text for c in timed), end_s=cues[-1]['end_s'],
                  source_seconds=bounds, speech_end_frame=cues[-1]['speech_end_frame'])
    return merged, [c.index for c in extra]


def repeated_address(utterance, cues, row, transcript, islands, cut, report, previous_end, fps):
    """Keep both separately timed calls to the same person, including the unassigned one."""
    address = cues[0]['text']
    size = len(address)
    if (not 2 <= size <= 4 or not re.fullmatch(r'[\u3400-\u9fff]{1,2}(?:总|经理|老师|医生|先生|女士|主任|总监|总裁)', address)
            or not utterance.text.startswith(address) or size not in utterance.punctuation):
        return None
    idx = utterance.characters[0].index
    start = idx - size
    marks, letters = transcript
    if (start < 0 or not letters or idx + size > len(letters)
            or (start and start not in marks) or idx not in marks or idx + size not in marks
            or any(i in marks for i in range(start + 1, idx + size) if i != idx)):
        return None
    raw = ''.join(letters[start:idx])
    if (raw != ''.join(letters[idx:idx + size])
            or any(a != b and (not _pinyin(a) or _pinyin(a) != _pinyin(b)) for a, b in zip(raw, address))
            or any(r['line'] == utterance.line for r in row.get('local_dialogue_repairs', ()))):
        return None
    first, second = row['units'][start:idx], row['units'][idx:idx + size]
    if any(t[1] >= t[2] for t in first + second):
        return None
    a, b = first[0][1], first[-1][2]
    c, d = second[0][1], second[-1][2]
    if (cues[0]['source_seconds'] != [c,d] or not .12 <= c - b <= .65 or b - a > 1.2
            or any(not 0 <= y[1] - x[2] <= .12 for group in (first, second) for x,y in zip(group,group[1:]))
            or not any(abs(lo-a) <= .1 and abs(hi-b) <= .1 and hi < c for lo,hi in islands)
            or not any(abs(lo-c) <= .1 and abs(hi-d) <= .1 and lo > b for lo,hi in islands)):
        return None
    rate = cut.get('source_fps')
    if not rate or not cut['source_in_s'] <= a < b < cut['source_out_s']:
        return None
    frames = [round(cut[k] * rate) for k in ('source_in_s','source_out_s')]
    matches = [r for r in report.get('dialogue_retained_unaligned', ()) if r['source'] == cut['path']
               and r['text'] == raw and utterance.line in r.get('nearby_script_lines', ())
               and r.get('selected_source_frames') == frames]
    if len(matches) != 1 or matches[0].get('source_seconds') != [a,b]:
        return None
    record = round(cut['record_start_s'] * fps)
    onset = record + math.floor((a - cut['source_in_s']) * fps + 1e-6)
    stop = record + math.ceil((b - cut['source_in_s']) * fps - 1e-6)
    if onset / fps < previous_end or stop / fps > cues[0]['start_s']:
        return None
    return dict(cues[0], start_s=onset/fps, end_s=stop/fps, source_seconds=[a,b],
                speech_start_frame=onset, speech_end_frame=stop)


def split_verb_object(utterance, cues):
    """Locate a one-character verb separated from its object before another predicate."""
    text = utterance.text
    if len(cues) < 2 or len(text) != len(utterance.characters) or text != ''.join(c['text'] for c in cues):
        return None
    split = 0
    for j, (left, right) in enumerate(zip(cues, cues[1:])):
        split += len(left['text'])
        if (left['end_s'] != right['start_s'] or len(left['text']) < 3 or len(right['text']) < 2
                or any(i in utterance.punctuation or i in utterance.atomic_boundaries
                       for i in range(split - 1, split + 2))):
            continue
        chars = utterance.characters[split - 2:split + 2]
        if (any(c.start >= c.end or c.script_pos is None for c in chars)
                or left['source_seconds'][1] != chars[1].end or right['source_seconds'][0] != chars[2].start
                or any(y.index != x.index + 1 or y.script_pos != x.script_pos + 1
                       or abs(y.start - x.end) > 1e-6 for x,y in zip(chars,chars[1:]))):
            continue
        words,_ = _clause_words(text,0,len(text),set(),12)
        for lead, verb, obj, following in zip(words, words[1:], words[2:], words[3:]):
            if (obj.start == split and len(verb.text) == len(obj.text) == 1
                    and (verb.kind, obj.kind, following.kind) == ('verb','noun','verb')
                    and len(lead.text) >= 2 and lead.kind in ('idiom','adverb','auxiliary')):
                return j, split
    return None


def sung_phrase(utterance, speaker, reference, first, islands, gap_sec, max_chars):
    """Protect a split lyric modifier + noun, reusing the existing segmenter."""
    if not re.split(r'[(（]', speaker or '', 1)[0].strip().endswith(_SINGING):
        return None
    chars = utterance.characters
    text = ''.join(utterance.display_text)
    if (text != reference or len(chars) != len(text)
            or any(c.script_pos != first + i or c.index != chars[0].index + i or c.start >= c.end
                   or len(utterance.display_text[i]) != 1 for i, c in enumerate(chars))
            or any(a.end > b.start for a, b in zip(chars, chars[1:]))
            or any(0 < i < len(chars) and grade == 2 for i, grade in utterance.punctuation.items())
            or not any(a <= chars[0].start and b >= chars[-1].end for a, b in islands)):
        return None
    gaps = {i: b.start - a.end for i, (a, b) in enumerate(zip(chars, chars[1:]), 1)
            if b.start - a.end >= gap_sec - 1e-9}
    if len(gaps) < 2 or max(gaps.values()) > 1.2 or gaps.keys() & utterance.punctuation.keys():
        return None
    words, interiors = _clause_words(text, 0, len(text), set(), max_chars)
    # Hearings and corrected words can differ. Only use the final display
    # word boundaries, and never join a gap between independent phrases.
    if not interiors.intersection(gaps):
        return None
    for modifier, head, predicate in zip(words, words[1:], words[2:]):
        if (modifier.kind == 'relative' and head.kind == 'noun' and predicate.kind == 'verb'
                and head.start in gaps and gaps.keys() <= (interiors | {head.start})
                and max(gaps) < predicate.start and predicate.start in utterance.punctuation):
            protected = set(utterance.atomic_boundaries) | interiors | gaps.keys() | {modifier.start}
            marks = {i: grade for i, grade in utterance.punctuation.items() if i not in protected}
            marks[predicate.start] = 2
            return replace(utterance, atomic_boundaries=tuple(sorted(protected)), punctuation=marks)
    return None
