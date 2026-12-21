"""Typeset a matched screenplay against the retained word clock.

This module only sees selected speech. Nothing here is used as an ASR unit,
an edit point, a speaker turn, or evidence for a sound cue.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import re

from local_evidence import clean
from subtitle_quantities import quantities, repeated_call


_NUMBER = re.compile(
    r'(?<![0-9])(?:[+＋−－-][ \t]*)?(?:[￥¥$][ \t]*)?[0-9]+(?:[,，][0-9]{3})*'
    r'(?:[.．][0-9]+)*(?:[ \t]*[%％‰‱])?')
_VERSION = re.compile(r'[a-zA-Z]*[0-9]+(?:[.．][0-9]+)+(?:[a-zA-Z][a-zA-Z0-9]*)?')
_STOPS = frozenset('，,；;：:、。！？.!?…')
_MAX_OMITTED = 5


def _script(text):
    """One slot per alignment position. Punctuation has no speech time of its own."""
    letters, glyphs, marks, locked = [], [], {}, set()
    for q in quantities(text):
        locked.update(range(q.start + 1, q.end))
    numeric = {i for match in _NUMBER.finditer(text) for i in range(*match.span())}
    for match in _VERSION.finditer(text):
        start = len(clean(text[:match.start()]))
        locked.update(range(start + 1, start + len(clean(match[0]))))
    prefix = ''
    for index, char in enumerate(text):
        if clean(char):
            letters.append(char)
            glyphs.append(prefix + char)
            prefix = ''
        elif index in numeric and not char.isspace():
            if char in '+＋−－-￥¥$':
                prefix += char
            elif glyphs:
                glyphs[-1] += char
        elif char in _STOPS and letters:
            pos = len(letters)
            marks[pos] = min(marks.get(pos, 3), 2 if char in '。！？.!?…' else 3)
    return letters, glyphs, marks, locked


def _bind(letters, marks, positions, observed, unplaced):
    """Bind small omissions to a real neighbouring word *within this clause*.

    Split a line across takes just once. Never expand across a whole missing
    clause, or use a single isolated match to supply a longer utterance.
    """
    assigned = defaultdict(list)
    start = 0
    for stop in sorted({*marks, len(letters)}):
        anchors = [p for p in range(start, stop) if p in positions]
        if (len(anchors) == 1 and stop - start > 2 and
                observed[anchors[0]].lower() != letters[anchors[0]].lower()):
            anchors = []  # A lone substitution cannot substantiate a missing clause.
        cursor = start
        for pos in [*anchors, stop]:
            if cursor < pos:
                n = pos - cursor
                # Some ASR letters have zero duration but already belong to a
                # spoken word. Keep them without creating another onset.
                present = all(p in observed for p in range(cursor, pos))
                short = (n <= _MAX_OMITTED and len(anchors) >= 2 and
                         len(anchors) * 3 >= stop - start)
                if anchors and (present or short):
                    owner, word = positions[cursor - 1 if cursor > start else pos]
                    assigned[owner].extend((p, word) for p in range(cursor, pos))
                else:
                    unplaced.append((cursor, pos))
            if pos < stop:
                owner, word = positions[pos]
                assigned[owner].append((pos, word))
            cursor = pos + 1
        start = stop
    return assigned


def _typeset(utterance, bound, letters, glyphs, marks, locked, offset):
    # Extra speech and its duration stay with the surrounding timed phrase.
    # Omitted letters share an observed interval, never an interpolated time.
    words = utterance.characters
    anchors = sorted({i for _, i in bound})
    spans = {}
    previous = 0
    for j, i in enumerate(anchors):
        end = anchors[j + 1] if j + 1 < len(anchors) else len(words)
        covered = words[previous:end]
        spans[i] = min(c.start for c in covered), max(c.end for c in covered)
        previous = end
    chars, display, breaks, ties = [], [], {}, []
    for k, (pos, i) in enumerate(bound):
        a, b = spans[i]
        if k:
            prior = bound[k - 1][0]
            if prior + 1 in marks or pos != prior + 1:
                breaks[k] = marks.get(prior + 1, 2)
            if (pos in locked and pos == prior + 1) or a < chars[-1].end - 1e-6:
                ties.append(k)
        chars.append(replace(words[i], text=letters[pos], script_pos=offset + pos, start=a, end=b))
        display.append(glyphs[pos])
    return replace(utterance, characters=tuple(chars), display_text=tuple(display),
                   punctuation=breaks, atomic_boundaries=tuple(ties), script_layout=True)


def display_entries(entries, lines, script, report):
    """Use the original screenplay, without rewriting any retained speech evidence."""
    evidence = report['subtitle_evidence']
    result = list(entries)
    grouped = defaultdict(list)
    for i, (u, _, cut, _, _) in enumerate(entries):
        if cut.get('has_audio', True):
            grouped[u.line].append(i)
    for number, indices in grouped.items():
        original = lines[number - 1]['text']
        offset = script[number - 1][0]
        letters, glyphs, marks, locked = _script(original)
        if not letters or repeated_call(''.join(letters)):
            continue
        positioned = [(c.script_pos - offset, (i, j)) for i in indices
                      for j, c in enumerate(entries[i][0].characters)
                      if c.script_pos is not None and c.end > c.start]
        positions = dict(positioned)
        if (not positions or len(positions) != len(positioned) or sorted(positions) != list(positions)
                or min(positions) < 0 or max(positions) >= len(letters)):
            continue
        missing = []
        observed = {c.script_pos - offset: c.text for i in indices for c in entries[i][0].characters
                    if c.script_pos is not None}
        bindings = _bind(letters, marks, positions, observed, missing)
        for a, b in missing:
            text = ''.join(glyphs[a:b])
            if (not any(r['line'] == number and r.get('text') == text for r in evidence['unplaced'])
                    and not any(msg.startswith(f'第{number}句“{clean(text)}”缺少可定位') for msg in report['warnings'])):
                evidence['unplaced'].append(dict(line=number, text=text, reason='no_clause_anchor'))
        for i, bound in bindings.items():
            u, window, cut, islands, cues = entries[i]
            display = _typeset(u, bound, letters, glyphs, marks, locked, offset)
            result[i] = display, window, cut, islands, cues
            before, after = ''.join(u.display_text), ''.join(display.display_text)
            if before != after:
                evidence.setdefault('script_display', []).append(dict(
                    line=number, source=cut['path'], source_seconds=[u.start, u.end],
                    spoken_text=before, subtitle_text=after, status='review'))
                _record_differences(evidence, u, display, cut['path'], before, after, complete=not missing)
        # A short gap restored inside a spoken clause is still auditable, but
        # "no subtitle generated" would now be a misleading review marker.
        for gap in report['speech_evidence']['lines'][number - 1].get('gaps', ()):
            a, b = gap['script_start'] - offset, gap['script_end'] - offset
            if any(left < b and right > a for left, right in missing):
                continue
            warning = f"第{number}句“{gap['text']}”缺少可定位的源声证据，未生成这部分字幕"
            if warning in report['warnings']:
                report['warnings'].remove(warning)
                if any(r['line'] == number and gap['text'] in clean(r['script_text'])
                       for r in evidence['script_differences']):
                    continue
                evidence['script_differences'].append(dict(
                    line=number, code='SCRIPT_DIFF', status='review', asr_text='',
                    script_text=gap['text'], subtitle_text=gap['text'], reason='句内漏字按剧本补全'))
    return _join_continuations(result, script)


def _join_continuations(entries, script):
    """Reunite adjacent pieces separated only by omitted script letters."""
    result = []
    for u, window, cut, islands, speech in entries:
        if result and u.script_layout:
            prev, earlier, prior_cut, _, old = result[-1]
            if (prev.script_layout and prev.line == u.line and prior_cut is cut
                    and not prev.ending_release and 0 <= u.start - prev.end <= .24 + 1e-6
                    and prev.characters[-1].index + 1 == u.characters[0].index
                    and prev.characters[-1].script_pos + 1 == u.characters[0].script_pos
                    and u.characters[0].script_pos not in script[u.line - 1][1]):
                n = len(prev.characters)
                u = replace(u, characters=prev.characters + u.characters,
                            display_text=prev.display_text + u.display_text,
                            punctuation={**prev.punctuation, **{k+n:v for k,v in u.punctuation.items()}},
                            atomic_boundaries=prev.atomic_boundaries + tuple(k+n for k in u.atomic_boundaries))
                window, speech = (earlier[0], window[1]), old + speech
                result.pop()
        result.append((u, window, cut, islands, speech))
    return result


def _record_differences(evidence, u, display, source, before, after, *, complete):
    """Retain both sides of a review, including signs stripped by alignment."""
    reviewed = False
    for item in evidence['script_differences']:
        if (item['line'] != u.line or item.get('source') != source or
                not u.start <= item['source_seconds'][0] <= u.end):
            continue
        expected = item['script_text']
        if not expected:
            continue
        reviewed = True
        # Bind signs and decimals to this occurrence, never a different number
        # elsewhere in the same source. The aligner omits their punctuation.
        a, b = item['source_seconds']
        token_ids = {c.index for c in u.characters if c.start < b and c.end > a}
        matched = ''.join(glyph for c, glyph in zip(display.characters, display.display_text)
                          if c.index in token_ids)
        if matched and (clean(matched) == clean(expected) or
                        (complete and matched == after and item.get('asr_text') == before and
                         item.get('asr_start') == 0 and item.get('asr_end') == len(u.characters))):
            expected = item['script_text'] = matched
        if expected in after:
            item['subtitle_text'] = expected
        elif item.get('asr_text') == before:
            item['subtitle_text'] = after
    if not reviewed and not any(r['line'] == u.line and r['source'] == source for r in evidence['untimed']):
        evidence['script_differences'].append(dict(
            line=u.line, source=source, source_seconds=[u.start, u.end], code='SCRIPT_DIFF',
            status='review', script_text=after, asr_text=before, subtitle_text=after,
            reason='已按剧本显示，保留所选原声供复核'))


def reading_margins(entries, display, fps, minimum):
    """Recover one or two frames lost to rounding without moving speech.

    Use unoccupied frames inside this cut first. Only a shared boundary
    within this same utterance may borrow from a longer neighbouring cue.
    """
    rows = [(cue, cut, i) for i, ((_, _, cut, _, _), group) in enumerate(zip(entries, display, strict=True))
            for cue in group]
    for index, (cue, cut, owner) in enumerate(rows):
        start, end = (round(cue[key] * fps) for key in ('start_s', 'end_s'))
        need = minimum - (end - start)
        if not 0 < need <= 2:
            continue
        first = round(cut['record_start_s'] * fps)
        limit = first + cut['record_length_frames']
        left = rows[index - 1][0] if index else None
        right = rows[index + 1][0] if index + 1 < len(rows) else None
        if left:
            first = max(first, round(left['end_s'] * fps))
        if right:
            limit = min(limit, round(right['start_s'] * fps))
        end += min(need, max(0, limit - end))
        start -= min(minimum - (end - start), max(0, start - max(first, cue['speech_start_frame'] - 5)))
        need = minimum - (end - start)
        if need and left and rows[index - 1][2] == owner and (
                start - round(left['start_s'] * fps) >= minimum + need and
                start - need >= max(cue['speech_start_frame'], left['speech_end_frame']) - 2):
            start -= need
            left['end_s'] = start / fps
        elif need and right and rows[index + 1][2] == owner and (
                round(right['end_s'] * fps) - end >= minimum + need and
                end + need <= right['speech_start_frame'] + 2):
            end += need
            right['start_s'] = end / fps
        cue.update(start_s=start / fps, end_s=end / fps)


def defer_wording(entries, display, evidence):
    """Stage changed text in the same transaction as the other display edits.

    Before finalization the editor must still see the exact selected wording.
    The existing bridge translator moves both sides of each patch together.
    """
    pending = evidence.get('display_corrections', {})
    changes, provisional = [], []
    offset = 0
    for (*_, speech), group in zip(entries, display, strict=True):
        local = [edit for edit in pending.get('changes', ()) if offset <= edit['index'] < offset + len(group)]
        if ''.join(c['text'] for c in speech) == ''.join(c['text'] for c in group):
            changes.extend(dict(edit, index=edit['index'] - offset + len(provisional)) for edit in local)
            provisional.extend(group)
        else:
            after = list(group)
            for edit in reversed(local):
                i = edit['index'] - offset
                after[i:i + len(edit['before'])] = edit['after']
            changes.append(dict(index=len(provisional), kind='script_wording',
                                before=deepcopy(speech), after=after))
            provisional.extend(speech)
        offset += len(group)
    if changes:
        evidence['display_corrections'] = dict(pending, status='pending', original_count=len(provisional),
                                               changes=changes)
    return provisional
