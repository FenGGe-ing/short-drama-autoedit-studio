"""Episode-local speech evidence for new edits.

The screenplay remains the alignment coordinate system. Only the selected
recording supplies dialogue for editorial decisions. No changes to ASR units,
neighbouring episodes, or subtitles imported from a user timeline.
"""

from collections import defaultdict
from difflib import SequenceMatcher
from itertools import groupby
import math
import re

from local_evidence import clean
from subtitle_quantities import meaning_changed, project_quantities, quantities, repeated_call


def script_rows(lines, report):
    """Recover the original punctuation and offsets on the second, cut-bounded pass."""
    records = report.get('speech_evidence', {}).get('lines', ())
    if len(records) != len(lines) or any(
            line['text'] != record['editorial_text'] for line, record in zip(lines, records)):
        return lines
    return [dict(line, text=record['script_text']) for line, record in zip(lines, records)]


def _publish(lines, records, texts):
    # planner.get_dialogue creates an episode-local list. Replace its elements,
    # never edit a shared screenplay dict or the immutable batch parse.
    for index, (record, actual) in enumerate(zip(records, texts, strict=True)):
        original = record['script_text']
        if (actual and clean(actual) == clean(original)
                and [q.text for q in quantities(actual)] == [q.text for q in quantities(original)]):
            text = original  # Keep the script's pauses, questions and emotional punctuation.
        else:
            text = actual
            ending = re.search(r'(?:[？！?!…]+|\.{3,})$', original)
            if actual and ending and not meaning_changed(actual, original) and clean(actual).endswith(clean(original)[-2:]):
                text += ending[0]
        record.update(spoken_text=actual, editorial_text=text)
        lines[index] = dict(lines[index], text=text)


_TITLE = re.compile(r'[\u3400-\u9fff](?:总|经理|老师|医生|先生|女士|主任|总监|总裁)')


def _reviewed_phonetics(diff, chars, target, names, speaker, heard, spelling):
    """Narrow spelling aid for timed names, sung lines and fragmented four-character terms.

    Keep the complete disagreement for review. Do not add syllables, rewrite
    another character's attested name, or resolve a change of fact this way.
    """
    from subtitle_language.script_spelling import _pinyin
    a, b = diff['asr_start'], diff['asr_end']
    raw, expected = diff['asr_text'], diff['script_text']
    if (not raw or len(expected) != len(raw) or len(heard) != len(target)
            or target[a:b] != expected.lower() or meaning_changed(raw, expected)):
        return
    if len(raw) == 1:
        if raw in '他她它' and expected in '他她它' and chars[a].start < chars[a].end:
            return '同音代词'
        return
    if raw in names or raw in spelling.text:
        return
    span = chars[a:b]
    if any(y.index != x.index+1 or y.start < x.end-1e-6 for x,y in zip(span,span[1:])):
        return
    sounds = tuple(map(_pinyin, raw))
    wanted = tuple(map(_pinyin, expected))
    matches = sum(x==y for x,y in zip(sounds,wanted))
    timed = all(c.start < c.end for c in span)
    if (len(raw)==4 and matches==3 and len(re.findall('[A-Za-z]', raw))==1
            and all(c.start < c.end or c.text.isascii() for c in span)
            and all(y.start-x.end <= .24 for x,y in zip(span,span[1:]))):
        from cut_decisions import word_stops
        if word_stops(expected)=={4} and len(word_stops(raw))>=3:
            return '成词读音与局部字母混识'
    if not timed or any(c.script_pos is None for c in span):
        return
    if (len(raw)==2 and len(heard)==2 and raw[0]=='小' and expected[0]==expected[1]
            and sounds[1]==wanted[1] and any(s.endswith(expected[1]) for s in names)):
        return '同一人物的称呼异读'
    if len(raw) >= 3 and sounds[:-1]==wanted[:-1] and raw[-1] in '呀啊咯喽哟呦' and expected[-1] in '呀啊咯喽哟呦':
        return '同音词与语气尾字'
    similarity = [SequenceMatcher(None, x,y).ratio() for x,y in zip(sounds,wanted)]
    if (re.split('[（(]',speaker)[0].endswith(('歌声','歌词','演唱','合唱','哼唱','独唱'))
            and len(heard)>=10 and 3*sum(x==y for x,y in zip(heard,target)) >= 2*len(heard)
            and all(c.end>c.start and c.script_pos is not None for c in chars)
            and min(similarity)>=.4 and sum(similarity)/len(similarity)>=.55
            and not meaning_changed(heard,target)):
        return '连续歌声与剧本歌词近音'
    if any(y.start-x.end > .24 for x,y in zip(span,span[1:])):
        return
    if (len(raw)==2 and sounds[0]==wanted[0] and raw[1] in '啊呀哎'
            and target[b:].startswith(('学长','学姐','老师','先生','小姐','哥哥','姐姐'))
            and len([s for s in names if s.endswith(expected)])==1):
        return '有称谓支持的角色简称'
    if (len(raw)>=3 and expected in names and matches and min(similarity)>=2/3
            and a>=2 and b+2<=len(heard) and heard[a-2:a]==target[a-2:a] and heard[b:b+2]==target[b:b+2]):
        score = sum(similarity)
        if not any(sum(SequenceMatcher(None,x,_pinyin(y)).ratio() for x,y in zip(sounds,name))>=score
                   for name in names if name != expected and len(name)==len(expected)):
            return '前后对白与唯一近音角色名'


def protect_spelling(heard, corrected, chars, script, spelling, names, target, speaker):
    """A homophone does not establish a different polarity, direction or quantity."""
    text = corrected['text']
    if text != heard and meaning_changed(heard, text):
        corrected['differences'].append(dict(code='SCRIPT_DIFF', asr_start=0, asr_end=len(heard),
                                             asr_text=heard, script_text=text, reason='否定、方向或数量读法待复核'))
        return heard
    if not corrected['differences']:
        return text
    from subtitle_language.script_spelling import _same_spelling_sound

    # A title can follow a spoken particle not present in the screenplay.
    # Match the actual word positions, not an entire SequenceMatcher opcode.
    out = list(text)
    for diff in corrected['differences']:
        reason = _reviewed_phonetics(diff, chars, target, names, speaker, heard, spelling)
        if reason:
            out[diff['asr_start']:diff['asr_end']] = diff['script_text']
            diff['reason'] = reason + '，保留识别对照待复核'
    for i, c in enumerate(chars[:-1]):
        p = c.script_pos
        if p is None or p+1 >= len(script) or chars[i+1].script_pos != p+1:
            continue
        actual, expected = heard[i:i+2], script[p:p+2]
        if (actual == expected or not (expected[0] == expected[1] and any(s.endswith(expected[0]) for s in names)
                or _TITLE.fullmatch(expected) and any(s.startswith(expected[0]) for s in names))
                or actual in spelling.text or actual in names or not _same_spelling_sound(actual, expected)
                or spelling.has_competing_spelling(expected, 0, 2) or meaning_changed(actual, expected)
                or chars[i+1].index != c.index+1 or not c.start < c.end <= chars[i+1].start < chars[i+1].end
                or chars[i+1].start - c.end > .24):
            continue
        out[i:i+2] = expected
    return ''.join(out)


def spoken_projection(chars, differences, atomic, readings, original, first, start, end, key, evidence):
    # Trusted spellings were already applied to chars. A residual difference is
    # a review, not permission to project other words onto a timed performance.
    display = [c.text for c in chars]
    blocked = set(atomic)
    numbers = project_quantities(chars, display, blocked, readings, original, first, start, end)
    evidence.setdefault('quantities', []).extend({**key, **item} for item in numbers)
    for diff in differences:
        lo, hi = diff['asr_start'], diff['asr_end']
        selected = chars[lo:hi]
        if selected:
            diff['subtitle_text'] = ''.join(display[lo:hi])
        diff['status'] = 'review'
        quantity = next((q for q in numbers if q['raw'] == diff['asr_text']
                         and q.get('source_seconds') == diff['source_seconds']), None)
        if quantity and quantity['script']:
            diff['script_text'] = quantity['script']
        if quantity and quantity['status'] == 'verified' and quantity['text'] == diff.get('subtitle_text'):
            diff['status'] = 'equivalent_quantity'
        elif meaning_changed(diff['asr_text'], diff['script_text']):
            diff['reason'] = '否定、方向或数量与剧本不一致，保留实录待复核'
            if not diff['script_text'] and selected:
                # A purely additive discrepancy is normally hidden by the
                # review UI. A spoken negation needs both sides of the clause.
                diff.update(extra_text=diff['asr_text'], script_text=clean(original)[start-first:end-first],
                            asr_text=''.join(c.text for c in chars), subtitle_text=''.join(display),
                            asr_start=0, asr_end=len(chars))
    for q in numbers:
        # Signs and decimal separators do not exist in the cleaned character
        # comparison. Surface these conflicts to the existing review marker path.
        if (q['status'] != 'review' or not q.get('source_seconds') or not q['script']
                or any(d['source_seconds'][0] <= q['source_seconds'][1] and
                       d['source_seconds'][1] >= q['source_seconds'][0] for d in differences)):
            continue
        differences.append(dict(code='SCRIPT_DIFF', script_text=q['script'], asr_text=q['raw'],
                                subtitle_text=q['text'], source_seconds=q['source_seconds'],
                                status='review', reason='数值、单位或有效时码待复核'))
    return tuple(display), tuple(sorted(blocked))


def _indexes(group):
    row = group['row']
    for pos in range(group['script_start'], group['script_end']):
        idx = row['map'].get(pos, row.get('untimed', {}).get(pos))
        if idx is not None:
            yield idx


def _guard_edges(groups, readings, marks):
    """Protect only unclaimed, contiguous parts of a quantity or leading negation."""
    claimed = set(i for g in groups for i in _indexes(g))
    row = groups[0]['row']
    units = row['units']
    for g in groups:
        indexes = list(_indexes(g))
        if not indexes:
            continue
        left, right = min(indexes), max(indexes)+1
        lo, hi = left, right
        for q in readings:
            if q.start < right and left < q.end:
                lo, hi = min(lo, q.start), max(hi, q.end)
        # A prefix at the start of an ASR clause must not be lost to global
        # alignment, e.g. "不同意..." matched to "同意...".
        for size in (2, 1):
            begin = lo-size
            if (begin >= 0 and (begin == 0 or begin in marks)
                    and ''.join(u[0] for u in units[begin:lo]) in ('不', '没', '别', '未', '没有', '不是', '不要')
                    and not any(i in marks for i in range(begin+1, lo+1))):
                lo = begin
                break
        extra = [*range(lo, left), *range(right, hi)]
        if not extra or claimed.intersection(extra) or len(extra) > 12:
            continue
        if any(not 0 <= units[i][1] < units[i][2] <= row['duration'] + 1e-6 for i in extra):
            continue
        boundaries = [*range(lo+1, left+1), *range(right, hi)]
        if any(i in marks or not -1e-6 <= units[i][1]-units[i-1][2] <= .24+1e-6 for i in boundaries):
            continue
        a, b = min(g['a'], units[lo][1]), max(g['b'], units[hi-1][2])
        if any(other is not g and a < other['b']-1e-6 and b > other['a']+1e-6 for other in groups):
            continue
        g.update(a=a, b=b, speech_extra_indices=extra)
        claimed.update(extra)


def _assign_groups(span, utterance):
    """Attach heard words to their original groups. Never shift script coordinates."""
    positions = [c.script_pos for c in utterance.characters]
    follow = None
    for i in range(len(positions)-1, -1, -1):
        if positions[i] is not None:
            follow = positions[i]
        elif follow is not None:
            positions[i] = follow
    for group in span:
        indices = [i for i, pos in enumerate(positions)
                   if (group['script_start'] <= pos < group['script_end'] if pos is not None
                       else group is span[-1])]
        group['text'] = ''.join(utterance.display_text[i] for i in indices)
        # Display digits, decimals and confirmed extra words need not have a
        # 1:1 script position. These are true source indices for prosody users.
        group['speech_tokens'] = [
            dict(index=c.index, script_position=c.script_pos, text=c.text, source_seconds=[c.start, c.end])
            for i in indices if (c := utterance.characters[i]).end > c.start]


def _initial_address(row, parts, utterance, transcript, job):
    """Provide the visual stage with calls bracketed by two selected passages.

    Only the interval between neighbouring selected words is guaranteed at
    this stage. The physical-cut pass independently checks the retained range.
    """
    match = _TITLE.match(utterance.text)
    if not match:
        return None
    size = len(match[0])
    chars = utterance.characters[:size]
    index = chars[0].index
    _, letters = transcript
    if index < size or not letters or letters[index-size:index] != letters[index:index+size]:
        return None
    previous = next((g for g in reversed(parts) if g['line'] != utterance.line
                     and g['b'] <= row['units'][index-size][1]), None)
    if not previous:
        return None
    from cut_decisions import describe_retained_speech
    from subtitle_language.display_corrections import repeated_address
    from subtitle_timeline import _source_islands

    rate = row['fps']
    lo, hi = math.floor(previous['a']*rate), math.ceil(utterance.end*rate)
    retained = {}
    describe_retained_speech([dict(row=row, sub=parts, lo=lo, hi=hi)], retained)
    clip = dict(path=row['path'], source_fps=rate, source_in_s=float(lo/rate),
                source_out_s=float(hi/rate), record_start_s=0.)
    cue = dict(text=match[0], source_seconds=[chars[0].start, chars[-1].end],
               start_s=chars[0].start-clip['source_in_s'])
    return repeated_address(utterance, [cue], row, transcript, _source_islands(row, 25, job),
                            clip, retained, previous['b']-clip['source_in_s'], 25)


def _record_span(record, row, utterance):
    chars = utterance.characters
    record['spans'].append(dict(
        source=row['path'], source_seconds=[utterance.start, utterance.end],
        raw=''.join(row['units'][c.index][0] for c in chars),
        aligned=''.join(c.text for c in chars if c.script_pos is not None and c.end > c.start),
        text=''.join(utterance.display_text),
        # source word index, original global script position (nullable), observed start/end
        words=[[c.index, c.script_pos, *row['units'][c.index][1:3]] for c in chars]))


def prosody_segments(group):
    """Return coverage denominator and actual timed segments for dialogue_prosody.

    Acoustic users must not index a corrected string by original script offset.
    An extra word has a source time but no script position (-1). Group letters
    on the same acoustic token exactly once for pause and energy measurements.
    """
    by_time = {}
    count = group['script_end'] - group['script_start']
    for token in group['speech_tokens']:
        position = token['script_position']
        if position is None:
            count += 1
        a,b = token['source_seconds']
        segment = by_time.setdefault((a,b), dict(start=a, end=b, text='', chars=0,
                                               script_index=position if position is not None else -1))
        segment['text'] += token['text']
        segment['chars'] += 1
    return count, [by_time[key] for key in sorted(by_time)]


def prepare_dialogue(lines, originals, groups, report, job):
    """Project selected speech before visual intake. Revalidate against physical cuts later."""
    from cut_decisions import word_stops
    from subtitle_language.script_spelling import SpellingReference
    from subtitle_timeline import _new_evidence, _script_lines, _source_islands, _source_transcription, _utterances
    from subtitle_width import screenplay_terms

    references = [clean(line['text']) for line in originals]
    vocabulary = screenplay_terms(job or {}, originals, references, word_stops)
    terms = tuple(vocabulary)
    names = {s for s, kind in vocabulary.items() if kind == 'character' and 2 <= len(s) <= 4}
    script = _script_lines(originals)
    script_text = ''.join(references)
    spelling = SpellingReference.from_lines(line['text'] for line in originals)
    # Punctuation-only screenplay rows are omitted by dialogue_selection.
    # Retain their source row numbers so the next utterance keeps its own gaps.
    selected_lines = {item['line']: item for item in report['dialogue_selection']['lines']}
    records = [dict(line=i, script_text=line['text'], gaps=selected_lines.get(i, {}).get('gaps', []), spans=[])
               for i, line in enumerate(originals, 1)]
    report['speech_evidence'] = dict(version=1, lines=records, events=[], stage='selected')
    by_source = defaultdict(list)
    for g in groups:
        by_source[g['row']['path']].append(g)
    readings = {}
    transcripts = {}
    for path, selected in by_source.items():
        transcript = _source_transcription(selected[0]['row'], readings=readings)
        transcripts[path] = transcript
        _guard_edges(selected, readings[path], transcript[0])

    preview = _new_evidence()
    for path, parts in groupby(groups, key=lambda g: g['row']['path']):
        parts = list(parts)
        row = parts[0]['row']
        # Use the same voice evidence as the cut-bounded pass for selected
        # zero-time endings. No provisional model or realignment.
        needs_voice = any(g['script_end'] - 1 in row.get('untimed', {}) for g in parts)
        islands = _source_islands(row, 25, job) if needs_voice else ()
        cut = dict(source_in_s=0., source_out_s=row['duration'], record_length_frames=math.ceil(row['duration']*25))
        utterances = _utterances(dict(row=row, sub=parts), cut, originals, script, terms,
                                 (transcripts[path], islands), None, (), preview, 25, script_text, spelling,
                                 readings=readings[path], names=names)
        for g in parts:
            g['text'] = ''
            g['speech_tokens'] = []
        for u in utterances:
            anchors = [c.script_pos for c in u.characters if c.script_pos is not None]
            if not anchors:
                continue
            span = [g for g in parts if g['line'] == u.line and
                    g['script_start'] <= max(anchors) and g['script_end'] > min(anchors)]
            _assign_groups(span, u)
            call = _initial_address(row, parts, u, transcripts[path], job)
            if call:
                head = span[0]
                head.update(text=call['text']+head['text'], a=call['source_seconds'][0])
                begin = u.characters[0].index-len(call['text'])
                head['speech_tokens'][:0] = [
                    dict(index=i, script_position=None, text=c, source_seconds=list(row['units'][i][1:3]))
                    for i,c in enumerate(call['text'], begin)]
                report['speech_evidence']['events'].append(dict(kind='repeated_address', status='selected',
                    line=u.line, source=path, text=call['text'], source_seconds=call['source_seconds']))
            _record_span(records[u.line-1], row, u)
    texts = [''] * len(records)
    for g in groups:
        texts[g['line']-1] += g['text']
    _publish(lines, records, texts)


def _review_window(path, a, b, rows, sections, cached):
    """A bounded candidate interval only. A change of shot is not proof of a word."""
    if not (.04 <= b-a <= 5 and path in cached and any(c['path'] == path
            and c['source_in_s'] <= a and b <= c['source_out_s'] for _, c in sections)):
        return None
    row = rows[path]
    cuts = (row.get('picture_evidence') or {}).get('cuts', ())
    frames = [cut.get('frame') if isinstance(cut, dict) else cut for cut in cuts]
    islands = cached[path][2]
    return dict(source=row['path'], window_seconds=[a, b],
                raw=''.join(u[0] for u in row['units'] if a <= u[1] <= u[2] < b),
                voice_windows=[[max(lo, a), min(hi, b)] for lo, hi in islands if lo < b and hi > a],
                shot_frames=[f for f in frames if isinstance(f, int) and a*row['fps'] <= f <= b*row['fps']])


def _nearby_window(index, records, rows, sections, cached):
    left, right = records[index-1]['spans'], records[index+1]['spans']
    if left and right and left[-1]['source'] == right[0]['source']:
        return _review_window(left[-1]['source'], left[-1]['source_seconds'][1], right[0]['source_seconds'][0],
                              rows, sections, cached)


def _unassigned(item, records, rows, sections, cached):
    raw, path = item['text'], item['source']
    a, b = item['source_seconds']
    dense = len(raw) >= 3 and repeated_call(raw) and b-a < .06*len(raw)
    event = dict(kind='dense_repeat' if dense else 'unassigned', status='review', raw=raw,
                 source=path, raw_seconds=[a,b], nearby_lines=item['nearby_script_lines'])
    spans = [(r['line'], *s['source_seconds']) for r in records for s in r['spans'] if s['source']==path]
    left = max(((end,n) for n,start,end in spans if end <= a), default=None)
    right = min(((start,n) for n,start,end in spans if start >= b), default=None)
    if left and right:
        candidate = _review_window(path, left[0], right[0], rows, sections, cached)
        if candidate:
            event.update(candidate=candidate, nearby_lines=[left[1], right[1]])
    return event


def finish_dialogue(lines, entries, cues, report, sections, cached):
    """Publish only retained speech, leaving unresolved text out of beats and hit points."""
    state = report['speech_evidence']
    records = state['lines']
    rows = {run['row']['path']:run['row'] for run, _ in sections}
    for record in records:
        record['spans'] = []
    for utterance, _, cut, _, _ in entries:
        _record_span(records[utterance.line-1], rows[cut['path']], utterance)
    evidence = report['subtitle_evidence']
    reviews = {item['line'] for field in ('quantities', 'script_differences', 'take_differences', 'dense_repeats',
                'timing_reviews', 'untimed', 'unplaced', 'realignment') for item in evidence.get(field, ())
               if item.get('status', 'review') not in ('verified', 'equivalent_quantity', 'realigned')}
    reviews.update(item['line'] for item in report['dialogue_selection'].get('alternate_readings', ())
                   if item.get('choice') == 'review')
    texts = [''] * len(records)
    for cue in cues:
        texts[cue['line']-1] += cue['text']
    events = []
    for run, cut in sections:
        for group in run['sub']:
            # Once retained, pass the same confirmed evidence to angle matching.
            for tail in evidence['realignment']:
                if (tail.get('position_basis') == 'previous_timed_word'
                        and tail['line'] == group['line'] and tail['source'] == cut['path']
                        and group.get('text', '').endswith(tail['anchor_text'])
                        and abs(group['b']-tail['source_seconds'][1]) < 1e-6):
                    group['text'] += tail['text']
    for i, record in enumerate(records):
        if not record['spans']:
            record['confidence'] = 'unplaced'
            event = dict(line=i+1, kind='missing_line', status='review', script=record['script_text'])
            if (0 < i < len(lines)-1 and lines[i-1].get('scene') == lines[i].get('scene') == lines[i+1].get('scene')
                    and (candidate := _nearby_window(i, records, rows, sections, cached))):
                event['candidate'] = candidate
            events.append(event)
        elif record['gaps'] or i+1 in reviews:
            record['confidence'] = 'review'
        else:
            record['confidence'] = 'aligned'
    calls = evidence.get('confirmed_calls', ())
    for call in calls:
        events.append(dict(kind='repeated_address', status='confirmed', **call))
    for call in evidence.get('collective_replies', ()):
        events.append(dict(kind='collective_reply', status='review', **call))
    for cluster in evidence.get('dense_repeats', ()):
        events.append(dict(kind='dense_repeat', status='review', **cluster))
    for item in report.get('dialogue_retained_unaligned', ()):
        raw = item['text']
        a, b = item['source_seconds']
        if any(r['source']==item['source'] and r['raw']==raw and r['source_seconds']==[a,b] for r in calls):
            continue
        events.append(_unassigned(item, records, rows, sections, cached))
    for item in report['dialogue_selection'].get('anchored_responses', ()):
        events.append(dict(kind='anchored_response', line=item['line'], source=item['path'],
                           source_seconds=item['source_seconds'], raw=item['recognized'], basis=item['kind']))
    state.update(stage='retained', events=events, cues=cues)
    _publish(lines, records, texts)
