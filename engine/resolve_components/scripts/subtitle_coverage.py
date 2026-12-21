"""Deterministic dialogue-to-subtitle coverage audit. Full evidence stays on disk."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dialogue_evidence import (DIALOGUE_ROLES, NON_DIALOGUE_ROLES, current_script, digest,
                              key, native_tokens, normalized, number, read, sha, uncertain)

EPS = 1e-7

def interval(row):
    a, b = row.get('source_start_seconds'), row.get('source_end_seconds')
    return (a, b) if number(a) and number(b) and 0 <= a < b else None

def covers(first, last, ranges):
    cursor = first
    for start, end in sorted(ranges):
        if start > cursor + EPS:
            break
        cursor = max(cursor, end)
    return cursor + EPS >= last

def overlaps(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > EPS

def _inspect(plan, required):
    issues, expected = [], []
    def issue(code, message, at=0, **extra):
        issues.append({'code': code, 'message': message, 'at': max(0, int(at)) if number(at) else 0, **extra})
    required = bool(plan.get('script_title') or plan.get('subtitle_evidence_path')) if required is None else required
    if not required:
        return {'status': 'not_required', 'issues': [], 'expected_speech_count': 0}
    audio_rows = plan.get('audio', [])
    if (isinstance(audio_rows, list) and audio_rows and not plan.get('subtitles') and
        all(isinstance(r, dict) and r.get('role') in NON_DIALOGUE_ROLES for r in audio_rows)):
        return {'status': 'verified', 'issues': [], 'expected_speech_count': 0, 'subtitle_count': 0,
                'checked_source_count': 0, 'meaning': 'Only explicitly classified music/sfx/tail audio is selected; no dialogue subtitle index is needed.'}
    if not plan.get('subtitle_evidence_path'):
        issue('subtitle_evidence_missing', 'Independent dialogue evidence is required; subtitle text cannot establish its own completeness')
        return {'status': 'pending', 'issues': issues}
    evidence = read(plan['subtitle_evidence_path'])
    if not isinstance(evidence, dict) or evidence.get('schema_version') != 1:
        issue('subtitle_evidence_schema', 'Supported independent dialogue evidence schema_version=1 is required')
        return {'status': 'pending', 'issues': issues}
    transcript = evidence.get('transcription', {})
    if sha(transcript['path']) != transcript.get('sha256'):
        issue('subtitle_transcription_changed', 'Original native transcript changed; regenerate the affected evidence revision')
        return {'status': 'pending', 'issues': issues}
    raw = read(transcript['path'])
    records = {}
    for record in raw.get('files', []):
        identity = key(record['path'])
        if identity in records:
            issue('subtitle_transcription_duplicate_source', 'Raw transcription has duplicate source records', path=record['path'])
        records[identity] = record
    bound_script = evidence.get('script')
    script = current_script(plan)
    if script or bound_script:
        if not script or not isinstance(bound_script, dict) or key(script) != key(bound_script.get('path', '')) or sha(script) != bound_script.get('sha256'):
            issue('subtitle_script_changed', 'Evidence must match the current plan script path and bytes; revise only affected decisions')
    elif plan.get('script_title'):
        issue('subtitle_script_binding_missing', 'A scripted plan needs current script_path or source_inventory_path and a matching script hash')
    sources = {}
    for source in evidence.get('sources', []):
        identity = key(source['path'])
        if identity in sources:
            issue('subtitle_duplicate_source_evidence', 'Duplicate evidence source cannot establish unique decisions', path=source['path'])
        sources[identity] = source
    fps = plan.get('fps')
    if not number(fps) or fps <= 0:
        issue('subtitle_timeline_fps_unknown', 'Verified timeline FPS is required')
        return {'status': 'pending', 'issues': issues}
    source_checks = {}
    audio_rows = plan.get('audio', [])
    if not isinstance(audio_rows, list):
        issue('subtitle_audio_unknown', 'Actual planned audio array is missing or invalid')
        return {'status': 'pending', 'issues': issues}
    for ai, audio in enumerate(audio_rows):
        where = {'audio_index': ai}
        if not isinstance(audio, dict):
            issue('subtitle_audio_unknown', 'Audio record is invalid', **where)
            continue
        at, role = audio.get('at', 0), audio.get('role')
        if role in NON_DIALOGUE_ROLES:
            continue
        if role not in DIALOGUE_ROLES:
            issue('subtitle_audio_role_unknown', 'Classify actual audio content before claiming subtitle coverage', at, **where)
            continue
        props = audio.get('properties', {})
        gain = props.get('AudioVolume', audio.get('gain_db', 0)) if isinstance(props, dict) else audio.get('gain_db', 0)
        if audio.get('enabled') is False or audio.get('muted') is True or (number(gain) and gain <= -100):
            issue('subtitle_dialogue_audio_disabled', 'Disabled or inaudible dialogue audio cannot count as confirmed audible speech', at, **where)
            continue
        sf = audio.get('source_fps')
        if not number(sf) or sf <= 0 or type(at) is not int or any(type(audio.get(k)) is not int for k in ('in', 'out')) or not 0 <= audio['in'] < audio['out']:
            issue('subtitle_audio_mapping_invalid', 'Source and timeline frame positions must be explicit and independently timed', at, **where)
            continue
        selected = audio['in'] / sf, audio['out'] / sf
        duration = audio.get('duration', math.floor((selected[1] - selected[0]) * fps + EPS))
        if type(duration) is not int or duration <= 0 or abs(duration - (selected[1] - selected[0]) * fps) > 1 + EPS:
            issue('subtitle_retimed_audio_unverified', 'Retimed/truncated audio requires a verified source-to-timeline mapping', at, **where)
            continue
        identity = key(audio.get('path', ''))
        source = sources.get(identity)
        if source is None:
            issue('subtitle_source_evidence_missing', 'Selected dialogue audio has no independent source evidence', at, path=audio.get('path'), **where)
            continue
        if identity not in source_checks:
            tokens, problems, source_error = [], [], None
            try:
                record = records.get(identity)
                if sha(audio['path']) != source.get('sha256'):
                    source_error = ('subtitle_source_changed', 'Selected source bytes changed; its cached dialogue decisions are stale')
                elif digest(record) != source.get('raw_record_sha256'):
                    source_error = ('subtitle_raw_index_changed', 'Evidence no longer matches the complete original transcript record')
                fact = source.get('fps_fact', {})
                if not source_error and (not number(fact.get('fps')) or fact['fps'] != sf or fact.get('origin') not in ('native', 'ffprobe', 'asset_metadata', 'native_transcription_properties') or not fact.get('evidence')):
                    source_error = ('subtitle_source_fps_unverified', 'Source FPS disagrees with the independently captured fact')
                if not source_error and (record or {}).get('properties', {}).get('FPS') is not None:
                    native_fps = float(record['properties']['FPS'])
                    if native_fps != sf:
                        source_error = ('subtitle_source_fps_unverified', 'Native raw source FPS and evidence disagree')
                if not source_error:
                    tokens, problems = native_tokens(record, sf)
                    if source.get('tokens') != tokens:
                        source_error = ('subtitle_raw_tokens_changed', 'Cached tokens were removed or changed; regenerate from the complete raw transcript')
            except (OSError, ValueError, TypeError, KeyError) as exc:
                source_error = ('subtitle_source_evidence_unreadable', str(exc))
            source_checks[identity] = (tokens, problems, source_error, sf)
        tokens, problems, source_error, checked_fps = source_checks[identity]
        if checked_fps != sf:
            source_error = ('subtitle_source_fps_unverified', 'The same source has conflicting frame rates across selected audio clips')
        if source_error:
            issue(*source_error, at, **where)
            continue
        reviews = [r for r in source.get('reviews', []) if isinstance(r, dict) and interval(r) and
                   r.get('status') == 'observed' and r.get('method') == 'local_listening' and
                   r.get('dialogue_status') in ('present', 'none') and isinstance(r.get('reason'), str) and r['reason'].strip()]
        if not covers(*selected, [interval(r) for r in reviews]):
            issue('subtitle_listening_coverage_pending', 'Selected source audio is not completely covered by saved local listening decisions', at, **where)
        overrides = [interval(r) for r in reviews if r.get('transcription_override') == 'listening_complete']
        if problems and not covers(*selected, overrides):
            issue('subtitle_transcription_unreliable', 'No reliable complete word index: ' + ', '.join(problems[:3]) + '; explicit complete local listening override required', at, **where)
        relevant = [t for t in tokens if overlaps(interval(t), selected)]
        assignments = Counter()
        token_map = {t['id']: t for t in tokens}
        validated = []
        for di, decision in enumerate(source.get('decisions', [])):
            if not isinstance(decision, dict):
                issue('subtitle_decision_invalid', 'Dialogue decision must be an object', at, **where)
                continue
            span = interval(decision)
            ids = decision.get('token_ids')
            if not span or not isinstance(ids, list) or any(not isinstance(t, str) or t not in token_map for t in ids) or len(ids) != len(set(ids)):
                issue('subtitle_decision_invalid', 'Decision needs a valid source interval and unique original token IDs', at, decision_index=di, **where)
                continue
            if not overlaps(span, selected):
                continue
            decision_at = at + max(0, round((max(span[0], selected[0]) - selected[0]) * fps))
            for token_id in ids:
                assignments[token_id] += 1
            if ids:
                first = min(interval(token_map[t])[0] for t in ids)
                last = max(interval(token_map[t])[1] for t in ids)
                if abs(first - span[0]) > EPS or abs(last - span[1]) > EPS:
                    issue('subtitle_decision_token_binding', 'Decision boundaries must span exactly its original tokens; use separate listening additions for missed speech', decision_at, **where)
                selected_ids = [t['id'] for t in tokens if overlaps(interval(t), span)]
                if set(ids) != set(selected_ids):
                    issue('subtitle_decision_token_binding', 'A merged decision cannot omit intervening original tokens', decision_at, **where)
            if not covers(max(span[0], selected[0]), min(span[1], selected[1]), [interval(r) for r in reviews]):
                issue('subtitle_decision_listening_missing', 'Text decision lacks corresponding listened source coverage', decision_at, **where)
            if decision.get('status') != 'observed' or not isinstance(decision.get('reason'), str) or not decision['reason'].strip() or decision.get('kind') not in ('speech', 'non_speech'):
                issue('subtitle_decision_pending', 'Recognized/unknown words need an explicit retained/corrected/non-speech decision', decision_at, **where)
                continue
            if span[0] < selected[0] - EPS or span[1] > selected[1] + EPS:
                issue('subtitle_cut_inside_dialogue', 'Selected source cut bisects a dialogue decision; split on reliable word boundaries or locally review the cut', decision_at, **where)
                continue
            if decision['kind'] == 'speech':
                if uncertain(decision.get('text', '')):
                    issue('subtitle_uncertain_text', 'Unrecognized or corrupt ASR text cannot count as complete spoken text', decision_at, **where)
                    continue
                if not any(r['dialogue_status'] == 'present' and overlaps(interval(r), span) for r in reviews):
                    issue('subtitle_dialogue_review_conflict', 'Speech decision conflicts with a no-dialogue listening declaration', decision_at, **where)
                validated.append({'start': at + (span[0] - selected[0]) * fps, 'end': at + (span[1] - selected[0]) * fps,
                                  'text': decision['text'], 'audio_index': ai, 'token_ids': ids,
                                  'units': [{'text': token_map[t]['text'], 'start': at + (interval(token_map[t])[0] - selected[0]) * fps,
                                             'end': at + (interval(token_map[t])[1] - selected[0]) * fps} for t in ids]
                                           if ids and normalized(''.join(token_map[t]['text'] for t in ids)) == normalized(decision['text'])
                                           else [{'text': decision['text'], 'start': at + (span[0] - selected[0]) * fps, 'end': at + (span[1] - selected[0]) * fps}],
                                  'spoken_ranges': [(at + (first - selected[0]) * fps, at + (last - selected[0]) * fps)
                                                    for first, last in ([interval(token_map[t]) for t in ids] or [span])]})
        for token in relevant:
            token_at = at + max(0, round((max(interval(token)[0], selected[0]) - selected[0]) * fps))
            if assignments[token['id']] != 1:
                issue('subtitle_token_unaccounted' if assignments[token['id']] == 0 else 'subtitle_token_decided_twice',
                      'Every selected original transcript token needs exactly one explicit decision', token_at, token_id=token['id'], **where)
            if interval(token)[0] < selected[0] - EPS or interval(token)[1] > selected[1] + EPS:
                issue('subtitle_cut_inside_word', 'A selected source boundary cuts inside a timed ASR token; no automatic substring guessing', token_at, token_id=token['id'], **where)
        if not relevant and not covers(*selected, [interval(r) for r in reviews if r['dialogue_status'] == 'none']) and not validated:
            issue('subtitle_empty_transcript_unconfirmed', 'Empty ASR is not silence; explicit no-dialogue listening or locally transcribed speech is required', at, **where)
        expected.extend(validated)
    # Compare connected temporal groups: permits a phrase split across cues or a
    # cue combining adjacent words, without losing order or duplicate detection.
    cues = []
    for ci, cue in enumerate(plan.get('subtitles', [])):
        if not isinstance(cue, dict) or any(type(cue.get(k)) is not int for k in ('start', 'end')) or not 0 <= cue['start'] < cue['end'] or not isinstance(cue.get('text'), str):
            issue('subtitle_cue_invalid', 'Subtitle cue needs text and ordered timeline frames', subtitle_index=ci)
            continue
        if cue.get('enabled') is False:
            issue('subtitle_cue_disabled', 'Expected final-film subtitle cue is disabled', cue['start'], subtitle_index=ci)
        if not normalized(cue['text']):
            issue('subtitle_cue_empty', 'Empty or punctuation-only subtitle cannot cover speech', cue['start'], subtitle_index=ci)
        cues.append({**cue, 'index': ci})
    nodes = [('speech', e) for e in expected] + [('cue', c) for c in cues]
    parent = list(range(len(nodes)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, (kind, row) in enumerate(nodes):
        for j in range(i):
            other_kind, other = nodes[j]
            if kind != other_kind and min(row['end'], other['end']) - max(row['start'], other['start']) > -1 + EPS:
                parent[find(i)] = find(j)
    groups = {}
    for i, node in enumerate(nodes):
        groups.setdefault(find(i), []).append(node)
    for group in groups.values():
        spoken = sorted([r for k, r in group if k == 'speech'], key=lambda r: (r['start'], r['end'], r['audio_index']))
        shown = sorted([r for k, r in group if k == 'cue'], key=lambda r: (r['start'], r['end'], r['index']))
        at = min(r['start'] for _, r in group)
        expected_text = normalized(''.join(r['text'] for r in spoken))
        actual_text = normalized(''.join(r['text'] for r in shown))
        if expected_text != actual_text:
            issue('subtitle_text_coverage_mismatch', 'Spoken text and visible subtitle sequence differ (missing, duplicated, extra, or reordered characters)', at,
                  expected_text=expected_text, subtitle_text=actual_text,
                  audio_indices=sorted({r['audio_index'] for r in spoken}), subtitle_indices=[r['index'] for r in shown])
        if spoken and shown:
            if (abs(shown[0]['start'] - spoken[0]['start']) > 1 or
                abs(max(r['end'] for r in shown) - max(r['end'] for r in spoken)) > 1 or
                any(not covers(first, last, [(r['start'] - 1, r['end'] + 1) for r in shown])
                    for word in spoken for first, last in word['spoken_ranges'])):
                issue('subtitle_timing_incomplete', 'Subtitle outer boundaries and covered speech intervals must match within one timeline frame', at)
            if expected_text == actual_text:
                units, cursor = [], 0
                for speech in spoken:
                    for unit in speech['units']:
                        length = len(normalized(unit['text']))
                        units.append({**unit, 'char_start': cursor, 'char_end': cursor + length})
                        cursor += length
                cursor = 0
                for cue in shown:
                    finish = cursor + len(normalized(cue['text']))
                    bound = [unit for unit in units if unit['char_start'] < finish and unit['char_end'] > cursor]
                    if bound and (cursor != bound[0]['char_start'] or finish != bound[-1]['char_end']):
                        issue('subtitle_split_timing_unverified', 'Cue splits a source token or corrected phrase without reliable internal word times; review only this split', cue['start'], subtitle_index=cue['index'])
                    elif bound and (abs(cue['start'] - bound[0]['start']) > 1 or abs(cue['end'] - bound[-1]['end']) > 1):
                        issue('subtitle_cue_word_timing_mismatch', 'Cue text is complete but its matched original words have different source timing', cue['start'], subtitle_index=cue['index'])
                    cursor = finish
    return {'status': 'pending' if issues else 'verified', 'issues': issues,
            'expected_speech_count': len(expected), 'subtitle_count': len(cues),
            'checked_source_count': len(source_checks), 'meaning': 'Deterministic completeness against bound local dialogue evidence; not automatic speech recognition accuracy.'}

def inspect_subtitle_coverage(plan, required=None):
    try:
        if not isinstance(plan, dict):
            raise ValueError('Plan must be an object')
        if plan.get('subtitle_authority') == 'script':
            from script_subtitles import inspect_script_subtitles
            report = inspect_script_subtitles(plan)
        else:
            report=_inspect(plan, required)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        report={'status': 'pending', 'issues': [{'code': 'subtitle_evidence_unreadable', 'message': str(exc), 'at': 0}]}
    if isinstance(plan,dict) and isinstance(plan.get('style_contract'),dict):
        from subtitle_layout import inspect_subtitle_layout
        layout=inspect_subtitle_layout(plan)
        report['layout']=layout
        report['issues'].extend(layout['issues'])
        if layout['issues']:report['status']='pending'
    return report

def compact(report):
    counts = Counter(row['code'] for row in report['issues'])
    groups = []
    for code, count in counts.items():
        first = next(row for row in report['issues'] if row['code'] == code)
        groups.append({'code': code, 'count': count, 'first_at': first.get('at', 0), 'message': first['message'][:180]})
    return {'status': report['status'], 'issue_count': len(report['issues']), 'groups': groups[:8], 'remaining_groups': max(0, len(groups) - 8)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    try:
        report = inspect_subtitle_coverage(read(args.plan), required=True)
    except (OSError, ValueError) as exc:
        report = {'status': 'pending', 'issues': [{'code': 'subtitle_plan_unreadable', 'message': str(exc), 'at': 0}]}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({**compact(report), 'report': str(Path(args.report).resolve())}, ensure_ascii=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
