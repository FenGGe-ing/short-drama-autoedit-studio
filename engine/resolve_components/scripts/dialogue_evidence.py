"""Prepare reusable, independently sourced dialogue evidence. No model or Resolve calls."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata

DIALOGUE_ROLES = {'original', 'dialogue', 'voiceover', 'vo', 'narration', 'replacement'}
NON_DIALOGUE_ROLES = {'music', 'sfx', 'tail'}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

def key(path):
    return os.path.normcase(str(Path(path).resolve())).casefold()

def number(value):
    return type(value) in (int, float) and math.isfinite(value)

def normalized(text):
    # No homophone, traditional/simplified, case or numeral rewriting here.
    return ''.join(c for c in unicodedata.normalize('NFC', str(text)) if not c.isspace() and not unicodedata.category(c).startswith('P'))

def uncertain(text):
    value = str(text).strip()
    return not normalized(value) or value in ('(...)', '…', '...', '[inaudible]', '[unintelligible]') or '\ufffd' in value

def tc_seconds(value, fps):
    match = re.fullmatch(r'(\d+):(\d{2}):(\d{2}):(\d{2})', str(value))
    if not match or fps not in (24, 25, 30):
        raise ValueError('Reliable native HH:MM:SS:FF and independently known 24/25/30 source FPS required')
    h, m, s, f = map(int, match.groups())
    if m >= 60 or s >= 60 or f >= fps:
        raise ValueError('Invalid source timecode')
    return h * 3600 + m * 60 + s + f / fps

def native_tokens(record, fps):
    """Rebuilt from immutable raw transcript at every audit, never from subtitle text."""
    problems, tokens = [], []
    if not isinstance(record, dict) or record.get('ok') is not True:
        return [], ['transcription_failed']
    transcription = record.get('transcription')
    if not isinstance(transcription, dict) or not isinstance(transcription.get('segments'), list):
        return [], ['transcription_structure_unknown']
    for i, segment in enumerate(transcription['segments']):
        if not isinstance(segment, dict) or not isinstance(segment.get('words'), list) or not segment['words']:
            problems.append('segment_' + str(i) + '_has_no_reliable_words')
            continue
        text_parts = []
        for j, word in enumerate(segment['words']):
            token_id = 's' + str(i) + 'w' + str(j)
            try:
                if not isinstance(word, dict) or not isinstance(word.get('text'), str):
                    raise ValueError('text')
                first, last = tc_seconds(word['start'], fps), tc_seconds(word['end'], fps)
                if not 0 <= first < last:
                    raise ValueError('word span')
                tokens.append({'id': token_id, 'source_start_seconds': first, 'source_end_seconds': last,
                               'text': word['text'], 'uncertain': uncertain(word['text'])})
                text_parts.append(word['text'])
            except (ValueError, KeyError, TypeError):
                problems.append(token_id + '_has_no_reliable_word_time')
        if isinstance(segment.get('text'), str) and normalized(segment['text']) != normalized(''.join(text_parts)):
            problems.append('segment_' + str(i) + '_text_word_mismatch')
    previous_start = -1
    try:
        duration = float(record.get('properties', {}).get('Frames')) / fps
    except (TypeError, ValueError, ZeroDivisionError):
        duration = None
    for token in tokens:
        first, last = token['source_start_seconds'], token['source_end_seconds']
        if first < previous_start:
            problems.append('word_order_unreliable')
        if duration is not None and last > duration + 1 / fps:
            problems.append('word_time_outside_native_source')
        previous_start = first
    return tokens, problems

def current_script(plan):
    if isinstance(plan.get('script_path'), str) and plan['script_path']:
        return plan['script_path']
    if plan.get('source_inventory_path'):
        return read(plan['source_inventory_path']).get('script', {}).get('path')
    return None

def selected_windows(plan, facts=None):
    result = {}
    rates = {key(row['path']): row.get('fps') for row in (facts or {}).get('sources', [])}
    for audio in plan.get('audio', []):
        if not isinstance(audio, dict):
            raise ValueError('Actual audio selection must contain objects')
        if audio.get('role') in NON_DIALOGUE_ROLES:
            continue
        path = audio.get('path')
        fps = (audio.get('source_fps') if audio.get('source_fps') is not None else rates.get(key(path))) if path else None
        if not path or not number(fps) or fps <= 0 or any(type(audio.get(k)) is not int for k in ('in', 'out')):
            raise ValueError('Selected audio needs path, native frame in/out and source FPS facts; no source is silently skipped')
        if not 0 <= audio['in'] < audio['out']:
            raise ValueError('Selected audio source range is invalid')
        result.setdefault(key(path), {'path': path, 'ranges': []})['ranges'].append((audio['in'] / fps, audio['out'] / fps))
    for row in result.values():
        merged = []
        for first, last in sorted(row['ranges']):
            if merged and first <= merged[-1][1]:
                merged[-1][1] = max(last, merged[-1][1])
            else:
                merged.append([first, last])
        row['ranges'] = merged
    return result

def prepare_evidence(plan, transcription_path, *, script_path=None, facts=None, reuse=None):
    raw = read(transcription_path)
    records = raw.get('files') if isinstance(raw, dict) else None
    if not isinstance(records, list):
        raise ValueError('Native transcript must have a files array')
    lookup = {}
    for record in records:
        if isinstance(record, dict) and isinstance(record.get('path'), str):
            identity = key(record['path'])
            if identity in lookup:
                raise ValueError('Duplicate native source record: ' + record['path'])
            lookup[identity] = record
    fact_rows = {key(row['path']): row for row in (facts or {}).get('sources', [])}
    transcript = {'path': str(Path(transcription_path).resolve()), 'sha256': sha(transcription_path)}
    script_path = script_path or current_script(plan)
    script = {'path': str(Path(script_path).resolve()), 'sha256': sha(script_path)} if script_path else None
    previous = read(reuse) if reuse else {}
    reusable = {key(r['path']): r for r in previous.get('sources', [])} if previous.get('schema_version') == 1 and previous.get('script') == script else {}
    reused_count = 0
    sources = []
    selection_facts = {'sources': []}
    for identity, record in lookup.items():
        value = fact_rows.get(identity, {}).get('fps', record.get('properties', {}).get('FPS'))
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = None
        selection_facts['sources'].append({'path': record['path'], 'fps': value})
    selection_facts['sources'] += [row for identity, row in fact_rows.items() if identity not in lookup]
    for identity, chosen in selected_windows(plan, selection_facts).items():
        record = lookup.get(identity)
        fact = fact_rows.get(identity)
        if fact is None:
            props = record.get('properties', {}) if isinstance(record, dict) else {}
            fps = props.get('FPS')
            try:
                fps = float(fps)
            except (TypeError, ValueError):
                fps = None
            fact = {'fps': fps, 'origin': 'native_transcription_properties', 'evidence': 'Original native transcript properties.FPS'}
        else:
            fact = {k: fact.get(k) for k in ('fps', 'origin', 'evidence')}
        valid_fps = number(fact.get('fps')) and fact['fps'] in (24, 25, 30) and fact.get('origin') in ('native', 'ffprobe', 'asset_metadata', 'native_transcription_properties') and bool(fact.get('evidence'))
        tokens, problems = native_tokens(record, fact['fps']) if valid_fps else ([], ['source_fps_unverified'])
        if not isinstance(record, dict) or record.get('ok') is not True:
            problems = list(dict.fromkeys(problems + ['transcription_failed']))
        source = {'path': chosen['path'], 'sha256': sha(chosen['path']), 'fps_fact': fact,
                  'raw_record_sha256': digest(record), 'tokens': tokens, 'transcription_problems': problems,
                  'reviews': [{'source_start_seconds': first, 'source_end_seconds': last, 'status': 'pending',
                               'method': 'local_listening', 'dialogue_status': 'unknown', 'reason': ''} for first, last in chosen['ranges']],
                  'decisions': [{'token_ids': [t['id']], 'source_start_seconds': t['source_start_seconds'],
                                 'source_end_seconds': t['source_end_seconds'], 'kind': 'unresolved' if t['uncertain'] else 'speech',
                                 'text': t['text'], 'status': 'pending', 'reason': ''} for t in tokens]}
        old = reusable.get(identity)
        if old and all(old.get(k) == source.get(k) for k in ('sha256', 'fps_fact', 'raw_record_sha256', 'tokens')):
            source['reviews'] = copy.deepcopy(old.get('reviews', []))
            source['decisions'] = copy.deepcopy(old.get('decisions', []))
            reused_count += 1
        sources.append(source)
    base = {'schema_version': 1, 'transcription': transcript, 'script': script, 'sources': sources, 'reused_source_count': reused_count}
    base['cache_key'] = digest({'transcription': transcript['sha256'], 'script': script,
                                'sources': [{k: row[k] for k in ('path', 'sha256', 'fps_fact', 'raw_record_sha256')} for row in sources]})
    return base

def write_prepared(plan, transcription_path, output, **kwargs):
    candidate = prepare_evidence(plan, transcription_path, **kwargs)
    output = Path(output)
    if output.exists():
        existing = read(output)
        if existing.get('cache_key') == candidate['cache_key']:
            return {'status': 'reused', 'path': str(output.resolve()), 'meaning': 'Saved reviews reused; inspect new selected ranges before completion.'}
        raise ValueError('Evidence changed; choose a new revision path instead of overwriting reviewed evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(candidate, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'status': 'prepared_pending_review', 'path': str(output.resolve()), 'source_count': len(candidate['sources']),
            'meaning': 'Preparation is not listening approval; no subtitles were used to construct this index.'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--transcriptions', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--script')
    parser.add_argument('--facts')
    parser.add_argument('--reuse', help='Previous evidence revision; reuse only unchanged source/record/script decisions')
    args = parser.parse_args()
    try:
        result = write_prepared(read(args.plan), args.transcriptions, args.output,
                                script_path=args.script, facts=read(args.facts) if args.facts else None, reuse=args.reuse)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = {'status': 'pending', 'message': str(exc)}
    print(json.dumps(result, ensure_ascii=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
