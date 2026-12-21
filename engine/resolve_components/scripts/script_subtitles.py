"""Exact script-authority subtitle coverage; ASR locates words, never rewrites them.

Plan opt-in: subtitle_authority='script', script_dialogue_path=<artifact>.
An artifact binds the entire episode extracted from the original script bytes.
Mappings partition cue characters and may span cues or share one cue. Missing
material and uncertain timing are pending markers, never invented listening.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from dialogue_evidence import current_script, digest, key, native_tokens, number, read, sha

def display_text(text, profile):
    if not isinstance(text, str):
        raise ValueError('Subtitle and script text must be strings')
    if profile == 'domestic':
        return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))
    # Presentation line wrapping only; punctuation, case, every letter remain.
    return re.sub(r'\s+', ' ', text).strip()

def script_paragraphs(path):
    path = Path(path)
    if path.suffix.lower() == '.docx':
        with zipfile.ZipFile(path) as z:
            root = ET.fromstring(z.read('word/document.xml'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        return [''.join(t.text or '' for t in p.findall('.//w:t', ns))
                for p in root.findall('.//w:p', ns)]
    if path.suffix.lower() in ('.txt', '.md'):
        return path.read_text(encoding='utf-8-sig').splitlines()
    raise ValueError('Script authority currently supports DOCX/TXT/MD; use a source-bound text extraction for other formats')

def _episode_number(value):
    if value.isdigit():
        return int(value)
    digits = dict(zip('零一二三四五六七八九', range(10)))
    if '十' in value:
        a, b = value.split('十', 1)
        return (digits.get(a, 1) if a else 1) * 10 + digits.get(b, 0)
    return digits.get(value)

def episode_dialogues(path, episode, profile):
    paragraphs = script_paragraphs(path)
    headers = []
    for i, text in enumerate(paragraphs):
        match = re.fullmatch(r'\s*第\s*([\d零一二三四五六七八九十]+)\s*集\s*', text)
        if match:
            headers.append((i, _episode_number(match[1])))
    selected = [i for i, (_, n) in enumerate(headers) if n == int(episode)]
    if len(selected) != 1:
        raise ValueError('Episode requires exactly one explicit source header')
    h = selected[0]
    first, last = headers[h][0], headers[h + 1][0] if h + 1 < len(headers) else len(paragraphs)
    segments, dialogues, problems = [], [], []
    for i in range(first, last):
        text = paragraphs[i]
        sid = 'p' + str(i)
        segments.append({'id': sid, 'paragraph_index': i, 'text': text})
        if not text.strip() or text.lstrip().startswith(('▲', '△', '人物', '场景', '第')):
            continue
        match = re.fullmatch(r'([^:：()（）\n]{1,40})(?:[（(].*?[）)])?\s*[:：]\s*(.+)', text)
        if not match:
            # Scene numbers/headings are supported; other prose is never silently
            # treated as non-dialogue when it could be multiline dialogue.
            if not re.match(r'^\s*\d+[-－]\d+', text):
                problems.append({'segment_id': sid, 'text': text, 'reason': 'unclassified_script_paragraph'})
            continue
        speaker, body = match[1].strip(), match[2]
        if profile == 'overseas' and re.search(r'[\u3400-\u9fff]', body):
            pos = max(m.end() for m in re.finditer(r'[\u3400-\u9fff]', body))
            body = body[pos:].lstrip('。！？；：，、… \t')
            if not body or not re.match(r'[A-Za-z“"‘]', body):
                problems.append({'segment_id': sid, 'text': text, 'reason': 'bilingual_target_not_identified'})
                continue
        dialogues.append({'id': sid, 'segment_id': sid, 'speaker': speaker, 'text': body})
    return {'episode': str(episode), 'profile': profile, 'source_segments': segments,
            'dialogues': dialogues, 'extraction_pending': problems}

def prepare_authority(script_path, episode, profile, dialogue_source=None):
    inventory = episode_dialogues(dialogue_source or script_path, episode, profile)
    result = {'schema_version': 1, 'authority': 'script',
            'script': {'path': str(Path(script_path).resolve()), 'sha256': sha(script_path)},
            **inventory, 'mappings': [], 'cue_timing': []}
    if dialogue_source:
        primary = episode_dialogues(script_path, episode, 'domestic')
        result['dialogue_source'] = {'path': str(Path(dialogue_source).resolve()), 'sha256': sha(dialogue_source)}
        result['primary_inventory'] = primary
    return result

def inherited_sources(plan, baseline, provenance):
    """Return source-mapped timeline ranges with unchanged raw timing evidence.

    Only raw timing/identity is consulted. ASR wording and listening decisions
    never establish or deny the exact script text. Native source-byte checks
    remain in the existing media preflight, rather than rehashing every movie
    on each subtitle audit.
    """
    path = baseline.get('subtitle_evidence_path')
    if not path or key(path) != key(provenance.get('path', '')) or sha(path) != provenance.get('sha256'):
        return []
    evidence = read(path)
    transcript = evidence.get('transcription', {})
    if sha(transcript['path']) != transcript.get('sha256'):
        return []
    raw = read(transcript['path'])
    records = {key(r['path']): r for r in raw.get('files', [])}
    sources = {key(s['path']): s for s in evidence.get('sources', [])}
    fields = ('path', 'role', 'at', 'in', 'out', 'source_fps')
    ranges = []
    fps = plan.get('fps')
    if not number(fps) or fps <= 0 or fps != baseline.get('fps'):
        return []
    for audio in baseline.get('audio', []):
        if audio.get('role') not in ('original', 'dialogue', 'voiceover', 'vo', 'narration', 'replacement'):
            continue
        if not any(all(r.get(f) == audio.get(f) for f in fields) for r in plan.get('audio', [])):
            continue
        sf = audio.get('source_fps')
        if (not number(sf) or sf <= 0 or any(type(audio.get(f)) is not int for f in ('at', 'in', 'out')) or
            not 0 <= audio['in'] < audio['out']):
            continue
        identity = key(audio['path'])
        record, source = records.get(identity), sources.get(identity)
        if not source or not record or digest(record) != source.get('raw_record_sha256'):
            continue
        fact = source.get('fps_fact', {})
        if fact.get('fps') != sf or fact.get('origin') not in ('native', 'ffprobe', 'asset_metadata', 'native_transcription_properties'):
            continue
        tokens, _ = native_tokens(record, sf)
        # Retain real native word spans, including words with ASR misspellings.
        for token in tokens:
            first, last = token['source_start_seconds'], token['source_end_seconds']
            if last <= audio['in'] / sf or first >= audio['out'] / sf:
                continue
            ranges.append((audio['at'] + (max(first, audio['in'] / sf) - audio['in'] / sf) * fps,
                           audio['at'] + (min(last, audio['out'] / sf) - audio['in'] / sf) * fps))
    return ranges

def inspect_script_subtitles(plan):
    issues = []
    def issue(code, message, at=0, **fields):
        issues.append({'code': code, 'message': message, 'at': at if type(at) is int and at >= 0 else 0, **fields})
    artifact = read(plan['script_dialogue_path'])
    if artifact.get('schema_version') != 1 or artifact.get('authority') != 'script':
        raise ValueError('Script dialogue artifact schema_version=1 and authority=script required')
    script = current_script(plan)
    binding = artifact['script']
    if not script or key(script) != key(binding['path']) or sha(script) != binding.get('sha256'):
        issue('subtitle_script_changed', 'Current script bytes/path differ from script authority; rebuild affected mappings')
        return {'status': 'pending', 'text_status': 'pending', 'issues': issues, 'authority': 'script'}
    profile = plan.get('style_contract', {}).get('subtitle_profile', artifact.get('profile'))
    if profile not in ('domestic', 'overseas') or profile != artifact.get('profile'):
        raise ValueError('Authority and plan require one matching domestic/overseas profile')
    if str(plan.get('episode')) != str(artifact.get('episode')):
        issue('subtitle_script_episode_mismatch', 'Plan and script authority episode differ')
    dialogue_source = artifact.get('dialogue_source')
    if dialogue_source:
        adopted = plan.get('subtitle_english_reference_path')
        if (profile != 'overseas' or not adopted or key(adopted) != key(dialogue_source['path']) or
            sha(adopted) != dialogue_source.get('sha256') or
            (plan.get('subtitle_english_reference_sha256') and sha(adopted) != plan['subtitle_english_reference_sha256'])):
            issue('subtitle_script_reference_changed', 'Adopted English script reference path/bytes differ from authority')
            return {'status': 'pending', 'text_status': 'pending', 'issues': issues, 'authority': 'script'}
        primary = episode_dialogues(script, plan['episode'], 'domestic')
        if artifact.get('primary_inventory') != primary:
            issue('subtitle_script_inventory_changed', 'Complete primary script episode inventory must remain bound')
        fresh = episode_dialogues(adopted, plan['episode'], profile)
        if ([r['speaker'] for r in primary['dialogues']] != [r['speaker'] for r in fresh['dialogues']]):
            issue('subtitle_script_reference_alignment', 'Primary and adopted translation must preserve every dialogue and speaker in order')
    else:
        fresh = episode_dialogues(script, plan['episode'], profile)
    for field in ('source_segments', 'dialogues', 'extraction_pending'):
        if artifact.get(field) != fresh[field]:
            issue('subtitle_script_inventory_changed', 'Authority must retain the complete source-derived episode inventory', field=field)
    for problem in fresh['extraction_pending']:
        issue('subtitle_script_extraction_pending', 'Unclassified original script paragraph requires a source decision', **problem)
    expected = {r['id']: r for r in fresh['dialogues']}
    cues = plan.get('subtitles', [])
    if not isinstance(cues, list):
        raise ValueError('subtitles must be an array')
    texts, accounted = [], Counter()
    for i, cue in enumerate(cues):
        if (not isinstance(cue, dict) or not isinstance(cue.get('text'), str) or
            any(type(cue.get(k)) is not int for k in ('start', 'end')) or not 0 <= cue['start'] < cue['end']):
            raise ValueError('Cue requires explicit existing integer start/end frames and text')
        texts.append(display_text(cue['text'], profile))
        if cue.get('enabled') is False:
            issue('subtitle_cue_disabled', 'Mapped subtitle cue is disabled', cue['start'], subtitle_index=i)
        if ((profile == 'domestic' and ('\n' in cue['text'] or '\r' in cue['text'] or any(unicodedata.category(c).startswith('P') for c in cue['text']))) or
            (profile == 'overseas' and len(cue['text'].splitlines()) > 2)):
            issue('subtitle_script_display_style', 'Domestic subtitles use one unpunctuated line; overseas uses at most two punctuated lines', cue['start'], subtitle_index=i)
    mapped_count, last_order = 0, (-1, -1)
    mappings = artifact.get('mappings', [])
    by_id = {}
    for mapping in mappings:
        rid = mapping.get('dialogue_id')
        if rid not in expected or rid in by_id:
            issue('subtitle_script_mapping_invalid', 'Unknown or duplicate script dialogue mapping', dialogue_id=rid)
            continue
        by_id[rid] = mapping
    for rid, row in expected.items():
        mapping = by_id.get(rid)
        if mapping is None:
            issue('subtitle_script_dialogue_uncovered', 'Entire episode dialogue has no cue or explicit unavailable/not-adopted decision', dialogue_id=rid, speaker=row['speaker'], text=row['text'])
            continue
        if mapping.get('status') in ('not_adopted', 'no_matching_material'):
            if not isinstance(mapping.get('reason'), str) or not mapping['reason'].strip() or mapping.get('cue_spans'):
                issue('subtitle_script_mapping_invalid', 'Unused dialogue needs an explicit reason and no cue spans', dialogue_id=rid)
            issue('subtitle_script_dialogue_' + mapping['status'], 'Script dialogue retained as a manual timeline marker: ' + str(mapping.get('reason', '')), dialogue_id=rid, speaker=row['speaker'], text=row['text'])
            continue
        pieces, local_order = [], last_order
        spans = mapping.get('cue_spans', [])
        if mapping.get('status') not in ('mapped', 'partially_mapped') or not isinstance(spans, list) or not spans:
            issue('subtitle_script_mapping_invalid', 'Mapped dialogue needs ordered cue_spans', dialogue_id=rid)
            continue
        for span in spans:
            ci = span.get('cue_index')
            if type(ci) is not int or not 0 <= ci < len(cues):
                issue('subtitle_script_mapping_invalid', 'Cue index is outside current subtitle inventory', dialogue_id=rid)
                continue
            a, b = span.get('char_start', 0), span.get('char_end', len(texts[ci]))
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(texts[ci]):
                issue('subtitle_script_mapping_invalid', 'Character offsets must select real displayed characters', cues[ci]['start'], dialogue_id=rid)
                continue
            order = (ci, a)
            if order < local_order:
                issue('subtitle_script_dialogue_order', 'Script dialogue and mapped subtitle order differ', cues[ci]['start'], dialogue_id=rid)
            local_order = (ci, b)
            for c in range(a, b):
                accounted[(ci, c)] += 1
            pieces.append(texts[ci][a:b])
        last_order = local_order
        actual = display_text(('' if profile == 'domestic' else ' ').join(pieces), profile)
        wanted = display_text(row['text'], profile)
        partial = mapping.get('status') == 'partially_mapped'
        if partial:
            # A partial subtitle is never a complete speech. Every omitted
            # source character remains explicit; displayed text stays exact.
            selected = mapping.get('source_char_ranges')
            missing = mapping.get('missing_source_ranges')
            coverage = Counter()
            valid = profile == 'domestic' and isinstance(selected, list) and bool(selected) and isinstance(missing, list) and bool(missing)
            selected_text, last_end = [], 0
            if valid:
                for part in selected:
                    a, b = part.get('start') if isinstance(part, dict) else None, part.get('end') if isinstance(part, dict) else None
                    if type(a) is not int or type(b) is not int or not last_end <= a < b <= len(wanted):
                        valid = False
                        break
                    selected_text.append(wanted[a:b]); coverage.update(range(a, b)); last_end = b
                for part in missing:
                    a, b = part.get('start') if isinstance(part, dict) else None, part.get('end') if isinstance(part, dict) else None
                    if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(wanted) or
                            not isinstance(part.get('reason'), str) or not part['reason'].strip()):
                        valid = False
                        break
                    coverage.update(range(a, b))
                valid = valid and all(coverage[i] == 1 for i in range(len(wanted)))
            if not valid:
                issue('subtitle_script_mapping_invalid', 'Partial mapping needs ordered exact source ranges and a reason for every omitted character, with no gaps or overlaps', dialogue_id=rid)
            else:
                wanted = ''.join(selected_text)
                first_cue = spans[0].get('cue_index') if isinstance(spans[0], dict) else None
                gap_at = cues[first_cue]['start'] if type(first_cue) is int and 0 <= first_cue < len(cues) else 0
                issue('subtitle_script_dialogue_partially_mapped', 'Only source characters with reliable timing are subtitled; explicitly omitted script text remains pending', gap_at, dialogue_id=rid, missing_source_ranges=missing, source_text=row['text'])
        if actual != wanted:
            issue('subtitle_script_text_mismatch', 'Every displayed character must match source dialogue; no homophone or synonym substitution', dialogue_id=rid, expected_text=wanted, subtitle_text=actual)
        elif not partial:
            mapped_count += 1
    for ci, text in enumerate(texts):
        if any(accounted[(ci, j)] != 1 for j, c in enumerate(text) if not c.isspace()):
            issue('subtitle_script_cue_unaccounted', 'Cue has missing, extra or multiply mapped characters', cues[ci]['start'], subtitle_index=ci)
    # Existing frames are retained and bound to the prior plan, never called
    # listened or phoneme-verified. Only affected windows need human timing work.
    timing = {r.get('cue_index'): r for r in artifact.get('cue_timing', []) if isinstance(r, dict)}
    cached_baselines = {}
    inherited_count = 0
    for ci, cue in enumerate(cues):
        fact = timing.get(ci, {})
        baseline = fact.get('baseline', {})
        valid = False
        if fact.get('origin') in ('existing_cue', 'inherited') and isinstance(baseline, dict) and baseline.get('path'):
            path = baseline['path']
            if path not in cached_baselines:
                prior = read(path)
                ranges = inherited_sources(plan, prior, artifact.get('timing_provenance', {}))
                cached_baselines[path] = (sha(path), prior, ranges)
            hashed, prior, ranges = cached_baselines[path]
            bi = baseline.get('cue_index')
            if hashed == baseline.get('sha256') and type(bi) is int and 0 <= bi < len(prior.get('subtitles', [])):
                old = prior['subtitles'][bi]
                valid = ((cue['start'], cue['end']) == (old.get('start'), old.get('end')) and
                         any(min(cue['end'], last) > max(cue['start'], first) for first, last in ranges))
        if not valid:
            issue('subtitle_script_timing_provenance_missing', 'Cue frames lack a verifiable original timing reference; do not invent boundaries', cue['start'], subtitle_index=ci)
        else:
            inherited_count += 1
    text_codes = {'subtitle_script_timing_provenance_missing'}
    return {'status': 'pending' if issues else 'verified', 'authority': 'script',
            'text_status': 'pending' if any(r['code'] not in text_codes for r in issues) else 'verified',
            'issues': issues, 'expected_speech_count': len(expected), 'mapped_dialogue_count': mapped_count,
            'subtitle_count': len(cues), 'checked_source_count': 1,
            'timing_status': 'inherited' if inherited_count == len(cues) else 'pending',
            'inherited_timing_count': inherited_count, 'actual_audio_listening_performed': False,
            'meaning': 'Script exactness is independent of ASR wording and listening status; unresolved timing/material stays marked for manual work.'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--authority', help='Override script_dialogue_path for this audit only')
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    plan['subtitle_authority'] = 'script'
    if args.authority:
        plan['script_dialogue_path'] = args.authority
    from subtitle_coverage import inspect_subtitle_coverage
    report = inspect_subtitle_coverage(plan, required=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'text_status': report.get('text_status'), 'issue_count': len(report['issues']), 'report': str(Path(args.report).resolve())}))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
