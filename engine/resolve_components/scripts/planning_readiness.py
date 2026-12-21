"""Production planning evidence gate, separate from creative/output acceptance.

Opt in with planning_contract={schema_version: 1, workflow: 'task-v1',
subtitle_timing: [{cue_index: 0, audio_index: 0, token_ids: ['s0w0']}]}.
The task runner adds identity metadata; it must never invent these token IDs,
observations, source windows, or listening declarations. See
skills/drama-auto-edit/references/planning-contract.md for the complete contract.

Legacy plans without a contract remain readable. This gate verifies evidence
bindings and decisions, not whether a supplied observation is aesthetically
correct or whether a human/agent really listened. It never approves a film.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from card_coverage import inspect_card_coverage, path_key
from dialogue_evidence import DIALOGUE_ROLES, digest, native_tokens, normalized, tc_seconds
from sound_story import inspect_sound_story
from subtitle_coverage import inspect_subtitle_coverage


WORKFLOW = 'task-v1'
AUDIO_REVIEW_MODES = {'strict', 'evidence_assisted'}
_LOCAL_CARD_PENDING = {'card_cut_inside_word'}
_LOCAL_SUBTITLE_PENDING = {
    'subtitle_script_dialogue_no_matching_material',
    'subtitle_script_dialogue_not_adopted',
    'subtitle_script_dialogue_partially_mapped',
    'subtitle_script_display_style',
    'subtitle_script_extraction_pending',
    'subtitle_cut_inside_word',
    'subtitle_cut_inside_dialogue',
}
_FOUNDATION_SOUND_CODES = {
    'false_listening_claim', 'source_audio_listening_missing',
    'source_not_observed', 'source_event_scan', 'missing_source_review',
    'unreviewed_event', 'source_review_unknown_event',
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _covers(first, last, spans):
    cursor = first
    for a, b in sorted(spans):
        if a > cursor + 1e-7:
            break
        cursor = max(cursor, b)
    return cursor >= last - 1e-7


def _raw_word_details(record, fps, tokens, problems):
    """Locate native diagnostics without discarding raw word-order gaps.

    A malformed/absent timecode has unknown scope and cannot be waved through.
    A zero-length word has a known point, useful for excluding an unused tail.
    """
    segments = (record.get('transcription') or {}).get('segments', [])
    words, positions, by_segment, cursor = {}, {}, {}, 0
    for si, segment in enumerate(segments):
        rows = segment.get('words') if isinstance(segment, dict) else None
        ids = []
        if not isinstance(rows, list) or not rows:
            cursor += 1  # Unknown segments also break raw-word continuity.
        else:
            for wi, word in enumerate(rows):
                identity = f's{si}w{wi}'
                words[identity], positions[identity] = word, cursor
                ids.append(identity)
                cursor += 1
        by_segment[si] = ids

    def span(row):
        try:
            first, last = tc_seconds(row['start'], fps), tc_seconds(row['end'], fps)
            return (first, last) if 0 <= first <= last else None
        except (KeyError, ValueError, TypeError):
            return None

    diagnostics = []
    def add(code, ids, spans=None):
        diagnostics.append({'code': code, 'token_ids': ids,
                            'spans': spans if spans is not None else [span(words[t]) for t in ids]})

    valid_ids = {token['id'] for token in tokens}
    for code in dict.fromkeys(problems):
        match = re.fullmatch(r'(s\d+w\d+)_has_no_reliable_word_time', code)
        segment_match = re.fullmatch(r'segment_(\d+)_(has_no_reliable_words|text_word_mismatch)', code)
        if match and match[1] in words:
            add(code, [match[1]])
        elif segment_match:
            si = int(segment_match[1])
            segment = segments[si]
            ids = by_segment[si]
            if segment_match[2] == 'has_no_reliable_words':
                add(code, [], [span(segment)])
            else:
                # A skipped malformed word also makes native_tokens report a
                # segment mismatch. Attribute that secondary symptom to the
                # omitted word only when the full raw text still agrees.
                texts = [words[t].get('text') if isinstance(words[t], dict) else None for t in ids]
                raw_text_agrees = (all(isinstance(t, str) for t in texts) and
                                   normalized(segment.get('text')) == normalized(''.join(texts)))
                omitted = [t for t in ids if t not in valid_ids]
                add(code, omitted if raw_text_agrees and omitted else ids)
        elif code == 'word_order_unreliable':
            for previous, current in zip(tokens, tokens[1:]):
                if current['source_start_seconds'] < previous['source_start_seconds']:
                    ids = [previous['id'], current['id']]
                    # The uncertain order covers the whole intervening span.
                    add(code, ids, [(min(t['source_start_seconds'] for t in (previous, current)),
                                     max(t['source_end_seconds'] for t in (previous, current)))])
        elif code == 'word_time_outside_native_source':
            duration = float(record['properties']['Frames']) / fps
            for token in tokens:
                if token['source_end_seconds'] > duration + 1 / fps:
                    add(code, [token['id']])
        else:
            add(code, [], [None])
    return positions, diagnostics


class _Inspection:
    def __init__(self, plan):
        self.plan = plan
        self.issues = []
        self.pending = []
        self.hashes = {}
        self.evidence = {}
        self.bound_evidence = {}
        self.audio_review_mode = 'strict'
        self.transcript_bindings = {}
        self.transcript_pending_keys = set()

    def problem(self, code, message, **fields):
        self.issues.append({'code': code, 'severity': 'error', 'message': message, **fields})

    def defer_review(self, code, message, **fields):
        self.pending.append({'code': code, 'severity': 'pending', 'message': message, **fields})

    def sha(self, path):
        identity = path_key(path)
        if identity not in self.hashes:
            with Path(path).open('rb') as stream:
                self.hashes[identity] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return self.hashes[identity]

    def audit_existing(self, checks):
        coverage = checks.get('coverage') or inspect_card_coverage(self.plan, required=True)
        sound = checks.get('sound') or inspect_sound_story(self.plan, required=True)
        subtitles = checks.get('subtitles') or inspect_subtitle_coverage(self.plan, required=True)
        layout_codes = {r['code'] for r in subtitles.get('layout', {}).get('issues', [])}
        for row in coverage.get('issues', []):
            if row['code'] in _LOCAL_CARD_PENDING:
                self.pending.append({**row, 'check': 'coverage'})
            else:
                self.problem('planning_' + row['code'], row.get('message', row['code']),
                             **{k: row[k] for k in ('path', 'at', 'group') if k in row})
        for row in sound.get('errors', []) + sound.get('pending', []):
            if row in sound.get('errors', []) or row['code'] in _FOUNDATION_SOUND_CODES:
                self.problem('planning_' + row['code'], row.get('message', row['code']),
                             **{k: row[k] for k in ('path', 'at', 'where') if k in row})
            else:
                self.pending.append({**row, 'check': 'sound'})
        for row in subtitles.get('issues', []):
            code = row['code']
            # Exact source-token mapping below supersedes the old baseline-cue
            # overlap check. Layout and explicitly missing material stay local.
            if code == 'subtitle_script_timing_provenance_missing':
                continue
            if code in _LOCAL_SUBTITLE_PENDING or code in layout_codes:
                self.pending.append({**row, 'check': 'subtitles'})
            else:
                self.problem('planning_' + code, row.get('message', code),
                             **{k: row[k] for k in ('path', 'at', 'subtitle_index', 'dialogue_id') if k in row})
        if (subtitles.get('expected_speech_count', 0) > 0 and
                subtitles.get('mapped_dialogue_count') == 0):
            self.problem('planning_dialogue_mapping_absent',
                         'No script dialogue has an adopted cue. Resolve actual matching material for this episode; marking every line unavailable does not establish a dialogue edit.',
                         path=self.plan.get('script_dialogue_path'))
        return {'coverage': coverage, 'sound': sound, 'subtitles': subtitles}

    def evidence_bindings(self):
        contract = self.plan.get('sound_story') or {}
        for row in (self.plan.get('card_coverage') or {}).get('files', []):
            if isinstance(row, dict) and row.get('evidence', {}).get('review_status') == 'synthetic_fixture':
                self.problem('planning_fixture_evidence',
                             'Replace this test card observation with a real use/exclude decision bound to current extracted evidence.',
                             path=row.get('path'))
        for index, row in enumerate(contract.get('evidence', [])):
            if not isinstance(row, dict):
                continue
            identity = row.get('id')
            if not _text(identity):
                continue
            if identity in self.evidence:
                self.problem('planning_duplicate_evidence', 'Give each observed source record a unique ID.', evidence_id=identity)
                continue
            self.evidence[identity] = row
            if row.get('review_status') == 'synthetic_fixture':
                self.problem('planning_fixture_evidence',
                             'Test placeholders cannot enter a production plan. Inspect the named source and replace this record with the actual observation.',
                             evidence_id=identity, path=row.get('media_path', row.get('source')))
                continue
            if row.get('type') not in ('frame', 'listening') or row.get('review_status') != 'observed':
                continue
            path = row.get('media_path', row.get('source'))
            first, last = row.get('source_start_seconds'), row.get('source_end_seconds')
            try:
                if not _text(path) or not Path(path).is_absolute():
                    raise ValueError('media_path must be an absolute source-media path, without a prose frame suffix')
                if not _number(first) or not _number(last) or not 0 <= first < last:
                    raise ValueError('source_start_seconds/source_end_seconds must identify the actually observed source window')
                if not _text(row.get('observation')):
                    raise ValueError('actual source observation is missing')
                if row.get('media_sha256', row.get('sha256')) != self.sha(path):
                    raise ValueError('media_sha256 does not match the current source bytes')
                if row['type'] == 'frame':
                    # The coverage validator has already verified extraction
                    # bytes. Link this picture observation to that same set.
                    decisions = (self.plan.get('card_coverage') or {}).get('files', [])
                    matching = [r for r in decisions if path_key(r.get('path', '')) == path_key(path)]
                    metadata = row.get('metadata_path')
                    if (not _text(metadata) or not matching or
                        not any(path_key(r.get('evidence', {}).get('metadata_path', '')) == path_key(metadata) for r in matching)):
                        raise ValueError('metadata_path must reference this source\'s verified card_coverage evidence set')
                    extracted = _read(metadata)
                    frame_paths = row.get('frame_paths')
                    known = {path_key(f['path']) for f in extracted.get('frames', [])}
                    if (not isinstance(frame_paths, list) or not frame_paths or
                        any(not _text(p) or path_key(p) not in known for p in frame_paths)):
                        raise ValueError('frame_paths must name the extracted images actually inspected')
                self.bound_evidence[identity] = (path_key(path), row['type'], first, last)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.problem('planning_observation_binding_invalid',
                             'Refresh only this source observation: ' + str(exc), evidence_id=identity, path=path)

    def observed_span(self, refs, path, kind, first, last):
        return _covers(first, last, [(a, b) for identity in refs
                       for source, typ, a, b in [self.bound_evidence.get(identity, (None, None, 0, 0))]
                       if source == path_key(path) and typ == kind])

    def scoped_native_tokens(self, record, fps, path):
        tokens, problems = native_tokens(record, fps)
        positions, diagnostics = _raw_word_details(record, fps, tokens, problems)
        if not problems:
            return tokens, positions
        identity, windows = path_key(path), []
        style = self.plan.get('style_contract') or {}
        excluded = {style.get('tail_video_index'), style.get('freeze_video_index')}
        for kind in ('video', 'audio'):
            for index, row in enumerate(self.plan.get(kind, [])):
                if (kind == 'video' and index in excluded) or (kind == 'audio' and row.get('role') not in DIALOGUE_ROLES):
                    continue
                if path_key(row.get('path', '')) != identity:
                    continue
                if (row.get('source_fps') != fps or not all(_number(row.get(k)) for k in ('in', 'out')) or
                    not 0 <= row['in'] < row['out']):
                    raise ValueError('Selected source windows need a common measured FPS and legal in/out')
                windows.append((row['in'] / fps, row['out'] / fps))
        required_ids = set()
        audios = self.plan.get('audio', [])
        for row in self.plan.get('planning_contract', {}).get('subtitle_timing', []):
            if not isinstance(row, dict):
                continue
            index = row.get('audio_index')
            if type(index) is int and 0 <= index < len(audios) and path_key(audios[index].get('path', '')) == identity:
                ids = row.get('token_ids')
                if isinstance(ids, list):
                    required_ids.update(t for t in ids if isinstance(t, str))
        blocking = []
        for row in diagnostics:
            spans = row['spans']
            unknown = not spans or any(value is None for value in spans)
            overlaps = not unknown and any(
                (first <= a < last if a == b else a < last - 1e-7 and b > first + 1e-7)
                for a, b in spans for first, last in windows)
            if not windows or unknown or overlaps or required_ids.intersection(row['token_ids']):
                blocking.append(row['code'])
                continue
            key = (identity, row['code'], tuple(row['token_ids']), tuple(spans))
            if key not in self.transcript_pending_keys:
                self.transcript_pending_keys.add(key)
                self.defer_review('planning_unused_native_word_pending',
                    'Native word defect is outside every adopted source window and displayed token mapping; review this unused source interval before adopting it.',
                    path=path, native_problem=row['code'], token_ids=row['token_ids'],
                    source_start_seconds=min(a for a, _ in spans),
                    source_end_seconds=max(b for _, b in spans), at=0)
        if blocking:
            raise ValueError('original native word timings are incomplete in an adopted or unknown window: ' +
                             ', '.join(dict.fromkeys(blocking)))
        return tokens, positions

    def bound_native_transcript(self, path, fps):
        """Verify source/text provenance without claiming the audio was heard.

        Use the same immutable native source record as subtitle timing. Even a
        source with no displayed cue needs its own record; a different clip's
        transcript or a current subtitle cannot stand in for it.
        """
        identity = path_key(path)
        cached = self.transcript_bindings.get((identity, fps))
        if cached is not None:
            return cached
        evidence_path = self.plan.get('subtitle_evidence_path')
        if not _text(evidence_path):
            raise ValueError('subtitle_evidence_path must bind the current native source transcription')
        evidence = _read(evidence_path)
        transcript = evidence['transcription']
        if self.sha(transcript['path']) != transcript.get('sha256'):
            raise ValueError('raw transcript bytes changed')
        raw = _read(transcript['path'])
        records = {path_key(row['path']): row for row in raw['files']}
        sources = {path_key(row['path']): row for row in evidence['sources']}
        if len(records) != len(raw['files']) or len(sources) != len(evidence['sources']):
            raise ValueError('duplicate native source identities')
        source, record = sources.get(identity, {}), records.get(identity)
        fact = source.get('fps_fact', {})
        if (not record or source.get('sha256') != self.sha(path) or
            source.get('raw_record_sha256') != digest(record) or
            fact.get('fps') != fps or not _text(fact.get('evidence')) or
            fact.get('origin') not in ('native', 'ffprobe', 'asset_metadata', 'native_transcription_properties')):
            raise ValueError('native transcript must bind the current media hash, raw source record and measured FPS')
        tokens, _ = self.scoped_native_tokens(record, fps, path)
        result = {'transcript_path': transcript['path'], 'token_count': len(tokens),
                  'uncertain_token_count': sum(token['uncertain'] for token in tokens)}
        self.transcript_bindings[(identity, fps)] = result
        return result

    def observed_sources(self):
        plan = self.plan
        contract = plan.get('sound_story') or {}
        reviews = {r.get('video_index'): r for r in contract.get('source_review', []) if isinstance(r, dict)}
        style = plan.get('style_contract') or {}
        excluded = {style.get('tail_video_index'), style.get('freeze_video_index')}
        decisions = {path_key(r['path']): r for r in (plan.get('card_coverage') or {}).get('files', []) if isinstance(r, dict) and _text(r.get('path'))}
        for index, video in enumerate(plan.get('video', [])):
            if not isinstance(video, dict) or index in excluded:
                continue
            review = reviews.get(index, {})
            refs = review.get('evidence_refs', [])
            fps = video.get('source_fps')
            if not _number(fps) or fps <= 0 or not all(_number(video.get(k)) for k in ('in', 'out')):
                self.problem('planning_source_timebase_missing', 'Read native source FPS and selected in/out before binding observations.', video_index=index)
                continue
            first, last = video['in'] / fps, video['out'] / fps
            path = video.get('path', '')
            if (review.get('picture_review') not in ('sampled', 'continuous') or
                not self.observed_span(refs, path, 'frame', first, last)):
                self.problem('planning_picture_observation_missing',
                             'Inspect this selected source window and bind the viewed extracted frame paths, current hash and source seconds.',
                             video_index=index, path=path, source_start_seconds=first, source_end_seconds=last)
            no_audio = False
            audio_extracted = False
            metadata_path = decisions.get(path_key(path), {}).get('evidence', {}).get('metadata_path')
            if metadata_path:
                try:
                    audio_status = _read(metadata_path).get('audio', {}).get('status')
                    no_audio = audio_status == 'no_audio_stream'
                    audio_extracted = audio_status == 'ok'
                except (OSError, ValueError, AttributeError):
                    pass
            if not no_audio and (review.get('audio_review') != 'listened' or
                                not self.observed_span(refs, path, 'listening', first, last)):
                fields = dict(video_index=index, path=path, source_start_seconds=first,
                              source_end_seconds=last, at=video.get('at', 0))
                assisted = self.audio_review_mode == 'evidence_assisted' and review.get('audio_review') == 'transcript_only'
                if assisted:
                    try:
                        if not audio_extracted:
                            raise ValueError('the selected source needs verified extracted audio')
                        # Card coverage has independently checked the WAV's
                        # existence/hash and its source-extraction identity.
                        binding = self.bound_native_transcript(path, fps)
                        self.defer_review('planning_audio_listening_pending',
                            'Editable rough cut uses observed picture and bound native transcription; source audio, embedded music and nonverbal sounds remain unlistened.',
                            **fields, **binding)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                        self.problem('planning_audio_evidence_missing', str(exc), **fields)
                else:
                    self.problem('planning_audio_observation_missing',
                                 'Bind real listening in strict mode; evidence-assisted mode requires an honest transcript_only review with current extracted audio and native source transcription.',
                                 **fields)
        cues = {r.get('cue_id'): r for r in contract.get('cues', []) if isinstance(r, dict)}
        for index, audio in enumerate(plan.get('audio', [])):
            if not isinstance(audio, dict) or audio.get('role') not in ('music', 'sfx'):
                continue
            fps = audio.get('source_fps')
            if not _number(fps) or fps <= 0 or not all(_number(audio.get(k)) for k in ('in', 'out')):
                self.problem('planning_cue_timebase_missing', 'Resolve the source-time window for this selected music/SFX cue.', audio_index=index)
                continue
            cue = cues.get(audio.get('cue_id'), {})
            first, last = audio['in'] / fps, audio['out'] / fps
            if (cue.get('audition_status') != 'auditioned' or
                not self.observed_span(cue.get('evidence_refs', []), audio.get('path', ''), 'listening', first, last)):
                fields = dict(audio_index=index, cue_id=audio.get('cue_id'), path=audio.get('path'),
                              source_start_seconds=first, source_end_seconds=last, at=audio.get('at', 0))
                if (self.audio_review_mode == 'evidence_assisted' and
                    cue.get('audition_status') == 'unverified' and _text(cue.get('reason'))):
                    self.defer_review('planning_cue_listening_pending',
                        'Unverified music/SFX candidate retained for the editable rough cut; suitability and audible hit timing require listening review. Reason: ' + cue['reason'],
                        **fields)
                else:
                    self.problem('planning_cue_audition_missing',
                                 'Bind actual audition evidence, or in evidence-assisted mode declare unverified with a specific selection reason; never relabel an unlistened cue auditioned.',
                                 **fields)

    def subtitle_timing(self):
        cues = self.plan.get('subtitles', [])
        rows = self.plan.get('planning_contract', {}).get('subtitle_timing', [])
        if not isinstance(rows, list):
            self.problem('planning_subtitle_timing_invalid', 'planning_contract.subtitle_timing must be an array of cue_index/audio_index/token_ids.')
            return
        if not cues and not rows:
            return
        try:
            evidence_path = self.plan.get('subtitle_evidence_path')
            if not _text(evidence_path):
                raise ValueError('subtitle_evidence_path is missing; prepare dialogue_evidence from the original native transcription')
            evidence = _read(evidence_path)
            transcript = evidence['transcription']
            if self.sha(transcript['path']) != transcript.get('sha256'):
                raise ValueError('raw transcript bytes changed; regenerate the affected dialogue evidence')
            raw = _read(transcript['path'])
            records = {path_key(r['path']): r for r in raw['files']}
            sources = {path_key(s['path']): s for s in evidence['sources']}
            if len(records) != len(raw['files']) or len(sources) != len(evidence['sources']):
                raise ValueError('duplicate raw transcript/source evidence identities')
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.problem('planning_subtitle_evidence_missing', str(exc), path=self.plan.get('subtitle_evidence_path'))
            return
        mapped, used_tokens, token_cache = set(), set(), {}
        for row in rows:
            ci = row.get('cue_index') if isinstance(row, dict) else None
            ai = row.get('audio_index') if isinstance(row, dict) else None
            try:
                if type(ci) is not int or not 0 <= ci < len(cues) or ci in mapped:
                    raise ValueError('cue_index must identify exactly one displayed cue, without duplicates')
                mapped.add(ci)
                audios = self.plan.get('audio', [])
                if type(ai) is not int or not 0 <= ai < len(audios) or audios[ai].get('role') not in DIALOGUE_ROLES:
                    raise ValueError('audio_index must identify the adopted dialogue/original audio segment')
                audio, cue = audios[ai], cues[ci]
                sf, tf = audio.get('source_fps'), self.plan.get('fps')
                if not _number(sf) or sf <= 0 or not _number(tf) or tf <= 0:
                    raise ValueError('source and timeline FPS facts are required')
                identity = path_key(audio['path'])
                source, record = sources.get(identity, {}), records.get(identity)
                fact = source.get('fps_fact', {})
                if fact.get('fps') != sf:
                    raise ValueError('each adopted segment must use the independently recorded source FPS')
                if identity not in token_cache:
                    if (source.get('sha256') != self.sha(audio['path']) or
                        not record or source.get('raw_record_sha256') != digest(record) or
                        fact.get('fps') != sf or fact.get('origin') not in ('native', 'ffprobe', 'asset_metadata', 'native_transcription_properties')):
                        raise ValueError('dialogue evidence must bind current source bytes, raw record and independently observed FPS')
                    token_cache[identity] = self.scoped_native_tokens(record, sf, audio['path'])
                tokens, raw_positions = token_cache[identity]
                ids = row.get('token_ids')
                if not isinstance(ids, list) or not ids or any(not _text(t) for t in ids) or len(set(ids)) != len(ids):
                    raise ValueError('token_ids must name the ordered original word tokens for this cue')
                lookup = {t['id']: (i, t) for i, t in enumerate(tokens)}
                if any(t not in lookup for t in ids):
                    raise ValueError('token_ids refer to unknown original words; read the saved dialogue evidence tokens')
                positions = [raw_positions[t] for t in ids]
                if positions != list(range(positions[0], positions[-1] + 1)):
                    raise ValueError('cue tokens must follow the contiguous original word order')
                if any((ai, t) in used_tokens for t in ids):
                    raise ValueError('a source word is assigned to more than one cue in this audio segment')
                first = lookup[ids[0]][1]['source_start_seconds']
                last = lookup[ids[-1]][1]['source_end_seconds']
                if first < audio['in'] / sf - 1e-7 or last > audio['out'] / sf + 1e-7:
                    raise ValueError('cue word window lies outside the adopted audio source range')
                start = audio['at'] + (first - audio['in'] / sf) * tf
                end = audio['at'] + (last - audio['in'] / sf) * tf
                if abs(cue['start'] - start) > 1 or abs(cue['end'] - end) > 1:
                    raise ValueError(f'cue frames must match original word mapping within one frame; expected {start:g}..{end:g}, found {cue["start"]}..{cue["end"]}')
                used_tokens.update((ai, t) for t in ids)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                self.problem('planning_subtitle_timing_unverified', str(exc), subtitle_index=ci,
                             audio_index=ai, path=self.plan.get('subtitle_evidence_path'))
        for ci in set(range(len(cues))) - mapped:
            self.problem('planning_subtitle_timing_missing',
                         'Map this cue to audio_index and ordered raw token_ids from subtitle_evidence_path; do not distribute script lines evenly.',
                         subtitle_index=ci, path=self.plan.get('subtitle_evidence_path'))


def inspect_planning_readiness(plan, *, required=False, checks=None):
    """Check a production contract; optional cached reports avoid duplicate IO.

``checks`` is internal to preflight and must be the checks for this exact plan;
it is never loaded from a plan or trusted as user-supplied validation.
"""
    contract = plan.get('planning_contract') if isinstance(plan, dict) else None
    active = required or contract is not None
    if not active:
        return {'schema_version': 1, 'status': 'ready', 'applicable': False, 'issues': [], 'pending': [],
                'meaning': 'Legacy plan not assessed by the task-v1 planning gate.'}
    audit = _Inspection(plan)
    try:
        if not isinstance(plan, dict):
            raise ValueError('Plan must be an object')
        if not isinstance(contract, dict) or contract.get('schema_version') != 1 or contract.get('workflow') != WORKFLOW:
            raise ValueError('planning_contract requires schema_version=1 and workflow=task-v1; load the task planning packet')
        mode = contract.get('audio_review_mode', 'strict')
        if mode not in AUDIO_REVIEW_MODES:
            raise ValueError('planning_contract.audio_review_mode must be strict or evidence_assisted')
        audit.audio_review_mode = mode
        audit.audit_existing(checks or {})
        audit.evidence_bindings()
        audit.observed_sources()
        audit.subtitle_timing()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        audit.problem('planning_contract_invalid', str(exc))
    return {'schema_version': 1, 'status': 'planning_incomplete' if audit.issues else 'ready',
            'applicable': True, 'issues': audit.issues, 'pending': audit.pending,
            'audio_review_mode': audit.audio_review_mode,
            'meaning': 'Evidence-bound planning readiness only; not visual, listening or final-film acceptance.'}
