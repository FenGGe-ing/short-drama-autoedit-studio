"""Explain the independent score pipeline without copying editorial text or paths to status."""
from collections import Counter


def describe_sources(request, job, library):
    sources = {}
    for role, files in zip(('music', 'sfx'), library):
        if not request.get('include_' + role, True):
            continue
        # Directory / Markdown expansion consumes *_file. Use the actual
        # selection, including for requests that also had a dormant manual path.
        mode = job.get('_library_sources', {}).get(role)
        if not mode:
            mode = ('virtual' if role in job.get('_virtual_audio', {}) else
                    'manual' if request.get(role + '_file') else 'automatic')
        sources[role] = dict(mode=mode, candidates=len(files))
    return sources


def remember_music(job, specs):
    # The batch shares this set. A failed/cancelled draft must not consume a song.
    from music_history import file_key
    from music_score import BatchMusicPool
    batch = job.get('_batch_music_pool')
    if job.get('_score_workspace') and isinstance(batch,BatchMusicPool):
        batch.remember_recordings(specs)
    paths = job.get('_previous_music_paths')
    if paths is not None:
        paths.update(file_key(row.get('library_source') or row['path'])
                     for row in specs if row.get('role') == 'music')


def remember_effects(job, specs, report, *, frames=None):
    """Count only effects that survived isolation, placement and native readback."""
    history = job.get('_batch_sfx_history')
    if history is None:
        return
    # Keep distance on the 25 fps planning clock. A long timeline with no
    # effects still separates the previous ending from the next opening.
    timed = type(frames) is int and frames > 0
    if timed:
        for previous in history:
            if isinstance(previous, dict) and type(previous.get('frames_to_next')) is int:
                previous['frames_to_next'] += frames
    from music_history import file_key
    from collections import defaultdict, deque
    receipts = defaultdict(deque)
    for row in report.get('sound_events', {}).get('events', ()):
        if row.get('status') == 'added' and row.get('library_source'):
            receipts[file_key(row['library_source'])].append(row)
    for spec in sorted((x for x in specs if x.get('role') == 'sfx'),
                       key=lambda x: x.get('record_start_s', 0)):
        source = spec.get('library_source') or spec.get('path')
        if not source:
            continue
        matched = receipts[file_key(source)]
        row = dict(matched.popleft()) if matched else {}
        row.update(status='added', library_source=str(source))
        for field in ('library_provenance', 'asset_id', 'recording_id'):
            if spec.get(field):
                row[field] = spec[field]
        digest = (spec.get('sfx_source_version') or {}).get('sha256')
        if digest and not (row.get('library_provenance') or {}).get('sha256'):
            row['library_provenance'] = dict(row.get('library_provenance') or {}, sha256=digest)
        if 'attack_frame' in spec:
            row['record_frame'] = spec['attack_frame']
        if timed and type(row.get('record_frame')) is int and 0 <= row['record_frame'] < frames:
            row['frames_to_next'] = frames - row['record_frame']
        if 'event_type' in spec:
            row['type'] = spec['event_type']
        history.append(row)


def selection_summary(report, sources, specs):
    summary = dict(sources=sources)
    if 'sfx' in sources and 'favorite_sfx' in report:
        summary['sources'] = dict(sources, sfx=dict(sources['sfx'],candidates=report['favorite_sfx']['available']))
    if 'music' in sources:
        plan = report.get('music_plan', {})
        narrative = plan.get('narrative_analysis', {})
        summary['music'] = dict(
            sections=len(plan.get('sections', [])),
            windows=len(narrative.get('music_windows', [])),
            continued=len(narrative.get('continued_turns', [])),
            auditioned=len({candidate['path'] for entry in plan.get('auditions', [])
                            for candidate in entry.get('candidates', []) if candidate.get('path')}),
            explicit=bool(plan.get('single_requested_music')),
            retained=len(plan.get('source_music', [])),
            planned_songs=plan.get('song_count'),
            recording_reason=(plan.get('recording_plan') or {}).get('reason', ''),
        )
    if 'sfx' in sources:
        spots = report.get('editorial_sound_spots', {})
        events = report.get('sound_events', {})
        proposed = spots.get('raw_proposals')
        if proposed is None and spots.get('density_40s') and spots.get('mode') == 'qwen_editorial':
            proposed = sum(block.get('proposed', 0) for block in spots['density_40s'])
        rejected = sum(row.get('group', 'hits') == 'hits' for row in spots.get('rejected', []))
        skips = Counter(row.get('reason_code') or 'other' for row in events.get('events', [])
                        if row.get('status') == 'skipped')
        summary['sfx'] = dict(
            model_used=bool(spots.get('model_used')), proposal_status=spots.get('proposal_status'),
            proposed=proposed, rejected=rejected,
            accepted=len(spots.get('events', [])), retained=events.get('source_retained', 0),
            skipped=dict(skips), planned=sum(row.get('role') == 'sfx' for row in specs),
        )
    return summary


def _music_note(data, count, songs):
    if songs < 2 and data.get('recording_reason'):
        return data['recording_reason']
    if data['explicit']:
        return '已指定单首音乐，按原曲铺设'
    if not songs:
        return '保留片中已有音乐' if data['retained'] else '本次没有新增配乐'
    if count == 1:
        return '当前来源仅有 1 首可选音乐'
    sections, windows = data['sections'], data['windows']
    note = f'{sections} 个剧情段，安排 {windows} 个配乐段'
    if songs == 1:
        if windows > 1:
            note += '，最终沿用同一首曲子'
        elif data['continued']:
            note += f"，{data['continued']} 处判断为续用原曲"
        elif sections <= 1:
            note += '，未判断出独立换曲点'
    return note


_SKIP_REASONS = {
    'no_candidate': '缺少相符音色', 'candidate_unavailable': '候选文件不可用',
    'protected': '落在受保护片段内', 'occupied': '原有片段占用落点',
    'preview_error': '混音预览未完成', 'tail_space': '尾音空间不足',
    'mix_headroom': '部分落点混音余量不足，已保留现有声音',
    'duplicate': '落点重复', 'duration': '音效时长不合适',
}


def _sfx_note(data, count, added):
    accepted, rejected = data['accepted'], data['rejected']
    if not count:
        return '当前来源没有可用音效，请查看素材与模板'
    if data['proposal_status'] == 'no_candidates':
        return '缺少可核实的字音或画格，未进入音效选材'
    if not data['model_used'] and not accepted:
        return '模型未完成音效判断，请查看任务日志'
    if not accepted and not added:
        if data['proposed'] == 0:
            return '模型没有提名音效落点'
        if rejected or data['proposal_status'] == 'rejected':
            # A single proposal can fail several checks. Never count rejected
            # image descriptions or individual checks as extra sound proposals.
            count = data['proposed']
            return f'{count} 个提名未通过落点核对' if count else '提名未通过落点核对'
        return '没有核实到合适的音效落点'
    parts = [f'{accepted} 个落点通过核对']
    if data['retained']:
        parts.append(f"{data['retained']} 处保留已有声音")
    if data['planned'] > added:
        parts.append(f"{data['planned'] - added} 处未通过原声复核")
    if data['skipped']:
        code = max(data['skipped'], key=data['skipped'].get)
        parts.append(_SKIP_REASONS.get(code, '有落点未通过选材或混音核对'))
    return '，'.join(parts)


def result_details(summary, specs):
    """Counts here refer only to clips remaining after the last A1 isolation check."""
    result = {}
    if 'music' in summary:
        songs = len({s.get('library_canonical_sha256') or s.get('library_source') or s['path']
                     for s in specs if s.get('role') == 'music'})
        count = summary['sources']['music']['candidates']
        result.update(music_songs=songs, music_note=_music_note(summary['music'], count, songs))
    if 'sfx' in summary:
        added = sum(s.get('role') == 'sfx' for s in specs)
        count = summary['sources']['sfx']['candidates']
        data = summary['sfx']
        layers = sum(s.get('role') == 'sfx' and bool(s.get('scene_layer')) for s in specs)
        note = _sfx_note(data, count, added)
        if layers:
            parts = [note] if data['accepted'] else []
            parts.append(f'实帧核实后加入 {layers} 段环境声或动作声')
            note = '，'.join(parts)
        result['sfx_note'] = note
    return result
