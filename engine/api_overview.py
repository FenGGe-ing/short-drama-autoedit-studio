"""One authorized API episode pass. Only the original camera checks can release a cut."""
import base64
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

if __package__:
    from . import api_episode as ae, episode_context, local_evidence as le, visual_review as review
    from .native.state import check_cancel
    from .picture_join import hard_cuts
else:
    import api_episode as ae
    import episode_context
    import local_evidence as le
    import visual_review as review
    from native.state import check_cancel
    from picture_join import hard_cuts


_GUIDE = (
    'lines 每行为[行号,剧本人物,实说对白,可选剧本动作]。相邻集仅作背景。'
    'turns 按行号从小到大选至多六句关键对白概括本集转折，每行限一次。'
    'line 取实说行号，quote 连续照抄该句中可唯一定位的短语，beat 用一句话简述剧情，'
    'pace 选 fast、normal 或 hold。无依据就留空数组，不生成时间码。'
)
_BOARDS = '每张拼图前给出唯一 id、所选对白行号和切镜源帧。clips 每个 id 只答一次，不跨图引用帧。'
_CLIP_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError)
_PATH = re.compile(r'(?i)(?:file:/+|[a-z]:[\\/]|\\\\[^\\\s]+\\|(?<!\w)/(?:home|users|mnt|tmp|var|volumes)/)[^\r\n，。！？；]*')


def _text(value):
    return _PATH.sub('[路径]', value)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _image(media, data):
    uri = 'data:image/' + media + ';base64,' + base64.b64encode(data).decode('ascii')
    return dict(type='image_url', image_url=dict(url=uri))


def _schema(ids, mode, spoken):
    # A single shared shape keeps the schema short. Check frame membership per board below.
    clip = review._object(id=dict(type='string'))
    if ids:
        fields = review.decision_schema([], mode)['properties']
        fields['review']['items']['properties']['frame'] = dict(type='integer', minimum=0)
        clip = review._object(id=review._choice(*ids), **fields)
    turn = review._object(line=dict(type='integer', minimum=1),
                          quote=dict(type='string', minLength=1, maxLength=24),
                          beat=dict(type='string', minLength=1, maxLength=32),
                          pace=review._choice('fast', 'normal', 'hold'))
    return review._object(clips=dict(type='array', items=clip, maxItems=len(ids)),
                          turns=dict(type='array', items=turn, maxItems=min(6, len(spoken))))


def _background(job, lines, spoken, story):
    """Use only the same short, linked script references allowed in scoring."""
    episode = str(job.get('episode', ''))
    if not episode.isdecimal() or not story or not spoken:
        return {}
    allowed = set(le.model_policy.cache_scope(job)[1] or ())
    neighbors = {n: {i: {k: _text(v) for k, v in episode_context._brief(line).items()}
                     for i, line in enumerate(script)}
                 for n, script in story.items()
                 if type(n) is int and str(n) in allowed and 0 < abs(n - int(episode)) <= 2}
    if not neighbors:
        return {}
    # Do not pass the job itself. It may contain prosody and unselected scene information.
    scope = dict(_script_scope=allowed, _score_episode=int(episode), _score_neighbors=neighbors)
    anchors = [SimpleNamespace(basis='speech', line=n, text=text, speaker=lines[n-1].get('speaker', ''))
               for n, text in spoken.items()]
    return episode_context.music_background(scope, anchors)


def _brief(turns, spoken):
    counts = Counter(t['line'] for t in turns)
    result = []
    for turn in sorted(turns, key=lambda t: t['line']):
        n, quote, beat = turn['line'], turn['quote'].strip(), turn['beat'].strip()
        if (n in spoken and counts[n] == 1 and le.clean(quote)
                and 0 <= spoken[n].find(quote) == spoken[n].rfind(quote)
                and le.clean(beat) and not re.search(r'\d+[:：]\d+|\d+\s*[秒帧]|[\r\n]', beat)
                and '[路径]' not in quote and not _PATH.search(beat)
                and not le.model_answer.incomplete_explanation(beat, 32)):
            result.append(dict(line=n, quote=quote, beat=beat, pace=turn['pace']))
    return dict(turns=result)


def _needs_board(row, selected, mode):
    # Match local_evidence.visual's coverage before grouping requests.
    return mode in ('thorough', 'ultra') or selected and (
        selected[0]['a'] >= .9 or row['duration'] - selected[-1]['b'] >= 1 or hard_cuts(row)
        or any(b['a'] - a['b'] >= .8 for a, b in zip(selected, selected[1:])))


def _unconfirmed(record, warnings, error):
    reason = str(error) if isinstance(error, review.ReviewNeeded) else '画面依据不足。'
    record.update(status='review', reason=reason)
    warnings.append(record['source'] + ' ' + reason + '沿用同期画面并标记复核。')


def _validated(first, answers, schema, samples, context, profile):
    """Replay in memory through visual_review.decide, including its uncertainty and brand guards."""
    replies = iter([first, *answers])

    def replay(_route, _payload):
        message = dict(role='assistant', content=_json(next(replies)))
        return dict(choices=[dict(finish_reason='stop', message=message)])

    return review.decide(replay, b'', schema, samples, context, lambda item: (), profile)


def _accept(job, work, row, source, record, context, first, intake, warnings):
    """Bind all deferred answers to this one source, even if the second pass reorders them."""
    samples = record['samples']
    schema = review.decision_schema(samples, intake['method'])
    if not le.model_transport._matches(first, schema):
        raise review.ReviewNeeded('画面判断或复核源帧与拼图不符。')
    targets = list(review.requests_for_details(first['review'], context))
    answers = [None] * len(targets)

    def commit():
        le._verify_visual_source(source)
        decision, details = _validated(first, answers, schema, samples, context, job['model_profile'])
        if not le._valid_visual_decision(decision):
            raise review.ReviewNeeded('画面依据不完整。')
        if decision['silent_use'] == 'drop':
            edges = [0, *hard_cuts(row), row['n']]
            if any(not any(a <= f < b for f, _ in samples) for a, b in zip(edges, edges[1:])):
                raise review.ReviewNeeded('尚有未观察的源镜头。')
        row['visual'], row['visual_details'] = decision, details
        record.pop('reason', None)
        record.update(status='confirmed', details=details)
        intake['clips_confirmed'] += 1
        intake['failed'] = intake['clips_confirmed'] < intake['clips_opened']

    def receive(index, answer):
        if answers[index] is not None:
            return
        answers[index] = answer
        if all(value is not None for value in answers):
            try:
                commit()
            except _CLIP_ERRORS as error:
                _unconfirmed(record, warnings, error)

    if not targets:
        commit()
        return
    record['reason'] = '原帧局部尚未核实。'
    pending = []
    for target in targets:
        check_cancel(job, work)
        le._verify_visual_source(source)
        views = review.native_views(source, job['ffmpeg'], target)
        le._verify_visual_source(source)
        frame = target['frame']
        text = review.DETAIL_PROMPT + f' 源帧 F{frame}，核查问题「{_text(target["question"])}」'
        content = [dict(type='text', text=text), *(_image(*view) for view in views)]
        settings = review._settings('camera_detail', review.detail_schema(frame))
        pending.append(dict(messages=[dict(role='user', content=content)], response_format=settings['response_format']))
    for i, payload in enumerate(pending):
        ae.queue_review(job, payload, partial(receive, i))


def run(job, work, rows, lines, groups, story, report):
    """Collect all boards first. No per-source network fallback, including on API errors."""
    if not le.is_api(job.get('model_profile')) or not ae.active(job):
        raise ValueError('整集画面核对需要已授权的 API 任务。')
    check_cancel(job, work)
    allowed = review.authorized_sources(job)
    paths = {row['path'] for row in rows}
    if (len(paths) != len(rows) or not all(allowed(path) for path in paths)
            or any(g['row']['path'] not in paths for g in groups or ())):
        raise review.ReviewNeeded('素材重复或不在本集外接授权范围内。')

    chosen = defaultdict(list)
    spoken = defaultdict(str)
    for group in groups or ():
        n = group['line']
        if type(n) is not int or not 1 <= n <= len(lines):
            raise review.ReviewNeeded('所选对白与本集行号不符。')
        chosen[group['row']['path']].append(group)
        spoken[n] += group['text']
    dialogue = []
    for n, text in sorted(spoken.items()):
        line = lines[n-1]
        spoken[n] = _text(text)
        entry = [n, _text(episode_context._actor(line)), spoken[n]]
        if line.get('action_before'):
            entry.append(_text(line['action_before'])[-55:])
        dialogue.append(entry)
    data = dict(lines=dialogue, **_background(job, lines, spoken, story))
    script = '\n'.join(' '.join(entry[1:]) for entry in dialogue)
    mode = job.get('analysis_mode', 'balanced')
    warnings = report.setdefault('warnings', [])
    records, boards, content = [], {}, []
    for row in rows:
        check_cancel(job, work)
        row.update(visual={}, visual_details=[])
        selected = sorted(chosen[row['path']], key=lambda g: g['a'])
        if groups is not None and not _needs_board(row, selected, mode):
            continue
        key = f'V{len(records)+1}'
        record = dict(id=key, source=Path(row['path']).name, status='review')
        records.append(record)
        try:
            source = row
            if row.get('source_state') is None:
                source = dict(row, source_state=le.file_state(row['path']))
            le._verify_visual_source(source)
            samples = le._visual_samples(row, selected, mode, external=True)
            record.update(samples=samples, frame_count=len(samples))
            if not samples:
                raise review.ReviewNeeded('没有可核对的源帧。')
            cuts = [f for f in hard_cuts(row) if samples[0][0] < f <= samples[-1][0]]
            context = review.context_for(job, selected, script, cuts, external=True)
            shot = le.montage(source, job['ffmpeg'], samples)
            label = dict(id=key, lines=list(dict.fromkeys(g['line'] for g in selected)), cuts=cuts)
            content.extend([dict(type='text', text=_json(label)), _image('jpeg', shot)])
            boards[key] = (row, source, record, context)
        except _CLIP_ERRORS as error:
            _unconfirmed(record, warnings, error)

    intake = dict(method=mode, clips_considered=len(rows), clips_opened=len(records),
                  clips_confirmed=0, failed=bool(records), clips=records)
    if not boards and not spoken:
        ae.set_brief(job, dict(turns=[]))
        return intake
    check_cancel(job, work)
    for _, source, _, _ in boards.values():
        le._verify_visual_source(source)
    prompt = _GUIDE + (_BOARDS + review.PROMPT if boards else '本轮无拼图，clips 填 []。') + '\n' + _json(data)
    content.insert(0, dict(type='text', text=prompt))
    schema = _schema(boards, mode, spoken)
    result = ae.ask(job, work, 'episode_overview', content, schema)
    ae.set_brief(job, _brief(result['turns'], spoken))
    by_id = defaultdict(list)
    for answer in result['clips']:
        by_id[answer['id']].append(answer)
    for key, (row, source, record, context) in boards.items():
        check_cancel(job, work)
        try:
            if len(by_id[key]) != 1:
                raise review.ReviewNeeded('整集判断缺少该素材或编号重复。')
            first = {k: v for k, v in by_id[key][0].items() if k != 'id'}
            _accept(job, work, row, source, record, context, first, intake, warnings)
        except _CLIP_ERRORS as error:
            _unconfirmed(record, warnings, error)
    return intake
