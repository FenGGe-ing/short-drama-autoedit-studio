"""Accept an episode plan once under the task lock. Reading never changes a plan."""
import hashlib
import json
import math
import re
import stat
from functools import lru_cache
from pathlib import Path

if __package__:
    from . import audio_track_contract as tracks
    from .native import state
    from .task_recovery import episode_id
else:
    import audio_track_contract as tracks
    from native import state
    from task_recovery import episode_id


_PLAN = '剪辑决定.json'
_RECEIPT = '剪辑决定凭据.json'


def _check(ok, reason):
    if not ok:
        raise ValueError('剪辑决定核对失败：' + reason)


def _unique(pairs):
    result = dict(pairs)
    _check(len(pairs) == len(result), '记录含重复字段')
    return result


def _read(path, *, optional=False):
    try:
        text = path.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        if optional:
            return None
        raise ValueError(f'缺少已保存的{path.name}，请核对原任务') from None
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'{path.name} 不完整或格式错误，请保留原记录并核对') from exc
    _check(isinstance(obj, dict), path.name + ' 应为对象')
    return obj


def _digest(value):
    # Same canonical JSON as the new-project and append journals.
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _rows(value, label):
    _check(isinstance(value, list) and all(isinstance(r, dict) for r in value),
           label + ' 应为记录数组')
    return value


def _number(n):
    return type(n) in (int, float) and math.isfinite(n) and n >= 0


def _version_state(source):
    saved = source.get('state')
    _check(isinstance(saved, list) and len(saved) == 3 and all(type(n) is int for n in saved),
           '源素材属性记录无效')
    return saved


def _check_versions(versions, selected, *, label='源片'):
    """A same-name replacement must not inherit another recording's cuts."""
    checked = set()
    for source in _rows(versions, '源素材版本'):
        file = Path(source['path']).resolve()
        _check(file in selected and file not in checked, '源素材版本与入选片段不匹配')
        checked.add(file)
        saved = _version_state(source)
        try:
            current = file.stat()
            _check(stat.S_ISREG(current.st_mode), f'{label}路径不是文件。{file.name}')
            now = [current.st_size, current.st_mtime_ns, current.st_ctime_ns]
            if now == saved:
                continue
            reason = f'{label}已被替换，请恢复原文件或新建任务。{file.name}'
            _check(saved[0] == current.st_size, reason)
            # If only the timestamps changed, verify content once on this
            # exceptional path. Normal recovery reads no large media files.
            with file.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            after = file.stat()
            _check(digest == source['sha256'] and now == [
                after.st_size, after.st_mtime_ns, after.st_ctime_ns], reason)
        except OSError as exc:
            raise ValueError(f'无法核对已入选的{label}，请检查原路径。{file.name}') from exc
    _check(checked == selected, '部分入选素材缺少版本记录')


def _clip(clip, label):
    start, end = clip.get('source_in_s'), clip.get('source_out_s')
    at = clip.get('record_start_s')
    _check(isinstance(clip.get('path'), str) and clip['path'].strip(), label + '缺少路径')
    _check(_number(start) and _number(end) and start < end and _number(at), label + '源区间或时间线位置无效')
    if 'source_fps' in clip:
        _check(_number(clip['source_fps']) and clip['source_fps'] > 0, label + '帧率无效')
    length = clip.get('record_length_frames')
    if 'record_length_frames' in clip or clip.get('music_reference') == 'original':
        _check(type(length) is int and length > 0, label + '帧数无效')
    return round(at * 25), length


def _check_sources(job, report, edit, episode):
    # Resolve each distinct source only once per validation, never read its media bytes.
    @lru_cache(maxsize=None)
    def path(name):
        _check(isinstance(name, (str, Path)) and str(name).strip(), '素材路径为空')
        return Path(name).resolve()

    root = path(job['media']) if job.get('media') else None
    allowed = None
    if 'media_files' in job:
        files = job['media_files']
        _check(isinstance(files, (list, tuple)) and files, '本集原始素材清单无效')
        allowed = {path(name) for name in files}
    _check(root is not None or allowed, '缺少本集素材归属信息')

    def owned(p):
        if root and p != root and root not in p.parents:
            return False
        if allowed is not None:
            return p in allowed
        # Pre-selector jobs used one flat episode folder. Nested paths need a
        # matching source observation from the episode's planner report.
        return p == root or p.parent == root or 'sources' in report

    if 'sources' in report:
        seen = {path(s.get('path')) for s in _rows(report['sources'], '规划素材')}
        _check(seen and all(owned(p) for p in seen), '规划报告中有非本集原片')
        allowed = seen

    def replacement(row, source, at, length):
        # A picture revision can draw on another episode, never its dialogue.
        if not root or row.get('has_audio') is not False or not row.get('source_fps'):
            return False
        fps = row['source_fps']
        first, last = (round(row[k] * fps) for k in ('source_in_s', 'source_out_s'))
        fixes = job.get('_picture_fixes', job.get('picture_fixes', []))
        for fix in _rows(fixes, '画面修正'):
            if episode_id(fix.get('episode', episode)) != episode:
                continue
            src, old = fix['source'], fix['from']
            if root not in source.parents or path(root / src['path']) != source:
                continue
            original = path(root / old['path'])
            if not owned(original) or first < src['in_frame']:
                continue
            if 'picture_fixes' not in report:
                return first == src['in_frame']
            for proof in _rows(report['picture_fixes'], '画面修正记录'):
                if (path(proof['replacement_source']) == source and path(proof['previous_source']) == original
                        and proof['previous_frames'] == [old['in_frame'], old['out_frame']]
                        and proof['replacement_frames'][0] == src['in_frame']
                        and first < last <= proof['replacement_frames'][1]
                        and proof['timeline_frames'][0] <= at < at + length <= proof['timeline_frames'][1]):
                    return True
        return False

    total = edit.get('timeline_frames')
    _check(type(total) is int and total > 0 and edit.get('fps', 25) == 25, '时间线帧数或帧率无效')
    cursor = 0
    for row in edit['segments']:
        at, length = _clip(row, '画面')
        _check(at == cursor and length, '画面不连续或缺少时长')
        p = path(row['path'])
        _check(owned(p) or replacement(row, p, at, length), '画面不属于本集或指定修正：' + p.name)
        cursor += length
    _check(cursor == total, '画面总帧数不符')
    for row in _rows(edit.get('dialogue_segments', []), '同期声'):
        at, length = _clip(row, '同期声')
        _check(owned(path(row['path'])), '同期声不属于本集')
        _check(at < total and (length is None or at + length <= total), '同期声超出正片')
    for cue in _rows(edit.get('subtitles'), '字幕'):
        a, b = cue.get('start_s'), cue.get('end_s')
        _check(_number(a) and _number(b) and a < b <= total / 25 + 1e-9
               and isinstance(cue.get('text'), str) and cue['text'].strip(), '字幕时间或文本无效')
        if 'source' in cue:
            _check(owned(path(cue['source'])), '字幕引用非本集原声')
    if 'selected_source_versions' in report:
        selected = {path(row['path']) for key in ('segments','dialogue_segments') for row in edit.get(key, [])}
        _check_versions(report['selected_source_versions'], selected)


def _original_sfx(row, total, versions):
    _check(row.get('sfx_reference') == 'original' and row.get('role') == 'sfx'
           and not row.get('music_reference'), '原文件音效的引用方式或用途无效')
    source = Path(row['path'])
    version = row.get('sfx_source_version')
    _check(source.is_absolute() and row.get('library_source') == row['path']
           and isinstance(version, dict) and version.get('path') == row['path'],
           '音效原文件、素材库与版本记录的绝对路径不一致')

    def frame(key):
        value = row.get(key)
        _check(_number(value) and abs(value * 25 - round(value * 25)) < 1e-5,
               '原文件音效区间须对齐 25 帧时间基')
        return round(value * 25)

    first, stop = frame('source_in_s'), frame('source_out_s')
    _check((first, stop) == (frame('library_source_in_s'), frame('library_source_out_s')),
           '音效源入出点与素材库选段不一致')
    length = row.get('record_length_frames')
    _check(length is not None and stop - first == length, '音效原文件选段与计划帧数不符')
    _check(frame('record_start_s') + length <= total, '原文件音效超出正片')

    digest = version.get('sha256')
    _check(isinstance(digest, str) and re.fullmatch(r'[0-9a-fA-F]{64}', digest), '音效原文件摘要无效')
    # Several independent trims can share one recording. Verify its bytes at
    # most once per validation, and never let a later row mask a conflicting version.
    key = source.resolve()
    proof = dict(path=str(key), state=_version_state(version), sha256=digest.lower())
    _check(versions.setdefault(key, proof) == proof, '同一音效原文件的版本记录不一致')


def _check_audio(edit):
    songs = set()
    effects = {}
    for row in edit['audio']:
        _clip(row, '配乐音效')
        role = tracks.audio_role(row.get('role'))
        if row.get('sfx_reference') == 'original' or 'sfx_source_version' in row:
            _original_sfx(row, edit['timeline_frames'], effects)
        if 'library_source' in row:
            name = row['library_source']
            _check(isinstance(name, str) and name.strip(), '音乐音效来源无效')
            if role == '配乐':
                songs.add(Path(name))
    if effects:
        _check_versions(list(effects.values()), set(effects), label='音效原文件')
    if 'music_plan' in edit:
        music = edit['music_plan']
        _check(isinstance(music, dict), '配乐计划无效')
        sources = set()
        for cue in _rows(music.get('cues', []), '配乐分段'):
            name = cue.get('library_source')
            _check(isinstance(name, str) and name.strip(), '配乐分段缺少来源')
            sources.add(Path(name))
        _check(sources == songs, '配乐计划与音频来源不一致')
    if 'audio_track_contract' in edit:
        contract = edit['audio_track_contract']
        _check(isinstance(contract, dict) and type(contract.get('tail_has_audio')) is bool, '音轨计划无效')
        tracks.expected_names(edit, contract['tail_has_audio'])


@lru_cache(maxsize=4)
def _journal_index(path, signature):
    """Keep only the binding index, never the multi-megabyte timeline snapshots."""
    journal = _read(path)
    records = {}
    for key, record in journal.get('episodes', {}).items():
        number = episode_id(key)
        _check(number not in records and isinstance(record, dict), '制作记录的集号重复或格式不符')
        records[number] = record.get('plan_sha256') if 'plan_sha256' in record else None
        if 'plan_sha256' in record:
            _check(isinstance(records[number], str) and records[number], '制作记录的计划摘要格式不符')
    return journal.get('task_id'), records


def _check_history(job, work, episode, digest):
    # Before the first native write a legacy plan may have no journal at all.
    root = work.parent.parent if work.parent.name == '分集' else work
    if root != work:
        _check(episode_id(work.name) == episode, '工作目录集号不匹配')
    config = _read(root / 'job.json', optional=True)
    if config is not None:
        _check(config.get('id') == job.get('id'), '工作目录属于其他任务')
    for name in ('新工程制作记录.json', '当前工程追加记录.json'):
        path = root / 'resolve' / name
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        owner, records = _journal_index(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        _check(owner == job.get('id'), '制作记录属于其他任务')
        if records.get(episode) is not None:
            _check(records[episode] == digest, '与原生制作记录的计划摘要不符')


def _validate(job, work, edit):
    episode = episode_id(job.get('episode'))
    report = _read(work / 'planner_report.json', optional=True)
    digest = _digest(edit)
    receipt = dict(schema_version=1, task_id=job.get('id'), episode=episode, plan_sha256=digest,
                   report_sha256=_digest(report) if report is not None else None)
    _check(isinstance(edit, dict) and _rows(edit.get('segments'), '画面'), '没有有效画面')
    _rows(edit.get('audio'), '音频')
    _check(isinstance(job.get('id'), str) and job['id'].strip(), '缺少任务身份')
    _check(episode_id(edit.get('episode', episode)) == episode and edit.get('task_id', job['id']) == job['id'],
           '计划任务或集号不匹配')
    report = report if report is not None else {}
    _check(episode_id(report.get('episode', episode)) == episode and report.get('task_id', job['id']) == job['id'],
           '规划报告任务或集号不匹配')
    _check(report.get('status', 'ready') == 'ready', '规划报告未完成')
    _check_sources(job, report, edit, episode)
    _check_audio(edit)
    # Older planners counted segments before splitting a shot for a revision.
    # A single replacement can leave a prefix and a suffix of the old shot.
    count = len(edit['segments'])
    used = report.get('used_segments', count)
    fixes = _rows(report.get('picture_fixes', []), '画面修正记录')
    _check(type(used) is int and 0 < used <= count and count - used <= 2 * len(fixes),
           '规划报告与计划的镜头数不符')
    for key, value in (('picture_frames', edit['timeline_frames']),
                       ('subtitle_count', len(edit['subtitles'])), ('fps', 25)):
        _check(key not in report or report[key] == value, '规划报告与计划不符：' + key)
    for key in ('story_beats', 'dialogue_loudness', 'music_plan'):
        _check(key not in report or report[key] == edit.get(key), '规划报告与计划不符：' + key)
    _check_history(job, work, episode, digest)
    return receipt


def _receipt(job, work, edit):
    try:
        return _validate(job, work, edit)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError('剪辑决定或关联记录结构不完整，请核对原任务') from exc


def load_accepted(job, work):
    """Validate a committed edit or raise. Never infer that an invalid file is missing."""
    work = Path(work)
    edit = _read(work / _PLAN)
    saved = _read(work / _RECEIPT, optional=True)
    actual = _receipt(job, work, edit)
    if saved is not None:
        _check(saved == actual, '凭据中的任务、集号、计划或报告摘要不符')
    # An accepted plan is immutable. Recovery must not silently relink a
    # missing original to another candidate, even after the library moves.
    checked = {}
    for row in edit['audio']:
        if 'library_canonical_sha256' in row:
            from library_selection import verify_sha256
            _check(row.get('path') == row.get('library_source'), '虚拟库原文件路径不一致')
            verify_sha256(row['path'], row.get('library_sha256'), checked=checked)
    return edit


def save_accepted(job, work, edit):
    """Publish the receipt first. The atomic appearance of the plan is the commit point."""
    work = Path(work)
    target = work / _PLAN
    # Check exactly the JSON shape readers will see (e.g. integer object keys).
    value = json.loads(json.dumps(edit, ensure_ascii=False, allow_nan=False), object_pairs_hook=_unique)
    if target.exists():
        accepted = load_accepted(job, work)
        _check(_digest(accepted) == _digest(value), '不允许覆盖已接受的剪辑决定')
        return
    receipt = _receipt(job, work, value)
    # No failure after publishing the plan can leave it without its matching receipt.
    # An orphan receipt before publication has never committed an edit.
    state.write(work / _RECEIPT, receipt)
    state.write(target, value)
