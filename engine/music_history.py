"""Reserve planned cues and remember music from verified Resolve timelines."""
from contextlib import closing, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import unicodedata
from functools import lru_cache
from fractions import Fraction


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_key(path):
    return os.path.normcase(os.path.abspath(path))


@lru_cache(maxsize=64)
def script_digest(script, mtime, size):
    digest = hashlib.sha256()
    with script.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def aliases(job):
    script = Path(job['script'])
    keys = ['script:' + file_key(os.path.realpath(script))]
    if script.is_file():
        stat = script.stat()
        keys.append('content:' + script_digest(script, stat.st_mtime_ns, stat.st_size))
    title = unicodedata.normalize('NFKC', job.get('series_title') or '').strip().casefold()
    if title:
        keys.append('title:' + title)
    return keys


def source_cue(cue):
    result = {'library_source': cue['library_source']}
    if cue.get('music_identity'):
        result['music_identity'] = cue['music_identity']
    return result


def planned_cues(edit):
    plan = edit.get('music_plan', {})
    cues = [source_cue(cue) for cue in plan.get('cues', [])]
    if plan.get('version', 1) < 3:
        return cues
    # One source can resume after a story pause or continue in another excerpt.
    by_source = {}
    for cue in cues:
        by_source.setdefault(file_key(cue['library_source']), cue)
    return list(by_source.values())


def _verify_transitions(segments):
    from audio_track_contract import MUSIC_TRACKS, checked_transitions

    track_ends = {}
    for row in segments:
        start, end, track = (row[key] for key in ('start_frame', 'end_frame', 'track_index'))
        if track not in MUSIC_TRACKS or start < track_ends.get(track, 0) or 'native_fades' not in row:
            raise ValueError('配乐片段的音轨、位置或原生淡化不符。')
        track_ends[track] = end
    checked_transitions(segments, '配乐')


def _original_trim(row, prefix):
    bounds = tuple(row.get(f'{prefix}_{edge}_s') for edge in ('in', 'out'))
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds)
            or not 0 <= bounds[0] < bounds[1]):
        raise ValueError('原曲片段缺少有效的源入点或源出点。')
    return bounds


def _check_native_source_trim(actual, trim):
    rate = actual.get('source_fps')
    origin = actual.get('media_source_start_frame')
    bounds = actual.get('source_bounds')
    if (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0 or type(origin) is not int
            or not isinstance(bounds, dict) or any(type(bounds.get(key)) is not int for key in ('start', 'end_inclusive'))
            or not origin <= bounds['start'] <= bounds['end_inclusive']):
        raise ValueError('缺少有效的原曲原生源帧回读。')
    first, last = (origin + math.floor(Fraction(str(seconds)) * Fraction(str(rate)) + Fraction(1, 2))
                   for seconds in trim)
    planned = (actual.get('source_start_frame'), actual.get('source_end_frame'))
    if any(type(value) is not int for value in planned) or planned != (first, last):
        raise ValueError('原曲入出点与计划的原生源帧不符。')
    if actual.get('source_full_pcm') is True:
        handles = actual.get('source_trim_handles', {})
        targets = dict(left=0, right=0, duration=actual['end_frame'] - actual['start_frame'])
        if first != 0 or bounds['start'] != 0 or not isinstance(handles, dict) or any(
                type(handles.get(key)) not in (int, float) or not abs(handles[key] - target) < .5
                for key, target in targets.items()):
            raise ValueError('原曲整段音频的原生修剪余量未通过回读。')
    elif abs(bounds['start'] - first) > 1 or abs(bounds['end_inclusive'] + 1 - last) > 1:
        raise ValueError('原曲片段的实际源入出点未通过达芬奇回读。')


def _check_original_cues(cues, planned, observed, fps):
    from audio_track_contract import fit_music_fades

    groups = [[] for _ in cues]
    by_position = {(row['track_index'], row['start_frame']): row for row in observed}
    if len(planned) != len(observed) or len(observed) != len(by_position):
        raise ValueError('原曲回读片段数量或轨道位置不符。')
    verified = []
    for row in planned:
        index = row.get('score_cue')
        if (row.get('music_reference') != 'original' or type(index) is not int
                or not 0 <= index < len(cues)):
            raise ValueError('原曲片段缺少有效的配乐段编号。')
        source = file_key(row['path'])
        if any(file_key(other) != source for other in (cues[index]['library_source'], row['library_source'])):
            raise ValueError('原曲片段的真实媒体与配乐曲目不符。')
        trim = _original_trim(row, 'source')
        if _original_trim(row, 'library_source') != trim:
            raise ValueError('原曲片段的计划入出点不一致。')
        start = round(row['record_start_s'] * fps)
        length = row['record_length_frames']
        if type(length) is not int or length <= 0 or abs((trim[1] - trim[0]) * fps - length) > .001:
            raise ValueError('原曲片段的源入出点与时间线长度不符。')
        actual = by_position.pop((row['track'], start), None)
        if (actual is None or actual['end_frame'] != start + length or file_key(actual['path']) != source
                or file_key(actual['library_source']) != source
                or ('score_cue' in actual and (type(actual['score_cue']) is not int or actual['score_cue'] != index))):
            raise ValueError('原曲片段的配乐段编号、真实媒体、轨道或时间线位置未通过达芬奇回读。')
        if _original_trim(actual, 'library_source') != trim:
            raise ValueError('原曲片段的源入出点未通过达芬奇回读。')
        fields = ('native_fades', 'transition_in', 'transition_out', 'closing_fade', 'gain_envelope')
        if 'music_reference' in actual or 'source_bounds' in actual:
            if actual.get('music_reference') != 'original' or actual.get('score_cue') != index:
                raise ValueError('原曲片段的引用方式或配乐段编号未通过回读。')
            _check_native_source_trim(actual, trim)
            fields += ('closing_fade_reason',)
        # A pre-update receipt may contain the exact original envelope. New writes
        # of a saturated saved plan instead reserve one frame on an unpaired side.
        if not any(all(option.get(key) == actual.get(key) for key in fields)
                   for option in (row, fit_music_fades(row, length))):
            raise ValueError('原曲片段的原生淡化或转场未通过达芬奇回读。')
        groups[index].append(actual)
        verified.append(actual)

    _verify_transitions(sorted(verified, key=lambda row: row['start_frame']))
    for cue, group in zip(cues, groups):
        first, end = (round(cue[field] * fps) for field in ('start_s', 'end_s'))
        covered = first
        for row in sorted(group, key=lambda row: row['start_frame']):
            if not first <= row['start_frame'] <= covered < row['end_frame'] <= end:
                raise ValueError('原曲片段在配乐段内出现空白或超出范围。')
            covered = row['end_frame']
        if not group or covered != end:
            raise ValueError('原曲片段未连续覆盖计划的配乐段。')


def _check_continuous_cues(edit, receipt):
    from audio_track_contract import fit_music_fades

    fps = receipt['fps']
    if fps != edit['fps']:
        raise ValueError('配乐回读帧率与剪辑计划不符。')
    plan = edit['music_plan']
    rows = edit['audio']
    if receipt.get('music_keyframes'):
        from music_envelope import compact_music
        if edit.get('music_volume_keys') != 1:
            raise ValueError('已有配乐决定未要求写入音量关键帧。')
        rows = compact_music(rows)
        if sum('gain_envelope' in row for row in rows) != receipt['music_keyframes']['clips']:
            raise ValueError('配乐音量关键帧的片段数量与计划不符。')
    planned = [row for row in rows if row['role'] in ('music', '配乐')]
    if plan.get('media_reference') == 'original' or any(row.get('music_reference') == 'original' for row in planned):
        _check_original_cues(plan['cues'], planned, receipt['segments'], fps)
        return
    keys = ('native_fades', 'transition_in', 'transition_out')
    expected = []
    for row in planned:
        start = round(row['record_start_s'] * fps)
        duration = round(row['source_out_s'] * fps) - round(row['source_in_s'] * fps)
        expected.append(dict(library_source=row['library_source'], path=file_key(row['path']),
                             track_index=row['track'], start_frame=start, end_frame=start + duration,
                             **{name: row[name] for name in keys if name in row}))
    actual = [dict(library_source=row['library_source'], path=file_key(row['path']),
                   track_index=row['track_index'], start_frame=row['start_frame'], end_frame=row['end_frame'],
                   **{name: row[name] for name in keys if name in row}) for row in receipt['segments']]
    expected.sort(key=lambda row: row['start_frame'])
    actual.sort(key=lambda row: row['start_frame'])
    cues = sorted((c['library_source'], round(c['start_s'] * fps), round(c['end_s'] * fps))
                  for c in plan['cues'])
    intervals = sorted((row['library_source'], row['start_frame'], row['end_frame']) for row in expected)
    if (cues != intervals or len(expected) != len(actual)
            or any(got != row and got != fit_music_fades(row, row['end_frame'] - row['start_frame'])
                   for row, got in zip(expected, actual))):
        raise ValueError('分集配乐曲目、轨道、位置或原生淡化未通过达芬奇回读。')
    _verify_transitions(actual)


def checked_cues(work, edit, *, legacy=False):
    plan = edit['music_plan']
    receipt = read(work/'resolve'/'配乐分段核对.json')
    if plan.get('version', 1) >= 3:
        _check_continuous_cues(edit, receipt)
        return planned_cues(edit)
    fps = receipt['fps']
    expected = [(c['library_source'], round(c['start_s']*fps), round(c['end_s']*fps)) for c in plan['cues']]
    actual = [(c['library_source'], c['start_frame'], c['end_frame']) for c in receipt['segments']]
    unique = {file_key(source) for source, _, _ in actual}
    requires_two = plan.get('version',1) < 2 and not plan.get('exception')
    if (expected != actual or (requires_two and len(unique) < 2)
            or any(start >= stop for _, start, stop in expected)
            or any(left[2] > right[1] for left,right in zip(expected,expected[1:]))
            or (not legacy and len(actual) != len(unique))):
        raise ValueError('分集配乐数量、曲目或切换位置未通过达芬奇回读。')
    return planned_cues(edit)


def legacy_cues(work, edit, binding):
    """Join old mixed stems to their library sources only when the saved track agrees."""
    snap = read(work/'resolve'/'原生时间线.json')
    if (snap.get('timeline_uid') != binding['timeline_uid'] or snap.get('uid') != binding['project_uid']):
        raise ValueError('历史配乐记录的工程或时间线身份不符。')
    by_stem = {file_key(a['path']): a for a in edit['audio'] if a.get('role') == 'music'}
    stems = [item for track in snap['tracks'] if track['kind'] == 'audio' and track['name'].startswith('配乐')
             for item in track['items'] if item.get('enabled', True)]
    if by_stem and not any(t['kind']=='audio' and t['name'].startswith('配乐') for t in snap['tracks']):
        raise ValueError('历史工程缺少可核对的配乐轨。')
    return [source_cue(by_stem[file_key(item['path'])]) for item in sorted(stems,key=lambda item:item.get('start',0))]


class MusicChoices:
    def __init__(self, committed=None):
        self.committed = committed or {}
        self.reserved = {}

    def nearby(self, episode, distance):
        result = []
        for n in (int(episode)-distance, int(episode)+distance):
            # A prepared replacement can fail at native write. Both the saved and
            # proposed tracks remain off limits until that replacement is verified.
            for cues in (self.committed.get(n, []), self.reserved.get(n, [])):
                result.extend(dict(c, episode=n) for c in cues)
        return result

    def configure(self, job, used=()):
        ep = int(job['episode'])
        job['adjacent_music'] = self.nearby(ep, 1)
        job['nearby_music'] = self.nearby(ep, 2)
        previous = {file_key(c['library_source']) for n, cues in self.committed.items()
                    if n != ep for c in cues if c.get('library_source')}
        previous.update(used)
        if job.get('_batch_music_pool') is not None:
            job['_previous_music_paths'] = previous
            return
        job['music_candidates'] = [dict(row, previously_used=file_key(row['path']) in previous)
                                   for row in job['music_candidates']]

    def reserve(self, episode, edit):
        self.reserved[int(episode)] = planned_cues(edit)


@contextmanager
def series_lock(path):
    # Windows releases the byte-range lock even if Python exits during rendering.
    import msvcrt
    with path.open('a+b') as lock:
        if not lock.tell():
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError('同一部剧已有剪辑任务在安排配乐，请等待该任务结束。') from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def series_id(db, keys):
    with db:
        db.execute('BEGIN IMMEDIATE')
        matches = {row[0] for key in keys for row in db.execute('SELECT series FROM aliases WHERE name=?', (key,))}
        if len(matches) > 1:
            raise ValueError('这个剧名和剧本分别已有不同的用曲记录，请检查剧名和剧本。')
        series = next(iter(matches), hashlib.sha256(keys[0].encode()).hexdigest())
        db.executemany('INSERT OR IGNORE INTO aliases VALUES (?, ?)', [(k, series) for k in keys])
        return series


class MusicHistory(MusicChoices):
    def __init__(self, db, series, job=None):
        self.db = db
        self.series = series
        self.job = job or {}
        rows = db.execute('SELECT episode, cues FROM episodes WHERE series=?', (series,))
        super().__init__({ep: json.loads(cues) for ep, cues in rows})

    def save(self, episode, cues, stamp):
        ep = int(episode)
        with self.db:
            updated = self.db.execute('''INSERT INTO episodes VALUES (?, ?, ?, ?)
                ON CONFLICT(series, episode) DO UPDATE SET cues=excluded.cues, stamp=excluded.stamp
                WHERE excluded.stamp >= episodes.stamp''',
                (self.series, ep, json.dumps(cues, ensure_ascii=False), stamp)).rowcount
        if updated:
            self.committed[ep] = cues

    def confirm(self, episode, work, edit, binding):
        receipt_path = verification_path(work, self.job)
        verify_saved_episode(self.job, work, read(receipt_path), binding, episode)
        self.save(episode, checked_cues(work, edit), receipt_path.stat().st_mtime_ns)


def verification_path(work, job):
    filename = '当前工程追加核验.json' if job.get('project_mode') == 'current' else '工程回导核验.json'
    return work/'resolve'/filename


def verify_saved_episode(job, work, receipt, binding, episode):
    if not isinstance(receipt, dict) or not isinstance(binding, dict):
        raise ValueError('分集保存记录或时间线身份格式错误。')
    snapshot = read(work/'resolve'/'原生时间线.json')
    if not isinstance(snapshot,dict):
        raise ValueError('原生时间线回读格式错误。')
    if job.get('project_mode') != 'current':
        verify_binding(receipt, binding, episode)
        if (snapshot.get('uid') != binding['project_uid'] or snapshot.get('timeline_uid') != binding['timeline_uid']
                or snapshot.get('timeline') != str(episode)
                or ('project' in snapshot and snapshot['project'] != binding['project'])):
            raise ValueError('回导配乐的工程或时间线身份与原生回读不符。')
        return
    expected = dict(project=snapshot['project'], project_uid=snapshot['uid'],
                    timeline=snapshot['timeline'], timeline_uid=snapshot['timeline_uid'])
    if (receipt.get('verified') is not True or receipt.get('original_timelines_preserved') is not True
            or not isinstance(receipt.get('binding'),dict)
            or not all(isinstance(v, str) and v for v in expected.values())
            or expected['timeline'] != str(episode) or expected['project_uid'] != job.get('target_project_uid')
            or expected['project'] != job.get('target_project_name')
            or any(binding.get(k) != v or (receipt.get('binding') or {}).get(k) != v for k, v in expected.items())):
        raise ValueError('追加配乐的工程或时间线身份与保存后的原生回读不符。')


def verify_binding(receipt, binding, episode):
    if (receipt.get('verified') is not True or receipt.get('timeline') != str(episode)
            or binding.get('timeline') != str(episode) or binding.get('project') != receipt.get('project')
            or not binding.get('timeline_uid') or not binding.get('project_uid')):
        raise ValueError('配乐所属的达芬奇分集时间线未通过回导核验。')


def import_work(history, work, pending):
    manifest = work/'job.json'
    if not manifest.is_file() or not (work/'status.json').is_file():
        return
    status_file = work/'status.json'
    stamp = status_file.stat().st_mtime_ns
    if history.db.execute('SELECT 1 FROM imported_v2 WHERE series=? AND work=? AND stamp=?',
                          (history.series, file_key(work), stamp)).fetchone():
        return
    try:
        old = read(manifest)
        if not isinstance(old, dict) or not isinstance(old.get('script'), str) or not old['script']:
            return
        old_keys = aliases(old)
        # Before a separate series_title field existed, allow a legacy project
        # title to match an explicit title already registered by the user.
        if 'series_title' not in old and isinstance(old.get('title'), str):
            old_keys.append('title:'+unicodedata.normalize('NFKC', old['title']).strip().casefold())
    except (ValueError, OSError, TypeError) as error:
        if pending:
            raise ValueError('无法读取同剧中断任务的制作记录：'+str(manifest)) from error
        print('跳过无法辨认剧目的旧任务：'+str(manifest), flush=True)
        return
    if not any(history.db.execute('SELECT 1 FROM aliases WHERE name=? AND series=?', (key, history.series)).fetchone()
               for key in old_keys):
        return
    try:
        status = read(status_file)
        if not isinstance(status, dict):
            raise ValueError('任务状态格式错误')
    except (OSError, ValueError):
        print('同剧旧任务状态损坏，改以已完成的达芬奇工程核实配乐：'+str(status_file), flush=True)
        status = {}
    completed = status.get('state') in ('completed', 'partial')
    recover = not status or (pending and status.get('state') == 'running')
    # 0.7.3 marked saved append episodes failed after looking for a new-project receipt.
    # Recover only the original task's completed native journal entries.
    appended = {}
    if old.get('project_mode') == 'current':
        try:
            journal = read(work/'resolve'/'当前工程追加记录.json')
            if old.get('id') and journal['task_id'] == old['id'] and journal['project_uid'] == old['target_project_uid']:
                appended = {n: r['binding'] for n, r in journal['episodes'].items() if r.get('phase') == 'completed'}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    if not completed and not recover and not appended:
        return
    batch = bool(old.get('episodes'))
    rows = {str(row['episode']): row for row in status.get('episodes') or []
            if isinstance(row,dict) and 'episode' in row} if batch else {str(old.get('episode')): status}
    digests = {}
    incomplete = False
    for item in old.get('episodes') or [old]:
        ep = str(item['episode'])
        row = rows.get(ep, {})
        directory = work/'分集'/ep if batch else work
        receipt_path = verification_path(directory, old)
        if completed and row.get('state') != 'completed' and ep not in appended:
            continue
        binding = row.get('binding') or appended.get(ep)
        try:
            receipt = read(receipt_path)
        except (OSError, ValueError):
            if completed and binding and binding.get('timeline') == ep:
                history.save(ep, [{'unverified_reason':'旧工程缺少可核对的分集配乐记录'}], manifest.stat().st_mtime_ns)
                incomplete = True
            continue
        if not binding and (recover or completed):
            if old.get('project_mode') == 'current':
                continue
            # The process can die after the verified DRP is published but before
            # the per-episode status is written. A partial export cannot qualify.
            project = receipt.get('project', '')
            drp = work.parent/(project+'.drp')
            if not drp.is_file():
                continue
            if drp not in digests:
                digests[drp] = hashlib.sha256(drp.read_bytes()).hexdigest()
            if digests[drp] != receipt.get('drp_sha256'):
                continue
            try:
                snap = read(directory/'resolve'/'原生时间线.json')
                binding = dict(project=snap['project'], timeline=snap['timeline'],
                               project_uid=snap['uid'], timeline_uid=snap['timeline_uid'])
            except (ValueError, TypeError, OSError, KeyError):
                history.save(ep, [{'unverified_reason':'历史工程缺少分集音轨回读'}], receipt_path.stat().st_mtime_ns)
                incomplete = True
                continue
        if not binding:
            continue
        try:
            verify_saved_episode(old, directory, receipt, binding, ep)
            edit = read(directory/'剪辑决定.json')
            cues = (checked_cues(directory, edit, legacy=True) if 'music_plan' in edit
                    else legacy_cues(directory, edit, binding))
        except (OSError, KeyError, TypeError, ValueError) as error:
            cues = [dict(unverified_reason='旧工程配乐来源无法核对')]
            incomplete = True
            print(f'第{ep}集旧工程的配乐记录不完整：{error}', flush=True)
        history.save(ep, cues, receipt_path.stat().st_mtime_ns)
    if not incomplete:
        with history.db:
            history.db.execute('INSERT OR REPLACE INTO imported_v2 VALUES (?, ?, ?)', (history.series, file_key(work), stamp))


@contextmanager
def for_job(job, work):
    root = job.get('music_history_root')
    if not root:
        cache = os.environ.get('XIAOZHI_MODEL_CACHE')
        root = Path(cache).parent if cache else Path(os.environ.get('LOCALAPPDATA', Path.home()))/'XiaozhiToolbox'/'autoedit'
    folder = Path(root)/'music-history'
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder/'usage.sqlite3', timeout=15)) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS aliases(name TEXT PRIMARY KEY, series TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS episodes(series TEXT, episode INTEGER, cues TEXT NOT NULL, stamp INTEGER NOT NULL,
                PRIMARY KEY(series, episode));
            CREATE TABLE IF NOT EXISTS pending(series TEXT, work TEXT, PRIMARY KEY(series, work));
            CREATE TABLE IF NOT EXISTS imported_v2(series TEXT, work TEXT, stamp INTEGER, PRIMARY KEY(series, work));
        ''')
        series = series_id(db, aliases(job))
        with series_lock(folder/(series+'.lock')):
            history = MusicHistory(db, series, job)
            previous = job.get('previous_music_work')
            pending = [Path(row[0]) for row in db.execute('SELECT work FROM pending WHERE series=?', (series,))]
            candidates = ([Path(previous)] if previous else []) + pending
            # Scan only immediate toolbox task folders in the chosen output location.
            # This also finds earlier completed episodes when upgrading from a build
            # that retained just one latest.json pointer.
            output_parent = Path(job['output_dir']).resolve().parent
            candidates.extend(path/'制作记录' for pattern in ('多集剪辑_*集_*', '多集试剪_*集_*', '第*集_自动剪辑_*')
                              for path in output_parent.glob(pattern))
            for candidate in dict.fromkeys(candidates):
                if candidate.resolve() != work.resolve():
                    import_work(history, candidate, candidate in pending)
            with db:
                db.execute('DELETE FROM pending WHERE series=?', (series,))
                db.execute('INSERT INTO pending VALUES (?, ?)', (series, str(work.resolve())))
            yield history
            with db:
                db.execute('DELETE FROM pending WHERE series=? AND work=?', (series, str(work.resolve())))
                if (work/'status.json').is_file():
                    db.execute('INSERT OR REPLACE INTO imported_v2 VALUES (?, ?, ?)',
                               (series, file_key(work), (work/'status.json').stat().st_mtime_ns))
