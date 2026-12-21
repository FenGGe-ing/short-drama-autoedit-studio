"""Temporary Resolve-rendered picture and source-audio references for scoring."""
from contextlib import contextmanager
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

from material_export import _catalog_id, _readback, _restore_render_configuration
from native.isolated_audio import (
    DEFAULT_RENDER_PRESET, IsolatedAudioRecoveryError, RenderGuard, RenderStartUnavailable, _queue_settings,
    _render_one, render_isolated_a1,
)
from native.state import check
from score_timeline import rate, timecode as frame_timecode


AUDIO_RENDER_PRESET = 'Audio Only'


def _load_audio_preset(project, guard, cancel, queue):
    for name in (AUDIO_RENDER_PRESET, DEFAULT_RENDER_PRESET):
        guard()
        cancel()
        check(project.IsRenderingInProgress() is False and _queue_settings(project) == queue,
              '达芬奇渲染队列已变动或正在渲染')
        if project.LoadRenderPreset(name):
            return True
    return False


def _format_fields(project):
    """Keep the actual fields for diagnostics. Reading these alone does not open Deliver."""
    fmt = project.GetCurrentRenderFormatAndCodec()
    return {k: fmt.get(k) for k in ('format', 'codec')} if isinstance(fmt, dict) else {}


def _valid_format(fmt):
    # A real audio-only format can have no video codec. Its saved preset
    # still has to restore that exact pair, including the empty field.
    return (all(isinstance(fmt.get(k), str) for k in ('format', 'codec'))
            and fmt['format'].strip().casefold() not in ('', 'unknown')
            and fmt['codec'].strip().casefold() != 'unknown')


def _settings_text(fmt, mode='该页不查询'):
    return f"格式={fmt.get('format')!r}，编码={fmt.get('codec')!r}，模式={mode!r}"


def _render_snapshot(view):
    view.idle()
    fmt = _format_fields(view.project)
    return dict(render_format=fmt, render_mode=view.render_mode())


def _valid_snapshot(value):
    mode = value['render_mode']
    return _valid_format(value['render_format']) and type(mode) is int and mode in (0, 1)


def _settings(value):
    return _settings_text(value['render_format'], value['render_mode'])


def _render_edges(rendered):
    state = rendered['state']
    first, end = rendered['bounds']
    return frame_timecode(state, first), frame_timecode(state, end - 1)


def _restore_copy_position(target, rendered, edit_view, verify, message):
    """Recover a confirmed render seek only on the same owned working copy."""
    state = rendered['state']
    edges = _render_edges(rendered)

    def observe():
        current = edit_view()
        check(current.GetUniqueId() == rendered['draft_id'], '达芬奇当前工作副本已切换')
        position = current.GetCurrentTimecode()
        check(position in (None, '', target, *edges),
              f'{message}；播放头已离开本次渲染边界，未继续定位，实际 {position!r}')
        return current, position

    # A page change or an accepted seek can briefly report the desired
    # position, then jump back to MarkIn. Require consecutive identical
    # samples. Never chase a moving viewer or seek across a timeline change.
    def settle(wait):
        start = time.monotonic()
        last = None
        while True:
            _, seen = observe()
            elapsed = time.monotonic() - start
            if seen and seen == last and (seen == target or elapsed >= wait):
                return seen
            check(elapsed < 2, f'{message}；播放头读数未稳定，实际 {seen!r}')
            last = seen
            time.sleep(.06)

    position = settle(0)
    for attempt in range(2):
        if position == target:
            return
        verify()
        current = edit_view()
        check(current.GetStartFrame() == state['start_frame'] and current.GetEndFrame() == state['end_frame']
              and current.GetStartTimecode() == state['start_timecode']
              and rate(current.GetSetting('timelineFrameRate')) == rate(state['fps']),
              '恢复播放头前，工作副本起止帧、起始时码或帧率发生变化')
        current, observed = observe()
        if observed == target and settle(0) == target:
            return
        check(position == observed and observed in edges, f'{message}；定位前播放头已移动')
        if attempt:
            print(f'配乐参考 · 播放头仍停在渲染边界 {position}，核实工作副本后再定位一次至 {target}', flush=True)
        check(current.SetCurrentTimecode(target), f'无法恢复时间线播放位置 {target}')
        position = settle(1.8)
        if position == target:
            verify()
            return
    raise RuntimeError(f'{message}；复核后仍停在渲染边界 {position!r}')


def _same_format(project, a, b):
    if not a or not b:
        return False
    if a == b:
        return True
    formats = project.GetRenderFormats() or {}
    fmt = _catalog_id(b['format'], formats)
    if _catalog_id(a['format'], formats) != fmt:
        return False
    codecs = project.GetRenderCodecs(fmt) or {}
    return _catalog_id(a['codec'], codecs) == _catalog_id(b['codec'], codecs)


def _same_configuration(project, actual, expected):
    return bool(_valid_snapshot(actual) and actual['render_mode'] == expected['render_mode']
                and _same_format(project, actual['render_format'], expected['render_format']))


def _confirm_configuration(view, expected, actual=None):
    """A different positive configuration is a conflict, even if a later poll would match."""
    if actual is None:
        actual = _render_snapshot(view)
    if not _same_configuration(view.project, actual, expected):
        view.stop(RuntimeError(f'交付页的导出设置未稳定或已改变（预期 {_settings(expected)}，实际 {_settings(actual)}）'))
    return actual


def _ready_configuration(view, cancel, expected=None):
    """Wait for an actual setting before recording a recovery point."""
    value = None

    def read():
        nonlocal value
        cancel()
        value = _render_snapshot(view)
        if not _valid_snapshot(value):
            return value  # Include the actual format, codec and mode in timeout diagnostics.
        if expected is not None:
            _confirm_configuration(view, expected, value)
        return True

    message = ('交付预设恢复后格式、编码或模式与原设置不一致，已保留恢复预设'
               if expected is not None else '达芬奇交付页尚未返回可用的导出格式，未改动导出设置。'
               '请在交付页选择有效的导出预设后重试')
    _readback(read, True, message)
    time.sleep(.05)
    cancel()
    return _confirm_configuration(view, expected or value)


def _preset_names(view, expected=None):
    """Extra ownership check for an initially conflicting Edit/Deliver pair."""
    view.confirmed_idle()
    check(view.page == 'deliver', '只能在交付页核对预设列表')
    names = view.project.GetRenderPresetList()
    view.idle()
    if (not isinstance(names, (list, tuple)) or not all(isinstance(n, str) and n for n in names)
            or len(names) != len(set(names))):
        view.stop(RuntimeError('无法核实交付预设列表，已停止操作'))
    result = frozenset(names)
    if expected is not None and expected != result:
        view.stop(RuntimeError('交付预设列表已变化，已停止操作'))
    return result


def _edit_format(view, allowed, position=None):
    view.confirmed_idle(position)
    check(view.page == 'edit', '只能在剪辑页核对剪辑页缓存')
    actual = _format_fields(view.project)
    view.confirmed_idle(position)
    if not _valid_format(actual) or not any(_same_format(view.project, actual, pair) for pair in allowed):
        view.stop(RuntimeError(f'剪辑页的导出格式或编码已变化（已核对 {allowed!r}，实际 {_settings_text(actual)}）'))
    return actual


def _recheck_binding(view, cancel, position, early, first):
    """Before any preset write, reproduce the same binding on one independent page crossing."""
    view.phase = '复核首次交付页设置'
    print('配乐参考 · 剪辑页与交付页读数不同，保存预设前再核对一次', flush=True)
    view.confirmed_idle(position)
    names = _preset_names(view)
    time.sleep(.15)
    cancel()
    _confirm_configuration(view, first)
    view.confirmed_idle(position)
    cancel()
    view.move('edit')
    view.phase = '复核剪辑页设置'
    cancel()
    # Edit can repeat its cached pair or catch up with Deliver. No third
    # pair, oscillation, unknown field, or change of cursor is evidence.
    edit = _edit_format(view, (early, first['render_format']), position)
    time.sleep(.08)
    cancel()
    _edit_format(view, (edit,), position)
    print(f'配乐参考 · 剪辑页复读 · {_settings_text(edit)}', flush=True)
    cancel()
    view.move('deliver')
    view.phase = '复核再次进入交付页'
    cancel()
    view.confirmed_idle(position)
    _confirm_configuration(view, first)
    time.sleep(.15)
    cancel()
    second = _confirm_configuration(view, first)
    _preset_names(view, names)
    view.confirmed_idle(position)
    print(f'配乐参考 · 两次进入交付页一致，采用交付页设置 · {_settings(second)}', flush=True)
    return second, edit, names


def _check_backup(view, previous, names, position):
    try:
        _confirm_configuration(view, previous)
        if names is not None:
            _preset_names(view, names)
            view.confirmed_idle(position)
        else:
            view.idle()
    except Exception as error:
        # A failed getter after Save must not enter the ordinary restore path.
        view.stop(error)


def _restore_configuration(view, previous, names=None, position=None, rendered=None):
    project = view.project
    view.phase = '恢复交付预设'
    view.read(idle=True, stable=True)
    allowed = None
    if names is not None:
        # The capture itself changes the renderer. Require a stable handoff
        # before restoring the verified backup, never an unreadable preset.
        handoff = _render_snapshot(view)
        if not _valid_snapshot(handoff):
            view.stop(RuntimeError(f'渲染结束后无法核实当前导出设置（{_settings(handoff)}）'))
        time.sleep(.05)
        _confirm_configuration(view, handoff)
        if rendered:
            cursor = view.confirmed_idle().GetCurrentTimecode()
            if cursor not in (position, *_render_edges(rendered)):
                view.stop(RuntimeError(f'恢复交付预设前播放头离开本次渲染边界，实际 {cursor!r}'))
        # Do not let the generic restore fallback cycle through a user's
        # unrelated presets if the built-in transition preset is absent.
        allowed = {previous['render_preset'], DEFAULT_RENDER_PRESET}

    def before_write():
        if names is not None:
            _preset_names(view, names | {previous['render_preset']})
        view.idle()

    _restore_render_configuration(view.recovery_project(allowed), previous, before_write=before_write)
    restored = _ready_configuration(view, lambda: None, previous)
    before_write()
    _confirm_configuration(view, previous)
    view.idle()
    check(project.DeleteRenderPreset(previous['render_preset']), '无法移除本次配乐参考使用的临时预设')
    _confirm_configuration(view, restored)
    if names is not None:
        _preset_names(view, names)
    view.idle()
    print(f'配乐参考 · 交付预设已恢复 · {_settings(restored)}', flush=True)
    return restored


def _restore_position(view, origin, target, rendered, confirmed, early, checked_edit=None):
    view.move(origin)
    if not target:
        return
    message = f'时间线播放位置读回不符（目标 {target!r}，原页面 {origin}）'
    view.phase = '核实原播放位置'
    if checked_edit is not None:
        # Only a pair reproduced on Edit before saving, or the confirmed
        # Deliver pair, is admissible. Pin one of them across both seeks.
        checked_edit = _edit_format(view, (checked_edit, confirmed['render_format']))
        time.sleep(.05)
        _edit_format(view, (checked_edit,))
        print(f'配乐参考 · 恢复后剪辑页复读 · {_settings_text(checked_edit)}', flush=True)
    current = view.read(idle=True, stable=True)
    if current.GetCurrentTimecode() == target:
        # A just-arrived viewer may display the old position for one tick.
        time.sleep(.06)
        if view.idle().GetCurrentTimecode() == target:
            return
    if origin != 'edit':
        view.move('edit')
    view.phase = '恢复播放位置'
    try:
        if rendered:
            def verify():
                if checked_edit is not None:
                    _edit_format(view, (checked_edit,))
                    return
                view.seek_guard()
                observed = _format_fields(view.project)
                # Some versions expose no renderer on Edit. The full preset
                # was checked on Deliver, before and after backup deletion.
                if not _valid_format(observed) and early is None and origin == 'edit':
                    return

                def matches():
                    view.seek_guard()
                    fmt = _format_fields(view.project)
                    if _valid_format(fmt) and _same_format(view.project, fmt, confirmed['render_format']):
                        return True
                    return fmt

                _readback(matches, True,
                          '恢复播放头前，达芬奇导出格式或编码已变化')
                view.seek_guard()

            _restore_copy_position(target, rendered, view.seek_guard, verify, message)
        else:
            if checked_edit is not None:
                _edit_format(view, (checked_edit,))
            current = view.seek_guard()
            if current.GetCurrentTimecode() != target:
                check(current.SetCurrentTimecode(target), f'无法恢复时间线播放位置 {target}')
            _readback(lambda: view.seek_guard().GetCurrentTimecode(), target, message)
    except Exception as error:
        if view.interrupted:
            raise IsolatedAudioRecoveryError(f'{message}。{error}') from error
        raise
    finally:
        if origin != 'edit' and not view.interrupted:
            view.move(origin)
    view.phase = '复核原页面和播放位置'
    _readback(lambda: view.idle().GetCurrentTimecode(), target, message)


@contextmanager
def _delivery(app, project, timeline, identity_guard, cancel, *, refresh=False, restore_start=False,
              rendered_copy=None):
    """Snapshot, render, and unwind only while Resolve still belongs to this operation."""
    from score_delivery import DeliveryView

    cancel()
    view = DeliveryView(app, project, timeline, identity_guard, time)
    active = view.begin()
    origin = view.page
    position = active.GetStartTimecode() if restore_start else active.GetCurrentTimecode()
    if restore_start:
        check(isinstance(position, str) and position, '无法读取本次新建分集的起始时码')
    elif rendered_copy is not None:
        check(isinstance(position, str) and position.strip(), '无法核实工作副本原播放位置，未开始参考渲染')
    initial = _render_snapshot(view) if origin == 'deliver' else None
    fields = initial['render_format'] if initial else _format_fields(project)
    early = fields if _valid_format(fields) else None
    print(f'配乐参考 · 起始页 {origin} · {_settings(initial) if initial else _settings_text(fields)}', flush=True)
    saved = False
    names = checked_edit = None
    preset = f'Xiaozhi_Score_{uuid4().hex}'
    try:
        if refresh:
            view.move('edit')
            cancel()
            view.idle()
            check(project.SetCurrentTimeline(timeline), '无法重新选择配乐工作副本')
            view.read(idle=True, stable=True)
        view.move('deliver')
        view.phase = '记录原交付设置'
        previous = _ready_configuration(view, cancel)
        print(f'配乐参考 · 交付页初读 · {_settings(previous)}', flush=True)
        if initial and _valid_snapshot(initial) and initial['render_mode'] != previous['render_mode']:
            view.stop(RuntimeError(f'交付页原渲染模式已改变（原 {_settings(initial)}，实际 {_settings(previous)}）'))
        if early is not None and not _same_format(project, previous['render_format'], early):
            if origin != 'edit' or refresh or restore_start or not isinstance(position, str) or not position.strip():
                view.stop(RuntimeError(f'交付页初始化后原导出设置不一致，未开始渲染'
                                       f'（原页 {origin} {early!r}，实际 {_settings(previous)}）'))
            previous, checked_edit, names = _recheck_binding(view, cancel, position, early, previous)
        previous['render_preset'] = preset
        cancel()
        view.phase = '保存原交付预设'
        if names is not None:
            check(preset not in names, '本次临时交付预设名已存在，未开始渲染')
        _check_backup(view, previous, names, position)
        saved = project.SaveAsNewRenderPreset(preset)
        check(saved, '无法保存当前达芬奇渲染设置')
        # Verify even when cancelled immediately after Save. Uncertain
        # ownership must prevent both rendering and preset restoration.
        try:
            cancel()
        finally:
            _check_backup(view, previous, names | {preset} if names is not None else None, position)
        view.phase = '提取配乐参考'
        try:
            yield RenderGuard(view.read, view.poll_render), view.queue
        except IsolatedAudioRecoveryError as error:
            # A lower-level ownership check (e.g. a user-edited track)
            # has already failed. Do not navigate, seek, or delete a preset.
            view.stop(error)
    finally:
        # Cancellation is not consulted during recovery. A positive loss of
        # ownership is permanent, including when a later read looks normal.
        try:
            if view.interrupted:
                raise IsolatedAudioRecoveryError(view.interrupted)
            if saved:
                confirmed = _restore_configuration(view, previous, names, position, rendered_copy)
                saved = False
                _restore_position(view, origin, position, rendered_copy, confirmed, early, checked_edit)
            else:
                view.move(origin)
            view.phase = '结束参考渲染'
            view.idle()
        except Exception as error:
            detail = f'{view.phase} · {error}' if view.phase not in str(error) else str(error)
            if saved:
                detail += f'（临时渲染预设 {preset}）'
            raise IsolatedAudioRecoveryError('配乐参考渲染现场需要核对：' + detail) from error


def _bounds(first, end, selection):
    check(first == int(first) and end == int(end)
          and selection['first'] <= first < end <= selection['end'],
          '配乐参考范围超出可见画面或未对齐时间线整帧')
    return int(first), int(end)


def _audio_rows(state, selection, include_tail):
    tracks = {track['index'] for track in state['tracks'] if track['kind'] == 'audio' and track['enabled']}
    rows = [*selection['source'], *selection.get('tail', [])] if include_tail else selection['source']
    return [row for row in rows if row['track'] in tracks and row['enabled']]


def _audio(project, timeline, work, state, selection, rows, guard, cancel, queue):
    first, end = _bounds(selection['first'], selection['end'], selection)
    start = state['start_frame']
    fps = rate(state['fps'])
    guard()
    check(timeline.GetStartFrame() == start and rate(timeline.GetSetting('timelineFrameRate')) == fps,
          '提取配乐声音参考前，时间线起点或帧率已变化')
    return render_isolated_a1(
        project, timeline, work, guard, source_tracks=tuple(sorted({row['track'] for row in rows})),
        source_item_uids={row['uid'] for row in rows}, span=(first-start, end-start),
        require_isolation=False, frame_rate=fps, render_queue=queue, cancel=cancel,
    )


def _dimensions(timeline):
    width = int(timeline.GetSetting('timelineResolutionWidth'))
    height = int(timeline.GetSetting('timelineResolutionHeight'))
    check(width > 0 and height > 0, '无法读取配乐画面参考的时间线画幅')
    scale = min(Fraction(1), Fraction(640, max(width, height)))
    return tuple(max(2, round(size * scale / 2) * 2) for size in (width, height))


def _verify_proxy(ffprobe, output, frames, fps, width, height, guard, cancel):
    args = [str(ffprobe), '-v', 'error', '-count_frames', '-show_entries',
            'stream=codec_type,codec_name,width,height,avg_frame_rate,start_time,nb_read_frames',
            '-of', 'json', str(output)]
    deadline = time.monotonic() + max(20, frames / float(fps) * 2)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        try:
            while True:
                guard()
                cancel()
                check(time.monotonic() < deadline, '核对配乐画面参考超时')
                try:
                    data, errors = process.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
    check(process.returncode == 0 and not errors, '配乐画面参考无法完整解码')
    streams = [row for row in json.loads(data).get('streams', []) if row['codec_type'] in ('audio', 'video')]
    check(len(streams) == 1 and streams[0]['codec_type'] == 'video', '配乐画面参考包含额外音视频流')
    stream = streams[0]
    check(stream.get('codec_name') == 'h264' and (stream.get('width'), stream.get('height')) == (width, height)
          and Fraction(stream.get('avg_frame_rate', '0')) == fps
          and Fraction(stream.get('start_time', '-1')) == 0 and int(stream.get('nb_read_frames', 0)) == frames,
          '配乐画面参考的画幅、帧率或起止帧与时间线不符')


def _video(project, timeline, output, bounds, state, guard, cancel, queue, ffprobe):
    first, end = bounds
    fps = rate(state['fps'])
    width, height = _dimensions(timeline)
    guard()
    cancel()
    check(timeline.GetStartFrame() == state['start_frame']
          and rate(timeline.GetSetting('timelineFrameRate')) == fps,
          '提取配乐画面参考前，时间线起点或帧率已变化')
    check(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
          '达芬奇渲染队列已变动或正在渲染')
    check(project.SetCurrentRenderMode(1), '无法设置配乐画面参考的渲染模式')
    guard()
    cancel()
    check(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
          '达芬奇渲染队列已变动或正在渲染')
    check(project.SetCurrentRenderFormatAndCodec('mp4', 'H264'), '无法设置配乐画面参考的 H.264 MP4 编码')

    def verify_job(job):
        check((job.get('FormatWidth'), job.get('FormatHeight')) == (width, height)
              and rate(job.get('FrameRate')) == fps, '配乐画面参考的渲染任务画幅或帧率读回不符')

    _render_one(
        project, timeline, output, guard, cancel, fps=fps, queue=queue, label='配乐画面参考',
        settings=dict(MarkIn=first, MarkOut=end-1, ExportVideo=True, ExportAudio=False,
                      FormatWidth=width, FormatHeight=height, FrameRate=round(float(fps), 3), DataBurnIn='None'),
        verify_job=verify_job,
    )
    _verify_proxy(ffprobe, output, end-first, fps, width, height, guard, cancel)


def _capture(app, project, timeline, folder, state, selection, spans, rows, guard, cancel, ffprobe=None,
             *, draft_id=None):
    if draft_id:
        guard()
        check(timeline.GetUniqueId() == draft_id, '配乐参考工作副本身份不符')
    if spans:
        ffprobe = ffprobe or shutil.which('ffprobe')
        check(ffprobe, '缺少 ffprobe，无法核对配乐画面参考')
    folder.mkdir()
    for refresh in (False, True):
        target = folder / '渲染续核' if refresh else folder
        if refresh:
            target.mkdir()
        references = dict(video=[], audio=None)
        try:
            rendered = {} if draft_id else None
            with _delivery(app, project, timeline, guard, cancel, refresh=refresh,
                           rendered_copy=rendered) as (active, queue):
                if rows:
                    check(_load_audio_preset(project, active, cancel, queue),
                          '无法载入达芬奇音频渲染预设')
                    references['audio'] = _audio(
                        project, timeline, target, state, selection, rows, active, cancel, queue)
                if spans:
                    active()
                    cancel()
                    check(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
                          '达芬奇渲染队列已变动或正在渲染')
                    check(project.LoadRenderPreset(DEFAULT_RENDER_PRESET), '无法载入达芬奇 H.264 Master 预设')
                for index, bounds in enumerate(spans, 1):
                    output = target / f'picture_{index:03d}.mp4'
                    _video(project, timeline, output, bounds, state, active, cancel, queue, ffprobe)
                    references['video'].append((*bounds, output))
                if draft_id:
                    # Authorize recovery only after the final render and
                    # its media verification have both completed.
                    last = spans[-1] if spans else (selection['first'], selection['end'])
                    rendered.update(draft_id=draft_id, state=state, bounds=last)
            return references
        except RenderStartUnavailable as error:
            if refresh or error.status != 'Ready':
                raise


def capture(app, project, timeline, work, state, selection, needs, guard, cancel, *, ffprobe=None, draft_id=None):
    """Capture requested composites and PCM whose sample zero is the first picture frame."""
    spans = [_bounds(first, end, selection) for first, end in needs['video']]
    rows = _audio_rows(state, selection, include_tail=True) if needs['audio'] else []
    if not spans and not rows:
        return dict(video=[], audio=None)
    folder = Path(work).resolve() / '配乐参考'
    return _capture(app, project, timeline, folder, state, selection, spans, rows, guard, cancel, ffprobe,
                    draft_id=draft_id)


def isolated_audio(app, project, timeline, work, state, selection, guard, cancel):
    """Render original dialogue and ambience with the copy's current clip isolation."""
    rows = _audio_rows(state, selection, include_tail=False)
    if not rows:
        return None
    folder = Path(work).resolve() / '分离后原声'
    references = _capture(app, project, timeline, folder, state, selection, [], rows, guard, cancel)
    return references['audio']
