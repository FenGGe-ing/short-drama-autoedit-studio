"""Render only the original source audio and restore the other tracks."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import subprocess
import time
import wave

from .state import check


RENDER_START_FAILURE='无法开始达芬奇同期声渲染'
DEFAULT_RENDER_PRESET='H.264 Master'


class IsolatedAudioUnavailable(RuntimeError):
    """No verified timeline reference is available."""


class IsolatedAudioRecoveryError(RuntimeError):
    """Native render state is uncertain. Preserve the timeline for recovery."""


class RenderGuard:
    """Separate checks for ordinary actions and polling our specific job."""

    def __init__(self, check_view, poll):
        self.check_view = check_view
        self.poll = poll

    def __call__(self):
        return self.check_view()


def _poll_render(guard, uid, signature):
    if isinstance(guard, RenderGuard) and uid and signature is not None:
        return guard.poll(uid, signature)
    return guard()


class RenderStartUnavailable(IsolatedAudioUnavailable):
    """The owned job did not start."""

    def __init__(self, message, status):
        super().__init__(f'{message}，任务状态 {status or "未知"}')
        self.status = status


def _require(value, message):
    if not value:
        raise IsolatedAudioUnavailable(message)
    return value


def _wav_format(project):
    formats = project.GetAudioRenderFormats() or {}
    extension = next((value for value in formats.values()
                      if isinstance(value, str) and value.lower() == 'wav'), None)
    _require(extension, '达芬奇未提供独立 WAV 音频渲染')
    codecs = project.GetAudioRenderCodecs(extension) or {}
    codec = next((value for label, value in codecs.items() if isinstance(value, str)
                  and ('pcm' in label.lower() or 'pcm' in value.lower())), None)
    return extension, _require(codec, '达芬奇未提供 WAV PCM 编码')


def _verify_wave(path, expected_frames, *, round_boundary=False):
    try:
        with wave.open(str(path), 'rb') as audio:
            _require((audio.getnchannels(), audio.getframerate(), audio.getsampwidth(),
                      audio.getcomptype()) == (2, 48000, 3, 'NONE'),
                     'A1 音频的声道、采样率、位深或时长与时间线不符')
            actual_frames = audio.getnframes()
            _require(actual_frames > 0 and abs(actual_frames - expected_frames) <= int(round_boundary),
                     'A1 音频的时长与时间线不符')
            audio.setpos(actual_frames - 1)
            _require(len(audio.readframes(1)) == 6, 'A1 音频文件在预期结束前已截断')
        if actual_frames != expected_frames:
            # Resolve can quantize fractional-rate in/out points separately.
            # Preserve the first sample and normalize only the final sample.
            normalized = path.with_suffix('.aligned.wav')
            with wave.open(str(path), 'rb') as source, wave.open(str(normalized), 'wb') as target:
                target.setparams(source.getparams())
                remaining = min(actual_frames, expected_frames)
                while remaining > 0:
                    count = min(remaining, 48000)
                    data = source.readframes(count)
                    _require(len(data) == count * 6, 'A1 音频文件在预期结束前已截断')
                    target.writeframesraw(data)
                    remaining -= count
                if actual_frames < expected_frames:
                    target.writeframesraw(bytes(6))
            normalized.replace(path)
    except (EOFError, OSError, wave.Error) as error:
        raise IsolatedAudioUnavailable('无法读取达芬奇生成的 A1 PCM 音频') from error


def _render_jobs(project):
    jobs = project.GetRenderJobList()
    check(isinstance(jobs, list) and all(isinstance(job, dict)
          and isinstance(job.get('JobId'), str) and job['JobId'] for job in jobs)
          and len({job['JobId'] for job in jobs}) == len(jobs),
          '无法核对达芬奇渲染任务归属')
    return {job['JobId']: job for job in jobs}


def _job_settings(job):
    dynamic = {'JobStatus', 'CompletionPercentage', 'TimeTakenToRenderInMs',
               'EstimatedTimeRemainingInMs', 'FramesRendered'}
    return {key: value for key, value in job.items() if key not in dynamic}


def _queue_settings(project):
    return {uid: _job_settings(job) for uid, job in _render_jobs(project).items()}


def _remove_render_job(project, uid, guard, queue, signature, label):
    _poll_render(guard, uid, signature)
    jobs = _render_jobs(project)
    if uid in jobs and signature is not None:
        check(_job_settings(jobs[uid]) == signature, f'{label}渲染任务的配置已变化')
    if project.IsRenderingInProgress():
        check(signature is not None and uid in jobs
              and (project.GetRenderJobStatus(uid) or {}).get('JobStatus') == 'Rendering',
              f'无法确认当前渲染属于本次{label}')
        check(not any((project.GetRenderJobStatus(other) or {}).get('JobStatus') == 'Rendering'
                      for other in jobs if other != uid), '检测到其他渲染正在运行')
        project.StopRendering()
        deadline = time.monotonic() + 10
        while project.IsRenderingInProgress():
            _poll_render(guard, uid, signature)
            check(time.monotonic() < deadline, f'{label}渲染仍在运行，已保留现场')
            time.sleep(.2)
        guard()
    if isinstance(guard, RenderGuard):
        guard()
    observed = _queue_settings(project)
    unrelated = {ident: job for ident, job in observed.items() if ident != uid}
    if uid in observed:
        check(signature is None or observed[uid] == signature, f'{label}渲染任务的配置已变化')
        check(not project.IsRenderingInProgress() and project.DeleteRenderJob(uid),
              f'无法移除本次{label}渲染任务')
    check(_queue_settings(project) == unrelated, '达芬奇渲染队列在清理期间发生变化')
    check(unrelated == queue, '达芬奇已有渲染任务发生变化')


def _render_format(project):
    settings=project.GetCurrentRenderFormatAndCodec()
    if (isinstance(settings,dict) and isinstance(settings.get('format'),str) and settings['format']
            and isinstance(settings.get('codec'),str)):
        return settings['format'],settings['codec']
    return None


def _initialize_owned_render(project, guard, previous, mode):
    # A newly created project can report a container with no selected codec.
    # Establish a restorable Deliver preset before applying the isolated PCM settings.
    guard()
    try:
        check(project.LoadRenderPreset(DEFAULT_RENDER_PRESET),'无法加载达芬奇内置渲染预设')
        guard()
        selected=_render_format(project)
        if selected is None or not selected[1]:
            check(project.SetCurrentRenderFormatAndCodec('mp4','H264'),'无法初始化达芬奇 MP4 渲染编码')
            selected=_render_format(project)
            check(selected is not None and tuple(value.lower() for value in selected)==('mp4','h264'),
                  '新工程达芬奇渲染格式初始化后读回不符')
        return selected
    except (AttributeError,TypeError,ValueError,RuntimeError) as error:
        try:
            guard()
            unchanged=_render_format(project)==previous and project.GetCurrentRenderMode()==mode
        except (AttributeError,TypeError,ValueError,RuntimeError):
            unchanged=False
        if unchanged:
            raise IsolatedAudioUnavailable(f'新工程无法初始化达芬奇渲染预设：{error}') from error
        raise IsolatedAudioRecoveryError(f'新工程渲染预设需要核对，已保留：{error}') from error


def _restore_render(project, guard, previous, mode, *, reset_preset):
    if reset_preset:
        guard()
        check(project.LoadRenderPreset(DEFAULT_RENDER_PRESET),'A1 音频核对后无法恢复新工程渲染预设')
    guard()
    if project.GetCurrentRenderMode() != mode:
        check(project.SetCurrentRenderMode(mode), 'A1 音频核对后无法恢复达芬奇渲染模式')
    if _render_format(project) != previous:
        check(project.SetCurrentRenderFormatAndCodec(*previous),
              'A1 音频核对后无法恢复达芬奇渲染格式')
    check(_render_format(project)==previous and project.GetCurrentRenderMode()==mode,
          'A1 音频核对后渲染模式或格式读回不符')


def _start_render(project, uid, guard, cancel, queue, signature, label):
    status = None
    for delay in (0, .25, .75):
        if delay:
            time.sleep(delay)
        guard()
        cancel()
        check(_queue_settings(project) == {**queue, uid: signature}, '达芬奇渲染队列已变动')
        if project.IsRenderingInProgress():
            check(delay and (project.GetRenderJobStatus(uid) or {}).get('JobStatus') == 'Rendering'
                  and not any((project.GetRenderJobStatus(other) or {}).get('JobStatus') == 'Rendering'
                              for other in queue), '达芬奇已开始其他渲染')
            return
        if project.StartRendering([uid]):
            return
        status = (project.GetRenderJobStatus(uid) or {}).get('JobStatus')
        if status in ('Rendering', 'Complete'):
            return
        if status not in (None, 'Ready'):
            break
    message = RENDER_START_FAILURE if label == 'A1 音频' else f'无法开始达芬奇{label}渲染'
    raise RenderStartUnavailable(message, status)


def _render_one(project, timeline, output, guard, cancel, *, settings, fps, queue, label,
                verify_job=None, audio_format=None):
    first_frame, last_frame = settings['MarkIn'], settings['MarkOut']
    uid = signature = None
    guard()
    cancel()
    check(not project.IsRenderingInProgress(), '达芬奇正在渲染')
    _require(_queue_settings(project) == queue, '达芬奇渲染队列已变动')
    try:
        options = dict(settings, SelectAllFrames=False, TargetDir=str(output.parent),
                       CustomName=output.stem, UseUniqueFilenames=False, ExportSubtitle=False)
        _require(project.SetCurrentRenderMode(1), f'无法设置达芬奇{label}渲染模式')
        guard()
        cancel()
        _require(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
                 '达芬奇渲染队列已变动或正在渲染')
        _require(project.SetRenderSettings(options), f'无法设置达芬奇{label}渲染')
        if audio_format is not None:
            current = _render_format(project) or ('', '')
            if tuple(part.lower() for part in current) != tuple(part.lower() for part in audio_format):
                guard()
                cancel()
                _require(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
                         '达芬奇渲染队列已变动或正在渲染')
                # Reapply the scoped options after trying a direct WAV selection.
                project.SetCurrentRenderFormatAndCodec(*audio_format)
                guard()
                cancel()
                _require(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
                         '达芬奇渲染队列已变动或正在渲染')
                _require(project.SetRenderSettings(options), f'无法应用达芬奇{label}的 WAV 渲染设置')
        guard()
        cancel()
        _require(_queue_settings(project) == queue and not project.IsRenderingInProgress(),
                 '达芬奇渲染队列已变动或正在渲染')
        created = project.AddRenderJob()
        _require(isinstance(created, str) and created and created not in queue, f'无法建立达芬奇{label}渲染任务')
        uid = created
        job = _require(_render_jobs(project).get(uid), f'无法读取新建的{label}渲染任务')
        signature = _job_settings(job)
        _require(job.get('TargetDir') and Path(job['TargetDir']).resolve() == output.parent
                 and job.get('IsExportVideo') is settings['ExportVideo']
                 and job.get('IsExportAudio') is settings['ExportAudio']
                 and job.get('TimelineName') == timeline.GetName()
                 and (job.get('MarkIn'), job.get('MarkOut')) == (first_frame, last_frame)
                 and job.get('OutputFilename') == output.name, f'{label}渲染任务范围或音视频类型与预期不符')
        if verify_job is not None:
            verify_job(job)
        _start_render(project, uid, guard, cancel, queue, signature, label)
        deadline = time.monotonic() + max(120, (last_frame - first_frame + 1) / float(fps) * 8)
        while True:
            _poll_render(guard, uid, signature)
            cancel()
            status = (project.GetRenderJobStatus(uid) or {}).get('JobStatus')
            if status == 'Complete' and not project.IsRenderingInProgress():
                break
            _require(status in ('Ready', 'Rendering', 'Complete'), f'达芬奇{label}渲染未完成，状态 {status}')
            _require(time.monotonic() < deadline, f'达芬奇{label}渲染超时')
            time.sleep(.2)
    finally:
        try:
            _remove_render_job(project, uid, guard, queue, signature, label)
        except Exception as error:
            raise IsolatedAudioRecoveryError(f'{label}渲染队列需要核对，已保留现场：{error}') from error


class _ProbeMutes:
    """Record only successful, read-back clip mutes. Never restore a track switch."""

    def __init__(self, timeline, baseline, idle):
        self.timeline = timeline
        self.idle = idle
        self.expected = deepcopy(baseline)
        self.clips = {item['uid']: item for track in self.expected['tracks']
                      if track['kind'] == 'audio' and track['enabled']
                      for item in track['items'] if item['enabled']}
        self.muted = []

    def _verify(self):
        from material_export import fingerprint, inspect_timeline

        self.idle()
        observed = inspect_timeline(self.timeline)
        check(fingerprint(observed) == fingerprint(self.expected),
              'A1 核对期间时间线结构、轨道或片段启用状态有额外变化，未覆盖这些改动')

    def _set(self, native, uid, enabled):
        from material_export import _readback

        self.idle()
        previous = not enabled
        check(uid in self.clips and native and str(native.GetUniqueId()) == uid
              and native.GetClipEnabled() is previous,
              'A1 核对片段身份或启用状态已变动')
        check(native.SetClipEnabled(enabled), '无法设置 A1 核对片段启用状态')
        _readback(native.GetClipEnabled, enabled, 'A1 核对片段启用状态读回不符')
        self.clips[uid]['enabled'] = enabled

    def mute(self, clip_ids, cancel):
        from material_export import _native_items

        items = _native_items(self.timeline)
        for uid in clip_ids:
            cancel()
            self._set(items.get(uid), uid, False)
            self.muted.append(uid)
        self._verify()

    def restore(self):
        from material_export import _native_items

        # No attribution is possible after a foreign change. In particular
        # never re-enable a clip just because it was enabled in the snapshot.
        self._verify()
        if not self.muted:
            return
        items = _native_items(self.timeline)
        for uid in reversed(self.muted):
            self._set(items.get(uid), uid, True)
        self._verify()


def render_isolated_a1(project, timeline, work, identity_guard, *, source_tracks=(1,),span=None,
                       cancel=lambda:None,initialize_default=False,frame_rate=None,
                       source_item_uids=None,require_isolation=True,render_queue=None):
    """Return time-aligned 48 kHz PCM from source audio tracks.

    A caller supplying render_queue also owns restoration of the Deliver preset.
    """
    timeline_uid = timeline.GetUniqueId()
    conflict = None

    def guard():
        nonlocal conflict
        if conflict:
            raise IsolatedAudioRecoveryError(conflict)
        for attempt in range(6):
            identity_guard()
            active = project.GetCurrentTimeline()
            uid = active.GetUniqueId() if active else None
            if uid and uid == timeline_uid:
                return
            if uid or render_queue is None or attempt == 5:
                conflict = ('达芬奇时间线已切换' if uid else '无法确认当前达芬奇时间线') + '，已停止 A1 音频核对'
                raise IsolatedAudioRecoveryError(conflict)
            time.sleep(.05)

    guard()
    cancel()
    check(not project.IsRenderingInProgress(), '达芬奇正在渲染，不能继续制作时间线')
    queue = _queue_settings(project)
    _require(queue == ({} if render_queue is None else render_queue),
             '达芬奇渲染队列已有任务或已变动，跳过 A1 音频核对')
    source_items = {track:timeline.GetItemListInTrack('audio',track) or [] for track in source_tracks}
    _require(all(timeline.GetIsTrackEnabled('audio',track) for track,items in source_items.items() if items),
             '视频素材音频轨未启用')
    other_tracks = [track for track in range(1, timeline.GetTrackCount('audio') + 1)
                    if track not in source_tracks and timeline.GetItemListInTrack('audio', track)
                    and timeline.GetIsTrackEnabled('audio', track)]
    if require_isolation:
        from .clips import read_voice_isolation
        _require(any((read_voice_isolation(item) or {}).get('enabled')
                     for items in source_items.values() for item in items),
                 '视频素材音频轨暂无人声分离片段可供核对')
    timeline_start = timeline.GetStartFrame()
    timeline_end = timeline.GetEndFrame()
    first_frame, end_frame = (timeline_start, timeline_end) if span is None else (
        timeline_start + span[0], timeline_start + span[1])
    _require(timeline_start <= first_frame < end_frame <= timeline_end and
             first_frame == int(first_frame) and end_frame == int(end_frame), 'A1 核对区间超出时间线或未对齐整帧')
    first_frame, end_frame = int(first_frame), int(end_frame)
    if frame_rate is None:
        _require(float(timeline.GetSetting('timelineFrameRate')) == 25, 'A1 音频核对需要有效的 25 fps 时间线')
        fps = Fraction(25)
    else:
        fps = Fraction(frame_rate)
        _require(fps > 0, '无法读取 A1 音频核对所需的时间线帧率')
    samples_per_frame = 48000 / fps
    extension, codec = _wav_format(project)
    previous = mode = None
    if render_queue is None:
        previous = _render_format(project)
        mode = project.GetCurrentRenderMode()
        _require(type(mode) is int and mode in (0, 1) and previous
                 and (previous[1] or initialize_default),
                 '无法读取 A1 音频核对前的达芬奇渲染模式和格式')
    folder = Path(work).resolve() / 'a1_probe'
    folder.mkdir()
    output = folder / 'isolated_a1.wav'
    mutes = None

    def idle():
        guard()
        check(not project.IsRenderingInProgress() and _queue_settings(project) == queue,
              'A1 核对期间渲染队列已变动或正在渲染')

    guard()
    cancel()
    initialized = previous is not None and not previous[1]
    if initialized:
        previous = _initialize_owned_render(project,guard,previous,mode)
    try:
        guard()
        cancel()
        if other_tracks or source_item_uids is not None:
            from material_export import inspect_timeline

            baseline = inspect_timeline(timeline)
            mutes = _ProbeMutes(timeline, baseline, idle)
            if source_item_uids is None:
                clip_ids = [item['uid'] for track in baseline['tracks']
                            if track['kind']=='audio' and track['enabled'] and track['index'] not in source_tracks
                            for item in track['items'] if item['enabled']]
            else:
                sources = set(source_item_uids)
                audible = {item['uid']: track['index'] for track in baseline['tracks']
                           if track['kind']=='audio' and track['enabled']
                           for item in track['items'] if item['enabled']}
                _require(sources and sources <= audible.keys() and
                         all(audible[uid] in source_tracks for uid in sources),
                         '要保留的同期声片段身份或启用状态已变化')
                clip_ids = [uid for uid in audible if uid not in sources]
            if clip_ids:
                mutes.mute(clip_ids, cancel)
        render_guard = RenderGuard(guard, identity_guard.poll) if isinstance(identity_guard, RenderGuard) else guard
        _render_one(project, timeline, output, render_guard, cancel, fps=fps, queue=queue, label='A1 音频',
                    settings=dict(MarkIn=first_frame, MarkOut=end_frame-1, ExportVideo=False,
                                  ExportAudio=True, AudioFormat=extension, AudioCodec=codec,
                                  AudioBitDepth=24, AudioSampleRate=48000),
                    audio_format=(extension, codec) if render_queue is not None else None)
        expected_frames = round((end_frame - first_frame) * samples_per_frame)
        _verify_wave(output, expected_frames, round_boundary=samples_per_frame.denominator != 1)
        return output
    finally:
        try:
            guard()
            check(not project.IsRenderingInProgress(), '达芬奇仍在渲染，已保留 A1 音频现场')
            if mutes is not None:
                mutes.restore()
            if previous is not None:
                _restore_render(project, guard, previous, mode, reset_preset=initialized)
        except Exception as error:
            raise IsolatedAudioRecoveryError(f'A1 音频渲染现场需要核对，已保留：{error}') from error


def voice_meter(job, wav, row, first_frame=0):
    from music_gain import measure_file

    try:
        return measure_file(job['ffmpeg'], wav, start_s=(row['at'] - first_frame) / 25,
                            duration_s=row['duration'] / 25)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        return dict(status='measurement_unavailable', valid=False, reason=str(error))


def voice_gain(measurement,current_gain,contains_speech,*,target=None):
    """Translate measured source-track loudness into one native clip gain change."""
    from dialogue_loudness import (NATIVE_MAX_GAIN_DB, NATIVE_MIN_GAIN_DB,
                                   native_gain_step,voice_gain_request,voice_target)

    if measurement.get('true_peak_dbtp') is None:
        return current_gain
    _,delta = voice_gain_request(measurement,contains_speech,target or voice_target())
    return min(NATIVE_MAX_GAIN_DB, max(NATIVE_MIN_GAIN_DB, native_gain_step(current_gain + delta)))
