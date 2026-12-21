"""Verify new effect peaks through Resolve's editable clip and stereo mix path."""
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import soundfile as sf

from audio_mix_preview import (
    BUS_HEADROOM_DBTP, EFFECT_PEAK_DBFS, MAX_EFFECT_PEAK_DBFS, MIN_EFFECT_PEAK_DBFS,
    MAX_PERCEPTUAL_DBFS, MIN_PERCEPTUAL_DBFS, PERCEPTUAL_PROFILE, RATE, SFX_PEAK_PROFILE,
    metered_effect_gain,
)
from music_gain import db, measure_file
from native.clips import apply_audio_gain, audio_gain
from native.isolated_audio import (
    IsolatedAudioRecoveryError, IsolatedAudioUnavailable, render_isolated_a1,
)
from native.state import CancelledError, check, write
from score_reference import _delivery, _load_audio_preset
from score_timeline import rate


REPORT_NAME = '音效原生峰值核对.json'
RETRY_REPORT_NAME = '音效原生峰值续核.json'
_PCM24_POSITIVE_LIMIT = 1. - 2 ** -23
_PEAK_TOLERANCE_DB = .00001
_TARGET_TOLERANCE_DB = .11
_AUDIBLE_FLOOR_DBFS = -70.
# A saturated PCM sample no longer tells us how far the bus overshot.
# Reserve about half the amplitude and verify the actual result.
_CLIPPED_RESERVE_DB = 6.


@dataclass(frozen=True)
class _Effect:
    item: object
    row: dict
    spec: dict
    uid: str
    gain: float
    target: float
    first_sample: int
    end_sample: int
    receipt: dict

    @property
    def perceptual(self):
        return self.spec['sfx_peak_profile'] == PERCEPTUAL_PROFILE


def _audio_tracks(timeline):
    tracks = {}
    for track in range(1, timeline.GetTrackCount('audio') + 1):
        enabled = timeline.GetIsTrackEnabled('audio', track)
        check(type(enabled) is bool, f'无法读取 A{track} 音轨启用状态')
        if enabled:
            items = timeline.GetItemListInTrack('audio', track) or []
            if items:
                tracks[track] = {item.GetUniqueId(): item.GetClipEnabled() for item in items}
    return tracks


def _check_item(item, uid, start, row):
    check(item.GetUniqueId() == uid and item.GetClipEnabled() is True
          and item.GetStart() == start + row['at']
          and item.GetEnd() == start + row['at'] + row['duration'],
          f'音效 {uid} 的身份、区间或启用状态已变化')


def _read_effects(items, tracks, start, frames, fps, receipt):
    effects = []
    seen = set()
    # Carry enough route output on either side to include ordinary filter tails
    # and to avoid cutting waveform interpolation at the native clip boundary.
    pad_frames = max(1, round(fps / 4))
    for item, row, spec in items:
        uid = item.GetUniqueId()
        first, count, track = row['at'], row['duration'], row['track']
        end = first + count
        check(uid and uid not in seen and tracks.get(track, {}).get(uid) is True,
              '无法在指定原生轨道定位要测量的音效')
        check(int(first) == first and int(end) == end and 0 <= first < end <= frames,
              f'音效 {uid} 的原生区间超出时间线或未对齐整帧')
        _check_item(item, uid, start, row)
        gain = audio_gain(item)
        check(gain is not None and math.isfinite(gain) and abs(gain - float(row['gain_db'])) < .02,
              f'音效 {uid} 的原生增益读回与写入值不符')
        profile = spec['sfx_peak_profile']
        if profile == PERCEPTUAL_PROFILE:
            target = spec.get('sfx_target_dbfs')
            check(type(target) in (int, float) and MIN_PERCEPTUAL_DBFS <= target <= MAX_PERCEPTUAL_DBFS,
                  f'音效 {uid} 缺少有效的听感峰值上限，需要 {MIN_PERCEPTUAL_DBFS:g} 至 {MAX_PERCEPTUAL_DBFS:g} dBFS')
        else:
            target = float(spec.get('sfx_target_dbfs', EFFECT_PEAK_DBFS))
            check(MIN_EFFECT_PEAK_DBFS <= target <= MAX_EFFECT_PEAK_DBFS, f'音效 {uid} 的峰值目标无效')
        lo, hi = max(0, int(first) - pad_frames), min(frames, int(end) + pad_frames)
        entry = dict(uid=uid, track_index=track, record_frames=[int(first), int(end)],
                     measurement_frames=[lo, hi], event_type=spec.get('event_type', 'sfx'),
                     display_name=spec.get('display_name') or row.get('display_name'),
                     sfx_peak_profile=profile, sfx_target_dbfs=target, initial_clip_gain_db=gain)
        if profile == PERCEPTUAL_PROFILE:
            entry['target_semantics'] = 'ceiling'
            if isinstance(spec.get('sfx_perception'), dict):
                entry['sfx_perception'] = spec['sfx_perception']
        if 'scale' in spec:
            entry['scale'] = spec['scale']
        effects.append(_Effect(item, row, spec, uid, gain, target,
                               round(lo * RATE / fps), round(hi * RATE / fps), entry))
        seen.add(uid)
        receipt['events'].append(entry)
    return effects


def _groups(effects):
    """Clips in a group have disjoint measurement windows, including tail context."""
    groups = []
    for event in sorted(effects, key=lambda effect: effect.first_sample):
        group = next((group for group in groups if group[-1].end_sample < event.first_sample), None)
        if group is None:
            groups.append([event])
        else:
            group.append(event)
    return groups


def _read(audio, first, end):
    audio.seek(first)
    signal = audio.read(end - first, dtype='float64', always_2d=True)
    if len(signal) != end - first or not np.isfinite(signal).all():
        raise IsolatedAudioUnavailable('达芬奇 PCM 采样区间读取不完整')
    return signal


def _check_pcm(audio, samples):
    if (audio.samplerate, audio.channels, audio.subtype, audio.frames) != (RATE, 2, 'PCM_24', samples):
        raise IsolatedAudioUnavailable('达芬奇立体声 PCM 的采样率、位深或时间线长度不符')


def _open_pcm(path):
    try:
        return sf.SoundFile(path)
    except (OSError, sf.LibsndfileError) as error:
        raise IsolatedAudioUnavailable(f'无法读取达芬奇音频测量文件 · {error}') from error


def _peak(signal):
    peak = float(np.max(np.abs(signal), initial=0.))
    return db(peak) if peak else None


def _full_scale(signal):
    # The positive endpoint of signed 24-bit PCM is one code below +1.
    return (signal >= _PCM24_POSITIVE_LIMIT) | (signal <= -1.)


def _saturated(signal):
    return int(np.count_nonzero(_full_scale(signal)))


def _quiet_gap(audio, first, end, cancel):
    while first < end:
        cancel()
        stop = min(first + RATE, end)
        peak = _peak(_read(audio, first, stop))
        if peak is not None and peak >= _AUDIBLE_FLOOR_DBFS:
            return False
        first = stop
    return True


def _clipping_spans(frame_counts):
    spans = []
    for frame, count in sorted(frame_counts.items()):
        if spans and spans[-1]['last_frame'] + 1 == frame:
            spans[-1]['last_frame'] = frame
            spans[-1]['full_scale_sample_values'] += count
        else:
            spans.append(dict(first_frame=frame, last_frame=frame, full_scale_sample_values=count))
    return spans


def _mix_levels(path, samples, ffmpeg, cancel, *, fps=None):
    frame_counts = {}
    offset, peak_sample, peak = 0, None, 0.
    with _open_pcm(path) as audio:
        _check_pcm(audio, samples)
        saturated = 0
        for signal in audio.blocks(blocksize=RATE, dtype='float64', always_2d=True):
            cancel()
            full_scale = _full_scale(signal)
            saturated += int(np.count_nonzero(full_scale))
            if fps is not None:
                counts = np.count_nonzero(full_scale, axis=1)
                positions = np.flatnonzero(counts)
                frames = (offset + positions) * fps.numerator // (RATE * fps.denominator)
                unique, first = np.unique(frames, return_index=True)
                for frame, count in zip(unique, np.add.reduceat(counts[positions], first)):
                    key = int(frame)
                    frame_counts[key] = frame_counts.get(key, 0) + int(count)
                absolute = np.abs(signal)
                maximum = int(np.argmax(absolute))
                if absolute.flat[maximum] > peak:
                    peak = float(absolute.flat[maximum])
                    peak_sample = offset + maximum // signal.shape[1]
            offset += len(signal)
    try:
        measured = measure_file(ffmpeg, path)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise IsolatedAudioUnavailable(f'无法测量达芬奇全混音真峰 · {error}') from error
    cancel()
    true_peak, sample_peak = measured['true_peak_dbtp'], measured['sample_peak_dbfs']
    if (measured['samples'] != samples or (true_peak is None and sample_peak is not None)
            or any(value is not None and not math.isfinite(value) for value in (true_peak, sample_peak))):
        raise IsolatedAudioUnavailable('无法核对达芬奇全混音真峰')
    result = dict(pcm=str(path), samples=samples, sample_rate=RATE, channels=2,
                  sample_peak_dbfs=measured['sample_peak_dbfs'], true_peak_dbtp=measured['true_peak_dbtp'],
                  full_scale_sample_values=saturated, true_peak_measurement=measured['method'])
    if fps is not None:
        result['clipping_spans'] = _clipping_spans(frame_counts)
        if peak_sample is not None:
            result['sample_peak_frame'] = peak_sample * fps.numerator // (RATE * fps.denominator)
    return result


def _capture(project, timeline, directory, start, frames, fps, tracks, groups, ffmpeg,
             guard, cancel, queue, receipt, phase):
    directory.mkdir()
    guard()
    cancel()
    check(timeline.GetStartFrame() == start and timeline.GetEndFrame() == start + frames
          and rate(timeline.GetSetting('timelineFrameRate')) == fps and _audio_tracks(timeline) == tracks,
          '音效峰值核对时，时间线范围、帧率或轨道启用状态已变化')
    sample_count = round(frames * RATE / fps)
    options = dict(span=(0, frames), frame_rate=fps, require_isolation=False, render_queue=queue, cancel=cancel)
    full = directory / '全混音'
    full.mkdir()
    path = render_isolated_a1(project, timeline, full, guard, source_tracks=tuple(tracks), **options)
    receipt[f'{phase}_mix'] = _mix_levels(path, sample_count, ffmpeg, cancel, fps=fps)
    stems = {}
    for index, group in enumerate(groups, 1):
        solo = directory / f'音效独奏-{index:02d}'
        solo.mkdir()
        uid_set = {event.uid for event in group}
        path = render_isolated_a1(project, timeline, solo, guard, **options,
                                  source_tracks=tuple(sorted({event.row['track'] for event in group})),
                                  source_item_uids=uid_set)
        with _open_pcm(path) as audio:
            _check_pcm(audio, sample_count)
            cursor = 0
            for event in group:
                cancel()
                if not _quiet_gap(audio, cursor, event.first_sample, cancel):
                    raise IsolatedAudioUnavailable('音效独奏在预计区间外有信号，无法区分插件延迟、轨道信号或相邻音效')
                signal = _read(audio, event.first_sample, event.end_sample)
                peak = _peak(signal)
                event.receipt[phase] = dict(pcm=str(path), sample_peak_dbfs=round(peak, 5) if peak is not None else None,
                                            full_scale_sample_values=_saturated(signal))
                stems[event.uid] = signal
                cursor = event.end_sample
            if not _quiet_gap(audio, cursor, sample_count, cancel):
                raise IsolatedAudioUnavailable('音效独奏在预计区间外有信号，无法区分插件延迟、轨道信号或相邻音效')
    return stems


def _gain_proposals(effects, stems, mix_path, cancel):
    peaks = {event.uid: _peak(stems[event.uid]) for event in effects}
    proposals = []
    # Resolve overlapping windows with cuts first. Each subsequent estimate uses
    # the sample-aligned sum with any earlier proposed gain changes.
    ordered = sorted(effects, key=lambda event: event.target -
                     (peaks[event.uid] if peaks[event.uid] is not None else _AUDIBLE_FLOOR_DBFS))
    with _open_pcm(mix_path) as full:
        for event in ordered:
            cancel()
            measured = peaks[event.uid]
            if measured is None or measured < _AUDIBLE_FLOOR_DBFS:
                event.receipt['proposal_reason'] = '独奏中没有可校正的信号，请核对声道路由、音轨推子或插件'
                continue
            first, end = event.first_sample, event.end_sample
            routed = stems[event.uid]
            mixed = _read(full, first, end)
            base = mixed - routed
            for earlier, gain in proposals:
                lo, hi = max(first, earlier.first_sample), min(end, earlier.end_sample)
                if lo < hi:
                    offset = earlier.first_sample
                    base[lo - first:hi - first] += (
                        stems[earlier.uid][lo - offset:hi - offset] * (10 ** ((gain - earlier.gain) / 20) - 1)
                    )
            # Only a saturated channel carrying this solo warrants a clipping
            # reserve. A neighboring overload stays in the full mix report.
            bus_clipped = np.any(_full_scale(mixed) & (routed != 0.))
            solo_clipped = event.perceptual and bool(event.receipt['initial']['full_scale_sample_values'])
            clipping = bus_clipped or solo_clipped
            if event.perceptual:
                target = event.target
                if solo_clipped:
                    target = max(MIN_PERCEPTUAL_DBFS, target - _CLIPPED_RESERVE_DB)
                elif bus_clipped:
                    target = max(MIN_PERCEPTUAL_DBFS, min(target, measured - _CLIPPED_RESERVE_DB))
            else:
                target = MIN_EFFECT_PEAK_DBFS if clipping else min(event.target, MAX_EFFECT_PEAK_DBFS - .1)
            try:
                planned = metered_effect_gain(base, routed * 10 ** (-event.gain / 20),
                                              profile=event.spec['sfx_peak_profile'], target_dbfs=target, return_receipt=True,
                                              current_gain_db=None if clipping and not event.perceptual else event.gain,
                                              native_proposal=True)
            except ValueError as error:
                event.receipt['proposal_reason'] = str(error)
                continue
            if planned.get('sfx_current_gain_fits') and _clip_is_safe(event, 'initial'):
                # Target chasing cannot repair an overload outside this solo.
                # Do not write and re-render a valid clip just to revert it.
                event.receipt['proposal_reason'] = '本条音效电平合格，超峰在本条音效未覆盖处，保留当前增益。'
                continue
            gain = planned['gain_db']
            if event.perceptual and gain >= event.gain:
                continue
            proposal = dict(clip_gain_db=gain, expected_sample_peak_dbfs=planned['sfx_peak_dbfs'],
                            expected_window_true_peak_dbtp=planned['sfx_mix_peak_dbtp'])
            if event.perceptual:
                proposal['peak_ceiling_dbfs'] = target
            event.receipt['proposal'] = proposal
            if 'sfx_unaffected_peak_dbtp' in planned:
                proposal['unaffected_peak_dbtp'] = planned['sfx_unaffected_peak_dbtp']
                if not clipping:
                    proposal['expected_affected_true_peak_dbtp'] = planned['sfx_affected_peak_dbtp']
                    event.receipt['proposal_reason'] = '同一窗口另有本条音效未覆盖的超峰，需以全混回读为准。'
            if clipping:
                proposal['clipped_input_estimate_dbtp'] = planned.get(
                    'sfx_affected_peak_dbtp', planned['sfx_mix_peak_dbtp'])
                proposal['expected_window_true_peak_dbtp'] = None
                source = '独奏和全混音' if solo_clipped and bus_clipped else '独奏' if solo_clipped else '全混音'
                strategy = '保守降低音效增益' if event.perceptual else '按音效下限尝试'
                event.receipt['proposal_reason'] = f'初测{source}含满刻度采样，无法准确推算真峰。{strategy}，以实际回读为准。'
            if abs(gain - event.gain) >= .02:
                proposals.append((event, gain))
    return proposals


def _mix_risk(mix):
    peak = mix['true_peak_dbtp']
    return mix['full_scale_sample_values'], max(0., peak - BUS_HEADROOM_DBTP) if peak is not None else 0.


def _clip_is_safe(event, phase):
    measurement = event.receipt[phase]
    peak = measurement['sample_peak_dbfs']
    if event.perceptual:
        # Allow one PCM24 code plus the five-decimal receipt rounding.
        ceiling = db(10 ** (event.target / 20) + 2 ** -23) + _PEAK_TOLERANCE_DB
        return (peak is not None and _AUDIBLE_FLOOR_DBFS <= peak <= ceiling
                and not measurement['full_scale_sample_values'])
    return (peak is not None and MIN_EFFECT_PEAK_DBFS - _PEAK_TOLERANCE_DB <= peak <= MAX_EFFECT_PEAK_DBFS
            and not measurement['full_scale_sample_values'])


def _prefer_verification(report, effects):
    before, after = (_mix_risk(report[f'{phase}_mix']) for phase in ('initial', 'verification'))
    old_bad, new_bad = ({event.uid for event in effects if not _clip_is_safe(event, phase)}
                        for phase in ('initial', 'verification'))
    if not any(after) and not new_bad:
        return True
    # Keep an incomplete improvement only if neither bus measurement nor any
    # previously valid solo regressed. A tied or conflicting retest is reverted.
    return (all(value <= initial for value, initial in zip(after, before)) and new_bad <= old_bad
            and (after != before or new_bad != old_bad))


def _quality_findings(report, effects, phase):
    mix = report[f'{phase}_mix']
    reasons, issues = [], []
    if any(_mix_risk(mix)):
        reason = (f"全混音真峰 {mix['true_peak_dbtp']} dBTP，满刻度采样 {mix['full_scale_sample_values']} 个。"
                  f'混音余量目标为 {BUS_HEADROOM_DBTP:g} dBTP。')
        reasons.append(reason)
        for span in mix.get('clipping_spans', ()):
            first, last = span['first_frame'], span['last_frame']
            overlapping = sorted({f"A{event.row['track']} {event.receipt['display_name'] or '音效'}"
                                  for event in effects if event.row['at'] <= last
                                  and first < event.row['at'] + event.row['duration']})
            context = f"此段有 {'、'.join(overlapping)}。" if overlapping else ''
            issues.append(dict(frame=first, title='全混削波',
                               note=f"这 {last-first+1} 帧有 {span['full_scale_sample_values']} 个满刻度采样。"
                                    f'{context}{reason}请回听并调整叠加音量。'))
        peak = mix.get('sample_peak_dbfs')
        frame = mix.get('sample_peak_frame')
        if not mix['full_scale_sample_values'] and peak is not None and peak > BUS_HEADROOM_DBTP and type(frame) is int:
            limited = sorted({f"A{event.row['track']} {event.receipt['display_name'] or '音效'}"
                              for event in effects if event.row['at'] <= frame < event.row['at'] + event.row['duration']
                              and not event.perceptual and _clip_is_safe(event, phase)
                              and event.receipt[phase]['sample_peak_dbfs'] < MIN_EFFECT_PEAK_DBFS + .1 - _PEAK_TOLERANCE_DB})
            context = f"此处的「{'、'.join(limited)}」已到独奏目标的最低可用档位。" if limited else ''
            issues.append(dict(frame=frame, title='全混音峰值超出余量',
                               note=reason+context+'请检查这一帧附近的混音。'))
    bad = [event for event in effects if not _clip_is_safe(event, phase)]
    perceptual = sum(event.perceptual for event in bad)
    if perceptual:
        reasons.append(f'有 {perceptual} 条音效独奏超出各自的听感峰值上限、出现削波或未测到可用信号。')
    if len(bad) > perceptual:
        reasons.append(f'有 {len(bad)-perceptual} 条旧规格音效独奏未达到 −5 至 0 dBFS 的目标范围或出现削波。')
    for event in bad:
        measured = event.receipt[phase]
        peak = measured['sample_peak_dbfs']
        level = f'{peak:g} dBFS' if peak is not None and peak >= _AUDIBLE_FLOOR_DBFS else '未测到可用信号'
        if event.perceptual:
            level += f'，本条上限 {event.target:g} dBFS'
        label = event.receipt['display_name'] or '音效'
        issues.append(dict(frame=event.row['at'], title='音效独奏峰值待复核',
                           note=f"A{event.row['track']} {label}。独奏 {level}，满刻度采样 "
                                f"{measured['full_scale_sample_values']} 个。请检查片段增益及音轨路由。"))
    return reasons, issues


def _restore_gains(touched, start, guard):
    issues = []
    for event, proposed in reversed(touched):
        try:
            guard()
            _check_item(event.item, event.uid, start, event.row)
            actual = audio_gain(event.item)
            check(actual is not None and min(abs(actual - proposed), abs(actual - event.gain)) < .02,
                  f'音效 {event.uid} 原生增益已变化，需核对写入现场')
            apply_audio_gain(event.item, event.gain)
        except Exception as error:
            issues.append(f'{event.uid} {error}')
    check(not issues, '。'.join(issues))


def calibrate(app, project, timeline, job, work, items, guard, cancel, *, restore_start=False):
    """Measure both editable states and keep the safer complete readback."""
    items = [(item, row, spec) for item, row, spec in items
             if spec.get('sfx_peak_profile') in (SFX_PEAK_PROFILE, PERCEPTUAL_PROFILE)]
    if not items:
        return dict(status='no_new_sfx', events=[])
    guard()
    cancel()
    work = Path(work).resolve()
    profiles = sorted({spec['sfx_peak_profile'] for _, _, spec in items})
    report = dict(status='unverified', profile=profiles[0] if len(profiles) == 1 else 'mixed', profiles=profiles,
                  mix_ceiling_dbtp=BUS_HEADROOM_DBTP, mix_output='resolve_deliver_stereo_pcm24', events=[])
    if PERCEPTUAL_PROFILE in profiles:
        report['perceptual_ceiling_range_dbfs'] = [MIN_PERCEPTUAL_DBFS, MAX_PERCEPTUAL_DBFS]
    if SFX_PEAK_PROFILE in profiles:
        key = 'target_range_dbfs' if len(profiles) == 1 else 'v1_target_range_dbfs'
        report[key] = [MIN_EFFECT_PEAK_DBFS, MAX_EFFECT_PEAK_DBFS]
    report_path = work / REPORT_NAME
    timeline_uid = timeline.GetUniqueId()

    def idle():
        guard()
        current = project.GetCurrentTimeline()
        check(current and current.GetUniqueId() == timeline_uid and not project.IsRenderingInProgress(),
              '音效峰值核对的达芬奇时间线已切换或正在渲染')

    effects, touched = [], []
    start = timeline.GetStartFrame()

    def rollback():
        changes = tuple(touched)
        touched.clear()
        try:
            _restore_gains(changes, start, idle)
        except Exception as error:
            report['recovery_reason'] = str(error)
            raise IsolatedAudioRecoveryError(f'音效峰值核对后增益需要复查：{error}') from error
        if changes:
            report['reverted_gain_changes'] = len(changes)

    try:
        idle()
        fps = rate(timeline.GetSetting('timelineFrameRate'))
        native_frames = timeline.GetEndFrame() - start
        check(native_frames == int(native_frames) and native_frames > 0, '无法读取音效核对时间线的帧数')
        frames = int(native_frames)
        report.update(timeline_uid=timeline_uid, timeline_start_frame=start, fps=str(fps), record_frames=[0, frames])
        tracks = _audio_tracks(timeline)
        effects = _read_effects(items, tracks, start, frames, fps, report)
        groups = _groups(effects)
        directory = work / '音效原生回读' / uuid4().hex[:12]
        directory.mkdir(parents=True)
        with _delivery(app, project, timeline, guard, cancel, refresh=True,
                       restore_start=restore_start) as (active, queue):
            idle()
            cancel()
            if not _load_audio_preset(project, active, cancel, queue):
                raise IsolatedAudioUnavailable('无法载入达芬奇音频渲染预设，未获得原生音频测量')
            initial = _capture(project, timeline, directory / '初测', start, frames, fps, tracks, groups,
                               job.get('ffmpeg'), active, cancel, queue, report, 'initial')
            # Quiet v2 clips already pass. Only re-solve them if the actual
            # mix is unsafe, since attenuation can still fix a bus overload.
            mix_unsafe = any(_mix_risk(report['initial_mix']))
            candidates = [event for event in effects if mix_unsafe or not event.perceptual
                          or not _clip_is_safe(event, 'initial')]
            proposals = _gain_proposals(candidates, initial, report['initial_mix']['pcm'], cancel) if candidates else []
            del initial
            for event, gain in proposals:
                idle()
                cancel()
                _check_item(event.item, event.uid, start, event.row)
                observed = audio_gain(event.item)
                check(observed is not None and abs(observed - event.gain) < .02, '复测前原生音效增益已变化')
                touched.append((event, gain))
                apply_audio_gain(event.item, gain)
            phase = 'initial'
            if touched:
                phase = 'verification'
                _capture(project, timeline, directory / '复测', start, frames, fps, tracks, groups,
                         job.get('ffmpeg'), active, cancel, queue, report, phase)
        idle()
        cancel()
        if phase == 'verification' and not _prefer_verification(report, effects):
            rollback()
            phase = 'initial'
            report['verification_reason'] = '复测未证实改善或出现新的超标，保留初测版本。'
        gains = {event.uid: gain for event, gain in touched}
        reasons, issues = _quality_findings(report, effects, phase)
        report.update(status='needs_review' if reasons else 'verified', gain_changes=len(touched),
                      retained_measurement=phase, final_mix=report[f'{phase}_mix'], review_issues=issues)
        if reasons:
            report['reason'] = ' '.join(reasons)
        for event in effects:
            final = event.receipt[phase]
            peak = final['sample_peak_dbfs']
            gained = gains.get(event.uid, event.gain)
            status = ('needs_review' if not _clip_is_safe(event, phase) else
                      'within_ceiling' if event.perceptual else
                      'target_reached' if abs(peak - event.target) <= _TARGET_TOLERANCE_DB else 'target_limited')
            event.receipt.update(status=status, final=final, final_clip_gain_db=gained)
            if event.uid in gains and peak is not None:
                predicted = event.receipt['proposal']['expected_sample_peak_dbfs']
                event.receipt['route_response_error_db'] = round(peak - predicted, 3)
        idle()
        cancel()
        write(report_path, report)
    except Exception as error:
        try:
            rollback()
        except IsolatedAudioRecoveryError as recovery:
            report.update(status='recovery_required', reason=str(error), final_mix=None)
            write(report_path, report)
            raise recovery from error
        unavailable = isinstance(error, IsolatedAudioUnavailable)
        restored = 'recovery_reason' not in report
        report.update(status='cancelled' if isinstance(error, CancelledError) else
                      'recovery_required' if isinstance(error, IsolatedAudioRecoveryError) else
                      'unverified' if unavailable else 'failed',
                      reason=str(error), gain_changes=0, final_mix=report.get('initial_mix') if restored else None)
        if restored:
            for event in effects:
                event.receipt.update(status='gain_preserved', final=event.receipt.get('initial'),
                                     final_clip_gain_db=event.gain)
        if unavailable and restored and 'initial_mix' in report:
            reasons, issues = _quality_findings(report,[event for event in effects if 'initial' in event.receipt],'initial')
            report.update(reason=' '.join([report['reason'],*reasons]),review_issues=issues)
        write(report_path, report)
        if not unavailable:
            raise
        idle()
        cancel()
        return report
    for event in effects:
        peak = event.receipt['final']['sample_peak_dbfs']
        gain = event.receipt['final_clip_gain_db']
        event.row['gain_db'] = gain
        event.row['metered_gain_db'] = gain
        event.spec.update(gain_db=gain, sfx_peak_dbfs=peak, sfx_native_peak_dbfs=peak)
    return report


def report_placement(work, report, specs, seconds):
    """Report the final timeline's accents separately from Foley and from model picks."""
    from sfx_guide import placement_density

    accents=[dict(second=spec['attack_frame']/25,kind=spec['event_type'],asset_id=spec.get('asset_id'),
                  filename=Path(spec.get('library_source',spec['path'])).name)
             for spec in specs if spec.get('sfx_editorial')]
    report['accent_density']=placement_density(seconds,accents)
    if report['status']!='no_new_sfx':
        write(Path(work)/REPORT_NAME,report)
    if report['status'] in ('needs_review','unverified'):
        print('音频需复核 · '+report.get('reason','未获得原生输出'),flush=True)
