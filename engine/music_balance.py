"""Balance the editable music against time-aligned production sound.

Treat the original calibrated gains as the safe reference. Fit a few slow
changes to each source passage. Re-decode the actual source positions and
fades before accepting a change, then let the SFX pass use that same score.
"""
import subprocess

import numpy as np
from scipy.signal import resample_poly

from audio_mix_preview import FPS, SAMPLES_PER_FRAME as STEP, _frame_range, effect_mix_window, effect_peak
from audio_track_contract import TAIL_FREEZE_FRAMES, TAIL_OVERLAY_FRAMES, _window, checked_transitions
from dialogue_loudness import native_gain_step
from music_dialogue import TARGET, gain_request
from music_gain import music_peak_envelope
from native.state import CancelledError, check_cancel
from score_headroom import _level_ramp


_MUSIC_LIMIT = 10**(-3.6/20)
_MIX_LIMIT = 10**(-.55/20)


def _frame_peaks(wave):
    return np.abs(wave.reshape(len(wave)//STEP, -1)).max(axis=1)


def _interpolate(wave, frames):
    # Include neighbouring taps, even when only a few hot frames need checking.
    pad = 16
    pos = frames[:, None]*STEP + np.arange(-pad, STEP+pad)
    part = wave[pos.clip(0, len(wave)-1)]
    part[(pos < 0) | (pos >= len(wave))] = 0
    result = resample_poly(part, 4, 1, axis=1)[:, 4*pad:-4*pad]
    result[:, ::4] = part[:, pad:-pad]
    return result


def _gain_bounds(dry, bed, want, other=None, *, can_split=False):
    """Bound both directions, since turning down music can uncover a hot peak.

    For an already hot original, only disallow moving closer to that rail.
    The previously verified gain (zero relative change) always stays feasible.
    """
    count = len(bed)//STEP
    raised = bed * 10**(want/20)
    risk = (_frame_peaks(dry) > .58) | (_frame_peaks(dry+raised) > .58)
    risk |= _frame_peaks(raised if other is None else raised+other) > .39
    if other is not None:
        risk |= _frame_peaks(other) > .39
    del raised
    upper = np.full(count, want, dtype=float)
    lower = np.full(count, -24., dtype=float)
    hot = np.zeros(count, dtype=bool)
    alternate_floor = lower.copy()
    index = np.flatnonzero(risk)
    for first in range(0, len(index), 48):
        frames = index[first:first+48]
        sound, base = _interpolate(bed, frames), _interpolate(dry, frames)
        magnitude = np.maximum(np.abs(sound), 1e-8)
        direction = np.sign(sound)
        music = 0. if other is None else direction * _interpolate(other, frames)
        background = direction * base
        ceiling = np.minimum(_MUSIC_LIMIT - music, _MIX_LIMIT - background)
        floor = np.maximum(-_MUSIC_LIMIT - music, -_MIX_LIMIT - background)
        high = np.min(ceiling/magnitude, axis=(1, 2))
        low = np.max(floor/magnitude, axis=(1, 2))
        upper[frames] = np.minimum(want, 20*np.log10(np.maximum(high, 1.)))
        lower[frames] = 20*np.log10(np.clip(low, 10**(-24/20), 1.))
        if can_split:
            peak = np.max(np.abs(base + sound), axis=(1, 2))
            hot[frames] = (peak >= 1.) & (peak > np.max(np.abs(base), axis=(1, 2)) + .001)
            # The other channel may partially cancel the music. In a hot
            # passage allow release only within the final .976 guard below.
            opposite = np.maximum(-_MUSIC_LIMIT - music, -.974 - background)
            ratio = np.max(opposite/magnitude, axis=(1, 2))
            alternate_floor[frames] = 20*np.log10(np.clip(ratio, 10**(-24/20), 1.))
    if hot.any():
        # The existing correction only needs room around the hot picture
        # frames. Do not relax the cancellation bound anywhere else.
        for i in np.flatnonzero(hot):
            span = slice(max(0, i-1), i+2)
            lower[span] = alternate_floor[span]
    return lower, upper, np.flatnonzero(hot)


def _boost_room(dry, bed, want, other=None):
    return _gain_bounds(dry, bed, want, other)[1]


def _steps(request, lower, upper, fade_in, fade_out, can_split):
    """Fit a bounded, piecewise-constant gain in native 0.1 dB steps.

    All frames in a proposed interval must allow the chosen gain. Penalize
    each cut and cap their number so syllables cannot turn into edit points.
    """
    end = len(request)
    budget = min(8, 1 + end//(7*FPS)) if can_split else 1
    # A pinned outro must not freeze a useful stretch of dialogue before it.
    # Permit one return to the reference even on a short closing passage.
    if can_split and end-fade_in-fade_out >= 2*FPS and lower[-1] == upper[-1] == 0.:
        budget = max(budget, 2)
    width = max(16, end//200)
    inner = range(fade_in+width, end-fade_out-width+1, width) if budget > 1 else ()
    edges = np.array([0, *inner, end])
    n = len(edges) - 1
    if n == 1:
        return [(0, end, max(-native_gain_step(-lower.max()),
                             native_gain_step(min(request.mean(), upper.min()))))]
    # For each pair of candidate boundaries, compute the least-squares
    # level and its error. Every interval admits the original gain.
    totals = np.r_[0., np.cumsum(request)][edges]
    low = np.maximum.reduceat(lower, edges[:-1])
    high = np.minimum.reduceat(upper, edges[:-1])
    costs = np.full((n, n), np.inf)
    for i in range(n):
        length = edges[i+1:] - edges[i]
        total = totals[i+1:] - totals[i]
        floor = np.ceil(np.maximum.accumulate(low[i:])*10 - 1e-8)
        ceiling = np.floor(np.minimum.accumulate(high[i:])*10 + 1e-8)
        g = np.clip(np.round(total/length*10), floor, ceiling)/10
        # The integral of request**2 is constant across all partitions.
        costs[i, i:] = g*(length*g - 2*total)
    best = np.full((min(budget, n)+1, n+1), np.inf)
    previous = np.zeros(best.shape, dtype=int)
    best[0, 0] = 0.
    # Changing for a short loud peak is useful even with a constant target.
    # For dialogue, require a sustained audible difference to justify a cut.
    penalty = 160. if np.ptp(request) > .1 else 65.
    for k in range(1, len(best)):
        scores = best[k-1, :-1, None] + costs + penalty
        previous[k, 1:] = np.argmin(scores, axis=0)
        best[k, 1:] = np.min(scores, axis=0)
    pieces = []
    for k in range(int(np.argmin(best[:, n])), 0, -1):
        i = previous[k, n]
        # The least-squares partition finds the broad changes. Fit its
        # plateau to the median so a short peak at the edge cannot pull an
        # otherwise steady passage away from its requested body level.
        a, b = int(edges[i]), int(edges[n])
        level = min(float(np.median(request[a:b])), float(upper[a:b].min()))
        gain = max(-native_gain_step(-lower[a:b].max()), native_gain_step(level))
        pieces.append((a, b, gain))
        n = i
    return pieces[::-1]


def _pieces(row, request, lower, upper, split, story_end):
    start, end = _frame_range(row)
    gain = float(row['gain_db'])
    if gain < -40. or gain > 24.:
        return [row]
    fades = row['native_fades']
    fi, fo = fades['fade_in'], fades['fade_out']
    # Only the last clip may extend beyond the story or carry closing_fade.
    fo = max(fo, end-story_end)
    split = (split and row.get('source_fps', FPS) == FPS
             and not any(k in row for k in ('library_in_s', 'library_out_s', 'track'))
             and abs(row['source_out_s']-row['source_in_s']-(end-start)/FPS) < 1e-6)
    steps = _steps(request, lower, np.minimum(upper, 24.-gain), fi, fo, split)
    def ramp(left, right):
        a, b, g = left
        _, c, h = right
        # Test only the actual overlap, not a distant peak in either region.
        # On a sign change the other side may be the only safe one.
        for outgoing in (abs(g) >= abs(h), abs(g) < abs(h)):
            length = (b-a-(fi if a == 0 else 0)) if outgoing else (c-b-(fo if c == end-start else 0))
            width = min(max(12, round(4*abs(g-h))), 32, (length-1)//2)
            first, last = (b-width, b) if outgoing else (b, b+width)
            other = h if outgoing else g
            if lower[first:last].max()-1e-8 <= other <= upper[first:last].min()+1e-8:
                return start+first, start+last
        return None

    # Both sides allow the reference level, including at a pinned template.
    for i in range(len(steps)-1):
        a, b, g = steps[i]
        _, c, h = steps[i+1]
        if g*h >= 0 or ramp(steps[i], steps[i+1]) is not None:
            continue
        if abs(g) >= abs(h):
            steps[i+1] = (b, c, 0.)
        else:
            steps[i] = (a, b, 0.)
    tail = dict(row, gain_db=round(gain + steps[0][2], 1))
    pieces = []
    for left, right in zip(steps, steps[1:]):
        g, h = left[2], right[2]
        if g == h:
            continue
        first, last = ramp(left, right)
        item, tail = _level_ramp(tail, first, last, end, round(g-h, 1))
        # Independent scores must not accept a shortened same-source ramp.
        item['transition_out']['id'] = f"body-{row['score_cue']}-{first}"
        pieces.append(item)
    return [*pieces, tail]


def _meter(wave, cue):
    return music_peak_envelope(wave,fade_in_s=cue['fade_in_s'],fade_out_s=cue['fade_out_s'])


def _can_split(job):
    return (not job.get('_score_workspace') or
            (job.get('_score_tail_lanes') and job.get('_native_preview_music_fps')==FPS))


def _unsafe(dry, wave, changed, neighbour):
    """Verify both channels of the actual re-seek, including intersample peaks."""
    old, new = dry + wave, dry + changed
    songs = changed if neighbour is None else changed + neighbour

    def exceeds(reference, trial, music):
        base, peak = np.abs(reference), np.abs(trial)
        return (np.any((peak >= 1.-2**-22) & (base < 1.-2**-22)) or
                np.any(peak > np.maximum(.976, base+.0001)) or
                np.max(np.abs(music)) > _MUSIC_LIMIT+.005)

    if exceeds(old, new, songs):
        return True
    risk = np.flatnonzero((_frame_peaks(new) > .58) | (_frame_peaks(songs) > .39))
    for first in range(0, len(risk), 48):
        take = risk[first:first+48]
        if exceeds(_interpolate(old, take), _interpolate(new, take), _interpolate(songs, take)):
            return True
    return False


def _one(job, work, original, rows, cue, index, frames, cues, dialogue):
    start, end = (round(cue[key]*FPS) for key in ('start_s', 'end_s'))
    own = sorted((r for r in rows if r['score_cue'] == index), key=lambda r: r['record_start_s'])
    others = [r for r in rows if r['score_cue'] != index and
              _frame_range(r)[0] < end and _frame_range(r)[1] > start]
    if not own or _frame_range(own[0])[0] != start or _frame_range(own[-1])[1] != end:
        raise ValueError('配乐分段与乐句范围不一致')
    wave = effect_mix_window(job, own, start, end)
    before = _meter(wave, cue)
    check_cancel(job, work)
    dry = effect_mix_window(job, original, start, end)
    voice = None
    if dialogue and cues:
        # The usual case needs no second decode. Retained tracks protect the
        # bus but cannot make a quiet speaker appear louder.
        voice = dry if dialogue == original else effect_mix_window(job, dialogue, start, end)
    request, analysis = gain_request(wave, voice, cues, start, cue, before)
    del voice
    info = dict(score_cue=index, before=before, after=before, status='unchanged',
                balance=analysis, gains_db=[r['gain_db'] for r in own])
    check_cancel(job, work)
    neighbour = effect_mix_window(job, others, start, end) if others else None
    if neighbour is not None:
        dry += neighbour
    lower, upper, hot = _gain_bounds(dry, wave, max(0., float(request.max())), neighbour,
                                     can_split=_can_split(job))
    if len(hot):
        # Reserve up to one normal crossfade on either side of a peak that
        # the music itself increased. Fit once, with the usual cut budget.
        info['hot_mix_frames'] = (hot[:25] + start).tolist()
        radius = round(1.2 * FPS)
        for i in hot:
            span = slice(max(0, i-radius), i+radius+1)
            request[span] = np.minimum(request[span], -4.)
    if np.max(np.abs(request)) < .05:
        return own, info
    # Existing loop joins and local peak protection may combine different
    # phases. Pin both bounds. Attenuation is not necessarily safe there.
    for left, right in zip(own, own[1:]):
        a, b = _frame_range(right)[0], _frame_range(left)[1]
        if b > a:
            lower[a-start:b-start] = upper[a-start:b-start] = 0.
    if not job.get('_score_workspace') and (job.get('_selected_templates') or {}).get('tail_has_audio', True):
        tail = max(0, frames+TAIL_FREEZE_FRAMES-TAIL_OVERLAY_FRAMES-start)
        lower[tail:] = upper[tail:] = 0.
    pieces = []
    for row in own:
        first, stop = _frame_range(row)
        span = slice(first-start, stop-start)
        pieces.extend(_pieces(row, request[span], lower[span], upper[span], _can_split(job), frames))
    if pieces == own:
        info.update(status='headroom')
        return own, info
    checked_transitions([_window(r) for r in rows if r['score_cue'] != index]+
                        [_window(r) for r in pieces], '配乐')
    check_cancel(job, work)
    # Re-decode the final source offsets, including MP3 delay, original fades
    # and any new crossfades. Never assume that a seek reproduced identical PCM.
    changed = effect_mix_window(job, pieces, start, end)
    actual = _meter(changed, cue)
    if (_unsafe(dry, wave, changed, neighbour) or
            actual['p50_dbfs'] > max(TARGET+3.2, before['p50_dbfs']+.04)):
        info.update(status='guarded')
        return own, info
    info.update(status='balanced', after=actual, peak_dbfs=round(effect_peak(changed), 3),
                mix_peak_dbfs=round(effect_peak(dry+changed), 3), gains_db=[r['gain_db'] for r in pieces])
    return pieces, info


def balance_score(job, work, original, music, frames, report, *, cues=(), dialogue=None):
    """Only refine new, verified original music before fitting SFX."""
    plan = report.get('music_plan') or {}
    if (not music or not job.get('ffmpeg') or not frames or not plan.get('cues')
            or plan.get('media_reference') != 'original' or 'body_meter' in plan
            or any(r.get('music_reference') != 'original' for r in music)):
        return
    original = list(original)
    dialogue = (list(dialogue) if dialogue is not None else
                [row for row in original if row.get('role') in (None, 'source', 'dialogue')])
    result = dict(target_p50_dbfs=TARGET, window_s=.4, cues=[])
    rows, updates, notices = list(music), [], []
    for i, cue in enumerate(plan['cues']):
        check_cancel(job, work)
        try:
            pieces, info = _one(job, work, original, rows, cue, i, frames, cues, dialogue)
            if info['status'] == 'balanced':
                norm = cue['normalization']
                speech = info['balance']['mode'] == 'speech'
                values = dict(reference_gain_db=norm['gain_db'], gain_db=pieces[0]['gain_db'],
                              clip_gain_db=pieces[0]['gain_db'], active_p85_after_dbfs=info['after']['p85_dbfs'],
                              active_p50_after_dbfs=info['after']['p50_dbfs'], clip_gains_db=info['gains_db'],
                              dialogue_dependent_processing=speech)
                rows = sorted([r for r in rows if r['score_cue'] != i]+pieces, key=lambda r: r['record_start_s'])
                updates.append((cue, values))
            elif info['status'] == 'guarded':
                notices.append(f'配乐第 {i+1} 段复测未通过峰值保护，保留原有增益。')
        except CancelledError:
            raise
        except (KeyError, IndexError, TypeError, ArithmeticError, ValueError, RuntimeError, OSError,
                subprocess.SubprocessError) as exc:
            info = dict(score_cue=i, status='unavailable', reason=str(exc)[:180])
            notices.append(f'配乐第 {i+1} 段未完成常态电平复测，保留原有增益。')
        result['cues'].append(info)
    # A cancellation halfway through must not leave the first cue's metadata
    # describing gains that were never committed to the clip list.
    check_cancel(job, work)
    if notices:
        report.setdefault('warnings', []).extend(notices)
    if updates:
        music[:] = rows
        for cue, values in updates:
            cue['normalization'].update(values)
            if values['dialogue_dependent_processing']:
                cue.pop('dialogue_duck_db', None)  # no single per-song duck value
        result['reference'] = {key: plan.pop(key) for key in ('normalization_target_active_p85_dbfs',
            'normalization_true_peak_ceiling_dbtp', 'mix_preview') if key in plan}
        for join in plan.get('transitions', ()):
            if 'meter' in join:
                join['reference_meter'] = join.pop('meter')
        plan['normalization_target_active_p50_dbfs'] = TARGET
        plan['dialogue_dependent_processing'] = any(v['dialogue_dependent_processing'] for _, v in updates)
    plan['body_meter'] = result
