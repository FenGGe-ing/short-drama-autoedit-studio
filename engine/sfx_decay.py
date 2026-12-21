"""Protect attacks when choosing native fade handles or shaping a PCM tail."""

import math

import numpy as np


# The WAV can lose up to 16 ms to a subframe delay and one native timeline frame.
_GUARD_SECONDS = .060
_GUARD_PEAK_RELATIVE_DB = -44.
_NATURAL_CLOSE_SECONDS = .008
_MAX_EXTENSION_SECONDS = .28
_RELEASE_LOOKBACK = .300
_HOT_PEAK_DB = -20.
_HOT_RMS_DB = -30.
_LONG_SECONDS = 2.
_LONG_LOOKBACK_SECONDS = 1.
_LONG_FADE_SECONDS = 1.4
_LONG_PEAK_DBFS = -20.


def native_tail_fade(pcm, *, sample_rate, frame_samples, protected_until):
    """Measure an effect's planned level before the editable timeline fade.

    Even when the last few samples have a protective taper, a long reverb can
    still have a very audible crest well before that taper. Use the louder
    channel, in absolute dBFS, and keep the entire attack outside the fade.
    """
    if len(pcm) < round(_LONG_SECONDS * sample_rate):
        return None
    first = max(protected_until, len(pcm) - round(_LONG_LOOKBACK_SECONDS * sample_rate))
    peak = float(np.max(np.abs(pcm[first:]), initial=0.))
    available = (len(pcm) - protected_until) // frame_samples
    frames = min(available, round(_LONG_FADE_SECONDS * sample_rate / frame_samples))
    return dict(window_samples=len(pcm) - first, peak_dbfs=_relative_db(peak, 1.),
                threshold_dbfs=_LONG_PEAK_DBFS,
                fade_out_frames=max(0, frames) if peak > 10 ** (_LONG_PEAK_DBFS / 20) else 0)


def _relative_db(value, reference):
    return round(20 * math.log10(max(1e-12, value / reference)), 2)


def _tail_stats(data, first, stop, peak):
    region=data[first:stop]
    if not len(region):
        return -240.,-240.
    # A one-sided tail must not disappear in a stereo average.
    return (_relative_db(float(np.max(np.abs(region))),peak),
            _relative_db(float(np.sqrt(np.max(np.mean(region**2,axis=0)))),peak))


def _padded_edge(data, protected, rate, peak):
    """Look behind quiet frame padding for an abrupt end in the recording."""
    end=len(data)
    width=round(rate*.040)
    first=max(protected,end-round(rate*.36))
    active=np.flatnonzero(np.max(np.abs(data[first:]),axis=1,initial=0)>peak*10**(-48/20))
    if not len(active):
        return None
    edge=first+int(active[-1])+1
    if end-edge<round(rate*.020) or edge-protected<round(rate*.14):
        return None
    # A gradual reverb will already be quiet immediately before this point.
    crest,rms=_tail_stats(data,edge-width,edge,peak)
    if crest>=_HOT_PEAK_DB or rms>=_HOT_RMS_DB:
        return edge


def _apply(pcm, end, preferred, protected, guard, peak, fade, *, natural, rate, native_step=None):
    data = pcm[:end].astype(np.float64, copy=True)
    before_tail = float(np.max(np.abs(data[-guard:])))
    edge = _padded_edge(data, protected, rate, peak) if natural else None
    stop = edge or end
    lookback = round(rate*_RELEASE_LOOKBACK)
    first = min(stop,max(protected,stop-lookback))
    crest,rms = _tail_stats(data,first,stop,peak)
    natural = natural and edge is None
    hot = not natural and (edge is not None or crest>=_HOT_PEAK_DB or rms>=_HOT_RMS_DB)
    if hot:
        # The last sample can be zero even while the preceding echo still
        # rings. Shape the decay earlier without changing length or attack.
        excess=max(0.,crest-_HOT_PEAK_DB,rms-_HOT_RMS_DB)
        desired=round(rate*min(.72,.54+.007*excess))
        fade=min(stop-protected,max(fade,desired))
    if native_step:
        # Original clips have handles. Use the measured release as a native
        # fade length, leaving the entire attack and the original PCM intact.
        available = max(0, (end - protected) // native_step)
        frames = min(available, math.ceil((end - stop + fade) / native_step))
        return data, dict(mode='native', release='padded_edge' if edge is not None else
                          'hot' if hot else 'natural' if natural else 'normal',
                          protected_until_sample=int(protected), extension_samples=int(end - preferred),
                          tail_peak_relative_db=crest, tail_rms_relative_db=rms,
                          fade_out_frames=int(frames))
    curve = np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    power = 1.
    if not natural:
        # Use one smooth envelope for both channels. Test successive time
        # spans against the real waveform, allowing for sub-frame alignment.
        limits=[(guard,_GUARD_PEAK_RELATIVE_DB)]
        if hot:
            limits.extend(((min(round(.136*rate),int(.28*fade)),-38.),
                           (min(round(.316*rate),int(.50*fade)),-25.)))
        for horizon,limit in limits:
            horizon=max(2,min(horizon,fade-1))
            ceiling=peak*10**(limit/20)
            dry=float(np.max(np.abs(data[stop-horizon:stop])))
            if dry>ceiling:
                power=max(power,math.log(ceiling/dry)/math.log(curve[-horizon]))
    curve[-1] = 0.
    data[stop-fade:stop] *= curve[:, None] ** power
    data[stop:] = 0.
    final_crest,final_rms=_tail_stats(data,first,stop,peak)
    return data, dict(
        mode='natural' if natural else 'shaped', curve='raised_cosine',
        curve_power=round(power, 4), fade_start_sample=int(stop - fade), fade_samples=int(fade),
        release='padded_edge' if edge is not None else 'hot' if hot else 'natural' if natural else 'normal',
        measured_tail_samples=int(stop-first), fade_end_sample=int(stop),
        tail_peak_relative_db=crest, tail_rms_relative_db=rms,
        rendered_tail_peak_relative_db=final_crest, rendered_tail_rms_relative_db=final_rms,
        guard_samples=int(guard), extension_samples=int(end - preferred),
        protected_until_sample=int(protected),
        source_guard_peak_relative_db=_relative_db(before_tail, peak),
        rendered_guard_peak_relative_db=_relative_db(float(np.max(np.abs(data[-guard:]))), peak),
    )


def shape_decay(pcm, *, sample_rate, anchor_sample, preferred_samples, max_samples, frame_samples, native=False):
    """Return a writable ``float64`` copy and its tail measurements, or ``None``.

    ``pcm`` is finite floating-point audio in samples-by-channels order, starting
    at the selected source offset. The anchor is relative to that offset. The
    result starts at the same offset and uses a whole number of timeline frames.
    It may extend past the preferred length without exceeding the source or
    available window. In native mode return the unmodified source interval
    and the editable fade length. The caller handles the head fade and gain.
    """
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or not pcm.shape[1] or sample_rate <= 0 or frame_samples <= 0:
        raise ValueError('音效衰减需要有效的采样率、帧长和 PCM 声道')
    maximum = min(max_samples, len(pcm)) // frame_samples * frame_samples
    preferred = min(preferred_samples // frame_samples * frame_samples, maximum)
    if not 0 <= anchor_sample < maximum or preferred <= 0:
        return None

    guard = max(frame_samples, round(sample_rate * _GUARD_SECONDS))
    close = max(2, round(sample_rate * _NATURAL_CLOSE_SECONDS))
    attack_start = max(0, anchor_sample - round(sample_rate * .065))
    attack_stop = min(len(pcm), anchor_sample + max(1, round(sample_rate * .075)))
    attack = np.abs(pcm[attack_start:attack_stop])
    crest, channel = np.unravel_index(attack.argmax(), attack.shape)
    peak = float(attack[crest, channel])
    if peak <= 1e-12:
        return None
    crest += attack_start
    protected = max(anchor_sample + round(sample_rate * .060), crest + round(sample_rate * .045))
    quiet_peak = peak * 10 ** (_GUARD_PEAK_RELATIVE_DB / 20)
    initial_tail_peak = np.max(np.abs(pcm[max(0, preferred - guard):preferred]))
    maximum = min(maximum, preferred + round(sample_rate * _MAX_EXTENSION_SECONDS))

    full_fade = None
    short_fade = None
    for end in range(preferred, maximum + 1, frame_samples):
        if end - guard <= max(anchor_sample, crest):
            continue
        tail_peak = float(np.max(np.abs(pcm[end - guard:end])))
        if tail_peak <= quiet_peak:
            # A nearby natural end is useful if the added part is still decay.
            added_peak = float(np.max(np.abs(pcm[preferred:end]), initial=0.))
            if added_peak <= max(quiet_peak, 1.25 * initial_tail_peak):
                return _apply(pcm, end, preferred, protected, guard, peak, close, natural=True,rate=sample_rate,
                              native_step=frame_samples if native else None)

        # A louder cut needs more release before the quiet frame reserve.
        available = end - protected
        drop_db = max(0., _relative_db(tail_peak, quiet_peak))
        desired = round(sample_rate * min(.32, .135 + .0045 * drop_db))
        minimum = round(sample_rate * (.100 + .0025 * drop_db))
        if full_fade is None and available >= max(guard + 2, desired):
            full_fade = end, max(guard + 2, desired)
        elif available >= max(guard + 2, minimum):
            short_fade = end, min(available, max(guard + 2, desired))

    choice = full_fade or short_fade
    if choice is None:
        return None
    end, fade = choice
    return _apply(pcm, end, preferred, protected, guard, peak, fade, natural=False,rate=sample_rate,
                  native_step=frame_samples if native else None)
