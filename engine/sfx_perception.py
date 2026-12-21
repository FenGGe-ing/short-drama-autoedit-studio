"""Level short, 48 kHz effects from their sound and their placement in the mix.

Band ratios and attack are production heuristics, not calibrated acoustic
sharpness. Tone uses channel powers. A separate compatibility check measures
attack contrast after folding the mixed clip down to a small mono speaker.
"""
import math

import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfilt, sosfiltfilt


RATE = 48000
PERCEPTUAL_PROFILE = 'perceptual_sfx_v2'
MIN_PERCEPTUAL_DBFS = -30.
MAX_PERCEPTUAL_DBFS = -3.
# ITU-R BS.1770, 48 kHz pre-filter and RLB weighting. The production bus
# here is stereo. Both channels have unit weight.
_K = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1., -1.69065929318241, .73248077421585],
               [1., -2., 1., 1., -1.99004745483398, .99007225036621]])
_BAND = butter(2, (2000, 10000), btype='bandpass', fs=RATE, output='sos')
_HANN = np.hanning(RATE // 25).astype('float32')
# Taper past the measured bands. A whistle just above 10 kHz or below
# 2 kHz should not acquire a much higher ceiling at a bin boundary.
_EDGE = np.interp(np.fft.rfftfreq(len(_HANN), 1 / RATE), [1000, 2000, 10000, 17000], [0., 1., 1., 0.])


def momentary_lufs(pcm):
    """400 ms K-weighted windows every 20 ms, including the final window."""
    width = RATE * 2 // 5
    if len(pcm) < width:
        pcm = np.pad(pcm, ((0, width - len(pcm)), (0, 0)))
    weighted = sosfilt(_K, pcm, axis=0)
    energy = np.r_[0., np.cumsum(np.sum(weighted ** 2, axis=1))]
    start = np.arange(0, len(pcm) - width + 1, RATE // 50)
    if start[-1] != len(pcm) - width:
        start = np.append(start, len(pcm) - width)
    power = (energy[start + width] - energy[start]) / width
    return -.691 + 10 * np.log10(np.maximum(power, 1.e-12))


def _character(pcm):
    # 40 ms windows, 10 ms hops. A short bright edge can hide inside a
    # bass-heavy hit. Reference its energy to the strongest window so that
    # quiet hiss in a fading tail never dominates the decision.
    width = len(_HANN)
    padded = np.pad(pcm.astype('float32'), ((width // 2, width // 2), (0, 0)))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)[::width // 4]
    power = np.sum(np.abs(rfft(blocks * _HANN, axis=-1)) ** 2, axis=1, dtype='float64')
    total = power.sum(axis=1)
    # 25 Hz bins at 48 kHz.
    low = power[:, :10].sum(axis=1)
    presence = power[:, 80:200].sum(axis=1)
    treble = power[:, 200:400].sum(axis=1)
    energy = float(total.sum())
    upper = np.sum(power * _EDGE, axis=1)
    burst = float(upper.max() / total.max())
    size = RATE // 500
    padded = np.pad(pcm, ((0, -len(pcm) % size), (0, 0)))
    envelope = np.mean(padded.reshape(-1, size, pcm.shape[1]) ** 2, axis=(1, 2))
    strong = int(np.flatnonzero(envelope >= .64 * envelope.max())[0])
    quiet = np.flatnonzero(envelope[:strong] < .01 * envelope.max())
    rise_ms = 2 * (strong - (int(quiet[-1]) + 1 if len(quiet) else 0))
    return (float(low.sum() / energy), float(presence.sum() / energy),
            float(treble.sum() / energy), float(upper.sum() / energy), burst, rise_ms)


def prepare_effect(pcm, family, strength=2, *, original=False):
    """Meter the actual waveform. Direct media references only use editable gain."""
    pcm = np.asarray(pcm, dtype='float64')
    if (pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or len(pcm) < RATE // 25
            or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 10 ** (-70 / 20)):
        raise ValueError('音效缺少有效的 48 kHz 声道采样')
    low, presence, treble, upper, burst, rise = _character(pcm)
    # Only reshape mixed sounds with a real low end and a protruding edge.
    # Use the same zero-phase band reduction in both channels, before metering.
    cut = round(min(2.5, max(0., (burst - .09) * 8), low * 8), 1)
    if cut and not original:
        pcm = pcm - (1 - 10 ** (-cut / 20)) * sosfiltfilt(_BAND, pcm, axis=0)
        pcm[-1] = 0.
    peak = float(np.max(np.abs(pcm)))
    routed = np.repeat(pcm, 2, axis=1) if pcm.shape[1] == 1 else pcm
    relative_lufs = float(momentary_lufs(routed).max()) - 20 * math.log10(peak)
    # A sustained tone and a sharp leading edge are independent risks.
    bright = min(1., math.sqrt(.60 * upper + .40 * burst))
    attack = max(0., 1. - rise / 30.) * math.sqrt(burst)
    emphasis = 1.35 * (strength - 2)
    # These are starting points. The same family can have a bass-only or
    # a metallic recording, and the same recording can be used in either role.
    if family in ('hit', 'drum', 'whoosh_hit'):
        ceiling = -6.1 + 1.6 * low - 3.8 * bright - 1.1 * attack
    elif family == 'whoosh':
        ceiling = -7.8 - 3.1 * bright - attack
    elif family in ('ding', 'drop'):
        ceiling = -10.1 - 2.1 * bright - attack
    else:
        ceiling = -7.2 + low - 4.2 * bright - 1.4 * attack
    loudness_limit = -14.8 + emphasis - 1.5 * bright
    if family in ('ding', 'drop', 'whoosh'):
        loudness_limit -= 1.5
    target = max(MIN_PERCEPTUAL_DBFS, min(MAX_PERCEPTUAL_DBFS, ceiling + emphasis,
                                         loudness_limit - relative_lufs))
    # A clip linked to the original cannot contain a printed EQ curve.
    # Apply the brightness reserve at the clip fader instead and preserve
    # the complete recording, including samples outside the active region.
    reserve = round(cut * bright, 1) if original else 0.
    target = max(MIN_PERCEPTUAL_DBFS, round(target - reserve, 1))
    detail = dict(low_fraction=round(low, 5), presence_2_5k_fraction=round(presence, 5),
                  treble_5_10k_fraction=round(treble, 5), burst_fraction=round(burst, 5),
                  rise_ms=rise, band_cut_db=0. if original else cut, brightness=round(bright, 4),
                  wav_peak_dbfs=target, wav_max_momentary_lufs=round(relative_lufs + target, 2),
                  loudness_limit_lufs=round(loudness_limit, 2))
    if original:
        from dialogue_loudness import native_gain_step
        gain = native_gain_step(min(30., target - 20 * math.log10(peak)))
        detail.update(nominal_clip_gain_db=gain, brightness_reserve_db=reserve)
        return pcm, detail
    return pcm * (10 ** (target / 20) / peak), detail


def contextual_target(detail, background, on_speech):
    """Favor clear words and quiet scenes. Loud beds cannot raise the ceiling."""
    local = float(np.percentile(momentary_lufs(background), 80))
    # Do not chase digital silence or a single explosive background transient.
    quiet = min(2.5, max(0., (-16. - local) * .25))
    speech = .35 + .9 * detail['brightness'] if on_speech else 0.
    # A dense effect can still mask speech even when its peaks are low.
    excess = detail['wav_max_momentary_lufs'] - max(-20., local) if on_speech else 0.
    reduction = min(5., max(quiet + speech, excess))
    target = max(MIN_PERCEPTUAL_DBFS, round(detail['wav_peak_dbfs'] - reduction, 1))
    return target, dict(detail, background_lufs_p80=round(local, 2), on_speech=bool(on_speech),
                        context_cut_db=round(detail['wav_peak_dbfs'] - target, 1))


def attack_contrast(effect, bed, attack, gain_db, on_speech):
    """Ranking evidence only. Never raise the level to compete with speech.

    Measure the same short section of both signals at the chosen clip gain.
    A long reverb, or a pause a second later, must not hide a masked attack.
    """
    lo, hi = max(0, attack - RATE//10), min(len(effect), attack + RATE*14//100)
    if hi - lo < RATE//50 or len(bed) != len(effect):
        return {}
    pair = np.stack((effect[lo:hi], bed[lo:hi])).astype('float64')
    if pair.ndim == 3:
        pair = pair.mean(axis=2)
    pair[0] *= 10**(gain_db/20)
    # Taper just the edges. A hit right at the file head can otherwise
    # disappear under a long Hann window.
    edge = RATE//500
    ramp = np.linspace(0., 1., edge)
    pair[:, :edge] *= ramp
    pair[:, -edge:] *= ramp[::-1]
    n = pair.shape[1]
    power = abs(rfft(pair, axis=1))**2 * (2./n**2)
    freq = np.fft.rfftfreq(n, 1/RATE)
    def band(low, high):
        energy = power[:, (freq >= low) & (freq < high)].sum(axis=1)
        return 10.*np.log10(np.maximum(energy, 1.e-12))
    voice, background = band(200, 5000)
    full, bed_full = band(32, 12000)
    treble, bed_treble = band(5000, 10000)
    delta = voice - background
    clear_treble = treble > -43 and treble - bed_treble >= 3
    # Penalize only large deficits. Keep a deliberate bass accent on a
    # quiet bed, and avoid a piercing alternate over a line of dialogue.
    risk = ''
    if not clear_treble and background > -49 and delta < -18 and (voice < -38 or delta < -23):
        risk = 'masked'
    elif not clear_treble and bed_full > -44 and full - bed_full < -19:
        risk = 'masked'
    elif on_speech and background > -35 and delta > 5 and voice > -23:
        risk = 'crowds_speech'
    return dict(mid_dbfs=round(float(voice), 2), bed_mid_dbfs=round(float(background), 2),
                mid_delta_db=round(float(delta), 2), full_delta_db=round(float(full-bed_full), 2),
                treble_delta_db=round(float(treble-bed_treble), 2), risk=risk)
