"""Measure the separation of production sound and a proposed editable score.

The filters are analysis only. The result is a slow gain request per picture
frame, relative to the calibrated original recording. No PCM is written.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfilt

from audio_mix_preview import FPS, RATE, SAMPLES_PER_FRAME


TARGET = -15.
MAX_LIFT = 14.
_HOP = RATE // 10
_WIDTH = 4
# BS.1770 pre-filter and RLB high pass at the preview rate (48 kHz).
_K = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285,
                1., -1.69065929318241, .73248077421585],
               [1., -2., 1., 1., -1.99004745483398, .99007225036621]])
_PRESENCE = butter(3, [1000, 4000], fs=RATE, btype='bandpass', output='sos')


def _levels(wave, filters):
    """400 ms sliding stereo energies at 100 ms intervals, with bounded scratch space."""
    blocks = len(wave) // _HOP
    energy = np.empty(blocks)
    zi = np.zeros((len(filters), 2, wave.shape[1]))
    for i in range(0, blocks, 50):
        stop = min(blocks, i + 50)
        part, zi = sosfilt(filters, wave[i*_HOP:stop*_HOP], axis=0, zi=zi)
        part = part.reshape(stop - i, -1)
        energy[i:stop] = np.einsum('ij,ij->i', part, part) / _HOP
    moving = np.convolve(energy, np.full(_WIDTH, 1 / _WIDTH), mode='valid')
    return 10 * np.log10(np.maximum(1e-12, moving)) - (.691 if filters is _K else 0.)


def _speech(cues, centers):
    """Subtitle display holds and unmatched captions are not speech evidence."""
    speaking = np.zeros(len(centers), dtype=bool)
    uncertain = np.zeros_like(speaking)
    spans = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        if cue.get('evidence') == 'caption_only':
            # An unmatched caption cannot establish a measured gap, but it
            # also cannot establish that this is a pause between speakers.
            a, b = cue.get('start_s'), cue.get('end_s')
            if type(a) in (int, float) and type(b) in (int, float) and 0 <= a < b:
                uncertain |= (centers >= a*FPS) & (centers < b*FPS)
            continue
        first, stop = cue.get('speech_start_frame'), cue.get('speech_end_frame')
        if type(first) is int and type(stop) is int and 0 <= first < stop:
            left, right = np.searchsorted(centers, [first, stop])
            if right > left:
                speaking[left:right] = True
                spans.append(slice(left, right))
    return speaking, spans, uncertain


def _recovery(speech):
    """Allow a little music through long pauses, never chase a breath."""
    ease = np.zeros(len(speech))
    edges = np.flatnonzero(np.diff(np.r_[False, ~speech, False]))
    for first, stop in edges.reshape(-1, 2):
        if stop - first < 16:
            continue
        i = np.arange(first, stop)
        # Hold after the preceding word and return before the next onset.
        rise = (i - first - 2) / 9 if first else 1.
        fall = (stop - i - 2) / 6 if stop < len(speech) else 1.
        x = np.clip(np.minimum(rise, fall), 0., 1.)
        ease[i] = x*x*(3 - 2*x)
    return ease


def gain_request(wave, voice, cues, start, cue, meter):
    """Find broad phrases where the music needs more or less space than usual."""
    frames = len(wave) // SAMPLES_PER_FRAME
    p50, p85 = meter['p50_dbfs'], meter['p85_dbfs']
    base = float(np.clip(TARGET - p50, -24., MAX_LIFT))
    # Sparse notes can be far louder than the long decays setting the median.
    # Keep their upper body near target + 5 dB. Taper the extra allowance
    # for a clear voice / a pause to zero as the p85-p50 spread reaches 8 dB.
    note_room = max(0., TARGET + 5. - p85)
    info = dict(mode='body', base_gain_change_db=round(base, 3), speech_windows=0,
                lift_limit_db=round(min(MAX_LIFT, note_room), 3))
    fallback = np.full(frames, min(base, note_room))
    count = len(wave) // _HOP - _WIDTH + 1
    if count < 4 or voice is None or not cues:
        return fallback, info
    centers = (np.arange(count) + _WIDTH/2) * (FPS/10)
    speech, spans, uncertain = _speech(cues, centers + start)
    if not speech.any():
        return fallback, info
    # Exclude the crossfade, where the other cue may still be dominant.
    body = ((centers >= cue['fade_in_s'] * FPS) &
            (centers < frames - cue['fade_out_s'] * FPS))
    spoken = speech & body
    if spoken.sum() < 4:
        return fallback, info
    vocal = _levels(voice, _K)
    music = _levels(wave, _K) + base
    # A loud reply must not gate out the previous actor's quiet line.
    active = np.zeros(count, dtype=bool)
    for span in spans:
        heard = vocal[span][body[span]]
        if len(heard):
            floor = max(-38., np.percentile(heard, 70) - 11.)
            active[span] |= vocal[span] > floor
    active &= body & (music > -58.)
    if active.sum() < 4:
        return fallback, info
    # Only the difference matters. A low piano can share the same overall
    # level as the voice but leave the band carrying the consonants free.
    difference = vocal - music
    presence = _levels(voice, _PRESENCE) - _levels(wave, _PRESENCE) - base
    # A loud performance may already leave the music too far back. Let the
    # local speech calculation decide in that case, still subject to peak checks.
    clear = float(np.clip(np.percentile(difference[active], 75) - 10., 0., 3.))
    ceiling = min(MAX_LIFT, note_room + float(np.clip(8. - (p85-p50), 0., 3.)) + clear)
    wanted = np.full(count, np.nan)
    for i in np.flatnonzero(spoken):
        span = slice(max(0, i - 24), i + 25)
        use = active[span]
        if use.sum() < 4:
            continue
        gap = float(np.median(difference[span][use]))
        band = float(np.median(presence[span][use]))
        target = np.interp(band, [2, 10, 19, 27], [8.4, 7.5, 6.5, 4])
        weight = np.interp(band, [3, 10, 15, 23], [.89, .77, .67, .32])
        offset = weight * min(gap - target, band - 2.)
        if band > 20:
            offset = max(offset, -.3)
        wanted[i] = np.clip(offset, -5.5, 2.5)
    valid = np.flatnonzero(np.isfinite(wanted))
    if not len(valid):
        return fallback, info
    at = np.arange(count)
    broad = median_filter(np.interp(at, valid, wanted[valid]), 25, mode='nearest')
    smooth = gaussian_filter1d(broad, 4.2, mode='nearest')
    comeback = _recovery(speech | uncertain) * np.clip(3. - smooth, 0., 3.)
    offset = gaussian_filter1d(smooth + comeback, 1.8, mode='nearest')
    request = base + np.interp(np.arange(frames) + .5, centers, offset)
    info.update(mode='speech', speech_windows=int(active.sum()), lift_limit_db=round(ceiling, 3),
                gap_at_target_lu=round(float(np.median(difference[active])), 2),
                presence_at_target_db=round(float(np.median(presence[active])), 2),
                offset_range_db=[round(float(v), 2) for v in (offset.min(), offset.max())])
    return np.clip(request, -24., ceiling), info
