"""Subtle, editable endings for loud source audio cut against a much quieter shot."""
import math
from pathlib import Path
import wave

import numpy as np


FPS = 25
# Keep a speech guard even at a mixed-rate boundary (up to one frame of rounding).
_WORD_GUARD_S = .08
_MAX_FRAMES = 3


def _levels(row, seconds, length):
    """Read only a few frames of the existing speech waveform. Never decode a new proxy."""
    with wave.open(str(row['wav']), 'rb') as source:
        rate = source.getframerate()
        if source.getsampwidth() != 2 or source.getnchannels() != 1 or rate < 8000 or rate % FPS:
            return None
        start, samples = round(seconds * rate), length * (rate // FPS)
        if start < 0 or start + samples > source.getnframes():
            return None
        source.setpos(start)
        data = np.frombuffer(source.readframes(samples), dtype='<i2')
    if len(data) != samples:
        return None
    frames = (data.astype('float64') / 32768).reshape(length, -1)
    return 10 * np.log10(1e-12 + np.mean(frames ** 2, axis=1))


def _tail(left, right, first, following):
    if any(any(field in s for field in ('transition_in', 'transition_out', 'native_fades'))
           or not s.get('has_audio', True) or (s.get('voice_isolation') or {}).get('enabled')
           or s['record_length_frames'] < 6 for s in (left, right)):
        return None
    cut = round(left['record_start_s'] * FPS) + left['record_length_frames']
    if cut != round(right['record_start_s'] * FPS):
        return None
    start, next_start = left['source_in_s'], right['source_in_s']
    end = min(left['source_out_s'], start + left['record_length_frames'] / FPS)
    if left['path'] == right['path'] and abs(next_start - end) <= 1 / FPS:
        return None
    last_word = start
    for _, a, b in first['units']:
        if not (math.isfinite(a) and math.isfinite(b) and a <= b):
            return None
        if a < end and b >= start:
            last_word = max(last_word, b)
    frames = min(_MAX_FRAMES, math.floor((end - last_word - _WORD_GUARD_S) * FPS + 1e-6))
    if frames <= 0:
        return None
    before = _levels(first, end - 3 / FPS, 3)
    after = _levels(following, next_start, 2)
    if before is None or after is None:
        return None
    before += left.get('gain_db', 0.)
    after += right.get('gain_db', 0.)
    drop = float(before[-2:].mean() - after.max())
    # Do not gate ordinary room tone, a naturally finished tail or a contiguous bed.
    if before[-1] < -38 or drop < 8 or before[-1] < before[0] - 12:
        return None
    if before[-1] < -34:
        # An already decaying but still audible action or musical tail only
        # needs a short finish when the next shot is substantially quieter.
        if drop < 12 or max(before) < -30:
            return None
        frames = min(frames, 2)
    return dict(cut_frame=cut, fade_out=frames, drop_db=round(drop, 2),
                end_rms_dbfs=round(float(before[-1]), 2), speech_clearance_s=round(end - last_word, 4))


def soften_cuts(dialogue, rows, report):
    """Do not move a cut, crossfade two voices or rewrite already accepted plans."""
    sources = {str(row['path']): row for row in rows if row.get('path') and row.get('wav')}
    checks = []
    for left, right in zip(dialogue, dialogue[1:]):
        source, following = sources.get(str(left['path'])), sources.get(str(right['path']))
        if (not source or not following or 'units' not in source
                or source.get('frame_clock_drift') or following.get('frame_clock_drift')):
            continue
        try:
            edit = _tail(left, right, source, following)
        except (OSError, EOFError, wave.Error, ValueError, TypeError):
            # Missing or damaged optional evidence must not change the cut.
            continue
        if edit:
            left['source_cut_fade_out'] = edit['fade_out']
            left['native_fades'] = dict(fade_in=0, fade_out=edit['fade_out'])
            checks.append(dict(edit, source=Path(left['path']).name))
    if checks:
        report['source_cut_fades'] = checks
