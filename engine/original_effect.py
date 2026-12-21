"""Plan an editable effect from a bounded interval of its original recording."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from audio_mix_preview import (FPS, RATE, SAMPLES_PER_FRAME as STEP, effect_peak, effect_preview,
                               metered_effect_gain, PERCEPTUAL_PROFILE)
from local_evidence import file_state, fingerprint
from sfx_decay import native_tail_fade, shape_decay
from sfx_perception import prepare_effect
from sfx_spacing import audible_bounds


@lru_cache(maxsize=128)
def _digest(path, state):
    _, digest, actual = fingerprint(path)
    if actual != state:
        raise ValueError('计量期间音效原文件已发生变动')
    return digest


def reference(path, choice):
    """Use the same media and half-open range for import, preview and recovery."""
    source = Path(path).resolve(strict=True)
    state = file_state(source)
    if state != choice['state']:
        raise ValueError('音效原文件已发生变动，请重新选择')
    version = dict(path=str(source), state=list(state), sha256=_digest(source, state))
    length = choice['stop'] - choice['first']
    start = choice['library_first']
    end = (round(start * FPS) + length) / FPS
    row = dict(role='sfx', sfx_reference='original', path=str(source), library_source=str(source),
               source_in_s=start, source_out_s=end, library_source_in_s=start, library_source_out_s=end,
               record_start_s=choice['first']/FPS, record_length_frames=length,
               sfx_source_version=version, recording_id=choice['recording_id'], asset_timing=choice['measured'])
    if choice.get('native_fades'):
        row['native_fades'] = dict(choice['native_fades'])
    return row


def provisional_level(choice):
    """A pending isolation has no trustworthy bed until A1 is available."""
    detail = choice['sfx_perception']
    pcm = choice['data']
    level = metered_effect_gain(np.zeros_like(pcm), pcm, profile=PERCEPTUAL_PROFILE,
                                target_dbfs=detail['wav_peak_dbfs'], return_receipt=True,
                                current_gain_db=detail['nominal_clip_gain_db'])
    return dict(level, sfx_perception=detail)


def selected_preview(raw,choice):
    """Restore a native candidate after the ranking pass without retaining full PCM per spot."""
    begin=round(choice['library_first']*RATE)
    stop=begin+(choice['stop']-choice['first'])*STEP
    if not 0<=begin<stop<=len(raw):
        raise ValueError('已核实的音效区间超出原素材')
    # In original mode prepare_effect only meters the clip and proposes a
    # fader value. Its signal is exactly the source with these native fades.
    return effect_preview(raw[begin:stop].astype(np.float64,copy=False),choice)


def release_span(raw, *, begin, anchor, nominal):
    """Return preferred length and hard source boundary in whole record frames.

    Measure the first event only. A library entry may contain several takes,
    and its file length can include a long stretch of digital silence.
    """
    count = (len(raw) - begin) // STEP
    hit = (anchor - begin) // STEP
    if not 0 <= hit < count:
        return 0, 0
    blocks = raw[begin:begin+count*STEP].reshape(count, STEP, -1)
    # Per-channel energy prevents a wide or one-sided reverb cancelling out.
    energy = np.einsum('ijk,ijk->ik', blocks, blocks, dtype=np.float64).max(axis=1)
    main = float(energy[max(0,hit-1):hit+5].max())
    if main <= 0:
        return 0, 0
    relative = energy / main
    # A fresh strong attack after a valley is not part of a decaying tail.
    # Stop at the bottom of the valley, before any pickup into that attack.
    boundary = count
    for i in range(hit+5, count):
        if relative[i] < .04:
            continue
        valley = relative[i-4:i-1]
        if valley.max() < .025 and relative[i] > 16 * valley.max():
            boundary = i-4+int(valley.argmin())+1
            break
    # Follow the tail until its RMS stays below 5% of the attack for
    # 280 ms. A momentary dip between quiet echoes is not the end.
    hold = round(.28 * FPS)
    quiet = silent = 0
    for i in range(hit+1, boundary):
        quiet = quiet+1 if relative[i] < .05**2 else 0
        silent = silent+1 if relative[i] < 10**(-44/10) else 0
        if quiet >= hold:
            if silent >= 3:
                # Two quiet frames protect a dry ending, without inserting
                # a long silent handle or continuing into another take.
                end = i+1-silent+2
                return end, end
            return i+1, boundary
    # Sustained beds with no audible decay should not fill the analysis
    # window. Only here is the catalogue's nominal length a useful guide.
    if boundary > nominal and np.median(relative[max(hit,boundary-hold):boundary]) >= .063:
        body = max(nominal, hit+3)
        return min(boundary, body+round(.4*(boundary-body))), boundary
    return boundary, boundary


def select(raw, *, state, identity, begin, anchor, first, requested, available,
           family, strength=2, lead=0):
    """All source coordinates are samples. Record coordinates are planning frames."""
    if begin < 0 or begin % STEP or not begin <= anchor < len(raw):
        raise ValueError('原音效起点或主击位置无效')
    shaped = shape_decay(raw[begin:], sample_rate=RATE, frame_samples=STEP,
                         anchor_sample=anchor-begin, preferred_samples=requested*STEP,
                         max_samples=available*STEP, native=True)
    if shaped is None:
        return None
    pcm, decay = shaped
    count = len(pcm)//STEP
    protected = decay['protected_until_sample']
    # A one-frame head fade is safe only if the onset has enough preroll.
    head = int(begin > 0 and anchor - begin >= 2*STEP and effect_peak(pcm[:240]) > -55.)
    tail = native_tail_fade(pcm, sample_rate=RATE, frame_samples=STEP, protected_until=protected)

    def preview(tail):
        end = max(decay['fade_out_frames'], tail['fade_out_frames'] if tail else 0)
        # A constrained clip should not start fading almost at its attack.
        # Keep the fade needed to reach an abrupt edge behind silent padding.
        if decay['release'] != 'padded_edge':
            end = min(end, max(1, (count-lead)//2))
        fades = dict(fade_in=head, fade_out=end) if end else None
        data = effect_preview(pcm, {'native_fades': fades})
        data, detail = prepare_effect(data, family, strength, original=True)
        return data, detail, fades

    data, detail, fades = preview(tail)
    # Check quiet recordings at their intended positive fader gain as well.
    if tail and not tail['fade_out_frames'] and detail['nominal_clip_gain_db'] > 0:
        boosted = pcm * 10 ** (detail['nominal_clip_gain_db'] / 20)
        tail = native_tail_fade(boosted, sample_rate=RATE, frame_samples=STEP, protected_until=protected)
        if tail['fade_out_frames']:
            data, detail, fades = preview(tail)
    measured = dict(decay=decay, source_anchor_s=anchor/RATE, lead_frames=lead,
                    audible_frames=list(audible_bounds(data)))
    if tail:
        measured['long_tail'] = tail
    for check in (decay, tail):
        if check and fades and check['fade_out_frames'] > fades['fade_out']:
            check['requested_fade_out_frames'] = check['fade_out_frames']
            check['fade_out_frames'] = fades['fade_out']
    return dict(first=first, stop=first+count, lead=lead, library_first=begin/RATE,
                data=data, measured=measured, sfx_perception=detail, native_fades=fades,
                state=state, recording_id=identity)
