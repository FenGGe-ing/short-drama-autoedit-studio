"""Check whether a new dramatic window can use the recording already playing."""
import math
import re

import numpy as np

from local_evidence import clean
from music_arrangement import FPS


# A change of place alone can keep the story's musical intention. Flashbacks
# and resets stay separate even when two unrelated scenes share a mood tag.
_TIME = re.compile(r'闪回|回忆|回到(?:当日|当下|现实|现在)|梦境|次日|翌日|第二天|(?:年|天|个月|小时)后')
_LAYERS = ({'neutral','warmth','light','romance'}, {'suspense','menace','argument','conflict'},
           {'action','danger'}, {'aftermath','melancholy','neutral'})
_BREAKS = {'discovery','recognition','release','recovery','mediation','interruption','present_risk'}


def separate_reason(previous, incoming):
    """A related colour never overrides a verified change of story purpose."""
    boundary=incoming.get('narrative_boundary')
    before,after=previous['kind'],incoming['kind']
    if boundary=='time' or (boundary=='scene' and previous.get('scene')!=incoming.get('scene')
                            and any(_TIME.search(w.get('scene') or '') for w in (previous,incoming))):
        return '已定位时空转换，保留独立的配乐分界'
    support=incoming.get('turn_support') or {}
    if boundary=='turn' and incoming.get('activity_phrase') and incoming.get('music_treatment')=='enter':
        return '连续动作已改变画面节奏，独立比较新录音'
    if (boundary=='turn' and before!=after and support.get('terminal')
            and support.get('entered') and support.get('closing_cut')):
        return '片尾独立镜头已确认叙事结果，按新情绪重新选配'
    if (incoming.get('phase') in _BREAKS or after=='reveal' and incoming.get('dramatic_intensity',incoming['intensity'])>=3
            or before!=after and {before,after}.intersection(('action','danger'))):
        return '事态或观众掌握的信息已改变，单独处理新段'
    if before!=after and not any({before,after}<=group for group in _LAYERS):
        return '前后段的叙事用途不同，重新选配'
    if boundary=='scene':
        carry=incoming.get('music_treatment')=='carry' or incoming.get('carry')
        if (incoming.get('beat_entrance') or abs(previous['intensity']-incoming['intensity'])>1
                or previous.get('phase','')!=incoming.get('phase','')
                or (not carry and (before!=after or after=='neutral'))):
            return '换场后缺少情绪、强弱和叙事目的共同延续的依据'
    return ''


def reveal_pauses(sections, lines, cues, frames, blocked):
    """Leave only a short, located reaction gap after a major spoken disclosure."""
    result=[]
    timed=sorted((c for c in cues if type(c.get('speech_start_frame')) is int
                  and type(c.get('speech_end_frame')) is int
                  and 0<=c['speech_start_frame']<c['speech_end_frame']<=frames),
                 key=lambda c:c['speech_start_frame'])
    for row in sections:
        line=row.get('trigger_line')
        if not (row['kind']=='reveal' and row['intensity']>=3 and row.get('music_treatment')=='room'
                and row.get('decision_source') in ('local_model','api_model') and row.get('evidence_type')=='D'
                and row.get('timing',{}).get('basis')=='speech'
                and type(line) is int and 1<=line<=len(lines)):
            continue
        # A scripted direction involving music takes precedence, including a
        # request to continue it. Device playback is already handled separately.
        if any(re.search(r'配乐|音乐|背景乐|BGM|停乐',lines[line-1].get(k) or '',re.I)
               for k in ('action_before','transition_before','action_after')):
            continue
        spoken=[c for c in timed if c.get('line')==line]
        evidence=clean(row.get('evidence') or '')
        if (not spoken or len(evidence)<4 or len(spoken)!=sum(c.get('line')==line for c in cues)
                or any(c.get('evidence')=='caption_only' for c in spoken)
                or evidence not in clean(''.join(c.get('text','') for c in spoken))
                or spoken[0]['speech_start_frame']!=row['start_frame']):
            continue
        start=max(c['speech_end_frame'] for c in spoken)
        following=next((c for c in timed if c['speech_start_frame']>=start),None)
        if not following or following.get('evidence')=='caption_only':
            continue
        stop=following['speech_start_frame']
        # Neither a long unlocated interval nor overlapping speech is a breath.
        if (not 9<=stop-start<=FPS or stop>row['end_frame'] or stop>frames-5
                or any(c['speech_start_frame']<stop and c['speech_end_frame']>start for c in timed)
                or any(a<stop+4 and b>start-4 for a,b in blocked)
                or any(c['end_frame']>start-4 for c in result)):
            continue
        result.append(dict(kind='reveal_pause',trigger_line=line,start_frame=start,end_frame=stop,
                           start_s=start/FPS,end_s=stop/FPS,reason='重要信息说完后有已定位的短停顿，留出原声反应'))
    return result


def _pulse(profile, when, *, include_edges=False):
    """A local low-frequency pulse with beat phase, never a title or global BPM."""
    from music_features import _peaks,pulse_metrics
    series=profile.get('low_onset_series')
    if not series:
        return None
    origin=profile.get('pulse_origin_seconds',.032)
    hop=profile.get('pulse_hop_seconds',.01)
    first=max(0,math.floor((when-origin-4.)/hop))
    last=min(len(series),math.ceil((when-origin+4.)/hop))
    local=np.asarray(series[first:last],dtype=float)
    pulse=pulse_metrics(local,len(local)*hop,hop)
    if not pulse['bpm'] or pulse['bpm_confidence']<.65:
        return None
    times=origin+(first+_peaks(local,hop))*hop
    offset=min(times-when,key=abs,default=None)
    if offset is None or abs(offset)>31/pulse['bpm']:
        return None
    result=dict(bpm=pulse['bpm'],confidence=pulse['bpm_confidence'],offset_s=round(float(offset),5))
    if include_edges:
        result['beats']=[round(float(t-when),5) for t in times if abs(t-when)<=1.]
    return result


def aligned_overlap(job, work, left, right, anchor, lo, hi):
    """Fit an ordinary fade to shared observed pulses without moving the story cut."""
    from music_features import analyze
    if any(s['level'].get('phrase_join') or not s['match'].get('bpm')
           or s['match'].get('bpm_confidence',0.)<.65 for s in (left,right)):
        return None
    pulses=[]
    for source in (left,right):
        when=source['match']['start_s']+(anchor-source['render_start'])/FPS
        pulse=_pulse(analyze(job,source['row']['path'],work),when,include_edges=True)
        if not pulse:
            return None
        pulses.append(pulse)
    outgoing,incoming=pulses
    if abs(outgoing['bpm']/incoming['bpm']-1.)>.06:
        return None
    common={anchor+round((a+b)*FPS/2) for a in outgoing['beats'] for b in incoming['beats']
            if abs(a-b)<=1/FPS}
    edges=sorted(at for at in common if lo<=at<=hi)
    if not edges or not edges[0]<anchor<edges[-1] or edges[-1]-edges[0]<max(6,(hi-lo)//2):
        return None
    return dict(start_frame=edges[0],end_frame=edges[-1],outgoing=outgoing,incoming=incoming)


def turn_context(previous, incoming, stems):
    """Never replay a previously used source span to simulate a new section."""
    at=incoming['start_frame']
    used=[]
    for stem in stems:
        if stem and stem['row']['path']==previous['row']['path']:
            first=stem['match']['start_s']
            used.append((first,first+stem['level']['source_passage_frames']/FPS))
    source=previous['match']['start_s']+(at-previous['render_start'])/FPS
    offset=(at-incoming['render_start'])/FPS
    before=previous['window']
    stronger=(incoming['kind']=='conflict' and before['kind']!='conflict'
              or incoming['intensity']>before['intensity'] or incoming.get('beat_entrance'))
    verified_end=previous['match']['start_s']+previous['level']['source_passage_frames']/FPS
    return dict(source=source,offset=offset,adjacent=round(source-offset,5),used=used,verified_end=verified_end,
                marked=bool(incoming.get('beat_entrance')),stronger=bool(stronger),at=at)


def source_options(profile, starts, length, turn):
    """Keep the uninterrupted source first. For a jump, seek the same pulse phase."""
    from music_features import _peaks
    available=profile['analyzed_seconds']
    continuous=turn['adjacent']
    turn['outgoing_pulse']=pulse=_pulse(profile,turn['source'])
    if (continuous>=0 and continuous+length<=available
            and all(a>=continuous+length or b<=turn['verified_end'] for a,b in turn['used'])):
        yield continuous
    if pulse:
        # Snap *before* scoring and verifying the audio, never shift an already
        # approved passage later in the timeline writer.
        series=np.asarray(profile['low_onset_series'],dtype=float)
        hop=profile.get('pulse_hop_seconds',.01)
        origin=profile.get('pulse_origin_seconds',.032)
        attacks=origin+_peaks(series,hop)*hop
        offsets=np.asarray(starts)+turn['offset']+pulse['offset_s']
        indices=np.searchsorted(attacks,offsets)
        starts=sorted({round((attacks[i]-turn['offset']-pulse['offset_s'])*FPS)/FPS
                       for n,target in zip(indices,offsets) for i in (n-1,n)
                       if 0<=i<len(attacks) and abs(attacks[i]-target)<=.3})
    for start in starts:
        if (0<=start and start+length<=available
                and all(start>=b or start+length<=a for a,b in turn['used'])):
            yield float(start)


def choose_section(turn, profile, measurements, candidates, length, tag):
    """Require both narrative fit and a safe, measured handoff on the same song."""
    from music_passage import measured_accent
    if tag<0:
        return None
    radius=min(4.,turn['source'],length-turn['offset'])
    if radius<1.:
        return None
    before=measurements.measure(turn['source']-radius,radius)
    if not before:
        return None
    usable=[c for c in candidates if not c[0] and c[1]<=.15 and c[4]<=.18]
    # Keep the natural continuation unless another section is substantially
    # closer to the desired shape. Retain the unmodified scores in the receipt.
    usable.sort(key=lambda c:c[1]-(.035 if c[2]==turn['adjacent'] else 0.))
    outgoing=turn['outgoing_pulse']
    shortlist=usable[:16]
    shortlist.extend(c for c in usable[16:] if c[2]==turn['adjacent'])
    for candidate in shortlist:
        start=candidate[2]
        when=start+turn['offset']
        after=measurements.measure(when,radius)
        if not after:
            continue
        drive=after['drive']-before['drive']
        impact=after['impact']-before['impact']
        level=after['rms_db']-before['rms_db']
        proof=dict(previous_source_s=round(turn['source'],5),next_source_s=round(when,5),
                   drive_change=round(drive,4),impact_change=round(impact,4),level_change_db=round(level,3))
        if turn['marked']:
            at=turn['at']
            accent=measured_accent(profile,start,round(turn['offset']*FPS),at,at-2,at+2)
            if accent:
                proof['accent']=accent
        if turn['stronger'] and not proof.get('accent') and drive<.055 and impact<.065 and level<2.5:
            continue
        if start==turn['adjacent']:
            return candidate,dict(proof,method='continuous_source')
        incoming=_pulse(profile,when)
        if incoming and outgoing:
            # Nearest attacks can fall on opposite sides of the same half-beat.
            period=60/outgoing['bpm']
            delta=abs(math.remainder(incoming['offset_s']-outgoing['offset_s'],period))
            if abs(incoming['bpm']/outgoing['bpm']-1.)<=.06 and delta<=1/FPS:
                return candidate,dict(proof,method='pulse_aligned',outgoing=outgoing,incoming=incoming,
                                      phase_error_s=round(delta,5))
        elif (not outgoing and not incoming and max(before['impact'],after['impact'])<.35
              and abs(level)<=4.5 and abs(before['brightness']-after['brightness'])<.09
              and abs(before['bass_floor']-after['bass_floor'])<.30):
            # Quiet, unmetered phrases can dissolve, but cannot justify a hard cut.
            return candidate,dict(proof,method='quiet_crossfade')
    return None
