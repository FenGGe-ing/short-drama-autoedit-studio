"""Protect a short, scripted on-screen performance within an otherwise spoken clip."""
import math
from pathlib import Path
import re
import wave

import numpy as np

from local_evidence import file_state
from music_arrangement import FPS


_DEVICE = r'手机|音箱|音响|收音机|唱片机|录音机|播放器|电视机?|扬声器|广播'
_SINGING = re.compile(r'('+_DEVICE+r')(?:里|中|上)?(?:播放|播出|传来|外放|响起)?的?(?:歌声|歌唱声|演唱声)')
_PLAY = re.compile(r'('+_DEVICE+r')(?:里|中|上)?(?:播放|放了|放起|播出|外放|传来|响起).{0,12}(?:音乐|乐曲|曲子|歌曲|歌声|伴奏)')
_UNPLAYED = re.compile(r'没|未|不|别|停止|关掉|准备|打算|计划|假装|如果|正要|想用')


def _device_song(action, song):
    role = re.split('[（(]',song.get('speaker') or '',1)[0].strip()
    singing = _SINGING.fullmatch(role)
    if not singing or not action.get('scene') or action['scene']!=song.get('scene'):
        return False
    for clause in re.split(r'[。；，,;\n]',action.get('action_before') or ''):
        played = _PLAY.search(clause)
        if played and played[1]==singing[1] and not _UNPLAYED.search(clause):
            return True
    return False


def _audible_frames(row, start_s, count):
    """Check the already decoded, selected PCM. Silence between witnesses invalidates the span."""
    rate = 16000
    step = rate//FPS
    state = tuple(row['source_state'])
    if not row.get('hash') or file_state(row['path'])!=state:
        return None
    with wave.open(str(row['wav']),'rb') as pcm:
        if (pcm.getnchannels(),pcm.getsampwidth(),pcm.getframerate())!=(1,2,rate):
            return None
        pcm.setpos(round(start_s*rate))
        data = np.frombuffer(pcm.readframes(count*step),dtype='<i2')
    if len(data)!=count*step or file_state(row['path'])!=state:
        return None
    samples = data.reshape(count,step).astype(np.float32)/32768
    rms = np.sqrt(np.mean(samples**2,axis=1))
    active = rms>=max(.003,float(np.quantile(rms,.9))*.025)
    indices = np.flatnonzero(active)
    if len(indices)<2 or np.diff(indices).max()>round(.2*FPS):
        return None
    first,stop = int(indices[0]),int(indices[-1])+1
    coverage = len(indices)/(stop-first)
    if coverage>=.90:
        return first,stop,round(coverage,4)


def _span(row, clip, previous_end, action, song, anchors):
    first = round(clip['record_start_s']*FPS)
    last = first+clip['record_length_frames']
    source_in,source_out = clip['source_seconds']
    if not all(first<=cue['speech_start_frame']<cue['speech_end_frame']<=last
               and source_in-1/FPS<=cue['source_seconds'][0]<cue['source_seconds'][1]<=source_out+1/FPS
               for cue in anchors):
        return None
    spoken = round(action['record_start_s']*FPS)
    sung = round(song['record_start_s']*FPS)
    end = round(song['record_end_s']*FPS)
    if not first<=spoken<sung<end<=last or end-sung<FPS:
        return None
    # Only the instrumental lead-in before the spoken line can establish a
    # start. Overlapping analysis windows are not independent witnesses.
    support = []
    for witness in clip['support']:
        a,b = witness['source_seconds']
        if (witness.get('outside_timed_speech') is True and len(set(witness['pitch_classes']))>=2
                and source_in<=a<b<=source_out
                and previous_end<=first/FPS+a-source_in<first/FPS+b-source_in<=spoken/FPS):
            support.append((a,b))
    support.sort()
    if len(support)<2 or support[-1][0]-support[0][1]<.12:
        return None
    start = first+math.ceil((support[0][0]-source_in)*FPS)
    # Include a short sung release up to the selected cut. A lyric ending earlier
    # in the shot gives no evidence that playback continues beyond that lyric.
    if last-end<=round(.25*FPS):
        end = last
    if not first<=start<spoken or end-start>30*FPS or source_in+(end-first)/FPS>source_out+.001:
        return None
    audible = _audible_frames(row,source_in+(start-first)/FPS,end-start)
    if not audible:
        return None
    lo,hi,coverage = audible
    stop = start+hi
    start += lo
    if source_in+(start-first)/FPS>=support[0][1] or stop<round(song['record_end_s']*FPS)-1:
        return None
    evidence = dict(method='scripted_playback',path=row['path'],source_sha256=row['hash'],
                    source_seconds=[source_in+(x-first)/FPS for x in (start,stop)],
                    action_line=action['line'],singing_line=song['line'],audible_fraction=coverage,
                    instrumental_windows=[list(support[0]),list(support[-1])])
    return dict(start_frame=start,end_frame=stop,evidence=evidence)


def playback_coverage(beats,cues,receipts,source_rows):
    """Sparse pitch evidence by itself never authorizes leaving a clip unscored."""
    if not source_rows or not receipts:
        return []
    spans = []
    for index,(action,song) in enumerate(zip(beats,beats[1:])):
        if not _device_song(action,song):
            continue
        lines = {action['line'],song['line']}
        anchors = [cue for cue in cues if cue.get('line') in lines]
        paths = {cue.get('source') for cue in anchors}
        if len(paths)!=1 or not all(paths) or {c['line'] for c in anchors}!=lines:
            continue
        path = Path(paths.pop())
        row = next((r for r in source_rows if r.get('path') and Path(r['path'])==path),None)
        # A drifted source has no dependable linear map from picture frames to PCM.
        if (not row or not row.get('wav') or not row.get('source_state') or row.get('frame_clock_drift')
                or (row.get('voice_isolation') or {}).get('enabled')):
            continue
        for clip in receipts:
            # "detected" requests voice isolation, so its underlying audio is
            # no longer guaranteed to be what the listener hears.
            if (clip.get('status')!='uncertain' or clip.get('method')!='acoustic'
                    or not clip.get('contains_timed_speech') or (clip.get('voice_isolation') or {}).get('enabled')
                    or not clip.get('support') or Path(clip.get('path',''))!=path):
                continue
            try:
                span = _span(row,clip,beats[index-1]['record_end_s'] if index else 0.,action,song,anchors)
            except (KeyError,IndexError,TypeError,ValueError,OSError,EOFError,wave.Error):
                continue
            if span:
                spans.append(span)
                break
    return spans
