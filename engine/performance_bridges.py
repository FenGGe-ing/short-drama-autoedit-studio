"""Resolve an unassigned repeated introduction over a listener reaction.

Make the decision after the selected utterances have been aligned. Never
guess the end of a word from silence or replace speech with generated sound.
Only exact, integral 25 fps joins are eligible for this split edit.
"""
from collections import Counter
from difflib import SequenceMatcher
import math
from pathlib import Path
import re

import numpy as np

from local_evidence import clean
from performance_edit import _scan
from picture_join import frame_count


_HEARING = re.compile(r'听到|听见|闻言|听罢|听着|听清')
_CROWD = re.compile(r'掌声|鼓掌|拍手|喝彩')
_STAGE = re.compile(r'登台|上场|入场|(?:走|迈|登|步|上|来到|起身).{0,8}(?:台|话筒|麦克风|前方|中央|主位)')
_INTENTIONAL = re.compile(r'重复|(?:再|又).{0,4}(?:喊|叫|念|播|说|读)|复述|回声|回响|回忆|闪回|喃喃|自语|默念|齐声|齐呼|高呼|跟读|附和|呼喊|应声|模仿|复读|画外音|心声|旁白|内心|追问')


def _overlap(left, right, lines):
    """The entire unassigned utterance must be *heard*, not spoken, in the script."""
    if (not left['sub'] or not right['sub'] or right['lo'] != 0
            or 'protected_tail' in left['sub'][-1] or 'protected_head' in right['sub'][0]):
        return
    g, h = left['sub'][-1], right['sub'][0]
    i, j = g['line'], h['line']
    if not 1 <= i < j <= len(lines) or j != i+1 or h['a'] < 3.5:
        return
    prior, following = lines[i-1], lines[j-1]
    action = following.get('action_before','')
    if (not prior.get('scene') or prior['scene'] != following.get('scene')
            or not prior.get('speaker') or not following.get('speaker')
            or prior['speaker'] == following['speaker'] or following.get('flashback')
            or prior.get('action_after') or following.get('transition_before')
            or not _CROWD.search(action) or not _STAGE.search(action)
            or _INTENTIONAL.search(action+following['speaker'])
            or not re.search(r'主持|报幕|司仪|播报|宣读|广播|欢迎|有请|请出',prior['speaker']+prior['text'])):
        return
    hear = _HEARING.search(action)
    if not hear:
        return
    first = right['row']['units']
    words = [u for u in first if u[1] < h['a']-1e-6]
    if (not words or words != first[:len(words)] or any(b <= a for _,a,b in words)
            or words[-1][2] > h['a']-1.0):
        return
    phrase = clean(''.join(u[0] for u in words))
    spoken = clean(''.join(item['text'] for item in left['sub'] if item['line']==i))
    if (not 6 <= len(phrase) <= 22 or len(set(phrase)) < 4
            or phrase in clean(following['text']) or spoken != clean(prior['text'])):
        return
    chunks = [phrase[b:b+n] for _,b,n in SequenceMatcher(None,spoken,phrase,autojunk=False).get_matching_blocks() if n]
    if not chunks or ''.join(chunks) != phrase or min(map(len,chunks)) < 2:
        return
    # Cross-check each distinct part against the actual previous recording
    # and the script's listening cue. A shared name alone cannot trigger this.
    begin = min(item['a'] for item in left['sub'] if item['line']==i)
    recorded = clean(''.join(c for c,a,b in left['row']['units'] if a>=begin-1e-6 and b<=g['b']+1e-6))
    heard = clean(re.split(r'[。，；！？\n]',action[hear.end():],1)[0])
    pattern = '.{0,6}?'.join(re.escape(chunk) for chunk in chunks)
    if re.search(pattern,recorded) and re.search(pattern,heard):
        return phrase,words


def _recovered_word(run,report):
    word,a,b=run['row']['units'][-1]
    return next((r for r in report.get('subtitle_evidence',{}).get('realignment',())
                 if a==b and r.get('status')=='realigned' and r.get('line')==run['sub'][-1]['line']
                 and r.get('source')==run['row']['path'] and r.get('text')==word
                 and r.get('before')==[a,b] and r.get('after')),None)


def _word_end(run, clip, cues, report):
    """A delayed zero-duration ASR token must have independent recovered timing."""
    last = run['sub'][-1]
    speech = [c for c in cues if c.get('source') == clip['path'] and c['line']==last['line']]
    if not speech or not clean(''.join(c['text'] for c in speech)).endswith(clean(last['text'])[-2:]):
        return
    end = max(c['source_seconds'][1] for c in speech)
    units = run['row']['units']
    if not units or units[-1][2] > last['b']+1e-5:
        return
    if end < last['b']-.10 or units[-1][1]==units[-1][2]:
        repair=_recovered_word(run,report)
        if not repair or abs(repair['after'][1]-end)>=.04:
            return
    return max([end]+[b for _,a,b in units if b>a])


def _flatness(scan, start, end, *, sustained=False):
    """Short-time broadband energy. Never assume a long leading ASR token is silence."""
    import soundfile as sf
    with sf.SoundFile(str(scan.row['wav'])) as file:
        rate=file.samplerate
        size=round(rate*.032)
        if size < 128 or end-start < .12:
            return None
        file.seek(round(start*rate))
        n=round((end-start)*rate)//size*size
        data=file.read(n,always_2d=True,dtype='float32')
        if len(data)!=n or not np.isfinite(data).all():
            return None
        x=data.mean(axis=1).reshape(-1,size)
        power=np.abs(np.fft.rfft(x*np.hanning(size)))**2+1e-12
        values=np.exp(np.mean(np.log(power),axis=1))/power.mean(axis=1)
        if sustained:
            # A short tonal onset inside a long bed may be an early word.
            # A single average over the whole reaction would miss it.
            return float(np.min(np.convolve(values,np.full(4,.25),mode='valid')))
        return float(np.median(values))


def _applause(scan, first, stage, words, step):
    """Match intact applause on either side of a clearly distinct voiced island."""
    start, end = words[0][1], words[-1][2]
    stop = min(first/scan.fps,words[0][2]-.30)
    if start > .1:
        stop=min(stop,start-.10)
    elif words[0][2] < first/scan.fps or words[0][2] > first/scan.fps+.75:
        return
    # Keep both joins inside the original crowd sound. Verify the edge
    # windows, the sustained first bed, and the much more tonal voice.
    out=math.floor((stop*scan.fps+1e-6)/step)*step
    back=math.ceil(((end+.20)*scan.fps-1e-6)/step)*step
    if (out<scan.frames(.92) or back>=stage or back-out<scan.frames(.8)
            or back-out>scan.frames(5.) or stage-back>scan.frames(1.1)):
        return
    try:
        x,y=out/scan.fps,back/scan.fps
        before=_flatness(scan,0,x,sustained=True)
        after=_flatness(scan,y,y+.38,sustained=True)
        voice=_flatness(scan,words[0][2]-.16,end)
    except (OSError,ValueError,RuntimeError,ImportError):
        return
    if None in (before,after,voice) or min(before,after) < max(.045,voice*3):
        return
    # Avoid starting too early in the last vowel's reverb or at a loud
    # isolated peak. Prefer the closest level in the same ambience.
    options=[]
    level=float(np.median(scan.rms[out-scan.frames(.20):out]))
    for resume in range(back,stage,step):
        recent=scan.rms[resume:resume+scan.frames(.20)]
        delta=abs(float(np.median(recent))-level)
        if (-36 < level < -12 and delta<6 and scan.peak[out-1]<-7 and scan.peak[resume]<-6
                and np.percentile(scan.rms[out:back],85)>level+4):
            options.append((delta+(resume-back)/scan.fps,resume))
    if options:
        return out,min(options)[1]


def _grid(scan):
    # Source frame intervals that occupy a whole number of timeline frames.
    rate=round(scan.fps)
    if abs(rate-scan.fps)<1e-6 and rate>=25:
        return rate//math.gcd(rate,25)


def _first_attack(a, b, lo, eye, release, out, back, end, last):
    """Keep the first clap near the initial hand motion despite the L cut.

    Spend only the quiet lead and difference in the two applause handles.
    The original summed duration and the subsequent lip-sync are fixed.
    """
    original=(release,0,back)
    if (release-eye)/a.fps<.28:
        return original
    lead=b.frames(.42)
    hits=np.flatnonzero((b.peak[:lead]>-19) & (b.rms[:lead]>-35))
    if not len(hits) or hits[0]<2 or np.max(b.motion[:lead])<.045:
        return original
    first=int(hits[0])
    target=(int(np.argmax(b.motion[:lead]))+b.frames(.08))/b.fps
    step=_grid(b)
    resume=back-step
    if (resume/b.fps-last<.20-1e-6 or not np.all(b.peak[resume:back] < -9)
            or np.median(b.rms[resume:back]) < -36):
        return original
    duration=frame_count(a.row,release-lo)+frame_count(b.row,out)
    options=[]
    for stop in range(max(eye,math.ceil((end+.075)*a.fps)),release+1):
        length=frame_count(a.row,stop-lo)
        if (lo/a.fps+length/25 < end+.075 or not np.all(a.peak[stop-2:stop+1]<-24)
                or not np.all(a.rms[stop-2:stop+1]<-30)):
            continue
        for start in range(first):
            if (length+frame_count(b.row,out-start)+frame_count(b.row,step)!=duration
                    or not np.all(b.rms[:start+1]<-38)):
                continue
            onset=(length-frame_count(a.row,eye-lo))/25+(first-start)/b.fps
            if abs(onset-target)<.085:
                options.append((abs(onset-target),stop,start))
    if not options:
        return original
    _,stop,start=min(options)
    return stop,start,resume


def _geometry(left, right, a, b, words, end):
    """Find an uninterrupted second approach and fit both reactions ahead of it."""
    sa,sb=_grid(a),_grid(b)
    if (not sa or not sb or not a.levels or not b.levels or end is None
            or a.conflict(a.frames(end),left['hi']) or b.conflict(0,b.frames(right['sub'][0]['a']))
            or left['hi']/a.fps-end<1.15 or left['hi']/a.fps-end>4.5
            or any(end*a.fps<c<left['hi'] for c in a.cuts)):
        return
    cuts=[c for c in b.cuts if c<right['sub'][0]['a']*b.fps]
    if len(cuts)!=3:
        return
    first,stage,close=cuts
    if (not first/b.fps-.25<words[0][2]<stage/b.fps or words[-1][2]>stage/b.fps-.12
            or not b.moved(0,first) or not b.moved(first,stage)
            or not b.moved(stage,close,strong=True) or close-stage<b.frames(1.25)
            or not a.moved(a.frames(end),left['hi'],strong=True)):
        return
    intervals=_applause(b,first,stage,words,sb)
    if not intervals:
        return
    out,back=intervals
    # Give the word a real release. Cut before the first walk's footsteps
    # or a fresh musical sting, with the picture leading by at most 320 ms.
    eye=left['lo']+math.ceil((end*a.fps-left['lo']-1e-6)/sa)*sa
    release=next((t for t in range(eye,left['hi'],sa)
                  if .15<=t/a.fps-end<=.50 and (t-eye)/a.fps<=.32
                  and np.all(a.peak[t-2:t+1]<-24) and np.all(a.rms[t-2:t+1]<-32)),None)
    if release is None:
        return
    # A pan towards a new entrant can reveal half a face for a few frames.
    # Carry only the last syllable across the cut to the listening audience.
    lead=eye-round(.20*a.fps/sa)*sa
    if (lead>left['lo'] and 0<end-lead/a.fps<=.21 and release-lead<=a.frames(.40)
            and not any(lead<=c<=eye for c in a.cuts)
            and a.moved(lead,release,strong=True)
            and np.median(a.motion[lead:eye])>.035):
        eye=lead
    # Return to exact lip-sync at the start of the continuous approach.
    walk=math.ceil(stage/sb)*sb
    if (walk-stage)/b.fps>.18 or (walk-back)/b.fps>1.1:
        return
    budget=frame_count(b.row,out+walk-back)+frame_count(a.row,release-eye)
    child_span=round((budget*.37/25*b.fps)/sb)*sb
    listener_span=round((budget-frame_count(b.row,child_span))*b.fps/25)
    if (child_span<b.frames(.80) or child_span>out or listener_span<b.frames(1.40)
            or listener_span>stage-first-2 or frame_count(b.row,child_span)+frame_count(b.row,listener_span)!=budget):
        return
    # Centre a sustained gesture rather than selecting the midpoint of
    # the utterance. Ensure its onset and settle both fit in the insert.
    motion=np.convolve(b.motion[first:stage],np.ones(b.frames(.13)),mode='same')
    centre=first+int(np.argmax(motion))
    start=max(first+1,min(centre-round(listener_span*.36),stage-listener_span-1))
    if (centre-start<b.frames(.28) or start+listener_span-centre<b.frames(.40)
            or not b.moved(start,start+listener_span) or not b.moved(0,child_span)):
        return
    release,begin,back=_first_attack(a,b,left['lo'],eye,release,out,back,end,words[-1][2])
    return (eye,release),(begin,out,back),(child_span,start,start+listener_span,walk)


def _clips(start, pieces):
    result=[]
    for run, cut, lo, hi, label in pieces:
        row=run['row']
        duration=frame_count(row,hi-lo)
        if lo<run['lo'] or hi>run['hi'] or duration<9:
            return [],start
        result.append(dict(cut,source_in_s=float(lo/row['fps']),source_out_s=float(hi/row['fps']),
                           record_start_s=start/25,record_length_frames=duration,why=label))
        start+=duration
    return result,start


def _fit(pair, geometry, cue_list, start):
    (left,lc),(right,rc)=pair
    (eye,release),(begin_sound,out,back),(applause,lo,hi,walk)=geometry
    first=round(lc['record_start_s']*25)
    safe=first+frame_count(left['row'],release-left['lo'])
    sync=round(rc['record_start_s']*25)+frame_count(right['row'],walk)
    # Any selected speech or display text crossing the edit vetoes it, even
    # when a second grouping uses an earlier onset than the display view.
    for cue in cue_list:
        begin=min(round(cue['start_s']*25),cue.get('speech_start_frame',math.inf))
        stop=max(round(cue['end_s']*25),cue.get('speech_end_frame',-math.inf))
        if begin<sync and stop>safe:
            return
    audio,stop=_clips(start,[
        (left,lc,left['lo'],release,'保留完整介绍和收声'),
        (right,rc,begin_sound,out,'同期掌声起点'),
        (right,rc,back,right['hi'],'接回同场原掌声，后续动作和台词同步')])
    picture,finish=_clips(start,[
        (left,lc,left['lo'],eye,'介绍收字转观众，避开第一次走近'),
        (right,rc,0,applause,'保留鼓掌起势'),
        (right,rc,lo,hi,'保留听到介绍后的动作反应'),
        (right,rc,walk,right['hi'],'完整走近，恢复同期口型')])
    delta=lc['record_length_frames']+rc['record_length_frames']-(stop-start)
    if (not audio or not picture or finish!=stop or delta<=0
            or round(picture[-1]['record_start_s']*25)!=start+sync-first-delta
            or abs((picture[-1]['source_in_s']-picture[-1]['record_start_s'])
                   -(audio[-1]['source_in_s']-audio[-1]['record_start_s']))>1e-6):
        return
    retained=[dict(left,hi=release),dict(right,lo=begin_sound,hi=out,sub=[]),dict(right,lo=back)]
    return audio,picture,retained,sync,delta


def bridge_introductions(sections, lines, cues, editorial_cues, report, job):
    """Pair adjacent unique sources. Reject the whole edit on any ambiguous boundary."""
    report.pop('performance_bridges',None)
    used=Counter(clip['path'] for _,clip in sections)
    pending=report.get('subtitle_evidence',{}).get('display_corrections',{})
    # Preserve all already-approved timings, including delayed display fixes.
    layout=list(cues)+list(editorial_cues or ())
    if pending.get('status')=='pending':
        for change in pending['changes']:
            layout.extend(change['before'])
            layout.extend(change['after'])
    layout=list({id(c):c for c in layout}.values())
    cuts,retained,offsets,receipts=[],[],[],[]
    elapsed=0
    i=0
    while i<len(sections):
        left,clip=sections[i]
        pair=sections[i:i+2]
        candidate=None
        if len(pair)==2 and all(used[c['path']]==1 and c.get('has_audio')
                                and not r['row'].get('frame_clock_drift') and not r.get('repair_lines')
                                and not r.get('short_alternate') for r,c in pair):
            right,following=pair[1]
            candidate=_overlap(left,right,lines)
        if candidate:
            phrase,words=candidate
            end=_word_end(left,clip,cues,report)
            a,b=(_scan(r['row'],report,job) for r,_ in pair)
            geometry=a and b and _geometry(left,right,a,b,words,end)
            result=geometry and _fit(pair,geometry,layout,elapsed)
            if result:
                audio,picture,runs,sync,drop=result
                # The evidence audit should count a recovered last letter at
                # its verified location, never at its invalid ASR timestamp.
                raw=left['row']['units']
                if raw[-1][2]>audio[0]['source_out_s'] and (repair:=_recovered_word(left,report)):
                    units=[*raw[:-1],(raw[-1][0],*repair['after'])]
                    runs[0]['row']=dict(left['row'],units=units)
                receipts.append(dict(previous=clip['path'],source=following['path'],
                                     line=left['sub'][-1]['line'],repeated=phrase,
                                     recognized_seconds=[words[0][1],words[-1][2]],
                                     audio_frames=[[r['lo'],r['hi']] for r in runs],
                                     picture=picture,removed_frames=drop,
                                     reason='上一段已完整介绍，后一段开头仅在听者反应上重报。保留反应和同场掌声，登台起恢复同期'))
                offsets.append((sync,drop))
                cuts.extend(audio)
                retained.extend(runs)
                elapsed+=sum(c['record_length_frames'] for c in audio)
                i+=2
                continue
            report['warnings'].append(f'{Path(following["path"]).name} 开头疑似重复上一段的“{phrase}”，'
                                      '没有同时确认掌声、反应和完整语音的安全切点，保留原段待复核')
        cuts.append(dict(clip,record_start_s=elapsed/25) if offsets else clip)
        retained.append(left)
        elapsed+=clip['record_length_frames']
        i+=1
    if not offsets:
        return
    # Translate full utterances by integral frames. Source times and text
    # deliberately stay untouched. No second ASR/model/layout pass.
    for cue in layout:
        start=round(cue['start_s']*25)
        shift=sum(drop for sync,drop in offsets if start>=sync)
        if shift:
            for key in ('start_s','end_s'):
                cue[key]=(round(cue[key]*25)-shift)/25
            for key in ('speech_start_frame','speech_end_frame'):
                if key in cue:
                    cue[key]-=shift
    report['performance_bridges']=receipts
    return cuts,retained,elapsed


def apply_picture_bridges(cuts, receipts):
    """Materialize V1 independently. Adjacent untouched cuts keep their original handles."""
    insert={r['previous']:r['picture'] for r in receipts}
    paired={r['source'] for r in receipts}
    result=[]
    for clip in cuts:
        path=clip['path']
        if path in insert:
            result.extend(insert[path])
        elif path not in paired:
            result.append(clip)
    return result
