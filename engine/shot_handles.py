"""Compare nominal handles with a single bounded, evidence-based adjustment."""
import math
import re
import zlib

import numpy as np

from picture_join import frame_count
from shot_continuity import _unpack, join_evidence


HANDLE_TIERS = {'tight':(.16,.22),'normal':(.44,.56),'hold':(1.45,1.55)}
_HOLD = re.compile(r'…|\.{3}|[?!？！]|停|静默|沉默|屏息|顿|犹豫|迟疑|愣|怔|凝视|对视|出神|等待|僵|哽咽|哭|泪|叹|怒|惊|特写|伏笔|定格|慢镜|回忆|闪回')


def _tiers(run,scan):
    a,b = run['sub'][0]['a'],run['sub'][-1]['b']
    return {name:[max(0,math.floor((a-head)*scan.fps+1e-7)),
                  min(scan.n,math.ceil((b+tail)*scan.fps-1e-7))]
            for name,(head,tail) in HANDLE_TIERS.items()}


def _new_join(scan, candidate, other, head, original):
    """Look on the adjacent side too, including a repeated motion after a
    short change of angle. A missing scan is not evidence of continuity."""
    if other is None:
        return True
    neighbor=other['row']
    pic=neighbor.get('picture_evidence') or {}
    if (neighbor.get('frame_clock_drift') or not pic.get('_signature') or not pic.get('source_fps')
            or not pic.get('_source_key') or not scan.row['picture_evidence'].get('_source_key')
            or pic.get('frame_count')!=neighbor.get('n') or not 0<=other['lo']<other['hi']<=neighbor['n']):
        return False
    own=scan.row['picture_evidence']
    join=(join_evidence(pic,other['hi'],own,candidate) if head
          else join_evidence(own,candidate,pic,other['lo']))
    if not join or join['kind']!='natural_cut' or join['same_framing']:
        return False
    if (candidate>original)==head:
        return True  # Removing an entirely inert margin adds no new action.
    # Compare the exposed motion against the first/last second across the
    # seam, even when the two seam frames themselves look quite different.
    other_grid=_unpack(pic['_signature'],neighbor['n'])[other['lo']:other['hi'],:864]
    other_fps=float(neighbor['fps'])
    if head:
        other_grid=other_grid[::-1]
        visible=scan.grid[candidate:original+scan.frames(.20),:864][::-1]
    else:
        visible=scan.grid[max(0,original-scan.frames(.20)):candidate,:864]
    def sample(grid,fps):
        return grid[np.arange(0,min(len(grid),fps),fps/25).astype(int)].astype(np.int16)
    x,y=sample(visible,scan.fps),sample(other_grid,other_fps)
    if min(len(x),len(y))<4:
        return False
    # Four closely matching consecutive frames across two shots are risky
    # even if neither texture nor mean brightness is distinctive.
    for i in range(len(x)-3):
        offsets=np.flatnonzero(np.mean(np.abs(y[:-3]-x[i]),axis=1)<4)
        if any(np.mean(np.abs(y[j:j+4]-x[i:i+4]))<4 for j in offsets):
            return False
    return True


def _edge(run,scan,lines,other,head,original):
    """Traverse from the first/last word outwards, in native frames."""
    group=run['sub'][0 if head else -1]
    line=lines[group['line']-1]
    adjacent=(other['sub'][-1 if head else 0] if other and other.get('sub') else None)
    neighbor=lines[adjacent['line']-1] if adjacent else {}
    action=(line.get('action_before','') if head else
            line.get('action_after','')+neighbor.get('action_before',''))
    if (('protected_head' if head else 'protected_tail') in group or
            ('retained_head_s' if head else 'retained_tail_s') in run or
            (other and (not adjacent or adjacent['line']==group['line'] or not line.get('scene') or
                        neighbor.get('scene')!=line['scene'] or other.get('completed_action') or other.get('handoff')))
            or (line if head else neighbor).get('transition_before')
            or _HOLD.search(action+line.get('speaker','')+line.get('text',''))
            or run.get('completed_action') or run.get('handoff')):
        return original,'保护场次、动作交接或有意停连'
    if head:
        word=math.floor(group['a']*scan.fps+1e-7)
        limit=max(0,run.get('silent_start_floor',0),word-scan.frames(2.4),
                  max((c+scan.guard for c in scan.cuts if c<=word),default=0))
        indices=np.arange(word-1,limit-1,-1)
        size=word-original
    else:
        word=math.ceil(group['b']*scan.fps-1e-7)
        limit=min(scan.n,run.get('silent_end_ceiling',scan.n),word+scan.frames(2.4),
                  min((c-scan.guard for c in scan.cuts if c>=word),default=scan.n))
        indices=np.arange(word,limit)
        size=original-word
    if (size<3 or size>len(indices) or min(indices[0],indices[-1])<0 or
            max(indices[0],indices[-1])>=scan.n):
        return original,'切口贴字、跨镜或超出安全余量'
    pixels=scan.grid[indices,:864].astype(np.int16)
    local=np.count_nonzero(np.abs(np.diff(pixels,axis=0))>=6,axis=1)
    movement=np.r_[False,(local>=6)|(scan.motion[np.maximum(indices[1:],indices[:-1])]>.009)]
    peak,rms=scan.peak[indices],scan.rms[indices]
    valid=np.isfinite(peak)&np.isfinite(rms)
    audible=(peak>=min(-32.,scan.reference-14)) | (rms>=min(-43.,scan.reference-22))
    active=movement|audible|~valid
    # Preserve a continuous action or decay crossing this exact boundary.
    # A new onset after a quiet cut is not grounds to add a fresh beat.
    moving=(np.count_nonzero(movement[max(1,size-3):size])>=1
            and np.count_nonzero(movement[size:size+3])>=1)
    ringing=bool(audible[size-1] and size<len(indices) and audible[size])
    if moving or ringing:
        rest=scan.frames(.16)
        horizon=min(len(indices),size+scan.frames(.96))
        stop=next((n for n in range(size+rest+1,horizon+1) if not active[n-rest:n].any()),None)
        if stop is None or not valid[:stop].all():
            return original,'尚无稳定安静的动作落点'
        if moving:
            change=np.abs(pixels[stop-1]-pixels[max(0,size-4)])
            if np.count_nonzero(change>=16)<6 or np.count_nonzero(movement[size-2:stop])<3:
                return original,'细小抖动不足以证明连续动作'
        if ringing:
            # Do not pick up a second loud onset after the original tail.
            if np.max(rms[size:stop])>max(-18.,float(np.max(rms[size-2:size]))+6):
                return original,'相邻声音另起，沿用原切点'
        target=stop
        reason='动作跨越原切口，保留到姿态与同期声收住' if moving else '保全跨越原切口的换气或尾音'
    elif (other and not action and not _HOLD.search(neighbor.get('speaker','')+neighbor.get('text','')+
                                                    scan.row.get('visual',{}).get('note',''))
          and size>=scan.frames(1.12) and not active[scan.frames(.24):size].any()
          and np.max(np.ptp(pixels[scan.frames(.24):size],axis=0))<=9):
        target=scan.frames(.76)
        reason='同场接话间只有静止画面及底噪，留足换气和起落'
    else:
        return original,'保留原表演与口型'
    boundary=word-target if head else word+target
    lo,hi=sorted((boundary,original))
    if (scan.voice(min(word,lo),max(word,hi)) or scan.conflict(min(word,lo),max(word,hi))
            or not scan.quiet(max(0,boundary-2),min(scan.n,boundary+2))
            or any(lo-scan.guard<=c<=hi+scan.guard for c in scan.cuts)):
        return original,'邻近发声、源换镜或声画证据不足'
    try:
        if not _new_join(scan,boundary,other,head,original):
            return original,'相邻镜头可能重复、跳接或缺少核对依据'
    except (ValueError, TypeError, KeyError, zlib.error):
        return original,'相邻画面证据不可用，沿用原切点'
    return boundary,reason


def compare_handles(run,scan,lines,previous,following,legacy):
    """Measure against all three reference tiers. Existing special-case
    edits and mixed-rate dialogue protection retain final authority."""
    record=dict(source=scan.row['path'],source_fps=scan.fps,tiers=_tiers(run,scan),
                original_frames=[run['lo'],run['hi']],legacy_frames=list(legacy),
                proposed_frames=list(legacy),reasons=[])
    if (scan.reference is None or not math.isfinite(scan.reference) or scan.levels is None
            or scan.row.get('frame_clock_drift') or scan.row.get('local_dialogue_repairs')
            or run.get('short_alternate') or scan.row.get('untimed') or run.get('repair_lines')
            or not all(0<g['line']<=len(lines) for g in run['sub'])):
        record['reasons'].append('字音或动作资料不足，沿用原切点')
        return record
    for i,(other,original) in enumerate(zip((previous,following),legacy)):
        if original!=record['original_frames'][i]:
            record['reasons'].append('沿用已核实的原有专项剪点')
            continue
        boundary,reason=_edge(run,scan,lines,other,i==0,original)
        record['proposed_frames'][i]=boundary
        record['reasons'].append(reason)
    lo,hi=record['proposed_frames']
    if (hi-lo<scan.frames(.55) or lo/scan.fps>run['sub'][0]['a']+1e-6 or
            lo/scan.fps+frame_count(scan.row,hi-lo)/25<run['sub'][-1]['b']-1e-6):
        record['proposed_frames']=list(legacy)
        record['reasons'].append('按实际25帧时基不足以覆盖完整字音，保留原窗')
    return record


def confirm_handles(runs,i,scan,record):
    """The neighboring range may have been split or adjusted in the meantime."""
    proposal,legacy = record['proposed_frames'],record['legacy_frames']
    if [runs[i]['lo'],runs[i]['hi']]!=legacy:
        return False
    for head,index in ((True,i-1),(False,i+1)):
        side=0 if head else 1
        if proposal[side]==legacy[side] or not 0<=index<len(runs):
            continue
        try:
            if _new_join(scan,proposal[side],runs[index],head,legacy[side]):
                continue
        except (ValueError, TypeError, KeyError, zlib.error):
            pass
        record['reasons'].append('相邻剪点变更后无法确认动作连续，沿用原窗')
        return False
    runs[i].update(lo=proposal[0],hi=proposal[1])
    record.update(final_frames=proposal.copy(),applied=True)
    return True
