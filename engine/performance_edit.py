"""Choose complete, source-synchronous performances before timing any titles.

The script locates a beat, not an exact source frame. Use the decoded movement,
original sound and real cuts on both sides. All times below are source frames,
right end excluded. No decoded evidence means no speculative edit.
"""
import base64
import hashlib
import math
from pathlib import Path
import re
import zlib

import numpy as np

from picture_join import frame_count, hard_cuts, native_guard
from shot_continuity import _distances, _pair, _transitions, _unpack, join_evidence


# Stage directions are supporting evidence. No word alone causes a cut.
_ACTION = re.compile(r'起身|站|走|迈|跑|冲|离开|离去|出门|进门|上前|转身|推|拍|抓|拉|抬|递|取|拿|摔|倒|落|打|关|开|抱|甩|举|攥|握|扯|伸|敲|挥|翻|合上|放下|挡|指|掏|挪|碰|踢|坐|摇|蹲|搭|签')
_ESTABLISH = re.compile(r'回忆|闪回|梦境|转场|过渡|转到|切至|切回|回到|淡入|淡出|特写|全景|摇镜|推近|移焦')
_PAUSE = re.compile(r'沉默|沉吟|愣|静默|迟疑|停顿|停住|静止|屏息|怔|僵|犹豫|愕然|凝视|对视|相望|缓缓|慢慢|长叹|等待|欲言又止|定格|安静|泪|震惊|哽咽|回想|发呆')
# A production command has to account for the entire utterance. Short
# expressions such as asking for another item also occur in real dialogue.
_SLATE = re.compile(
    r'(?:(?:停|咔|卡)?这(?:一)?条(?:不要了?|作废)(?:重来|重新来|重新拍|重拍|再拍一条|再来一条)'
    r'|(?:停机|停拍|打板|拍摄中断)(?:重来|重新拍|重拍一条|再拍一条|重录一遍)'
    r'|(?:准备|全场安静)(?:打板|开始拍摄)|打板第?[零一二三四五六七八九十百两0-9]+[场镜条次遍]'
    r'|试音试音|试音一二三)')
_FILLER = re.compile(r'^[嗯啊哦唔诶哎呃]+$')
_DEPART = re.compile(r'离开|退场|走远|远去|离场|离去|出门|走出|出画|往.{0,6}(?:门|外|出口)|转身.{0,4}走|走吧|走走')
_REVEAL = re.compile(r'惊|猛然|忽然|突然|回头|出现|露出|亮起|浮现|发现|原来|悬念|揭开|特写|定格|留下|显出|看见|停下|传来')


def _volume(values):
    return 20 * np.log10(np.maximum(values, 1e-6))


def _read_levels(path, frames, fps):
    """Mono envelope on the native frame grid. Do not fill missing sound with silence."""
    import soundfile as sf
    peak = np.empty(frames, dtype=np.float32)
    rms = np.empty_like(peak)
    with sf.SoundFile(str(path)) as audio:
        rate = audio.samplerate
        if rate < fps or not len(audio):
            return None
        peak.fill(np.nan)
        rms.fill(np.nan)
        for start in range(0, frames, 1024):
            bounds = np.rint(np.arange(start, min(start + 1024, frames) + 1) * rate / fps).astype('int64')
            samples = audio.read(int(bounds[-1] - bounds[0]), dtype='float32', always_2d=True)
            if not len(samples):
                break
            samples = np.max(np.abs(samples), axis=1)
            offsets = np.minimum(bounds - bounds[0], len(samples))
            idx = offsets[:-1][offsets[:-1] < len(samples)]
            stop = start + len(idx)
            peak[start:stop] = _volume(np.maximum.reduceat(samples, idx))
            rms[start:stop] = _volume(np.sqrt(np.add.reduceat(samples ** 2, idx) / np.diff(offsets[:len(idx)+1])))
    return peak, rms


def _frame_features(job,row,grid):
    """Memoize measurements only. Every cut still uses the current script, words and shots."""
    from local_evidence import cache_path, cached_json, file_state, save
    n,fps = row['n'],float(row['fps'])
    wav = row.get('wav')
    path = None
    if job and job.get('evidence_cache') and wav:
        try:
            state = file_state(wav)
            with Path(wav).open('rb') as f:
                audio_hash = hashlib.file_digest(f,'sha256').hexdigest()
            identity = [n,str(row['fps']),hashlib.sha256(grid).hexdigest(),audio_hash]
            if file_state(wav) == state:
                path = cache_path(job,'performance-frames-v1',identity)
            item = cached_json(path)
            if isinstance(item,dict) and item.get('identity') == identity:
                raw = base64.b64decode(item['data'],validate=True)
                if len(raw) == 12*n and hashlib.sha256(raw).hexdigest() == item.get('sha256'):
                    motion,peak,rms = np.frombuffer(raw,dtype='<f4').reshape(3,n)
                    return motion.copy(),(peak,rms)
        except (OSError,ValueError,KeyError,TypeError):
            pass  # A missing or damaged optional cache is a fresh analysis.
    motion = _transitions(grid)['action']
    levels = _read_levels(wav,n,fps) if wav else None
    if path and levels is not None:
        try:
            if file_state(wav) == state:
                raw = np.asarray([motion,*levels],dtype='<f4').tobytes()
                save(path,dict(identity=identity,sha256=hashlib.sha256(raw).hexdigest(),
                               data=base64.b64encode(raw).decode('ascii')))
        except OSError:
            pass
    return motion,levels


class Evidence:
    """Bound measurements to the source used for the cut, never to a proxy filename."""
    def __init__(self, row, job=None):
        self.row = row
        self.fps = float(row['fps'])
        self.n = row['n']
        scan = row['picture_evidence']
        self.grid = _unpack(scan['_signature'], self.n)
        self.cuts = hard_cuts(row)
        self.motion,self.levels = _frame_features(job,row,self.grid)
        self.motion[self.cuts] = 0  # changing cameras is not action inside a shot
        self.guard = native_guard(row)
        self.voices = [(math.floor(a*self.fps+1e-6), math.ceil(b*self.fps-1e-6), c)
                       for c, a, b in row['units'] if b > a]
        self.reference = None
        if self.levels is not None:
            self.peak, self.rms = self.levels
            body = [self.rms[max(0,a):b] for a, b, _ in self.voices if b > a]
            if body:
                values = np.concatenate(body)
                values = values[np.isfinite(values)]
                if len(values):
                    self.reference = float(np.percentile(values, 75))

    def frames(self, seconds):
        return max(1, round(seconds*self.fps))

    def voice(self, lo, hi):
        return any(a < hi and b > lo for a, b, _ in self.voices)

    def conflict(self, lo, hi):
        return any(item.get('confidence', 0) >= .82 and item.get('kind') in
                   {'flash_frame','picture_backtrack','motion_jump'} and item['in_frame'] < hi and item['out_frame'] > lo
                   for item in self.row['picture_evidence'].get('anomalies', ()))

    def moved(self, lo, hi, *, strong=False):
        if hi - lo < 3:
            return False
        # Both sustained displacement and a brief local gesture can carry a beat.
        m = self.motion[lo+1:hi]
        change = _pair(self.grid[lo], self.grid[hi-1])['action']
        if strong:
            return bool((m > .021).sum() >= self.frames(.21) and change > .105)
        return bool((m > .008).sum() >= self.frames(.12) or (change >= .06 and m.max() >= .005))

    def sound(self, lo, hi, offset=22):
        if self.levels is None or hi <= lo:
            return False
        # A footstep can be very brief. A breath or laugh can be much softer
        # than dialogue. Compare to the actual voice on this take.
        ref = self.reference if self.reference is not None else -18.
        return bool(np.any(self.peak[lo:hi] > ref-offset+11) or np.any(self.rms[lo:hi] > ref-offset))

    def quiet(self, lo, hi):
        if hi <= lo:
            return False
        if self.levels is None:
            return not self.row.get('wav')
        base = self.reference if self.reference is not None else -20.
        return bool(np.all(self.peak[lo:hi] < min(-28,base-12))
                    and np.all(self.rms[lo:hi] < min(-42,base-21)))

    def rest(self, lo, hi):
        """Find a still, low-sound frame in a bounded interval, without assuming silence."""
        lo, hi = max(lo,1), min(hi,self.n-1)
        if hi < lo:
            return None
        cost = self.motion[lo:hi+1] * 1000
        if self.levels is not None:
            level = np.maximum(self.peak[lo-1:hi], self.peak[lo:hi+1])
            cost = cost + np.maximum(0, np.nan_to_num(level, nan=0.) + 42)
        return lo + int(np.argmin(cost))


def _scan(row, report, job=None):
    picture = row.get('picture_evidence') or {}
    if not picture.get('_signature') or picture.get('frame_count') != row.get('n'):
        return None
    try:
        return Evidence(row,job)
    except (OSError, ValueError, RuntimeError, ImportError, zlib.error) as exc:
        report['warnings'].append(f'{Path(row["path"]).name} 缺少可用的同期声画依据，沿用原切点。{exc}')
        return None


def _event(report, row, kind, before, after, why):
    report.setdefault('performance_choices', []).append(dict(
        source=row['path'], kind=kind, before=list(before), after=list(after), reason=why))


def action_preroll(row, prior, start, report):
    """Retain the visible wind-up when a silent-card selection starts on impact.

    The chosen angle can show only the reaction. Require a quiet start, rapid
    movement and a pair of transients straddling this exact native edit.
    """
    if (not row.get('wav') or row.get('units') or prior < 0
            or not .16 <= (start-prior)/row['fps'] <= 1.15):
        return start
    scan = _scan(row,report)
    if (scan is None or scan.levels is None or start not in scan.cuts
            or any(prior < c < start for c in scan.cuts) or start+scan.frames(.23) > scan.n
            or scan.conflict(prior,start+scan.frames(.23))):
        return start
    edge = scan.frames(.21)
    before = max(prior+1,start-edge)
    after = start+edge
    if edge < 2 or before >= start or not scan.quiet(prior,prior+scan.frames(.08)):
        return start
    if (np.max(scan.peak[before:start]) > -21 and np.max(scan.peak[start:after]) > -21
            and np.max(scan.motion[before:start]) > .07
            and np.max(scan.motion[start+1:after]) > .05
            and scan.moved(prior,start,strong=True)):
        return prior
    return start


def _same_excerpt(scan, other, lo, hi, other_cuts=()):
    """Confirm a repeated moving passage at consecutive frames, not just a similar setting."""
    if len(other) < hi-lo or hi-lo < scan.frames(.55):
        return False
    # Reject a shared static background, even with tiny differences from re-encoding.
    if not scan.moved(lo,hi):
        return False
    step = max(1,(hi-lo)//18)
    first = scan.grid[lo].astype('int16')
    # Many real takes open on a long held pose. The first eight similar
    # frames need not include the offset at which the action actually matches.
    sample = scan.grid[lo:hi:step]
    probe = step * int(np.argmax(np.abs(sample[:,::8].astype('int16')-first[::8]).sum(axis=1)))
    reference = scan.grid[lo+probe,::8].astype('int16')
    cuts = [c-lo for c in scan.cuts if lo<c<hi]
    for base in range(0,len(other)-(hi-lo)+1,512):
        ix = other[base:min(len(other)-(hi-lo)+1,base+512)]
        dist = np.mean(np.abs(ix[:,::8].astype('int16') - first[::8]),axis=1)
        possible = np.flatnonzero(dist < 3.0)
        if not len(possible):
            continue
        # Apply the existing full-frame rejection bound at a distinctive
        # second frame first. This only rejects impossible offsets.
        delta = other[base+possible+probe,::8].astype('int16')-reference
        for pos in possible[np.max(np.abs(delta),axis=1)<=32]:
            start = base + int(pos)
            if cuts != [c-start for c in other_cuts if start<c<start+hi-lo]:
                continue
            if np.array_equal(scan.grid[lo:hi],other[start:start+hi-lo]):
                return True
            match = _distances(sample, other[start:start+hi-lo:step])
            if np.max(match['action']) >= .024 or np.mean(match['composition']) >= .005:
                continue
            # Sampling only shortlists offsets. One unique prop, reaction or
            # cut between samples disqualifies the whole duplicate claim.
            for offset in range(0,hi-lo,128):
                n = min(128,hi-lo-offset)
                a = scan.grid[lo+offset:lo+offset+n]
                b = other[start+offset:start+offset+n]
                if np.max(np.abs(a.astype('int16')-b)) > 32:
                    break
                full = _distances(a,b)
                if np.max(full['action']) >= .024 or np.max(full['composition']) >= .009:
                    break
            else:
                return True
    return False


def reject_unused(row, runs, report):
    """Do not automatically splice leaders, unrelated takes or cloned inserts by filename."""
    anchor=row.get('action_placement')
    if anchor and not anchor.get('source_frames'):
        return False
    if row.get('unused_reason') and not anchor:
        why = row['unused_reason']
    else:
        heard = ''.join(x[0] for x in row['units'])
        if not runs or (heard and (row.get('score', 1) >= .3 or not _SLATE.fullmatch(heard))):
            # Spoken cards can be rejected here only for an explicit slate.
            # Ordinary unaligned speech needs neither a new scan nor a trim.
            return False
        scan = _scan(row, report)
        if scan is None:
            return False
        speech = sum(b-a for a,b,_ in scan.voices)/scan.fps
        why = None
        lo,hi=anchor['source_frames'] if anchor else (0,scan.n)
        if not heard and scan.quiet(lo,hi):
            y = scan.grid[:, :36*24]
            if not anchor and np.max(np.ptp(y, axis=1)) < 8 and np.ptp(y) < 12:
                why = '没有对白或有效声音，逐帧均为空白底色'
            for run in runs:
                other = run['row']
                pic = other.get('picture_evidence') or {}
                if (why or other is row or other['fps'] != row['fps'] or 'lo' not in run or 'hi' not in run
                        or not pic.get('_signature')):
                    continue
                # Only committed intervals count. The gap between two
                # lines may disappear when another card splits the take.
                first,last=run['lo'],run['hi']
                other_anchor=other.get('action_placement')
                if anchor and other_anchor and anchor['line']==other_anchor['line']:
                    a,b=other_anchor['source_frames']
                    first,last=max(first,a),min(last,b)
                elif not run['sub'] or (anchor and not any(g['line']==anchor['line'] for g in run['sub'])):
                    continue
                if last-first < hi-lo:
                    continue
                frames = _unpack(pic['_signature'],other['n'])[first:last]
                if _same_excerpt(scan,frames,lo,hi,[c-first for c in hard_cuts(other)]):
                    why = '同一连续动作已逐帧出现在所选表演内'
        elif heard and speech > .35:
            why = '无匹配对白，原声为场记或明确的废拍指令'
        if not why:
            return False
    if anchor:
        report['action_placements']=[item for item in report.get('action_placements',[]) if item['path']!=row['path']]
    _event(report,row,'exclude',(0,row['n']),(),why)
    report['warnings'].append(f'{Path(row["path"]).name} 已排除。{why}')
    return True


def remove_covered_actions(runs,report):
    """Compare against surviving dialogue and previously accepted inserts, never pending ones."""
    kept=[r for r in runs if r['sub']]
    result=[]
    for run in runs:
        row=run['row']
        if not run['sub'] and not row['units']:
            if reject_unused(row,kept,report):
                continue
            kept.append(run)
        result.append(run)
    return result


def redundant_line(extra, left, right):
    """A complete off-script line is evidence of speech, not by itself evidence of a retake."""
    text = ''.join(unit[0] for unit in extra)
    if _SLATE.fullmatch(text):
        return True
    return len(text) >= 4 and (text in left or text in right)


def _weak_pickup(scan, lo, hi, groups, before):
    """Distinguish stray edge bleed from a real reply, exclamation or an effect."""
    if scan.reference is None:
        return None
    extra = [(a,b,c) for a,b,c in scan.voices if a >= lo and b <= hi]
    if not extra:
        return None
    a,b = extra[0][0],extra[-1][1]
    text = ''.join(c for _,_,c in extra)
    if (a < 0 or b > scan.n or not np.all(scan.rms[a:b] < min(-35,scan.reference-20))
            or not np.all(scan.peak[a:b] < min(-26,scan.reference-14))):
        return None
    if before and len(text) >= 4 and a <= scan.frames(.16) and b <= lo+scan.frames(1.7):
        context = ''.join(g['text'] for g in groups[:3])
        if hi-b >= scan.frames(.22) and all(text[j:j+2] not in context for j in range(len(text)-1)):
            return b
    if (not before and _FILLER.fullmatch(text) and b-a <= scan.frames(.13)
            and hi-b <= scan.frames(.2) and a-lo > scan.frames(2.5)):
        return a
    return None


def _match_approach(previous,scan,target,old):
    """Enter after a visible reset if the pose converges toward the previous shot."""
    pic = previous['row'].get('picture_evidence') or {}
    if old-target < scan.frames(.9) or not pic.get('_signature') or not scan.quiet(target,old):
        return target
    frame = _unpack(pic['_signature'],previous['row']['n'])[previous['hi']-1]
    frames = scan.grid[target:old]
    diff = _distances(np.broadcast_to(frame,frames.shape),frames)
    distance = diff['action']
    if (distance[0] < .12 or distance[-1] > .8*distance[0]
            or diff['composition'][-1] >= .94*diff['composition'][0]):
        return target
    # Match on the approach, not on the hand already touching the target.
    for i,d in enumerate(distance):
        if (d <= .82*distance[0] and old-target-i >= scan.frames(.45)
                and scan.motion[target+i] > .012):
            return target+i
    return target


def _entry(run, previous, scan, lines):
    subs = run['sub']
    first = subs[0]
    row = scan.row
    line = lines[first['line']-1]
    action = line.get('action_before', '')
    prev = previous['sub'][-1] if previous and previous['sub'] else None
    same_turn = prev and prev['line'] == first['line']
    new_scene = not previous or (prev and lines[prev['line']-1].get('scene') != line.get('scene'))
    establishing = new_scene or line.get('transition_before') or _ESTABLISH.search(action)
    floor = run.get('silent_start_floor', 0)
    start = math.floor(first['a']*scan.fps+1e-6)
    lo = run['lo']
    if start <= floor or 'repair_lines' in run or run.get('short_alternate'):
        return lo, None
    lead = _weak_pickup(scan,lo,start,subs,True)
    if (lead is not None and not establishing and previous and previous.get('completed_action')
            and 'protected_head' not in first):
        # Leave the inhale. Never eat into the selected syllable.
        return lead, '前一镜已完成衔接动作，避开远弱于主体且与台词脱节的起始串音'
    if scan.voice(floor,start):
        return lo, None
    cuts = [c for c in scan.cuts if floor < c < start]
    if (previous and previous.get('handoff') and cuts and cuts[-1] < lo
            and 'protected_head' not in first and not _PAUSE.search(action)):
        # We have already seen the hand-off and its close-up reaction.
        # Resume on the settled reverse shot rather than repeating the lead.
        match = start-scan.frames(.8)
        if (match > lo and not scan.moved(lo,match) and not scan.sound(lo,match,16)
                and not scan.conflict(lo,match)):
            return match,'同一道具交接已在上镜完成，接到接收方动作后的稳定反打'
    if (same_turn and action and len(cuts) == 1 and floor < cuts[0] <= lo
            and scan.frames(.4) <= cuts[0]-floor <= scan.frames(1.1)
            and start-cuts[0] <= scan.frames(.68) and scan.sound(cuts[0],start)
            and not scan.conflict(floor,lo)):
        join = join_evidence(previous['row'].get('picture_evidence'),previous['hi'],
                             row['picture_evidence'],floor)
        if join and join['kind'] == 'natural_cut' and not join['same_framing']:
            return floor,'同一人跨素材续句，用原片完整短插镜连接两侧口型'
    if (not action and not establishing and not cuts and start-lo > scan.frames(.9)
            and not _PAUSE.search(line.get('speaker',''))):
        # Keep the expression change and the breath, remove only an inert prefix.
        latest = start-scan.frames(.54)
        if latest > lo and not scan.moved(lo,latest) and not scan.sound(lo,latest,18):
            rest = scan.rest(max(lo, latest-scan.frames(.22)), latest)
            if rest is not None:
                return rest,'同场接话前无动作、无台词的等待，保留换气和起口'
    if same_turn or not action or lo <= floor:
        return lo, None
    # An introductory move can begin before a fixed head allowance, even in
    # a flashback which the parser has assigned to the preceding spoken line.
    if (establishing and start-floor <= scan.frames(8) and not scan.conflict(floor,lo)
            and (scan.moved(floor,lo) or scan.sound(floor,lo))):
        return floor, '场景建立或转场从原动作开始，保留运镜和原声'
    if not (_ACTION.search(action) or _PAUSE.search(action)):
        return lo, None
    # If the previous take already completed this beat, don't replay its
    # preparation from another camera. Allow a small visible intake of breath.
    if previous and previous.get('completed_action'):
        if lo > start-scan.frames(.48) and not cuts:
            return max(floor,start-scan.frames(.48)), '上镜动作已收住，留下一镜说话前的准备'
        return lo, None
    prior = max((c for c in cuts if c <= lo),default=floor)
    # A real insert (hands, object, glance) immediately before the first
    # speaking shot can establish the response, unlike a few-frame fragment.
    if (prior > floor and start-prior < scan.frames(.68) and scan.frames(.42) <= prior-floor <= scan.frames(1.1)
            and scan.moved(floor,prior) and scan.sound(prior,start)):
        prior = floor
    target = prior + (scan.guard if prior > floor else 0)
    if target >= lo or scan.conflict(target,lo):
        return lo, None
    # Enter on the native shot, not in the middle of a reach, rack focus or
    # shoulder tap. For a long approach take the last distinct footfall.
    if start-target <= scan.frames(3.8):
        moving = scan.moved(target,min(start,lo+scan.frames(.35)))
        has_sound = scan.sound(target,start)
        if (moving and (has_sound or any(lo < c <= start for c in cuts))
                or prior < lo and prior in cuts and scan.moved(prior,lo,strong=True)):
            if lo-target > scan.frames(1.1):
                active = np.flatnonzero(scan.motion[target+1:lo] > .011)
                if (len(active) and active[0] > scan.frames(.72)
                        and not scan.sound(target,target+int(active[0])-scan.frames(.2),14)):
                    target += int(active[0])-scan.frames(.12)
            if (prev and prior in cuts and not new_scene
                    and lines[prev['line']-1].get('speaker','').split('（')[0] == line.get('speaker','').split('（')[0]):
                match = _match_approach(previous,scan,target,lo)
                if match > target:
                    return match, '同一角色换机位后姿态回退，在靠近上镜姿态的运动中接入'
            return target, '接话前有连续动作或原声落点，从动作起势进入'
    if start-target > scan.frames(3.8) and scan.levels is not None:
        begin = max(target, start-scan.frames(4.25))
        attacks = np.flatnonzero(scan.peak[begin:lo] > (scan.reference or -18)-8)
        if len(attacks):
            last = begin+int(attacks[-1])
            if (lo-last > scan.frames(.55) and scan.moved(last,lo)
                    and not scan.conflict(last,lo)):
                cut = next((c for c in cuts if lo < c < start),None)
                if (cut and cut-last > scan.frames(2.65) and scan.quiet(last+scan.frames(.2),cut)
                        and np.percentile(scan.motion[last+scan.frames(.25):cut],85) < .012):
                    return max(begin,cut-scan.frames(1.95)),'接近后长时间站定，从环视和起手准备进入'
                return max(begin,last-scan.frames(.14)), '长距离接近从最后一组有声动作进入'
    return lo, None


def _interrupted_hit(scan, end, hi, following):
    """Avoid cutting a *new* unresolved bass hit in half just before a spoken reply.

    A hit that decays normally, belongs to an on-screen movement, or is under
    speech must remain. This only changes the source boundary in actual silence.
    """
    if (not following or not following['sub'] or scan.reference is None
            or not scan.frames(.30) <= scan.n-end <= scan.frames(1.3)
            or following['sub'][0]['a']-following['lo']/float(following['row']['fps']) > .32
            or scan.voice(end,scan.n) or scan.moved(end,scan.n)
            or any(end <= cut < scan.n for cut in scan.cuts)):
        return None
    last = scan.n-scan.frames(.18)
    if np.median(scan.rms[last:]) < scan.reference-10:
        return None
    # Require an attack separated from the last syllable by real room tone,
    # plus enough padding after the protected word even after rate conform.
    gap = max(2,scan.frames(.08))
    for attack in range(end+gap,min(hi+1,scan.n-scan.frames(.25))):
        if (not scan.quiet(attack-gap,attack) or scan.peak[attack] < scan.reference-6
                or not np.all(scan.rms[attack:last] > scan.reference-21)):
            continue
        stop = attack-min(1,scan.guard)
        if stop/scan.fps < (end-1)/scan.fps+.07:
            continue
        import soundfile as sf
        with sf.SoundFile(str(scan.row['wav'])) as audio:
            start = round(attack*audio.samplerate/scan.fps)
            audio.seek(start)
            pcm = audio.read(round((scan.n-attack)*audio.samplerate/scan.fps),always_2d=True)
            rate = audio.samplerate
        if len(pcm) < rate*.2:
            continue
        wave = pcm[:,np.argmax(np.mean(pcm**2,axis=0))]
        power = np.abs(np.fft.rfft(wave*np.hanning(len(wave))))**2
        bass = np.sum(power[1:round(160*len(wave)/rate)])
        if bass > .82*np.sum(power):
            return stop
    return None


def _ringing(scan, frame):
    """At episode end there is no following clip to receive a crossfade."""
    if scan.levels is None:
        return bool(scan.row.get('wav'))
    # Include the actual 25 fps conform margin and one source frame beyond
    # the edit. The ASR voice reference may itself be silent on this card.
    lo=max(0,frame-math.ceil(scan.fps/25)-1)
    hi=min(scan.n,frame+1)
    return not (np.all(scan.peak[lo:hi] <= -26.) and np.all(scan.rms[lo:hi] <= -36.))


def _receding_exit(scan, end, cut, lines, line):
    """An episode freeze should not land on an incidental vacated background."""
    if (scan.n-cut < max(10,scan.frames(2.4)) or cut-end > scan.frames(1.25)
            or len([f for f in scan.cuts if f >= cut]) != 1 or scan.voice(cut,scan.n)):
        return False
    final = lines[line-1]
    context = ''.join(item.get('action_before','')+item.get('text','')
                      for item in lines[max(0,line-4):line] if item.get('scene') == final.get('scene'))
    if (not _DEPART.search(context) or _REVEAL.search(context) or final.get('action_after')
            or _PAUSE.search(context)):
        return False
    # Require movement to leave the centre and diminish across the shot.
    # This keeps a reveal, a new arrival and a held reaction intact.
    y = scan.grid[cut:,:864].reshape(-1,36,24)
    changes=[]
    for span in np.array_split(y,5):
        delta = np.abs(span[-1].astype('int16')-span[0])
        changes.append(float(np.mean(delta[:,5:19] > 15)))
    return (max(changes[:2]) > .25 and changes[-1] < .13
            and changes[-1] < .4*changes[2] and changes[3] < max(changes[:2]))


def _partial_return(run, scan, entered, after, current):
    """A time-limited action handle can just catch a return to the establishing shot."""
    if (len(entered)<3 or scan.levels is None or scan.row.get('frame_clock_drift')
            or scan.row.get('visual',{}).get('end')!='tight'):
        return None
    hi,lo=run['hi'],run['lo']
    first,second,cut=entered[-3:]
    action=current.get('action_after','')
    if (not action or _ESTABLISH.search(action) or _PAUSE.search(action)
            or re.search(r'道具|亮起|闪过|忽然|突然|出现|发现|一声|响起|揭开|包袱|停下|回头|特写|定格',action)
            or min(second-first,cut-second)<scan.frames(.72)
            or hi-cut>scan.frames(.40) or after-hi<scan.frames(.60)
            or not scan.moved(first,second) or not scan.moved(second,cut)
            or scan.moved(cut,hi) or scan.voice(cut-1,hi) or scan.conflict(cut-1,hi)):
        return None
    # Inspect the actual audible part. A fractional source frame at the end
    # may already be outside the duration written on the 25 fps timeline.
    audible_end=lo/scan.fps+frame_count(scan.row,hi-lo)/25
    if audible_end<=cut/scan.fps or _ringing(scan,cut):
        return None
    try:
        import soundfile as sf
        with sf.SoundFile(str(scan.row['wav'])) as stream:
            start=round((cut-1)/scan.fps*stream.samplerate)
            size=round(audible_end*stream.samplerate)-start
            stream.seek(start)
            excerpt=stream.read(size,dtype='float32')
        if (len(excerpt)!=size or _volume(np.max(np.abs(excerpt)))>=-29
                or not np.all(scan.rms[cut-1:hi]<-40)):
            return None
    except (OSError,ValueError,RuntimeError):
        return None
    # It has to return to the established composition for the entire fragment.
    # A quiet new close-up (including a very short insert) does not qualify.
    opening=next((c for c in scan.cuts if c>lo),None)
    if opening is None or opening-lo<scan.frames(.70) or opening>=first:
        return None
    for ref in (lo+(opening-lo)//2,opening-1):
        comparisons=(_pair(scan.grid[ref],frame) for frame in scan.grid[cut:hi])
        if all(item['composition'] < .045 and item['chroma']<.02 and item['spread']<=.25
               for item in comparisons):
            return cut
    return None


def _exit(run, following, scan, lines):
    last = run['sub'][-1]
    hi = run['hi']
    end = math.ceil(last['b']*scan.fps-1e-6)
    limit = run.get('silent_end_ceiling',scan.n)
    if limit <= end or 'repair_lines' in run or run.get('short_alternate'):
        return hi, None
    current = lines[last['line']-1]
    nxt = following['sub'][0] if following and following['sub'] else None
    next_line = lines[nxt['line']-1] if nxt else {}
    same_turn = nxt and nxt['line'] == last['line']
    new_scene = nxt and next_line.get('scene') != current.get('scene')
    action = next_line.get('action_before','') if nxt and not (same_turn or new_scene) else ''
    tail_cuts = [c for c in scan.cuts if end < c < limit]
    entered = [c for c in tail_cuts if c < hi]
    after = next((c for c in tail_cuts if c >= hi),limit)
    guard = min(scan.guard,1)  # a conform may add one native frame to a clip
    if 'protected_tail' in last:
        if new_scene and abs(last['protected_tail']-hi/scan.fps)<=1/scan.fps:
            stop=_partial_return(run,scan,entered,after,current)
            if stop is not None:
                return stop,'换场前动作已完整，定长余量只带入开场机位的无声残镜，收在原片换镜处'
        return hi,None
    if (following is None and tail_cuts and limit == scan.n and
            _receding_exit(scan,end,tail_cuts[0],lines,last['line'])):
        # The ending is conformed only once. Keep one spare frame before
        # the wide shot and give the close-up its last settled reaction.
        stop = tail_cuts[0]-guard
        if stop/scan.fps >= last['b']+.08 and not scan.voice(stop,scan.n):
            if _ringing(scan,stop):
                # An impact can start before the angle changes. Use the
                # existing clean handle, or finish the sound on the wide
                # angle while the subject is still visible. Never shave it.
                first=tail_cuts[0]+scan.frames(.56)
                last_safe=min(limit,tail_cuts[0]+scan.frames(1.55))
                if first<=hi<=last_safe and not _ringing(scan,hi):
                    return hi,None
                for boundary in range(first,last_safe+1):
                    if not _ringing(scan,boundary) and not scan.conflict(stop,boundary):
                        return boundary,'离场换镜处仍有同期声，保留完整落声后收住'
                return hi,None
            return stop,'收在末句回应和离场起势，避免在人物已走出画后的空背景定格'
    if limit == scan.n and not same_turn:
        stop = _interrupted_hit(scan,end,hi,following)
        if stop is not None and stop/scan.fps >= last['b']+.07:
            return stop,'下一镜立即接话，原片末端另起的低频重击没有衰减余量，在末字后重击前的静音帧收住'
    # Do this before extending a shot. A source can cut to the listener
    # two frames before the end of a split utterance.
    if entered and hi-entered[-1] < scan.frames(.36):
        boundary = entered[-1]-guard
        if (not same_turn and action and _ACTION.search(action) and limit-entered[-1] <= scan.frames(2.8)
                and not scan.voice(hi,limit) and not scan.conflict(hi,limit)
                and scan.moved(entered[-1],after,strong=True) and scan.sound(hi,after,16)):
            run['completed_action'] = True
            return limit,'末尾仅剩几帧但原片有连续动作及声音，保全镜与反打'
        if (boundary >= end+scan.frames(.06) and not scan.voice(boundary,hi)
                and (same_turn or not action or not scan.moved(entered[-1],min(limit,entered[-1]+scan.frames(.5))))):
            return boundary, '贴合原片换镜，消除接话处的几帧残镜'
    if same_turn:
        return hi,None
    pickup = _weak_pickup(scan,end,hi,run['sub'],False)
    if (pickup and len(entered) >= 2 and _ACTION.search(action)
            and pickup-entered[-1] >= scan.frames(1.7) and not _PAUSE.search(action)
            and not scan.voice(entered[-1],pickup)):
        # Multiple distinct prop shots: keep the reveal and its sound. A
        # terminal low-energy ASR blip need not keep a second display/hold.
        start = entered[-1]
        peaks = np.flatnonzero(scan.peak[start:pickup] > (scan.reference or -18)-8)
        if len(peaks):
            hit = start+int(peaks[-1])
            lo = max(start+scan.frames(.95),hit+scan.frames(.16))
            stop = scan.rest(lo,min(lo+scan.frames(.35),pickup-scan.frames(.38)))
            if (stop is not None and scan.moved(start,hit,strong=True)
                    and scan.quiet(stop,pickup) and scan.motion[stop] < .015):
                return stop, '保留道具展示和最后一次原声落点，收掉重复展示及极弱尾部误识别'
    if limit <= hi or scan.voice(hi,after):
        return hi,None
    at_end = following is None
    # A new scene needs a finished reaction. Conversely, when the current
    # shot is already moving into a subsequent line, don't add a fresh
    # unsolicited establishing shot just because it is present in the file.
    if (after < limit and after-hi <= scan.frames(.82) and not scan.voice(hi,limit)
            and not scan.conflict(hi,limit)):
        ahead = min(limit,after+scan.frames(1.1))
        motion_out = scan.moved(max(end,after-scan.frames(.65)),after,strong=True)
        motion_in = scan.moved(after,ahead,strong=True)
        heard = scan.sound(after,limit,18)
        carries = (motion_out or (after-end < scan.frames(.28)
                   and np.median(scan.motion[max(0,after-scan.frames(.2)):after]) > .02))
        if (at_end and limit-end <= scan.frames(5.4) and carries and motion_in and heard
                and np.percentile(scan.motion[after:ahead],75) > .045):
            return limit,'动作跨过最后一个原生镜头，保留动作结果和同期声'
        if (new_scene and after-end <= scan.frames(.95) and limit-after <= scan.frames(4)
                and scan.moved(after,limit) and heard):
            if scan.levels is not None and limit-after >= scan.frames(1.25):
                # A second onset cut off by EOF is not part of the preceding
                # completed laugh. End at its quiet trough before changing scene.
                a,b = limit-scan.frames(.4),limit-scan.frames(.08)
                stop = scan.rest(a,b)
                if (stop and scan.quiet(stop-1,stop+1) and scan.sound(after,a,18)
                        and np.max(scan.peak[stop:limit]) > (scan.reference or -18)-8
                        and np.max(scan.motion[stop:limit]) > .012):
                    return stop,'保留完整回应，在下一次动作刚起就断的残声前收住'
            return limit,'转场前的独立反应有表情动作和原声回应'
        if (action and _ACTION.search(action) and nxt['a'] < .85 and not motion_out
                and motion_in and heard and limit-after <= scan.frames(3.1)):
            run['completed_action'] = True
            return limit,'下一句接近起声，前一条的末镜给出了行动起因和有声转折'
    target = after-guard if after < limit else limit
    if target <= hi or scan.conflict(hi,target):
        return hi,None
    moving = scan.moved(max(end,hi-scan.frames(.1)),target)
    audible = scan.sound(hi,target,18)
    if at_end and target-hi <= scan.frames(1.25) and (moving or audible):
        return target,'最后一句后的动作、神态或原声尚未收束，保留到自然结束'
    if target-hi <= scan.frames(.65) and after == limit and audible:
        return target,'同期声音仍有明显尾音，保留落点'
    if (after==limit and entered and target-hi <= scan.frames(1.25)
            and scan.frames(.4) <= hi-entered[-1] <= scan.frames(1.1)
            and not scan.moved(entered[-1],target) and audible
            and re.search('接过|接下|拿到|递给|交给|交到|交还',action)
            and any(last['text'][i:i+3] in action for i in range(len(last['text'])-2))):
        # The spoken object is explicitly received in the next stage
        # direction. Keep its one reaction through the end of the sound.
        run['handoff'] = True
        return target,'台词所指实物已交接，保留一次完整回应和镜头内的原声收束'
    if action and _ACTION.search(action) and target-hi <= scan.frames(2.55):
        # Speech can straddle an embedded cut. Complete the new reaction
        # rather than leaving only its first frames or a half-closed prop.
        began = max((c for c in scan.cuts if c < hi),default=0)
        if (hi-began <= scan.frames(1.05) and moving and audible
                and abs(began-end) <= scan.frames(.7)):
            run['completed_action'] = True
            return target,'台词跨到动作镜头，延至动作声及表情结束'
    return hi,None


def _repair_lead(run, previous, following, scan, report):
    """Restore the entire demonstrated lead of a replacement line, not an arbitrary final slice."""
    if not previous or not following or not following.get('repair_lines'):
        return
    record = next((p for p in report.get('retained_repair_actions', ())
                   if p['source'] == scan.row['path'] and p['source_frames'] == [run['lo'],run['hi']]),None)
    if not record or not _ACTION.search(record['action']):
        return
    lo,hi = run['lo'],run['hi']
    start = max((b for a,b,_ in scan.voices if a < lo),default=0)
    if (start >= lo or hi-start > scan.frames(8) or scan.voice(start,hi)
            or scan.conflict(start,lo) or not scan.moved(start,lo) or not scan.sound(start,lo)):
        return
    # If preceding dialogue exists in the donor, require an actual shot start
    # after it, not a cut directly on its release.
    if start:
        boundary = next((c for c in scan.cuts if start < c < lo),None)
        if boundary is None:
            return
        start = boundary+scan.guard
    if start >= lo:
        return
    join = join_evidence(previous['row'].get('picture_evidence'),previous['hi'],
                         scan.row['picture_evidence'],start)
    if not join or join['kind'] != 'natural_cut' or join['same_framing']:
        return
    run['lo'] = start
    record['source_frames'] = [start,hi]
    record['joins'][0] = join
    _event(report,scan.row,'repair_lead',(lo,hi),(start,hi),'保留替换对白前连续可见的动作链和同期声')


def _restart_join(scan, left, right, a, b, cuts):
    """A restart can contain a low-level recording pickup at an embedded angle change.

    Retain the scripted false start and the new onset. Require a separate,
    sustained noise floor on the second angle with a return to room tone.
    """
    if (len(cuts) != 1 or scan.reference is None or len(left['text']) < 2
            or not right['text'].startswith(left['text']) or len(left['text']) >= len(right['text'])):
        return None
    cut = cuts[0]
    room = scan.frames(.09)
    if (cut-a < scan.frames(.18) or not scan.frames(.36) <= b-cut <= scan.frames(.95)
            or b <= cut + room + 1 or b >= scan.n):
        return None
    bed = scan.rms[cut:b-room]
    quiet_in = scan.rms[cut-room:cut]
    quiet_out = scan.rms[b-1:b+1]
    if (not np.all(np.isfinite(bed)) or not np.all(scan.peak[cut:b] < min(-26.,scan.reference-14))
            or not np.all(bed < scan.reference-21)
            or np.median(bed) < max(np.mean(quiet_in),np.mean(quiet_out))+4
            or np.max(scan.motion[cut:b]) > .065):
        return None
    return cut-min(1,scan.guard), b, '原声重复起句，两次起声均保留，中间换机位夹入低电平底噪'


def _chorus_entry(scan, cut, a, b):
    """Enter a group reaction as the silent wait gives way to the first movement.

    Keep the group inhale, the first audible call, and synchronous applause.
    Never slide sound relative to picture to compensate for source lip sync.
    """
    if (scan.reference is None or cut-a < scan.frames(.18)
            or not scan.frames(1.3) <= b-cut <= scan.frames(3.5)
            or scan.voice(cut-1,b) or scan.conflict(cut,b) or b >= scan.n or b-cut < 5):
        return
    grid = scan.grid[cut+1:b]
    changes = _distances(np.broadcast_to(grid[0],grid.shape),grid)['action']
    onset = np.flatnonzero(changes > .016)
    if not len(onset) or changes[-1] < .065:
        return
    start = cut+1+int(onset[0])
    if (not scan.frames(.45) <= b-start <= scan.frames(1.05) or start-cut < max(2,scan.frames(.68))
            or not scan.quiet(cut-1,start+1) or np.max(scan.motion[cut+1:start]) > .009
            or not scan.sound(b,min(scan.n,b+scan.frames(.25)),10)):
        return
    return cut-min(1,scan.guard),start,'集体回应从表情变化起势接入，保留吸气、第一声和后续同步动作'


def _reaction_entry(scan, cuts, a, b):
    """Shorten only a static pre-roll at the *start* of a long reaction.

    The reaction itself, any change of expression and its full sound remain
    continuous. Moving the cut is preferable to jumping inside a face.
    """
    for cut,stop in zip(cuts,cuts[1:]):
        if stop-cut < scan.frames(4) or cut-a < scan.frames(.24):
            continue
        end = min(stop,cut+scan.frames(2.6))
        grid = scan.grid[cut+1:end]
        movement = _distances(np.broadcast_to(grid[0],grid.shape),grid)['action']
        begins = np.flatnonzero(movement > .016)
        if not len(begins):
            continue
        onset = cut+1+int(begins[0])
        if (onset-cut < scan.frames(1.6) or not scan.moved(onset,stop)
                or np.max(scan.motion[cut+1:onset]) > .008):
            continue
        start = scan.rest(onset-scan.frames(1),onset-scan.frames(.68))
        if (start and scan.quiet(cut-1,start+1) and not scan.voice(cut-1,onset)
                and not scan.conflict(cut,start)):
            return cut-min(1,scan.guard),start,'收短反应镜头开头的静候，保留表情变化前的停顿和后续动作'


def _defocused_entry(scan, cut, b):
    """Verify a blurred, silent travel into a detailed close-up before a reply."""
    if (not scan.frames(1.25) <= b-cut <= scan.frames(2.6) or cut < scan.frames(.5)
            or b+scan.frames(.15) >= scan.n or scan.voice(cut-1,b)
            or scan.conflict(cut,b) or not scan.quiet(cut,cut+scan.frames(.55))):
        return
    # The second spatial derivative is measured in the same luma grid at
    # both ends. Require a real focus recovery while the camera is moving.
    y = scan.grid[cut-scan.frames(.5):b+scan.frames(.15),:864].astype('float32').reshape(-1,36,24)
    detail = np.std(np.diff(y,n=2,axis=1),axis=(1,2))+np.std(np.diff(y,n=2,axis=2),axis=(1,2))
    half = scan.frames(.5)
    low = np.median(detail[half:half*2])
    if (low <= 0 or low > .67*np.median(detail[:half]) or low > .81*np.median(detail[-half:])
            or np.median(scan.motion[cut+1:b]) < .025):
        return
    last = b-scan.frames(.46)
    if scan.levels is not None:
        # Stop before a breath, even if the image would look sharper later.
        attacks = np.flatnonzero(scan.peak[cut:last] > -30)
        if len(attacks):
            last = cut+int(attacks[0])-scan.frames(.08)
    if last-cut >= scan.frames(.57) and scan.quiet(cut,last):
        return cut-min(1,scan.guard),last,'略过换镜后无声、失焦的移动，保留回焦、呼吸与起口'


def _inside(scan, left, right, lines):
    a = math.ceil(left['b']*scan.fps-1e-6)
    b = math.floor(right['a']*scan.fps+1e-6)
    if (b-a < scan.frames(.68) or not 0 < a < b <= scan.n
            or left['line'] > right['line'] or right['line']-left['line'] > 1):
        return
    before, after = lines[left['line']-1], lines[right['line']-1]
    action = after.get('action_before','') if left['line'] != right['line'] else ''
    if (before.get('scene') != after.get('scene') or action or after.get('transition_before')
            or (left['line'] != right['line'] and before.get('action_after'))
            or _PAUSE.search(before.get('speaker','')+after.get('speaker',''))):
        return
    cuts = [c for c in scan.cuts if a < c < b]
    if cuts:
        if len(cuts)==1 and right['line'] == left['line']+1:
            from dialogue_selection import collective_reply
            if collective_reply(after,right['text']):
                entry = _chorus_entry(scan,cuts[0],a,b)
                if entry:
                    return entry
        if b-a >= scan.frames(5):
            bridge = _reaction_entry(scan,cuts,a,b) or _defocused_entry(scan,cuts[-1],b)
            if bridge:
                return bridge
        if scan.voice(a,b):
            return
        if before.get('speaker','').split('（')[0] == after.get('speaker','').split('（')[0]:
            restart = _restart_join(scan,left,right,a,b,cuts)
            if restart:
                return restart
        # Only drop a complete second performance of an identical moving
        # shot with no speech or distinct sound. Preserve any new angle.
        for start,mid,end in zip(cuts,cuts[1:],cuts[2:]):
            if (end-mid == mid-start and scan.quiet(mid,end)
                    and _same_excerpt(scan,scan.grid[start:mid],mid,end,[c-start for c in cuts])):
                return mid-min(1,scan.guard),end+min(1,scan.guard),'整镜运动逐帧重复，保留首次表演'
        return
    if (b-a < scan.frames(2.45) or scan.voice(a,b) or '…' in before['text'] or '……' in after['text']
            or scan.conflict(a,b)):
        return
    # A literal freeze or lifeless gap may be shortened, never a moving
    # reaction, change of focus, prop reveal, sustained breath or dramatic beat.
    first = a + scan.frames(.50)
    last = b - scan.frames(.58)
    if (not scan.quiet(first,last) or np.max(scan.motion[first:last]) > .006):
        return
    # A brief indicator or small prop can occupy just one luma cell and
    # survive the averaged motion tests. Use the same guard as _same_angle.
    if np.max(np.ptp(scan.grid[first:last,:864],axis=0))>25:
        return
    distances = _distances(np.broadcast_to(scan.grid[first],scan.grid[first:last].shape),
                           scan.grid[first:last])
    if np.max(distances['action']) > .015 or np.max(distances['composition']) > .005:
        return
    lo = scan.rest(first,first+scan.frames(.2))
    hi = scan.rest(last-scan.frames(.2),last)
    if lo and hi and hi-lo >= scan.frames(.8) and _pair(scan.grid[lo-1],scan.grid[hi])['action'] < .006:
        return lo,hi,'同一构图持续停帧且仅有底噪，保留前后停连和原声起落'


def _gaps(subs, fps):
    for index in range(1,len(subs)):
        left,right = subs[index-1:index+1]
        start = math.ceil(left['b']*fps-1e-6)
        stop = math.floor(right['a']*fps+1e-6)
        if stop-start >= max(1,round(.68*fps)):
            yield index, left, right, start, stop


def _ready(job,work):
    return bool(job and work and all(job.get(k) for k in ('ffmpeg','model_root','model_profile')))


def _plan_gaps(run, subs, scan, lines, job, work, queue):
    """Find feasible candidates before spending any of the episode's quota."""
    from interior_edit import prepare, priority, protected_gap, _story
    from local_evidence import is_api
    plans = []
    for index,left,right,start,stop in _gaps(subs,scan.fps):
        audit = dict(source=scan.row['path'], source_fps=scan.fps,
                     lines=[left['line'],right['line']], gap_frames=[start,stop],
                     shot_frames=[f for f in scan.cuts if start < f < stop], removed_frames=[])
        item = dict(audit=audit,index=index,choice=None)
        plans.append(item)
        if protected_gap(lines,left,right):
            audit['reason'] = '剧本换场、停连或已保护的表演'
            continue
        if (scan.row.get('local_dialogue_repairs') or (scan.row.get('untimed') and
                any(g.get('script_start') is None or g.get('script_end') is None or
                    any(g['script_start'] <= k < g['script_end'] for k in scan.row['untimed'])
                    for g in (left,right)))):
            audit['reason'] = '涉及补录或未对齐的字音，保留'
            continue
        item['choice'] = _inside(scan,left,right,lines)
        if item['choice']:
            continue
        plan = None
        if _ready(job,work) and not is_api(job['model_profile']):
            # A single, independently bounded object check. An uncertain
            # answer must not fall through to a second, less informed vote.
            option = next(_object_candidates(scan,left,right,lines),None)
            if option:
                windows,action = option
                a,b = windows[1]
                plan = dict(kind='object', windows=windows, action=action, span=[a,b+min(1,scan.guard)])
                audit.update(story=_story(lines,left,right), candidates=[plan])
        if not plan:
            plan = prepare(scan,left,right,lines,audit)
        if not isinstance(plan,dict):
            item['choice'] = plan
            continue
        a,b = plan['span']
        if (a-run['lo'] < scan.frames(.55) or run['hi']-b < scan.frames(.55)
                or a < start or b > stop or scan.voice(a,b) or scan.conflict(a,b)):
            audit['reason'] = '切口侵入原声、画面异常或残镜，保留'
            continue
        if _ready(job,work):
            audit['priority'] = priority(audit['story'],plan)
            queue.append((item,plan,scan))
    return subs,plans


def _review_gaps(queue, job, work, report):
    from interior_edit import reviewed_choice
    limit = 5 if (job or {}).get('analysis_mode') in ('thorough','ultra') else 2
    report['interior_review_limit'] = limit
    report.setdefault('interior_model_checks',0)
    for item,plan,scan in sorted(queue,key=lambda task:task[0]['audit']['priority'],reverse=True):
        audit = item['audit']
        if report['interior_model_checks'] >= limit:
            audit.update(review_skipped='budget',reason='本集镜内复核额度已用完，保留原段')
            continue
        report['interior_model_checks'] += 1
        audit['review_number'] = report['interior_model_checks']
        if plan['kind']=='object':
            if _choose_bridge(job,work,scan,plan['windows'],plan['action'],report):
                item['choice'] = (*plan['span'],'保留道具首次揭示与下一镜结果，避开无对白的物件状态倒跳')
            else:
                audit['reason'] = '道具状态倒跳证据不足，保留原段'
        else:
            item['choice'] = reviewed_choice(scan,plan,audit,job,work)


def _split(run, scan, lines, report, job, work, prepared=None):
    """Split the physical A/V range at the same frame, before caption anchoring."""
    if prepared is None:
        from interior_edit import word_groups
        queue=[]
        prepared=_plan_gaps(run,list(word_groups(run['sub'])),scan,lines,job,work,queue)
        _review_gaps(queue,job,work,report)
    subs,plans=prepared
    offset,lo = 0,run['lo']
    for item in plans:
        audit,index,choice = item['audit'],item['index'],item['choice']
        report.setdefault('interior_decisions', []).append(audit)
        for plan in audit.get('candidates',()):
            extra = plan if plan.get('advisory') else plan.get('alternative')
            if not extra:
                continue
            a,b = extra['span']
            if (a-lo < scan.frames(.55) or run['hi']-b < scan.frames(.55)
                    or lo/scan.fps+frame_count(scan.row,a-lo)/25 < subs[index-1]['b']-1e-6
                    or b/scan.fps > subs[index]['a']+1e-6):
                continue
            report.setdefault('interior_suggestions',[]).append(dict(
                source=scan.row['path'], source_fps=scan.fps, lines=audit['lines'], original_frames=audit['gap_frames'],
                source_frames=[a,b], source_in_s=a/scan.fps, source_out_s=b/scan.fps,
                kind=extra['kind'],compared_frames=plan['span'], reason=extra['reason'],
                evidence=audit.get('visual',{}).get('evidence',''),recommended=extra.get('recommended',False),
                applied=False))
        if not choice:
            continue
        a,b,why = choice
        if (a-lo < scan.frames(.55) or run['hi']-b < scan.frames(.55)
                or scan.voice(a,b) or any(s['b'] > a/scan.fps+1e-6 for s in subs[:index])
                or any(s['a'] < b/scan.fps-1e-6 for s in subs[index:])):
            audit['reason'] = '切口太靠近原声或会产生残镜，保留'
            continue
        audit.update(removed_frames=[a,b],reason=why)
        yield dict(run, sub=subs[offset:index],lo=lo,hi=a,first_group=run['first_group']+offset,
                   last_group=run['first_group']+index-1)
        _event(report,scan.row,'interior',(a,b),(),why)
        lo,offset = b,index
    if offset:
        yield dict(run, sub=subs[offset:],lo=lo,first_group=run['first_group']+offset)
    else:
        yield run


def _protect_conformed_end(scan, part, report, first, last, *, original=False):
    """A complete native range may still lose a vowel when floored to 25 fps."""
    lo,hi=part['lo'],part['hi']
    end=max(g['b'] for g in part['sub'])
    if last:
        end=max(end,part.get('retained_tail_s',end))
    def covers(a,b):
        return a/scan.fps + frame_count(scan.row,b-a)/25 >= end-1e-6
    if covers(lo,hi):
        return True
    if original:
        # An unmodified plan can lose the same sub-frame of live sound.
        # Leave a quiet timecode tail alone and never infer silence when
        # decoded evidence is missing.
        projected=lo/scan.fps+frame_count(scan.row,hi-lo)/25
        lost=max(lo,math.floor(projected*scan.fps+1e-6))
        if (scan.levels is None or not np.all(np.isfinite(scan.peak[lost:hi]))
                or not np.all(np.isfinite(scan.rms[lost:hi])) or scan.quiet(lost,hi)):
            return True
    # Only move a boundary in still room tone, without crossing a shot,
    # a word, an explicit handle or a previously removed interior interval.
    floor=part.get('silent_start_floor',0) if first else lo
    limit=part.get('silent_end_ceiling',scan.n) if last else hi
    start=part['sub'][0]
    latest=math.floor(min(start['a'],start.get('protected_head',start['a']))*scan.fps+1e-6)
    if first and 'retained_head_s' in part:
        latest=min(latest,math.floor(part['retained_head_s']*scan.fps+1e-6))
    def clear(a,b):
        return (not scan.voice(a,b) and scan.quiet(a,b) and not scan.conflict(a,b)
                and not any(a<=c<=b for c in scan.cuts) and not scan.moved(a,b))
    for distance in range(1,scan.frames(.17)+1):
        for a,b in ((lo,hi+distance),(lo-distance,hi),(lo+distance,hi)):
            if not (floor<=a<=latest and a<b<=limit and covers(a,b)):
                continue
            if b!=hi and (not clear(hi,b) or distance>math.ceil(scan.fps/25)):
                continue
            if a!=lo and (not clear(min(a,lo),max(a,lo)) or
                          (a>lo and a>latest-scan.frames(.12))):
                continue
            part.update(lo=a,hi=b)
            _event(report,scan.row,'conform',(lo,hi),(a,b),'按 25 帧实际可记录长度，在无声余量内保全末字')
            return True
    return False


def refine_ranges(runs, lines, report, *, job=None, work=None):
    """Respect take choices and word bounds, including multiple uses of a take."""
    from collections import Counter
    from shot_handles import compare_handles, confirm_handles
    uses = Counter(run['row']['path'] for run in runs)
    result = []
    report['interior_decisions'] = decisions = []
    report['interior_model_checks'] = 0
    report['interior_suggestions'] = []
    report['handle_comparisons'] = []
    pending=[]
    scans = {}
    prepared,queue = {},[]
    if _ready(job,work):
        from interior_edit import word_groups
        for run in runs:
            row=run['row']
            subs=list(word_groups(run['sub']))
            if next(_gaps(subs,float(row['fps'])),None) is None:
                prepared[id(run)] = subs,[]
                continue
            if row['path'] not in scans:
                scans[row['path']] = _scan(row,report,job)
            scan = scans[row['path']]
            if scan is not None:
                prepared[id(run)] = _plan_gaps(run,subs,scan,lines,job,work,queue)
    _review_gaps(queue,job,work,report)
    queue.clear()
    for i,run in enumerate(runs):
        row = run['row']
        revisited = uses[row['path']] != 1
        previous = runs[i-1] if i else None
        following = runs[i+1] if i+1 < len(runs) else None
        if not run['sub']:
            repair = previous and following and following.get('repair_lines')
            action = row.get('action_placement') and not row['units'] and row.get('wav')
            if revisited or not (repair or action):
                # Silent deduplication happens *after* all dialogue islands
                # have been fixed. No edge operation applies to this card.
                result.append(run)
                continue
        if not revisited:
            scan = scans.pop(row['path']) if row['path'] in scans else _scan(row,report,job)
        else:
            if row['path'] not in scans:
                scans[row['path']] = _scan(row,report,job)
            scan = scans[row['path']]
        if scan is None:
            result.append(run)
            continue
        if not run['sub']:
            _repair_lead(run,previous,following,scan,report)
            from interior_edit import action_handles
            first,last = action_handles(scan,run,lines)
            if (first,last) != (run['lo'],run['hi']):
                why = '保留剧本道具或动作的起落与停连，收短两端无声定帧'
                _event(report,row,'edges',(run['lo'],run['hi']),(first,last),why)
                run.update(lo=first,hi=last,why=why)
            result.append(run)
            continue
        snapshot=run.copy()
        first_change=len(report.get('performance_choices',()))
        first_decision=len(decisions)
        old = run['lo'],run['hi']
        if revisited:
            # Revisit only the chosen island. Never widen it back into a
            # discarded take, inserted action, or alternate angle.
            run.update(silent_start_floor=old[0],silent_end_ceiling=old[1])
            lo,hi=old
        else:
            lo,enter = _entry(run,previous,scan,lines)
            hi,leave = _exit(run,following,scan,lines)
        if (0 <= lo < hi <= row['n'] and hi-lo >= scan.frames(.42)
                and ('retained_head_s' not in run or lo/scan.fps<=run['retained_head_s']+1e-6)
                and ('retained_tail_s' not in run or hi/scan.fps>=run['retained_tail_s']-1e-6)
                and all(lo/scan.fps <= g['a']+1e-6 and hi/scan.fps >= g['b']-1e-6 for g in run['sub'])):
            if (lo,hi) != old:
                _event(report,row,'edges',old,(lo,hi),'。'.join(x for x in [enter,leave] if x))
                run.update(lo=lo,hi=hi)
        parts=list(_split(run,scan,lines,report,job,work,prepared.get(id(run))))
        changed=len(parts)>1 or (run['lo'],run['hi'])!=old
        if changed and not all(_protect_conformed_end(scan,part,report,j==0,j==len(parts)-1)
                               for j,part in enumerate(parts)):
            # Do not let an optional edit make an utterance shorter than
            # the selected recording. Undo its dependent hand-off flags too.
            run.clear()
            run.update(snapshot)
            del report['performance_choices'][first_change:]
            for decision in decisions[first_decision:]:
                if decision['removed_frames']:
                    decision.update(removed_frames=[],reason='换算后末字覆盖不足，撤销本段可选切口')
            report['warnings'].append(f'{Path(row["path"]).name} 新切点换算为 25 帧会侵入末字，沿用原段')
            parts=[run]
            changed=False
        if (not changed and scan.fps!=25 and
                not _protect_conformed_end(scan,run,report,True,True,original=True)):
            report['warnings'].append(f'{Path(row["path"]).name} 第{run["sub"][-1]["line"]}句末字落在不足一帧的有声尾段，'
                                      '未找到安全的静音余量，保留原切点供回听')
        if len(parts)>1:
            for part in parts:
                part['why'] = '按实测字音与动作保留第{}至{}句所在表演，已避开镜内冗余'.format(
                    part['sub'][0]['line'],part['sub'][-1]['line'])
        elif not revisited:
            legacy=(run['lo'],run['hi'])
            comparison=compare_handles(dict(run,lo=old[0],hi=old[1]),scan,lines,previous,following,legacy)
            comparison.update(final_frames=list(legacy),applied=False)
            report['handle_comparisons'].append(comparison)
            if comparison['proposed_frames']!=list(legacy):
                pending.append((len(result),scan,comparison))
        result.extend(parts)
    for i,scan,comparison in pending:
        if confirm_handles(result,i,scan,comparison):
            _event(report,scan.row,'edges',comparison['legacy_frames'],comparison['final_frames'],
                   '。'.join(comparison['reasons']))
    return result


def covers_action(row, cut, insert):
    """A listener shot must not hide the speaker getting up or beginning an action."""
    pic = row.get('picture_evidence') or {}
    if not pic.get('_signature'):
        return False
    fps = float(row['fps'])
    lo = max(0,round((cut['source_in_s']+insert['record_start_s']-cut['record_start_s'])*fps))
    hi = min(row['n'],lo+round(insert['record_length_frames']*fps/25))
    if hi-lo < 3:
        return False
    grid = _unpack(pic['_signature'],row['n'])[lo:hi]
    delta = _transitions(grid)['action']
    distance = _pair(grid[0],grid[-1])['action']
    return bool((distance > .10 and np.sum(delta > .024) >= max(3,round(.15*fps)))
                or (distance > .20 and np.median(delta) > .012))


def _object_candidates(scan, left, right, lines):
    """Look for a second handling motion after an already complete reveal.

    A candidate bridges a quiet frame before the motion to the *next*
    original shot. A model may pick a candidate only, never invent a range.
    """
    if (scan.levels is None or right['line'] != left['line']+1 or scan.reference is None
            or right['a']-left['b'] < 3.8):
        return
    before,after = lines[left['line']-1],lines[right['line']-1]
    action = after.get('action_before','')
    if (not action or before.get('scene') != after.get('scene') or after.get('transition_before')
            or _PAUSE.search(action) or _ESTABLISH.search(action)):
        return
    a,b = math.ceil(left['b']*scan.fps-1e-6),math.floor(right['a']*scan.fps+1e-6)
    cuts = [c for c in scan.cuts if a < c < b]
    for first,cut in zip(cuts,cuts[1:]):
        end = min(b,next((f for f in cuts if f > cut),b),cut+scan.frames(1.45))
        if (end-cut < scan.frames(.65) or cut-first < scan.frames(2.65)
                or scan.voice(first,end) or scan.conflict(first,end)):
            continue
        # A distinct moving detail that settles into a still close-up. A
        # changing person or camera travelling onward is not this pattern.
        window = scan.motion[cut+1:end]
        if (np.median(window) >= .006 or np.percentile(window,90) >= .03
                or np.median(scan.motion[first+1:first+scan.frames(.85)]) > .025):
            continue
        lo = max(first+scan.frames(1.2),cut-scan.frames(1.85))
        hi = cut-scan.frames(.45)
        changes = np.flatnonzero(scan.motion[lo:hi] > .05)
        if len(changes) < scan.frames(.14):
            continue
        onset = lo+int(changes[0])
        start = scan.rest(onset-scan.frames(.43),onset-scan.frames(.11))
        if (not start or start-first < scan.frames(.94) or cut-start > scan.frames(2)
                or not scan.quiet(start-1,start+2) or not scan.quiet(cut-1,cut+1)
                or not scan.sound(first,start,15) or not scan.sound(cut,end,15)
                or np.mean(scan.rms[start:cut] > scan.reference-13) > .15):
            continue
        yield [(max(first,start-scan.frames(2.2)),start),(start,cut),(cut,end)],action


def _incompatible(verdict,action):
    """A model vote alone is not evidence of a discontinuity."""
    if (not isinstance(verdict,dict) or verdict.get('f_place') != 'same' or verdict.get('g_rest') != 'resting'):
        return False
    a,b,c = (verdict.get(k) for k in ('c_end_a','d_end_b','e_start_c'))
    opposite = {'front':'back','back':'front','open':'closed','closed':'open'}
    prop = verdict.get('a_object')
    return bool(isinstance(prop,str) and len(prop) >= 2 and prop in action and verdict.get('b_observed')
                and a == c and isinstance(a,str) and a in opposite and b == opposite[a])


def _choose_bridge(job,work,scan,windows,action,report):
    """Use local vision only for ambiguous two-shot object actions, with a safe keep on failure."""
    from contextlib import ExitStack
    import subprocess
    from local_evidence import cache_path, is_api, model_identity
    import shot_cache
    from story_edit import compare_bridge, open_story_model

    profile = job.get('model_profile')
    if not profile or is_api(profile):
        return False
    row = scan.row
    try:
        model = model_identity(Path(job['model_root']),profile,job=job)
        cache = cache_path(job,'object-continuity-v4',[model, row['hash'], windows, action, str(row['fps'])])
        verdict = shot_cache.restore(cache,work,profile,shot_cache.bridge)
        if verdict is None:
            with ExitStack() as stack:
                request = open_story_model(stack,shot_cache.decision_job(job),work)
                verdict = compare_bridge(request,job,row,windows,action)
            shot_cache.store(cache,verdict,shot_cache.bridge)
        decision = isinstance(verdict,dict) and shot_cache.bridge(verdict) and _incompatible(verdict,action)
        report.setdefault('object_continuity',[]).append(dict(source=row['path'],windows=windows,action=action,
                                                                observed=verdict,confirmed=decision))
        return decision
    except (OSError,RuntimeError,ValueError,KeyError,IndexError,TypeError,subprocess.SubprocessError) as exc:
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job, work)
        report['warnings'].append(f'{Path(row["path"]).name} 道具连续性证据不足，保留同期原片。{exc}')
        return False
