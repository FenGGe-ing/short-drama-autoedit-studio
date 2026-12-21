"""Keep dramatic sections distinct from the editable music clips that cover them."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import re
import subprocess

from local_evidence import clean


FPS = 25
PLAN_VERSION = 3
CROSSFADE_FRAMES = 30
CLOSING_FADE_FRAMES = 18
CONFLICT_SCORE = 'conflict'
CONFLICT_FUNCTIONS = frozenset(('argument','menace'))
MIN_MUSIC_FRAMES = {'danger':60,'action':60,'reveal':72,'neutral':250,CONFLICT_SCORE:175}
FAMILIES = (frozenset(('suspense', 'menace')), frozenset(('neutral', 'warmth', 'aftermath')))
FAMILY_CARE = re.compile(r'亲情|看着儿子|看着女儿|妈妈|爸爸|母亲|父亲|宝贝|(?:孩子|儿子|女儿).{0,16}(?:高兴|宽慰|安慰)|妈我|妈你|爸我|爸你')
JOKE = re.compile(r'调侃|开玩笑|装可怜|憋不住笑|滑稽|故意逗')
GENTLE_DELIVERY = re.compile(r'[（(](?:温和|温柔|亲切|含笑|轻松|愉快|甜蜜|撒娇|欣喜|开心|宠溺)')


def _verified_scene_cuts(spots):
    """Only a picture verdict can invalidate a cut. A skipped sound is independent."""
    cuts={at for at in spots.get('verified_scene_cuts',()) if type(at) is int}
    cuts.update(s['frame'] for s in spots.get('events',())
                if s.get('effect')=='visual_transition' and type(s.get('frame')) is int
                and (s.get('evidence') in ('place_change','time_change') or
                     not s.get('evidence') and s.get('scene_change') and s.get('visual_change')))
    if 'rejected_scene_cuts' in spots:
        return cuts.difference(spots['rejected_scene_cuts'])
    # Older receipts recorded provisional votes before the picture check.
    return cuts.difference(r.get('frame') for r in spots.get('rejected',())
                           if r.get('fx')=='visual_transition' and str(r.get('reason','')).startswith((
                               '前后实帧没有共同证实地点或时间变化','相邻实帧变化很小','成片的两张实帧未共同支持')))


def observed_picture(picture, report):
    """Project source cuts and protected action handles onto the edited timeline."""
    by_path = report.get('picture_source_evidence', {})
    placement = report.get('action_placements', [])
    handles = report.get('protected_scene_handles', [])
    spots = report.get('editorial_sound_spots',{})
    scene_cuts = _verified_scene_cuts(spots)
    time_cuts = {s['frame'] for s in spots.get('events',()) if s.get('effect')=='visual_transition'
                 and s.get('evidence')=='time_change' and s.get('frame') in scene_cuts}
    annotated = []
    for clip in picture:
        path = clip['path']
        fps = clip['source_fps']
        start = round(clip['record_start_s'] * FPS)
        stop = start + clip['record_length_frames']
        lo, hi = (round(clip[key] * fps) for key in ('source_in_s', 'source_out_s'))

        def project(frame):
            return min(stop, start + round((frame - lo) * FPS / fps))

        cuts = [project(c['frame']) for c in by_path.get(path, {}).get('cuts', ())
                if c['confidence'] >= .75 and lo < c['frame'] < hi]
        action = next((a for a in placement if a.get('path') == path and
                       a['source_frames'][0] < hi and a['source_frames'][1] > lo), None)
        protected = []
        for handle in handles:
            if handle['source'] != Path(path).name:
                continue
            a, b = handle['seconds']
            left, right = max(lo, round(a * fps)), min(hi, round(b * fps))
            if right > left:
                protected.append(dict(handle,record_frames=[project(left),project(right)]))
        item=dict(clip,start_frame=start,end_frame=stop,source_shot_frames=sorted(set(cuts)),
                  action_placement=action,protected_actions=protected)
        if start in scene_cuts:
            item['scene_change']=True
        inside = scene_cuts.intersection(item['source_shot_frames'])
        if inside:
            item['scene_cut_frames']=sorted(inside)
        changes = time_cuts.intersection({start,*inside})
        if changes:
            item['time_cut_frames']=sorted(changes)
        annotated.append(item)
    return annotated


def speech_density(cues, start, stop):
    intervals = []
    for cue in cues:
        a = max(start, cue.get('speech_start_frame', round(cue['start_s'] * FPS)))
        b = min(stop, cue.get('speech_end_frame', round(cue['end_s'] * FPS)))
        if b > a:
            intervals.append((a, b))
    length, tail = 0, start
    for a, b in sorted(intervals):
        length += max(0, b - max(tail, a))
        tail = max(tail, b)
    return round(length / (stop - start), 4)


def validate_sections(sections, frames, kinds):
    previous = 0
    score_kinds = set(kinds)|{CONFLICT_SCORE}
    for row in sections:
        start, stop = row['start_frame'], row['end_frame']
        if (type(start) is not int or type(stop) is not int or start != previous or not start < stop <= frames
                or row['kind'] not in kinds or row.get('score_kind',row['kind']) not in score_kinds
                or type(row['intensity']) is not int or not 0 <= row['intensity'] <= 4
                or not row['reason'] or type(row['score']) is not bool or type(row['carry']) is not bool):
            raise ValueError('配乐情境缺少连续的有效帧区间')
        previous = stop
    if previous != frames:
        raise ValueError('配乐情境未覆盖完整正片')


def tag_picture(picture, sections):
    """Give each placed image segment its record-frame intersections with dramatic sections."""
    for clip in picture:
        start = round(clip['record_start_s'] * FPS)
        stop = start + clip['record_length_frames']
        labels = []
        for index, section in enumerate(sections):
            a, b = max(start,section['start_frame']),min(stop,section['end_frame'])
            if a < b:
                labels.append(dict(section_index=index,start_frame=a,end_frame=b,kind=section['kind'],label=section['label'],
                                   score_kind=section.get('score_kind',section['kind']),music_cue=section['music_cue']))
        if sum(label['end_frame']-label['start_frame'] for label in labels) != stop-start:
            raise ValueError('画面片段的配乐属性覆盖不完整')
        yield dict(clip,music_sections=labels)


def _continues(previous, current):
    if current.get('activity_phrase'):
        return False
    if previous['end_frame'] != current['start_frame']:
        return False
    if (current.get('scene_change') or (previous.get('scene') and current.get('scene')
            and previous['scene'] != current['scene'])):
        return False
    pair = {row.get('score_kind',row['kind']) for row in (previous,current)}
    if (pair=={'suspense','menace'} and current.get('music_treatment')=='carry'
            and previous['end_frame']-previous['start_frame']>=12*FPS and previous.get('evidence_type')=='D'
            and current.get('evidence_type')=='D' and current.get('timing',{}).get('basis')=='speech'):
        # Send the whole run to _turn so that a sustained, addressed threat
        # gets its own fit check. Short exchanges still carry the same cue.
        return False
    same_scene = bool(previous.get('scene')) and previous.get('scene')==current.get('scene')
    if not (current['carry'] or previous.get('music_bridge') or (len(pair)==1 and same_scene)):
        return False
    return ((len(pair) == 1 or any(pair <= group for group in FAMILIES))
            and abs(previous['intensity'] - current['intensity']) <= 1)


def bridge_reactions(sections):
    """Keep compatible reactions inside one score even when the story labels change."""
    for before, current, after in zip(sections,sections[1:],sections[2:]):
        if (any(s.get('scene_change') for s in (current,after)) or
                len({s['scene'] for s in (before,current,after) if s.get('scene')})>1):
            continue
        if not all(row['score'] for row in (before,current,after)):
            continue
        shared = before.get('score_kind',before['kind'])
        if (shared in ('suspense','melancholy','warmth')
                and shared==after.get('score_kind',after['kind']) and current['kind'] in ('neutral','suspense','reveal')
                and current['end_frame']-current['start_frame']<=75
                and abs(before['intensity']-after['intensity'])<=1):
            current.update(score_kind=shared,music_bridge=True,carry=True)
        elif (shared == after.get('score_kind',after['kind']) == 'reveal'
              and before.get('phase') == after.get('phase') == 'discovery'
              and current.get('score_kind',current['kind']) == 'suspense'
              and current.get('scene') and current['scene'] == after.get('scene')
              and current['end_frame']-current['start_frame']<=10*FPS
              and all(abs(current['intensity']-row['intensity'])<=1 for row in (before,after))):
            # A discovery followed by a corroborating clue can keep the same tension.
            for row in (before,current,after):
                row.update(score_kind='suspense',music_bridge=True)


def mark_conflict_escalation(sections, entrances=()):
    """Separate sustained open escalation from the quieter turns that precede it."""
    index = 0
    while index < len(sections):
        first = sections[index]
        stop = index+1
        if first['score'] and first['score_kind'] in CONFLICT_FUNCTIONS and first.get('music_treatment')!='room':
            while stop < len(sections) and sections[stop]['score'] and not sections[stop].get('scene_change') and (
                    sections[stop]['score_kind'] in CONFLICT_FUNCTIONS and sections[stop]['scene']==first['scene']
                    and sections[stop].get('music_treatment')!='room'):
                stop += 1
            group = sections[index:stop]
            forceful = [i for i,row in enumerate(group) if row['intensity']>=3 and (
                row.get('phase') in ('challenge','command','coercion','restraint','resistance')
                or row['kind']=='argument' and row.get('decision_source') in ('local_model','api_model'))]
            for moment,next_moment in zip(forceful,forceful[1:]):
                pivot = group[moment]
                follow = group[next_moment]
                if (follow['start_frame']-pivot['start_frame']>24*FPS
                        or group[-1]['end_frame']-pivot['start_frame'] < 8*FPS):
                    continue
                if 0 < pivot['start_frame']-first['start_frame'] < 6*FPS:
                    moment = 0
                for row in group[moment:]:
                    row.update(score_kind=CONFLICT_SCORE,score_reason='持续的公开对抗升级为强驱动配乐')
                group[moment]['carry'] = False
                break
            else:
                for moment,row in enumerate(group):
                    present = any(spot['priority']==3 and abs(spot['frame']-row['start_frame'])<=25
                                  and abs(spot['line']-row['trigger_line'])<=1 for spot in entrances
                                  if row.get('trigger_line') is not None)
                    if present and row['intensity']>=2 and group[-1]['end_frame']-row['start_frame']>=10*FPS:
                        for section in group[moment:]:
                            section.update(score_kind=CONFLICT_SCORE,score_reason='主动施压者入画后持续控制场面')
                        row['carry']=False
                        break
        index = stop


def carry_family_warmth(sections,lines):
    """An upbeat family reunion can still be scored in the caring musical palette."""
    for section in sections:
        number=section.get('trigger_line')
        if section.get('score_kind')!='light' or not number or number>len(lines):
            continue
        line=lines[number-1]
        current='。'.join((line.get('action_before',''),line.get('text',''),line.get('speaker','')))
        same_scene=[item for item in lines[max(0,number-2):number+3] if item.get('scene')==line.get('scene')]
        context='。'.join(current+ '。'+clean(item.get('text','')) for item in same_scene)
        if FAMILY_CARE.search(context) and not JOKE.search(current):
            section.update(score_kind='warmth',score_reason='亲近的人之间分享好消息，沿用亲情织体')


def music_window_minimum(window):
    return MIN_MUSIC_FRAMES.get(window['kind'],105)


def prioritize_music(windows, maximum=3):
    """Choose a few substantial dramatic entrances among the proposed score changes."""
    long = [index for index,w in enumerate(windows) if w['end_frame']-w['start_frame']>=music_window_minimum(w)]

    def weight(index):
        row = windows[index]
        seconds = (row['end_frame']-row['start_frame'])/FPS
        stake = 1.35 if row['kind'] in (CONFLICT_SCORE,'danger','action') else 1.
        return stake*(seconds**.65)*(1+.17*row['intensity']) + (1.2 if index==long[0] else 0.)

    return set(sorted(long,key=weight,reverse=True)[:maximum])


def cue_windows(sections, subtitles):
    """A scene can have many labels while a continuous source cue plays across them."""
    groups = []
    for index, current in enumerate(sections):
        if not current['score'] or current['kind'] == 'silence':
            continue
        if groups and _continues(sections[groups[-1][-1]], current):
            groups[-1].append(index)
        else:
            groups.append([index])
    windows = []
    for indexes in groups:
        first, last = (sections[i] for i in (indexes[0], indexes[-1]))
        start, stop = first['start_frame'], last['end_frame']
        shape = [dict(start_offset_frame=s['start_frame']-start,end_offset_frame=s['end_frame']-start,
                      kind=s.get('score_kind',s['kind']),intensity=s['intensity'],narrative_kind=s['kind'])
                 for s in (sections[i] for i in indexes)]
        # The longest response can describe the texture but cannot replace
        # the location, treatment or reason of a declared entrance.
        representative = first if first.get('music_treatment') in ('enter','beat') else max(
            (sections[i] for i in indexes), key=lambda s: s['end_frame'] - s['start_frame'])
        function = representative.get('score_kind',representative['kind'])
        intensity = round(sum((s['end_offset_frame']-s['start_offset_frame'])*s['intensity'] for s in shape)/(stop-start))
        arc = representative.get('arc', 'steady')
        if last['intensity'] != first['intensity']:
            arc = 'build' if last['intensity'] > first['intensity'] else 'release'
        following = sections[indexes[-1] + 1] if indexes[-1]+1 < len(sections) else None
        if following and not following['score']:
            # Retain room for the new sound or line after an explicit hand-off.
            fade_out = .18 if last.get('score_kind',last['kind']) in ('action','danger') else .40
        elif last['kind'] == 'aftermath' or not following:
            fade_out = .72
        else:
            fade_out = .64
        fade_in = (.92 if function==CONFLICT_SCORE else
                    .22 if first.get('score_kind',first['kind']) in ('action','danger') else .55)
        if following and following.get('phase')=='interruption':
            fade_out = min(fade_out,.28)
        windows.append(dict(representative,kind=function,narrative_kind=representative['kind'],intensity=intensity,
                            start_frame=start,end_frame=stop,section_indexes=indexes,section_shape=shape,arc=arc,
                            dialogue_density=speech_density(subtitles,start,stop),fade_in_s=fade_in,fade_out_s=fade_out))
    return windows


class AuditionOrder:
    """Stable metadata ranking for one episode and mood. Never cache the winners."""
    def __init__(self, candidates, kind, episode, metadata_fit):
        self.strong = kind == CONFLICT_SCORE
        scored = []
        for row in candidates:
            tag = float(metadata_fit(row['description'], kind))
            if tag < 0 and not row['explicit']:
                continue
            identity = row.get('recording_id') or row['path'].name
            tie = hashlib.sha256(f"{episode}:{kind}:{identity}".encode()).digest()
            scored.append((row,tag,tie))
        scored.sort(key=lambda item: (-int(item[0]['explicit']), -item[1], item[0]['previous'], item[2]))
        self.explicit = [row for row,_,_ in scored if row['explicit']]
        self.positive = [row for row,tag,_ in scored if tag > 0]
        self.unknown = [row for row,tag,_ in scored if tag == 0]
        self.eligible = [row for row,tag,_ in scored if tag >= 0]

    def shortlist(self, limit, blocked=(), *, diversify=False, allowed=None):
        """Reapply current reservations before assigning each folder's audition quota."""
        from music_audition import spread
        selected, picked = [], set(blocked)
        identities=set()

        def pick(rows, count, folder_limit=1):
            count = min(count, limit - len(selected))
            if count <= 0:
                return
            scan = count*2 if diversify and count>1 else count
            first, reserve = [], []
            folder_counts = {}
            scanned=set(identities)
            for row in rows:
                path = row['path']
                if path in picked or (allowed is not None and path not in allowed):
                    continue
                ident=row.get('recording_id')
                if ident and ident in scanned:
                    continue
                if ident:
                    scanned.add(ident)
                folder = path.parent
                seen = folder_counts.get(folder, 0)
                if seen < folder_limit:
                    first.append(row)
                    folder_counts[folder] = seen + 1
                    if len(first) == scan:
                        break
                elif len(reserve) < scan:
                    reserve.append(row)
            ordered = (first + reserve)[:scan]
            if diversify:
                ordered = spread(ordered,count,selected)
            for row in ordered[:count]:
                picked.add(row['path'])
                if row.get('recording_id'):
                    identities.add(row['recording_id'])
                selected.append(row)

        pick(self.explicit, 1)
        quota = limit*4//5 if self.strong else limit*2//3
        pick(self.positive, max(1,quota-len(selected)), folder_limit=5 if self.strong else 1)
        pick(self.unknown, limit - len(selected))
        pick(self.eligible, limit - len(selected))
        return selected


def scout_pool(candidates, section, episode, metadata_fit, *, limit=12):
    return AuditionOrder(candidates, section['kind'], episode, metadata_fit).shortlist(limit)


def evaluate(job, work, section, candidates, matcher):
    seconds = (section['end_frame'] - section['start_frame']) / FPS

    def match(row):
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job,work)
        try:
            result = matcher(job,row['path'],seconds,section,work,description=row['description'])
            if result.get('appropriate') and result['duration_s'] + 1 / FPS < seconds:
                result = dict(result,appropriate=False,reason='该段音乐长度不足以覆盖安排的正片区间')
            if result.get('appropriate') and (not math.isfinite(result['score']) or result['start_s'] < 0):
                raise ValueError('选曲返回了无效的源时间或分数')
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            result = dict(appropriate=False,reason=str(error)[:160],unreadable=True)
        return row,result

    with ThreadPoolExecutor(max_workers=3) as workers:
        return list(workers.map(match,candidates))


def asset_filename(index, label, path):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',path.stem)[:42].strip(' .') or '音乐'
    return f'配乐{index:02d}_{label}_{stem}.wav'


def _gentle_lead_in(previous, incoming, sections, beats):
    """Reuse a planned entrance when the argument has already turned into a gentle exchange."""
    if (previous['kind'] not in ('argument','menace',CONFLICT_SCORE) or incoming['kind']!='light'
            or incoming['intensity']>1 or incoming.get('beat_entrance') or not incoming.get('scene')):
        return
    boundary = incoming['start_frame']
    bridge = next((s for s in sections if s['end_frame']==boundary),None)
    if (not bridge or bridge['kind']!='neutral' or bridge.get('score_kind','neutral')!='neutral'
            or not bridge['score'] or bridge['carry'] or bridge['intensity']>1
            or bridge.get('scene')!=incoming['scene']):
        return
    # Only take the trailing run of corroborating delivery directions. A joke
    # within a dispute or a single speaker smiling is not a change of scene.
    speakers = set()
    first = None
    for beat in reversed(beats):
        seconds = beat.get('record_start_s')
        if not isinstance(seconds,(int,float)) or not math.isfinite(seconds):
            return
        at = round(seconds*FPS)
        if at>=boundary:
            continue
        speaker = beat.get('speaker') or ''
        delivery = GENTLE_DELIVERY.search(speaker)
        if at<bridge['start_frame'] or beat.get('scene')!=incoming['scene'] or not delivery:
            break
        speakers.add(speaker[:delivery.start()].strip())
        first = at, beat.get('line')
    if first and len(speakers)>=2 and '' not in speakers:
        start, line = first
        if (boundary-start>=music_window_minimum(incoming)
                and start-previous['start_frame']>=music_window_minimum(previous)):
            incoming.update(start_frame=start,trigger_line=line,reason='同场对话已转为轻松回应，提前承接后段配乐')


_TIME_CUT = re.compile(
    r'^(?:【|\[)?(?:闪回结束|回忆结束|回到(?:当下|现实|现在|当日)|切回|闪出|梦醒|梦境结束|'
    r'进入(?:回忆|梦境)|闪回|回忆(?=[。，、：\s】\]]|$)|画面一转|转场|次日|翌日|第二天|'
    r'[数几一二两三四五六七八九十百\d]+(?:年|天|个月|小时)后(?=[，。：\s]|$))')
_ARRIVAL = re.compile(r'(?:车|轿|巴士).{0,10}(?:驶入|驶来|停下|停在|开进)|门.{0,5}(?:推开|打开)|走进|闯入|冲入|现身|进门')
_NOTICE = re.compile(r'谁|什么人|怎么了|怎么回事|快看|你看|那是|来了|到了|望向|看向|转头')


def _story_changes(sections, beats, lines, picture):
    """A heading can precede the new image by a whole line. Locate the
    cut in the speech gap, not at the heading or at the first new word.
    """
    named = {b['line']: b for b in beats if b.get('line') and 'record_start_s' in b}
    spoken = sorted(named.values(), key=lambda b:b['record_start_s'])
    cuts = sorted({p for shot in picture for p in
                   (shot.get('start_frame'), *shot.get('source_shot_frames', ())) if type(p) is int})
    confirmed = {s['start_frame'] for s in picture if s.get('scene_change')}
    confirmed.update(at for shot in picture for at in shot.get('scene_cut_frames',()))
    time_cuts = {at for shot in picture for at in shot.get('time_cut_frames',()) if at in confirmed}
    boundaries = {0: '开场'}
    boundaries.update({p:'场景转换，跟随画面' for p in confirmed if p>0})
    adjusted = {}
    timing = {s.get('trigger_line'): s.get('timing',{}) for s in sections}

    def direction(beat):
        line = beat['line']
        script = lines[line-1] if 0<line<=len(lines) else {}
        transition = script.get('transition_before') or beat.get('transition_before')
        action = script.get('action_before') or beat.get('action_before') or ''
        return str(transition or '') or (_TIME_CUT.match(action.strip()) or [''])[0]

    handled = set()
    for index, current in enumerate(spoken[1:],1):
        prior = spoken[index-1]
        number = current['line']
        moment = round(current['record_start_s']*FPS)
        previous = round(prior.get('record_end_s',prior['record_start_s'])*FPS)
        change = current.get('scene') and current['scene']!=prior.get('scene')
        cue = direction(current)
        if not (change or cue):
            continue
        handled.add(number)
        visible = [p for p in cuts if previous<=p<=moment]
        start = timing.get(number,{}).get('picture_record_frames')
        if start and previous<=start[0]<=moment:
            visible.append(start[0])
        # A combined heading can still start on the old speaker before a
        # separately staged flashback. Do not book a second change there.
        if (not cue and not any(t in confirmed for t in visible)
                and not (start and previous<=start[0]<=moment) and index+1<len(spoken)
                and spoken[index+1].get('scene')==current.get('scene') and direction(spoken[index+1])):
            continue
        entry = next((t for t in visible if t in confirmed), min(visible,default=moment))
        if entry>0:
            reason = '时空转换' if cue else '场景转换'
            if cue:
                time_cuts.add(entry)
            boundaries[entry] = reason + ('，跟随画面进入' if visible else '，跟随新场对白')
            adjusted[number] = (entry, boundaries[entry])
    # Sections alone are sufficient on imported or speech-free timelines.
    for previous,section in zip(sections,sections[1:]):
        line = section.get('trigger_line')
        changed = section.get('scene') and previous.get('scene') and previous['scene']!=section['scene']
        transition = section.get('timing',{}).get('transition_before','')
        if line not in handled and _TIME_CUT.match(transition.strip()):
            frame = section['start_frame']
            time_cuts.add(frame)
            boundaries[frame] = '时空转换，跟随定位到的场次起点'
        elif section.get('scene_change') or (changed and line not in handled):
            frame = section['start_frame']
            boundaries.setdefault(frame, '画面场景转换' if section.get('scene_change') else '剧本换场')

    # A stage direction can describe several actions before a later
    # reaction. A timed silent cut plus a response is stronger evidence
    # of the arrival than the beginning of the unrelated preceding line.
    for section in sections:
        line = section.get('trigger_line')
        if (line not in named or line in adjusted or section['kind'] not in ('suspense','reveal')
                or not _ARRIVAL.search(named[line].get('action_before',''))):
            continue
        first = section['start_frame']
        for previous,current in zip(spoken,spoken[1:]):
            if 'record_end_s' not in previous:
                continue
            lo, hi = round(previous['record_end_s']*FPS),round(current['record_start_s']*FPS)
            if not (first < lo < hi < section['end_frame'] and hi-lo >= FPS and
                    named[line].get('scene')==current.get('scene') and
                    _NOTICE.search(current.get('text','')+current.get('action_before',''))):
                continue
            if any(first<=t<=hi for t in boundaries):
                break
            edge = next((t for t in cuts if lo+2<=t<=hi-3),None)
            if edge is not None:
                adjusted[line] = (edge,'来人或事件打断原场面，跟随反应前的实际换镜')
                break
    return boundaries,adjusted,time_cuts


_URGENT_PHASES = {'contact','coercion','present_risk','recovery','release','discovery','recognition','mediation'}
_GENTLE = {'neutral','light','warmth'}


def _sustained_entry(previous, row, following):
    """Two related statements can move the story even if each is a short cue."""
    if not following or row['end_frame']!=following['start_frame'] or row['kind']==following['kind']:
        return False
    gentle = {'light','warmth'}
    pressure = {'argument','menace','suspense','melancholy','reveal'}
    destination = pressure if previous['kind'] in gentle else gentle if previous['kind'] in pressure else set()
    if not {row['kind'],following['kind']}<=destination:
        return False
    if following['end_frame']-row['start_frame']<12*FPS:
        return False
    seen = {clean(previous.get('evidence',''))}
    for item in (row, following):
        words = clean(item.get('evidence',''))
        if (item.get('decision_source')!='api_model' or item.get('music_treatment')!='enter'
                or item.get('evidence_type')!='D' or item.get('timing',{}).get('basis')!='speech'
                or len(words)<4 or words in seen or item['end_frame']-item['start_frame']<5*FPS):
            return False
        seen.add(words)
    return True


# An observation of a new action is stronger than a reaction shot or a camera
# description. Only consider what was actually recorded, never a model reason.
_ACTED_CHANGE = re.compile(
    r'发现|认出|找到|接住|抱起|拥抱|相拥|搂住|抱住|搀扶|扶起|救起|救下|护住|挡在|安抚|包扎|'
    r'递给|归还|放下武器|亮出|揭开|撕毁|摔碎|扔掉|夺走|拦住|跪下|倒地|冲出|挣脱')
_UNCONFIRMED_ACTION = re.compile(
    r'看不清|无法确认|似乎|也许|疑似|可能|准备|打算|假装|演练|排练|险些|'
    r'(?:没|未|并非|不曾|没有|不会|并无).{0,6}(?:' + _ACTED_CHANGE.pattern + r')')


def _closing_action_speech(row, sections):
    """Measure only contiguous, independent observations in the final cue."""
    if row.get('music_treatment')!='enter':
        return 0
    actions, lines = set(), set()
    frames = 0
    cursor = row['start_frame']
    for index in row.get('section_indexes',()):
        part = sections[index]
        start, stop = part['start_frame'], part['end_frame']
        if (start!=cursor or not part['score'] or part['kind']!=row['kind']
                or part.get('score_kind',part['kind'])!=row['kind']):
            return 0
        cursor = stop
        timing = part.get('timing',{})
        source = part.get('evidence_type') or ''
        basis = timing.get('basis')
        words = clean(part.get('evidence',''))
        if len(words)<4 or stop-start<FPS//2:
            continue
        if source=='D' and basis in ('speech','heard_trigger'):
            if words not in lines:
                lines.add(words)
                frames += stop-start
            continue
        if not (source=='V' and basis in ('edited_picture_cut','edited_picture')
                or (source=='V' or source.startswith('A')) and basis in ('retained_action_view','located_action')):
            continue
        shot = timing.get('picture_record_frames')
        if not shot or len(shot)!=2 or not shot[0]<=start<shot[1]:
            continue
        visible = min(stop,shot[1])-start
        if (visible>=FPS//2 and words not in actions and _ACTED_CHANGE.search(words)
                and not _UNCONFIRMED_ACTION.search(words)):
            actions.add(words)
            frames += visible
    return frames if cursor==row['end_frame'] and actions and lines and actions.isdisjoint(lines) else 0


def _passage_support(row, sections, protected=()):
    """Count timed evidence, not just the longest member chosen by cue_windows."""
    from music_sections import performance_change
    speech, images, shots = set(), set(), set()
    frames = 0
    powers = []
    entered = False
    expression = 0
    develops = closing_cut = spoken_choice = False
    protected_start = min((max(row['start_frame'],lo) for lo,hi in protected
                           if lo<row['end_frame'] and hi>row['start_frame']),default=row['end_frame'])
    last = None
    for index in row.get('section_indexes',()):
        part = sections[index]
        start,stop = part['start_frame'],min(protected_start,part['end_frame'])
        if last is not None and any(gap['kind']!=row['kind'] or gap.get('music_treatment')!='room'
                                    for gap in sections[last+1:index]):
            break
        last = index
        if (not row['start_frame']<=start<stop or part.get('score_kind',part['kind'])!=row['kind']
                or part['kind']!=row['kind'] or not part['score']):
            continue
        timing = part.get('timing',{})
        words = clean(part.get('evidence',''))
        if len(words)<4:
            continue
        if part.get('evidence_type')=='D' and timing.get('basis') in ('speech','heard_trigger'):
            speech.add(words)
            spoken_choice |= (stop-start>=FPS//2 and bool(_DECISION.search(words))
                              and not _UNCONFIRMED_CHOICE.search(part['evidence']))
        elif (part.get('evidence_type')=='V' or part.get('decision_source')=='retained_evidence'):
            shot = timing.get('picture_record_frames')
            if not shot or len(shot)!=2 or not shot[0]<=start<shot[1]:
                continue
            if part.get('evidence_type')=='V' and min(stop,shot[1])-start>=FPS//2 and timing.get('basis') in (
                    'edited_picture_cut','edited_picture','retained_action_view','located_action'):
                level = performance_change(row['kind'],part['evidence'])
                develops |= bool(images and words not in images and level>expression)
                expression = max(expression,level)
                closing_cut |= (level==2 and shot[0]==start==row['start_frame'] and shot[1]>=row['end_frame'])
            images.add(words)
            shots.add(tuple(shot))
        else:
            continue
        frames += stop-start
        powers.append(part['intensity'])
        entered |= part.get('music_treatment')=='enter' and start==row['start_frame']
    terminal = protected_start==sections[-1]['end_frame']
    return dict(frames=frames, spoken=len(speech), views=len(images), shots=len(shots), entered=entered,
                closing_action_speech_frames=_closing_action_speech(row,sections) if terminal else 0,
                expression=expression, develops=develops, closing_cut=closing_cut, spoken_choice=spoken_choice,
                rise=powers[-1]-powers[0] if powers else 0, terminal=terminal)


_DECISION = re.compile(
    r'决定|绝不|拒绝|不同意|不愿意|再也不|不再|放弃|退出|取消|作废|辞职|离开|分手|离婚|'
    r'^(?:我|我们|以后|那就)?不(?!知道|清楚|好意|错|舒服|够|见)[\u4e00-\u9fff]{1,3}了.{2,}|'
    r'我(?:宁愿|不会|一定|必须|只能)|别再|凭什么|休想')
_UNCONFIRMED_CHOICE = re.compile(
    r'[？?“「『]|(?:吗|呢|么|吧)[。！\s]*$|如果|要是|假如|万一|是否|听说|据说|[他她]说|'
    r'(?:并没有|没有|还没|未曾|不想|不打算).{0,5}(?:决定|放弃|拒绝|离开|退出|分手|取消)')


_DISPATCH = re.compile(
    r'(?:警报|告警|求救|遇袭|失联|出事|起火|突发|'
    r'(?:出现|发生|检测到|监测到|发现|接到).{0,12}(?:异常|险情|事故|袭击|危险|反应|威胁|火情|火灾|爆炸|泄漏|入侵)).{0,32}'
    r'(?:立刻|马上|立即|紧急|火速|赶紧|迅速|尽快).{0,6}'
    r'(?:出动|出发|救援|支援|增援|搜救|赶往|赶到|赶去|过去|前往|撤离|疏散|封锁|拦截)')
_DEPARTURE = re.compile(r'起跑|跑动|奔跑|跑开|跑出|跑向|跑远|跑离|奔向|冲出|冲向|快步离开|驶离|疾驰')


def _unconfirmed_dispatch_view(words):
    return _UNCONFIRMED_ACTION.search(words) or re.search(r'没|未|并非|并无|停止|不|即将|将要|欲|试图',words)


def _closing_dispatch(previous, row, support, sections, picture, observations):
    """A new call to action after the fight. Confirm both call and departure on screen."""
    at, end = row['start_frame'], row['end_frame']
    if (not observations or not picture or previous['kind']!='action' or previous['intensity']<3
            or row['kind']!='suspense' or not support['terminal'] or not support['entered']
            or support['spoken']!=1 or support['shots']<2 or not row.get('section_indexes')
            or at-previous['start_frame']<12*FPS or support['frames']!=end-at
            or end-at<max(6*FPS,music_window_minimum(row)) or row.get('music_treatment')!='enter'):
        return
    speech = sections[row['section_indexes'][0]]
    if (speech['start_frame']!=at or speech['intensity']<2 or speech.get('evidence_type')!='D'
            or speech.get('decision_source') not in ('local_model','api_model')
            or speech.get('timing',{}).get('basis') not in ('speech','heard_trigger')):
        return
    text = speech.get('evidence','')
    if (not _DISPATCH.search(clean(text)) or _UNCONFIRMED_CHOICE.search(text)
            or re.search(r'未(?!知)|没|并非|别(?:立刻|立即|马上)|不用|不要|不必|禁止|无需|演习|演练|模拟|'
                         r'误报|谎报|虚惊|解除|取消|撤销|假设|昨天|曾经|上次',text)):
        return
    if any(p['intensity']>2 or p['kind'] not in ('neutral','aftermath','suspense')
           for p in sections if at-2*FPS<p['end_frame']<=at):
        return
    cuts = {t for p in picture for t in (p.get('start_frame'),*p.get('source_shot_frames',()))}
    calls, moves = [], {}
    for obs in observations:
        t = obs.get('frame')
        if type(t) is not int or not at<=t<end:
            continue
        words = obs.get('text') or ''
        if _unconfirmed_dispatch_view(words):
            continue
        delta = obs.get('visual_change') or {}
        if re.search(r'通话|接听|呼叫|(?:对讲|通讯|通信|无线电|电话|耳麦).{0,8}(?:说|讲|喊|通报|汇报)',words):
            calls.append(t)
        elif _DEPARTURE.search(words) and (delta.get('area') or 0)>=.10 and (delta.get('mean') or 0)>=10:
            moves[t] = words
    for index in row['section_indexes']:
        part = sections[index]
        t, timing = part['start_frame'], part.get('timing',{})
        shot = timing.get('picture_record_frames') or ()
        if (t in moves and t in cuts and calls and min(calls)<t and part.get('evidence_type')=='V'
                and part.get('music_treatment')=='enter' and timing.get('basis')=='edited_picture_cut'
                and _DEPARTURE.search(part.get('evidence') or '') and not _unconfirmed_dispatch_view(part['evidence'])
                and len(shot)==2 and shot[0]==t and min(end,shot[1])-t>=FPS):
            if any(t+FPS//3<=u<shot[1] and moves[u]!=moves[t] for u in moves):
                return t


def _family_exchange(previous, row, sections, observations, protected):
    """A short form of address can open a sustained, separately filmed exchange."""
    at, end = row['start_frame'], row['end_frame']
    indexes = row.get('section_indexes', ())
    if (not observations or row['kind'] != 'warmth' or len(indexes) < 2
            or previous['kind'] not in ('reveal', 'suspense', 'argument', 'menace', CONFLICT_SCORE)
            or at - previous['start_frame'] < 12*FPS or end - at < 20*FPS
            or any(lo < end and hi > at for lo, hi in protected)):
        return False
    first, reply = (sections[i] for i in indexes[:2])
    turn = reply['start_frame']
    if (indexes[1] != indexes[0]+1 or first['start_frame'] != at or first['end_frame'] != turn
            or turn-at < 3*FPS or min(end, reply['end_frame'])-turn < 10*FPS
            or first.get('scene') != reply.get('scene') or reply.get('scene_change')
            or not re.fullmatch(r'妈|妈妈|爸|爸爸|娘|爹|哥|哥哥|姐|姐姐|奶奶|爷爷|外婆|外公', clean(first.get('evidence','')))
            or len(clean(reply.get('evidence',''))) < 4):
        return False
    for part in (first, reply):
        timing = part.get('timing', {})
        shot = timing.get('picture_record_frames') or ()
        if (part['kind'] != 'warmth' or part.get('score_kind','warmth') != 'warmth'
                or not part.get('score') or part.get('phase') or part['intensity'] > 2
                or part.get('decision_source') != 'local_model' or part.get('music_treatment') != 'enter'
                or part.get('evidence_type') != 'D' or timing.get('basis') != 'speech'
                or len(shot) != 2 or not shot[0] <= part['start_frame'] < shot[1]):
            return False
    if first['timing']['picture_record_frames'][1] > reply['timing']['picture_record_frames'][0]:
        return False
    views = {v['frame']: v.get('text') or '' for v in observations
             if type(v.get('frame')) is int and at <= v['frame'] < min(end, reply['end_frame'])}
    if (not views.get(at) or not views.get(turn) or views[at] == views[turn]
            or any(re.search(r'威胁|持刀|殴打|扇耳光|冷笑|嘲笑|怒吼|掐脖|推搡', text) for text in views.values())):
        return False
    # A cut and an affectionate term alone are not evidence of a release.
    care = re.compile(r'搀扶|扶住|扶.{0,5}手臂|拥抱|搂住|牵手|握住.{0,3}手|安慰|轻拍|抚摸')
    uncertain = re.compile(r'没有|未见|看不清|不像|疑似|似乎|并未|并非|拒绝|试图|想要')
    return (bool(care.search(views[turn])) and not uncertain.search(views[turn]) and
            any(turn < t < turn+6*FPS and re.search(r'微笑|笑着|含笑|放松|欣慰|点头笑', text)
                and not uncertain.search(text)
                for t, text in views.items()))


def _sustained_alarm(previous, row, sections, observations, protected):
    """A cutaway followed by a short spoken trigger and visible distress."""
    at, end = row['start_frame'], row['end_frame']
    ids = row.get('section_indexes', ())
    if (not observations or previous['kind'] not in ('warmth','light') or row['kind']!='suspense'
            or len(ids)<2 or ids[1]!=ids[0]+1 or at-previous['start_frame']<12*FPS
            or end-at<20*FPS or any(lo<end and hi>at for lo,hi in protected)):
        return False
    a,b=(sections[i] for i in ids[:2])
    t=b['start_frame']
    if (a['start_frame']!=at or a['end_frame']!=t or not 2*FPS<=t-at<=15*FPS
            or min(end,b['end_frame'])-t<10*FPS or a.get('scene')!=b.get('scene')
            or any(not x.get('score') or x['kind']!='suspense' or x.get('decision_source')!='local_model'
                   or x.get('phase') for x in (a,b))
            or a.get('evidence_type')!='V' or a.get('timing',{}).get('basis')!='edited_picture_cut'
            or a.get('music_treatment')!='carry' or b.get('music_treatment')!='enter'
            or b.get('evidence_type')!='D' or b.get('timing',{}).get('basis')!='speech'
            or b['intensity']<=a['intensity'] or not 2<=len(clean(b.get('evidence','')))<=4):
        return False
    first=a['timing'].get('picture_record_frames') or ()
    late=b['timing'].get('picture_record_frames') or ()
    if len(first)!=2 or len(late)!=2 or not at==first[0]<first[1]<=late[0]<=t<late[1]:
        return False
    evidence={v['frame']:v.get('text') or '' for v in observations if type(v.get('frame')) is int
              and at<=v['frame']<min(end,b['end_frame']) and not re.search(
                  r'似乎|可能|不清|未见|没有|假装|并非|并未|疑似',v.get('text') or '')}
    return bool(re.search(r'凝重|警觉|惊愕|震惊|神色一变|笑容消失',evidence.get(at,''))
                and any(late[0]<=f<late[1] and abs(f-t)<=FPS and re.search(
                    r'按.{0,3}胸|捂.{0,3}胸|捂嘴|踉跄|攥紧|浑身一颤|瞪大双眼',v) for f,v in evidence.items())
                and any(f>=max(t+3*FPS,late[1]) and re.search(
                    r'惊愕|惊恐|惊慌|惊惧|惊叫|震惊|含泪|落泪|颤抖|痛苦',v) for f,v in evidence.items()))


def _sustained_reply(support):
    return support['frames']>=10*FPS and support['spoken']>0 and support['views']>0


def _returns_to(previous, following):
    return bool(following and (previous['kind']==following['kind']
                or {previous['kind'],following['kind']}=={'warmth','light'}))


def _reconsider(previous, row, following, support, reply=None):
    """Offer a second audition. Only the later fit check may reuse a related recording."""
    elapsed = row['start_frame']-previous['start_frame']
    if not support['frames']:
        return ''
    prior, kind = previous['kind'],row['kind']
    frames = support['frames']
    voice, views = support['spoken'], support['views']
    length = f'{frames/FPS:g}秒'
    if (previous.get('return_kind')==kind and previous['end_frame']==row['start_frame']
            and elapsed>=music_window_minimum(previous) and _sustained_reply(support)):
        return f'短转折已结束，后续对白和画面共同确认{length}的新处境'
    if elapsed<7*FPS:
        return ''
    # Related palettes can share a recording, provided it suits the new
    # purpose. Do not grant that reuse without listening to the next passage.
    if (row.get('music_treatment')=='carry' and {prior,kind} in ({'light','warmth'},{'suspense','menace'})
            and previous['end_frame']==row['start_frame'] and elapsed>=12*FPS
            and frames>=18*FPS and voice and previous.get('evidence_type')=='D'
            and previous.get('timing',{}).get('basis')=='speech'
            and len(clean(previous.get('evidence','')))>=4 and row.get('evidence')!=previous.get('evidence')):
        return f'对白转入另一种持续{length}的情境，按新用途复核原曲'
    # A filmed outcome at the end need not be as long as a middle scene.
    # Require its own cut, an observed change and enough actual picture for a
    # playable phrase. A freeze or a generic reaction cannot meet these tests.
    minimum = max(4*FPS,music_window_minimum(row))
    if (support['terminal'] and support['entered'] and support['closing_cut']
            and frames>=minimum and elapsed>=12*FPS):
        return f'片尾实切镜头呈现新的表演结果，保留{length}收束段参与选配'
    contrast = (prior in _GENTLE)!=(kind in _GENTLE)
    if not contrast or 'neutral' in (prior,kind):
        return ''
    if support.get('contrast_frames'):
        return f"跨镜头和对白的主情绪转向持续{support['contrast_frames']/FPS:g}秒，保留首次转向"
    # The new role can begin within a shot and stay quiet to the end. Require
    # two playable phrases of distinct, timed evidence across picture and voice.
    closing = support['closing_action_speech_frames']
    if support['terminal'] and elapsed>=max(8*FPS,2*music_window_minimum(previous)) and closing>=2*minimum:
        return f'片尾动作和实录对白共同确认{closing/FPS:g}秒的情绪转向，按新处境选配'
    returning = _returns_to(previous,following)
    brief_return = returning and following['end_frame']-following['start_frame']<music_window_minimum(following)
    if (support['develops'] and support['expression']==2 and views>=2 and frames>=2*minimum
            and (support['rise']>0 or support['entered'] or support['terminal'] or brief_return)
            and (not returning or brief_return)):
        return f'连续画面中的表演逐步改变并持续{length}，按新的情绪比较音乐'
    if (support['entered'] and support['expression'] and support['spoken_choice']
            and frames>=minimum and elapsed>=12*FPS and row.get('music_treatment')=='enter'
            and (not returning or brief_return or reply and _sustained_reply(reply)
                 and following['start_frame']==row['end_frame'])):
        return f'首处转折得到表演和明确表态共同确认，按{length}戏点比较音乐'
    if frames>=10*FPS and voice and views and (support['entered'] and not returning or brief_return or frames>=18*FPS):
        return f'画面和对白共同确认持续{length}的转折，合并同向证据再选配'
    if (frames>=13*FPS and views and row.get('phase')=='mourning'
            and row.get('decision_source')=='retained_evidence' and (not returning or brief_return)):
        return f'失落的表演持续{length}，短回应不撤销这段转折'
    if (support['entered'] and frames>=13*FPS and support['shots']>=2 and views>=2
            and (not returning or brief_return)):
        return f'不同镜头持续{length}确认新的主情绪'
    if (support['terminal'] and support['entered'] and kind in ('melancholy','reveal','suspense')
            and frames>=6*FPS and support['rise']>=2 and support['shots']>=2 and views>=3):
        return f'结尾多处画面共同确认情绪逐步加强，按{length}完整收束段比较'
    return ''


def _turn(previous,row,following,*,support=None,reply=None):
    """Decide whether this point needs a different recording within a single scene."""
    kind, prior = row['kind'],previous['kind']
    at = row['start_frame']
    elapsed, span = at-previous['start_frame'],row['end_frame']-at
    marked = bool(row.get('beat_entrance'))
    if (prior in ('argument','menace',CONFLICT_SCORE) and kind=='suspense' and elapsed>=7*FPS and span>=8*FPS
            and row.get('timing',{}).get('basis') in ('speech','heard_trigger')
            and not (following and following['kind']==prior and span<12*FPS)
            and (row.get('formal_context') and row.get('phase')=='held_conflict'
                 or (previous['intensity']>row['intensity'] and support and support['spoken']
                     and support['frames']>=10*FPS))):
        return 'optional','交锋转入持续的观察或求证，减低推进力度并独立比较乐段'
    if (row.get('activity_phrase') and elapsed>=7*FPS and span>=7*FPS
            and row.get('music_treatment')=='enter'):
        return 'optional','独立动作段由实切和连续画面证实，按新的节奏重新比较音乐'
    if kind==prior and not marked:
        return 'hold','同一段戏的强弱变化，沿用原曲的起伏'

    # An expression can be intense without changing the stakes. In contrast,
    # an enacted threat, discovery or release can justify a short new passage.
    basis = row.get('timing',{}).get('basis')
    evidence = row.get('evidence_type')
    visual = evidence=='V' or basis in ('edited_picture','edited_picture_cut','picture_only')
    brief_reply = (basis in ('speech','caption_context') and
                   len(clean(row.get('evidence','')))<=2 and not row.get('phase'))
    decisive = (kind in ('action','danger',CONFLICT_SCORE) or row.get('phase') in _URGENT_PHASES
                or row.get('timing',{}).get('protected_action_frames'))
    # "Carry" can describe a musical intention even as the meaning of a
    # conversation reverses. Check whether the current recording supports
    # that sustained, directly located turn before committing to continuity.
    reversal = (kind in ('argument','menace','reveal') and prior in _GENTLE | {'romance'}
                and row['intensity']>=3 and span>=10*FPS and evidence=='D'
                and basis in ('speech','heard_trigger') and len(clean(row.get('evidence','')))>=4)
    source = row.get('decision_source')
    treatment = row.get('music_treatment')
    if support and support.get('confirmed_reversal') and elapsed>=12*FPS and prior in _GENTLE:
        return 'optional','实测对白与当下反应相合，后续不同镜头再次确认情绪转向'
    if support and not (marked or decisive or reversal or brief_reply):
        reason = _reconsider(previous,row,following,support,reply)
        if reason:
            return 'optional',reason
    room_turn = (source=='api_model' and treatment=='room' and (
        evidence=='D' and basis in ('speech','heard_trigger') and len(clean(row.get('evidence','')))>=4
        or (evidence=='V' or (evidence or '').startswith('A')) and basis in ('located_action','retained_action_view')))
    if (not marked and not decisive and source in ('local_model','api_model')
            and treatment in ('room','carry') and not reversal and not room_turn):
        return 'hold','剧情判断建议延续当前配乐'
    forceful = ((kind in ('argument','menace') and row['intensity']>=2)
                or (kind in ('reveal','suspense') and row['intensity']>=3))
    strong = decisive or (forceful and not visual and not brief_reply)
    if marked or strong:
        # A same-mood accent just before a real scene cut belongs to the
        # outgoing phrase. Leave room for the music on the incoming picture.
        if marked and kind==prior and not decisive and span<7*FPS:
            return 'hold','短暂重拍留在原曲，避免紧接下一次换曲'
        minimum = 4*FPS if marked else music_window_minimum(row)
        if span>=minimum and elapsed>=min(4*FPS,minimum):
            return 'change','强情节重拍' if marked else '关键情节转折'
        return 'hold','强情节过短，保留前后乐句'

    if brief_reply:
        return 'hold','短应答没有单独改变剧情走向'
    # A disclosure and its reaction form one passage even when the story
    # returns to the earlier question afterwards. Anchor it on the disclosure.
    if (kind=='reveal' and not visual and basis in ('speech','caption_context','heard_trigger')
            and len(clean(row.get('evidence','')))>=4 and elapsed>=7*FPS and span>=7*FPS):
        return 'change','新信息揭晓并持续影响后续情节'
    if elapsed>=7*FPS and (span<10*FPS or elapsed<12*FPS) and _sustained_entry(previous,row,following):
        return 'optional','相邻两段独立对白共同改变原处境，从首句比较新配乐'
    # Give an established cue time to play. Brief changes of colour, including
    # an A-B-A reaction, belong in its internal shape, not separate auditions.
    if elapsed<12*FPS:
        return 'hold','当前乐句刚建立，普通情绪波动沿用原曲'
    if following and following['kind']==prior and span<18*FPS:
        return 'hold','短暂反应后回到原处境'
    minimum = 12*FPS if kind=='neutral' else 10*FPS
    if visual:
        # A change inferred only from a face or shot size needs sustained
        # support. A settled return from conflict can use a quieter cue.
        minimum = (13 if kind in _GENTLE and prior not in _GENTLE else 18)*FPS
    if span<minimum:
        return 'hold','画面变化不足以单独换曲' if visual else '新情绪尚未持续成段'
    return 'optional','主情绪已持续转变，新段仍克制铺底' if room_turn else '持续的主情绪变化'


def _spoken_setup(opening,main,start,sections,subtitles):
    """One neutral lead-in to a challenge can be the pickup of the same cue."""
    at=main['start_frame']
    if (opening['kind']!='neutral' or opening['intensity']>1
            or opening.get('music_treatment') not in (None,'carry')
            or opening.get('timing',{}).get('basis') not in ('speech','heard_trigger')
            or opening.get('evidence_type')!='D' or main.get('evidence_type')!='D'
            or main.get('music_treatment')!='enter' or main.get('phase') in _URGENT_PHASES
            or main['end_frame']-at<max(12*FPS,2*(at-start))):
        return False
    # Do not overwrite an actual turn, a decision or an observed action
    # merely because it shares a neutral score label with an introduction.
    for part in sections:
        if part['end_frame']<=start or part['start_frame']>=at:
            continue
        if (part['kind']!='neutral' or part.get('phase') or part.get('activity_phrase')
                or part.get('music_treatment') in ('enter','beat')
                or part.get('timing',{}).get('protected_action_frames')
                or _DECISION.search(clean(part.get('evidence') or ''))):
            return False
    # Wrapped subtitles of one utterance are a single setup. Two complete
    # lines can establish their own exchange even within the same few seconds.
    spoken={c.get('line') for c in subtitles if c.get('evidence')!='caption_only'
            and start<=c.get('speech_start_frame',round(c['start_s']*FPS))<at}
    return not spoken or spoken=={opening.get('trigger_line')}


def _score_opening(local,beats_at,start,sections,subtitles,protected):
    """Choose a single developing cue for a short establishing shot and its main scene."""
    if len(local)<2:
        return
    opening,main=local[:2]
    lead=main['start_frame']-opening['start_frame']
    at=main['start_frame']
    # Include the unscored establishing picture and deduct the two handles
    # that would actually be heard under another song.
    duration=at-start
    solo=duration-CROSSFADE_FRAMES//2*(1+int(bool(start)))
    if (any(start<=b<=at for b in beats_at) or any(a<=at and b>start for a,b in protected)
            or opening.get('activity_phrase') or opening.get('phase')
            or opening.get('music_treatment')=='beat'):
        return
    # A few frames establishing a room cannot own the music for a sustained
    # challenge that follows immediately. Preserve the *actual* dramatic
    # attack in the receipt, but don't cut a tiny first recording for it.
    if (0<lead and solo<8*FPS and opening['kind'] in ('neutral','suspense','menace')
            and main['kind'] in ('argument','menace',CONFLICT_SCORE)
            and main.get('timing',{}).get('basis') in ('speech','heard_trigger')
            and main.get('music_treatment') in ('enter','beat') and main['intensity']>=2
            and main['end_frame']-main['start_frame']>=10*FPS and not main.get('change_reason')
            and len(clean(main.get('evidence') or ''))>=4):
        short=duration<4*FPS and opening.get('music_treatment')!='enter'
        if short or _spoken_setup(opening,main,start,sections,subtitles):
            pickup=dict(frame=at,prior_kind=opening['kind'])
            if not short:
                pickup.update(basis='spoken_setup',solo_frames=max(0,solo))
            local[:2]=[dict(main,start_frame=opening['start_frame'],
                            opening_pickup=pickup,arc=main['arc'] if short else 'build',
                            reason='短开场后立即进入持续交锋，以交锋确定首曲。'+main['reason'])]
            return
    if opening['kind']!='neutral':
        return
    if (opening.get('formal_context') and main['kind']=='suspense' and lead<12*FPS
            and main['end_frame']-main['start_frame']>=12*FPS
            and main.get('timing',{}).get('basis') in ('speech','heard_trigger')
            and main.get('music_treatment') in ('enter','carry') and not main.get('change_reason')
            and main['start_frame'] not in beats_at):
        local[:2]=[dict(main,start_frame=opening['start_frame'],arc='build',formal_context=True,
                        opening_pickup=dict(frame=main['start_frame'],prior_kind=opening['kind']),
                        reason='事务交涉开场紧接持续的试探，克制铺向已核实的转折。'+main['reason'])]
        return
    if (lead>=12*FPS or main['start_frame'] in beats_at or main.get('change_reason')
            or main['kind'] not in ('suspense','light','warmth','melancholy','argument')
            or main['kind']=='argument' and main.get('music_treatment')!='carry'
            or main['intensity']>1 or main.get('phase') or main.get('music_treatment')=='room'
            or main['end_frame']-main['start_frame']<max(18*FPS,lead*2)):
        return
    local[:2]=[dict(main,start_frame=opening['start_frame'],arc='build',
                    reason='从环境交代铺向本场主要情绪。'+main['reason'])]


def _entrances(sections, subtitles, beats, markers, picture, lines, decisions=None,protected=(),spoken_turns=(),observations=()):
    from music_passages import long_contrast,rebase_after_cut,dramatic_exchange
    boundaries, shifted, time_cuts = _story_changes(sections, beats, lines, picture)
    end = sections[-1]['end_frame']
    starts = sorted(t for t in boundaries if 0<=t<end)
    runs = []
    for cue in cue_windows(sections,subtitles):
        move = shifted.get(cue.get('trigger_line'))
        if move and move[0] < cue['end_frame']:
            cue = dict(cue,start_frame=move[0],change_reason=move[1])
        runs.append(cue)
    beats_at = {v['frame'] for v in markers}
    entrances = []
    for a,b in zip(starts, [*starts[1:], end]):
        # Preserve real scenes even if they have the same mood or start
        # with an unscored establishing view. Carrying across ordinary
        # dialogue gaps is still allowed inside a scene.
        local = []
        for item in runs:
            start,stop = max(a,item['start_frame']), min(b,item['end_frame'])
            if stop<=start:
                continue
            if start==a and item['start_frame']<a and any(x['start_frame']==a for x in runs):
                continue
            row=dict(item,start_frame=start,end_frame=stop)
            if local and row['kind']==local[-1]['kind'] and start not in beats_at and not row.get('activity_phrase'):
                prior=local[-1]
                if row['intensity']!=prior['intensity']:
                    prior['arc']='build' if row['intensity']>prior['intensity'] else 'release'
                prior['section_indexes']=prior['section_indexes']+row['section_indexes']
                prior['end_frame']=stop
            else:
                local.append(row)
        base = next(s for s in sections if s['start_frame']<=a<s['end_frame'])
        opening = local[0]['start_frame'] if local else b
        establishing = base.get('timing',{}).get('basis')=='scene_picture' and a>0
        if not local or (opening-a>=MIN_MUSIC_FRAMES['neutral'] and not establishing):
            local.insert(0,dict(base,start_frame=a,end_frame=opening,kind='neutral',score_kind='neutral',
                                intensity=1,arc='steady',reason='新场环境交代，克制铺底'))
        rebase_after_cut(local,sections,a,beats_at,protected,FPS)
        _score_opening(local,beats_at,a,sections,subtitles,protected)
        # React to genuine escalations inside a long, otherwise uniform
        # passage. A marker never displaces a scene or a later reversal.
        for at in sorted(beats_at):
            for i,row in enumerate(local):
                if (row['kind'] in ('argument','menace',CONFLICT_SCORE,'danger','action')
                        and row['start_frame']+4*FPS<=at<=row['end_frame']-4*FPS):
                    local[i:i+1]=[dict(row,end_frame=at),dict(row,start_frame=at)]
                    break
        evidence=[_passage_support(row,sections,protected) for row in local]
        chosen=[]
        for i,row in enumerate(local):
            at=row['start_frame']
            if at in beats_at:
                row['beat_entrance']=True
            if not chosen:
                boundary = 'opening' if not a else 'time' if a in time_cuts else 'scene'
                chosen.append(dict(row,start_frame=a,hard_boundary=bool(a),change_reason=boundaries[a],
                                   narrative_boundary=boundary))
                continue
            previous=chosen[-1]
            support=evidence[i]
            if previous.get('resolve_at') is not None:
                if at<previous['resolve_at']:
                    continue
                if at==previous['resolve_at']:
                    chosen.append(dict(row,narrative_boundary='turn',hard_boundary=False,
                                       change_reason='短转折结束，重新进入已确认的稳定情境'))
                    continue
            if previous['kind'] in ('warmth','light','romance') and at-previous['start_frame']>=10*FPS:
                exchange=dramatic_exchange(local,sections,evidence,i,protected,beats_at,FPS)
                if exchange and exchange['end_frame']-at>=music_window_minimum(exchange):
                    chosen.append(dict(exchange,hard_boundary=False,narrative_boundary='turn'))
                    continue
            sustained=long_contrast(local,evidence,i,protected,beats_at,FPS)
            if sustained:
                support['contrast_frames']=sustained
            # Short reaction / reverse shots can split one sustained reversal.
            # A matched speech onset, an observed reaction and a second, distinct
            # shot carrying the consequence are all required in the same scene.
            if (spoken_turns and row['kind'] in ('reveal','suspense','menace')
                    and support['entered'] and support['views'] and support['frames']>=FPS
                    and any(at<=t<min(at+FPS,row['end_frame']) for t in spoken_turns)):
                for nxt,proof in zip(local[i+1:],evidence[i+1:]):
                    moment=nxt['start_frame']
                    if moment-at>16*FPS or any(lo<nxt['end_frame'] and hi>at for lo,hi in protected):
                        break
                    if (nxt['kind'] in ('suspense','menace','danger','argument','reveal')
                            and proof['entered'] and proof['views'] and proof['frames']>=FPS
                            and moment-at>=music_window_minimum(row)
                            and nxt.get('timing',{}).get('basis')=='edited_picture_cut'
                            and nxt.get('evidence')!=row.get('evidence')):
                        support['confirmed_reversal']=dict(reaction_frame=at,confirmation_frame=moment)
                        break
            following=local[i+1] if i+1<len(local) else None
            reply=evidence[i+1] if following else None
            choice,why=_turn(previous,row,following,support=support,reply=reply)
            if choice=='hold' and _family_exchange(previous,row,sections,observations,protected):
                choice,why='optional','称呼后有持续的亲人对话，关切和释然的反应共同确认情绪转向'
            if choice=='hold' and _sustained_alarm(previous,row,sections,observations,protected):
                choice,why='optional','表情转沉，接着的短对白、身体反应和后续镜头共同确认不安持续'
            if choice=='hold' and not following:
                departure=_closing_dispatch(previous,row,support,sections,picture,observations)
                if departure is not None:
                    support['departure_frame']=departure
                    choice,why='optional','动作收束后紧急通报开启新任务，通话和出动镜头共同确认转入悬念'
            if choice=='hold':
                if decisions is not None:
                    decisions.append(dict(frame=at,kind=row['kind'],continued_from=previous['start_frame'],
                                          supported_frames=support['frames'],music_treatment=row.get('music_treatment'),
                                          reason=why))
                continue
            if (choice=='optional' and _returns_to(previous,following) and following['start_frame']==row['end_frame']
                    and support['entered'] and support['spoken_choice'] and support['expression']
                    and _sustained_reply(reply)):
                row['return_kind']=following['kind']
            row['turn_support']=support
            row.setdefault('change_reason',why+'。'+(row.get('score_reason') or row.get('reason','')))
            row['hard_boundary']=choice=='change'
            row['narrative_boundary']='turn'
            if beats:
                _gentle_lead_in(previous,row,sections,beats)
            chosen.append(row)
        entrances.extend(chosen)
    return entrances


_RULES = re.compile(r'规矩|规章|纪律|规定|守则|禁令|条例|严格遵守|事先警告|必须记住')
_RESTRICTION = re.compile(r'(?:严禁|禁止|不得|不许|不准|绝不能|绝对不能|千万不能|不能擅自).{0,6}'
                          r'(?:靠近|进入|越过|接触|过问|打听|透露|外传|泄露|翻阅|查看|插手|干涉|碰触|带走)')
_ADMONISH = re.compile(r'(?:抬手|伸手|手指|举手)(?:直指|前指|指向|指着)|指人|指着对方|拍桌警告|厉声训斥')
_ASSENT = re.compile(r'明白|记住|知道了|听懂|懂了|放心|保证|照办|遵守')
_PRIVATE_INTENT = re.compile(r'^(?:我们?)?(?:要|还要|会|得|必须|一定|非得|决心|暗中|偷偷|悄悄|打算|务必).{0,10}'
                             r'(?:追查|查清|查明|调查|查出|弄清|找出|揭开|拿到证据|揭穿|揪出|潜入|混进|跟踪|试探|套出)')
_ROUTINE_OR_RETRACTED = re.compile(r'安全须知|安全规定|安全培训|当心|小心|受伤|事故|取消|解除|解禁|作废|'
                                   r'并非|并没有|不是|没有这|从来没有|开玩笑|说着玩|不再禁止')


def _warning_underscore(window, sections, speech, observations, protected):
    """Reconsider a neutral cue only after a brief private turn was folded into it."""
    from music_sections import (_OFFICIAL_ROLE, _WORKPLACE, _REPORTED, _INDIRECT_TURN, _indirect_turn,
                                _enacted, PAST_REPORT, WARM, CARE_OFFER)
    indexes = window['section_indexes']
    if len(indexes) != 2 or window['kind'] != 'neutral' or window['intensity'] != 1:
        return
    lead, tail = (sections[i] for i in indexes)
    start, turn, end = lead['start_frame'], tail['start_frame'], tail['end_frame']
    if (start != window['start_frame'] or end > window['end_frame'] or turn-start < 16*FPS
            or lead.get('scene') != tail.get('scene') or tail.get('scene_change') or tail.get('timing', {}).get('transition_before')
            or not 0 < end-turn < 7*FPS or lead['kind'] != 'neutral' or tail['kind'] != 'suspense'
            or tail['intensity'] < 2 or any(lo < end and hi > start for lo, hi in protected)
            or any(not s.get('score') or s.get('phase') or s.get('score_kind') != s['kind']
                   or s.get('decision_source') != 'local_model' or s.get('evidence_type') != 'D'
                   or s.get('music_treatment') != 'enter' or s.get('timing', {}).get('basis') != 'speech'
                   for s in (lead, tail))):
        return
    heard = [a for a in speech if start <= a.at < end]
    if (not heard or heard[0].at != start or not any(a.at == turn for a in heard)
            or any(not a.measured or a.end > end or a.voice != 'live' and (a.at < turn or a.voice != 'internal') for a in heard)
            or len({a.scene for a in heard if a.scene}) > 1
            or any(a.transition for a in heard[1:]) or any(a.end > b.at for a, b in zip(heard, heard[1:]))):
        return
    visible = [v for v in observations if start <= v['frame'] < end]
    if any(FAMILY_CARE.search(a.text) or CARE_OFFER.search(a.text) for a in heard) or any(
            WARM.search(v['text']) or JOKE.search(v['text']) for v in visible):
        return
    # A later intention may confirm the tension. It cannot supply an earlier
    # warning or move its onset. Keep third-party reports and negations out.
    intents = [a for a in heard if a.at >= turn and a.speaker and _PRIVATE_INTENT.search(a.text)
               and not (PAST_REPORT.search(a.text) or _REPORTED.search(a.text)
                        or re.search(r'不[要用想必能会再敢愿去]|没有|别去|无须|无需|如果|据说|转告|已经', a.text))]
    if len({a.speaker for a in intents}) != 1:
        return
    actor = intents[0].speaker
    for i, (rules, ban, reply) in enumerate(zip(heard, heard[1:], heard[2:])):
        if (rules.at-start < 5*FPS or not 0 <= turn-reply.end <= 4*FPS or rules.end-rules.at + ban.end-ban.at < 6*FPS
                or ban.at-rules.end > 2*FPS or reply.at-ban.end > 4*FPS or not ban.speaker
                or ban.speaker == actor or rules.speaker not in ('', ban.speaker) or reply.speaker not in ('', actor)
                or any(_indirect_turn(a) for a in (rules, ban, reply))
                or _ROUTINE_OR_RETRACTED.search(rules.text + ban.text) or re.search(r'不明白|没听懂|不放心|做不到|不接受|不同意', reply.text)
                or not _RULES.search(rules.text) or not _RESTRICTION.search(ban.text) or not _ASSENT.search(reply.text)):
            continue
        speakers = {a.speaker for a in heard[:i]}
        views = [v['text'] for v in visible if rules.at <= v['frame'] < ban.end
                 and not _INDIRECT_TURN.search(v['text']) and not _REPORTED.search(v['text'])]
        if (not {actor, ban.speaker} <= speakers or not (_OFFICIAL_ROLE.search(ban.speaker)
                or any(_WORKPLACE.search(v) for v in views)) or not any(_enacted(_ADMONISH, v) for v in views)):
            continue
        # Keep both editorial boundaries and the neutral lead-in, including
        # the crossfade handle. Only the within-cue matching target changes.
        offset = rules.at - window['render_start']
        for j, phase in enumerate(window['section_shape']):
            if (phase['kind'] == 'neutral' and phase['start_offset_frame'] < offset
                    and phase['end_offset_frame'] == turn-window['render_start']):
                window['section_shape'][j:j+1] = [
                    dict(phase, end_offset_frame=offset),
                    dict(phase, start_offset_frame=offset, kind='menace', intensity=2)]
                reason = '先给交谈留空间，现场连续警告后才逐步增加压力，沿用同一首曲子收束'
                window.update(kind='menace', score_kind='menace', formal_context=True, arc='build',
                              reason=reason, change_reason=reason,
                              turn_support=dict(window.get('turn_support') or {}, warning_frame=rules.at,
                                                restriction_frame=ban.at, response_frame=reply.at, intent_frame=intents[0].at))
                return


def continuous_windows(sections, subtitles, tail_frames, beat_candidates=(), *, story_beats=(),picture=(),lines=(),decisions=None,
                       protected=(),spoken_turns=(),observations=(),recording_plan=None):
    """Keep scene changes and sustained dramatic turns on the final picture clock."""
    if not sections:
        return []
    if observations:
        from music_passages import activity_phrases
        actions=activity_phrases(sections,picture,observations,protected,FPS)
        sections=[dict(s,activity_phrase=actions[s['start_frame']]) if s['start_frame'] in actions
                  else s for s in sections]
    entrances = _entrances(sections,subtitles,story_beats,beat_candidates,picture,lines,decisions,protected,spoken_turns,observations)
    if observations and (recording_plan is None or recording_plan.get('enabled')):
        from music_passages import combat_phrases
        combat_phrases(entrances,sections,picture,observations,protected,FPS)
    if recording_plan is not None:
        from music_phrasing import plan_recordings
        entrances=plan_recordings(entrances,sections,subtitles,picture,lines,story_beats,protected,recording_plan,FPS)
        if decisions is not None:
            # Do not report an old "continue" vote at the same frame where
            # the phrase pass has now proposed an independent recording.
            fresh={w['start_frame'] for w in entrances if w.get('prefer_distinct')}
            decisions[:]=[d for d in decisions if d['frame'] not in fresh]
    windows=phrase_windows(entrances,sections,subtitles,tail_frames)
    if (observations and lines and subtitles and (recording_plan is None or recording_plan.get('enabled'))
            and any(w['kind']=='neutral' and w.get('decision_source')=='local_model'
                    and len(w['section_indexes'])==2 for w in windows)):
        from music_sections import _dialogue
        speech = _dialogue(lines, subtitles, story_beats, sections[-1]['end_frame'])
        for window in windows:
            _warning_underscore(window, sections, speech, observations, protected)
    # Later reaction decisions still point to the old cue if a previously
    # merged phrase has just been given its own recording.
    if decisions is not None:
        for window in windows:
            if window.get('prefer_distinct'):
                for d in decisions:
                    if window['start_frame']<d['frame']<window['end_frame']:
                        d['continued_from']=window['start_frame']
    return windows


def phrase_windows(entrances,sections,subtitles,tail_frames):
    """Reserve real source handles after all editorial entrances are known."""
    windows = []
    end = sections[-1]['end_frame'] + tail_frames
    for i,lead in enumerate(entrances):
        start = lead['start_frame'] if i else 0
        stop = entrances[i+1]['start_frame'] if i+1 < len(entrances) else end
        left = min(CROSSFADE_FRAMES//2,(start-windows[-1]['start_frame'])//2) if i else 0
        # Very short adjacent cuts may have to share an entrance. Audition
        # its pickup now, so no unmeasured source is added at assembly time.
        if i and stop-start<=2:
            left=max(left,min(start,3))
        right = 0
        if i+1 < len(entrances):
            next_stop = entrances[i+2]['start_frame'] if i+2 < len(entrances) else end
            right = min(CROSSFADE_FRAMES//2,max(1,(next_stop-stop)//2))
        indexes = [j for j,s in enumerate(sections) if s['start_frame']<stop and s['end_frame']>start]
        window = dict(lead,start_frame=start,end_frame=stop,section_indexes=indexes,
                      render_start=start-left,render_end=stop+right,dialogue_density=speech_density(subtitles,start,stop))
        if lead.get('score_intensity'):
            window.update(dramatic_intensity=lead['intensity'], intensity=lead['score_intensity'])
        window['section_shape'] = [dict(start_offset_frame=max(s['start_frame'],start-left)-(start-left),
            end_offset_frame=min(s['end_frame'],stop+right)-(start-left),
            kind=s.get('score_kind',s['kind']) if s['score'] else 'neutral',
            intensity=s.get('score_intensity',s['intensity']) if s['score'] else 1,narrative_kind=s['kind'])
            for s in sections if s['start_frame']<stop+right and s['end_frame']>start-left]
        activity=lead.get('activity_phrase') or {}
        if activity.get('activity')=='combat':
            for phase in window['section_shape']:
                if start<=start-left+phase['start_offset_frame']<activity['release_frame']:
                    phase['kind']='action'
        windows.append(window)
    return windows


_STOP_MUSIC = re.compile(
    r'(?:背景音乐|背景乐|配乐|音乐|BGM)[\s：:，,]*(?:突然|骤然|随即|逐渐|立刻|瞬间)?'
    r'(?:戛然而止|骤(?:然)?停|停(?:止|下|顿|掉)|消失|留白|静音|切断|中断|淡出至静音|渐弱至无声|断掉)'
    r'|(?:停掉|停止|切断|暂停|关掉|撤掉|停|无)\s*(?:背景音乐|背景乐|配乐|音乐|BGM)|停乐',re.I)
_STOP_LENGTH = re.compile(r'([0-9]+(?:\.[0-9]+)?|半|一|二|两|三|四|五|六|七|八|九|十)\s*(?:秒|s\b)',re.I)
_CHINESE_SECONDS = dict(zip('半一二两三四五六七八九十',(.5,1,2,2,3,4,5,6,7,8,9,10)))


def script_music_pauses(lines, subtitles, frames):
    """Only production directions attached to retained script lines authorize silence."""
    times = {}
    for cue in subtitles:
        if cue.get('line') is None:
            continue
        start = cue.get('speech_start_frame',round(cue['start_s']*FPS))
        end = cue.get('speech_end_frame',round(cue['end_s']*FPS))
        before,after = times.get(cue['line'],(start,end))
        times[cue['line']] = min(before,start),max(after,end)
    found = []
    for i,(start,end) in times.items():
        if not 1<=i<=len(lines):
            continue
        line = lines[i-1]
        for name,at in (('action_before',start),('transition_before',start),('action_after',end)):
            for clause in re.split(r'[。；;\n]',line.get(name) or ''):
                match = _STOP_MUSIC.search(clause)
                if (not match or re.search(r'(?:不(?:要|会|能|曾|让)?|没有|并未|未)\s*$',clause[:match.start()])
                        or re.search('手机|耳机|播放器|音箱|收音机|唱片机',clause)
                        and not re.search('背景乐|配乐|BGM',clause,re.I)):
                    continue
                amount = _STOP_LENGTH.search(clause[match.end():match.end()+16])
                value = amount[1] if amount else '1'
                seconds = _CHINESE_SECONDS[value] if value in _CHINESE_SECONDS else float(value)
                at = max(0,min(frames,int(at)))
                stop = min(frames,at+round(min(5.,seconds)*FPS))
                if stop>at:
                    found.append(dict(start_frame=at,end_frame=stop,line=i,evidence=clause.strip(),field=name))
    merged = []
    for item in sorted(found,key=lambda row:row['start_frame']):
        if merged and item['start_frame']<=merged[-1]['end_frame']:
            old = merged[-1]
            old['end_frame'] = min(old['start_frame']+5*FPS,max(old['end_frame'],item['end_frame']))
        else:
            merged.append(item)
    return [dict(row,start_s=row['start_frame']/FPS,end_s=row['end_frame']/FPS,
                 kind='script_pause',trigger_line=row['line'],reason=row['evidence']) for row in merged]


def uncovered_intervals(start, end, covered):
    cursor = start
    for a,b in sorted(covered):
        if b<=cursor or a>=end:
            continue
        if a>cursor:
            yield cursor,a
        cursor = max(cursor,b)
    if cursor<end:
        yield cursor,end
