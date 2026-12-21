"""Independent evidence for dialogue cutaways. All record indices are 25 fps."""
import math
import re

import numpy as np

from local_evidence import clean
from picture_join import frame_count, hard_cuts, native_range, seam, spoken
from shot_continuity import _unpack


DETAIL = re.compile(r'合同|证件|证书|账单|报表|订单|短信|消息|照片|手机|屏幕|录音|视频|戒指|手表|礼物|盒子|钥匙|银行卡|文件|签名|收据|证明|报告|清单|项链|信封|遗嘱|亲子鉴定|[零一二三四五六七八九十百千万亿\d]+元')
TURN = re.compile(r'为什么|怎么|凭什么|竟然|居然|原来|到底|难道|承认|撒谎|骗|根本|不是|没想到|惊|怒|震|冷笑|反应|愣|颤|[?!？！]')
IDENTITY = re.compile(r'身份|亲生|亲父|亲妈|真相|就是我|原来是|冒充|继承人|失散|身世|真名')
_UNCLEAR = re.compile(r'不清|无法辨|难以辨|看不到|认不出|不确定|疑似|猜测|存疑|无法确认|'
                      r'(?:没有?|无|未见)(?:明显|清晰|明确)?(?:变化|反应|新增|新信息)|仅闭口|只是闭口|'
                      r'口型冲突|动作倒跳|提前揭示|仅换机位|收益相当|没有增益')
_DISPLAY = re.compile(r'屏幕|手机|聊天|短信|信息框|界面|文字|消息|金额|数字')
_FUTURE = re.compile(r'取消|发送|删除|支付成功|到账|已签|签完|转账|接收|[0-9０-９]{2,}|[一二三四五六七八九十百千万亿]+元')
_MOTION = re.compile(r'抬|收|转|偏|移|避|缩|皱|睁|瞪|笑|变|僵|愣|怔|惊|退|握|攥|松|颤|低头|垂|咬|抿')
_UNRELIABLE_ROLE = re.compile(r'旁白|画外|内心|心声|众人|齐声|同学们|群众|[、/和]|[Oo][Ss]|[Vv][Oo]')


def start(clip):
    return round(clip['record_start_s']*25)


def end(clip):
    return start(clip) + clip['record_length_frames']


def words_and_turns(cuts, groups, beats, report=None):
    """Index only words actually retained on the dialogue track, not the script."""
    by_line = {b['line']:b for b in beats}
    unresolved = {r['line'] for r in (report or {}).get('speech_evidence',{}).get('lines',())
                  if r.get('gaps') or r.get('confidence') in ('unplaced','review')}
    words, references = {}, {}
    for clip in cuts:
        if not clip.get('has_audio', True):
            continue
        pos = start(clip)
        for group in groups:
            row, line = group['row'], group['line']
            beat = by_line.get(line)
            if (not beat or line in unresolved or row['path'] != clip['path'] or row.get('frame_clock_drift')
                    or group['b'] <= clip['source_in_s'] or group['a'] >= clip['source_out_s']):
                continue
            actual = []
            for text,a,b in row['units']:
                if not (max(group['a'],clip['source_in_s'])-1e-6 <= a < b
                        <= min(group['b'],clip['source_out_s'])+1e-6):
                    continue
                first = pos + math.floor((a-clip['source_in_s'])*25+1e-6)
                last = pos + math.ceil((b-clip['source_in_s'])*25-1e-6)
                if (last>end(clip) or first < round(beat['record_start_s']*25)-1 or
                        last > round(beat['record_end_s']*25)+1):
                    continue
                actual.append((text,first,last,a,b))
            if actual:
                words.setdefault(line,[]).extend((t,u,v) for t,u,v,_,_ in actual)
                a,b = actual[0][3], min(actual[0][3]+.8,actual[-1][4])
                if (b-a>=.36 and row.get('picture_evidence') and not row.get('local_dialogue_repairs')
                        and not any(a < f/row['fps'] < b for f in hard_cuts(row))):
                    references.setdefault(line,dict(path=row['path'],source_in_s=a,source_out_s=b,
                                                    speaker=beat['speaker'],line=line))
    return words,references


def heard(words, line, until):
    return ''.join(t for t,_,b in words.get(line,()) if b<=until)


def role(speaker):
    return re.split(r'[（(：:]',speaker or '')[0].strip()


def listener(beat, neighbors, references, preferred=None):
    """A reference from a distinct recorded speaker, never an inferred name."""
    speaker = role(beat['speaker'])
    known = {}
    for other in neighbors:
        if not other or other['line'] not in references:
            continue
        person = role(other['speaker'])
        if (not person or not speaker or person==speaker
                or _UNRELIABLE_ROLE.search(other['speaker']+beat['speaker'])):
            continue
        ref = references[other['line']]
        if preferred is None or ref['path']==preferred:
            known[person] = ref
    return next(iter(known.values())) if len(known)==1 else None


def local_change(row, lo, hi):
    """Measure a sustained local change of state, not a uniform flash or a pan."""
    evidence = row.get('picture_evidence') or {}
    if (not evidence.get('_signature') or not 0<=lo<hi<=row['n'] or hi-lo<6
            or evidence.get('frame_count')!=row['n']
            or any(lo<c<hi for c in hard_cuts(row))
            or any(e['in_frame']<hi and e['out_frame']>lo and e.get('confidence',0)>=.8
                   for e in evidence.get('anomalies',()))):
        return None
    luma = _unpack(evidence['_signature'],row['n'])[lo:hi,:864].astype(np.int16)
    delta = luma - np.median(luma[:2],axis=0)
    delta -= np.median(delta,axis=1,keepdims=True)
    patches = np.count_nonzero(np.abs(delta)>=18,axis=1)
    # One transient at a seam, compression noise or a static listening face
    # does not establish an actual reaction.
    count = max(3,round(float(row['fps'])*.12))
    hits = np.flatnonzero(np.convolve((patches>=6).astype(int),np.ones(count,dtype=int),'valid')==count)
    onset = int(hits[0]) if len(hits) else None
    peak = int(max(patches))
    settled = int(np.median(patches[-count:]))
    return dict(peak_cells=peak, settled_cells=settled,
                onset_frame=lo+onset if onset is not None else None,
                response=bool(onset is not None and onset>=2 and peak<350 and settled>=5
                              and np.count_nonzero(np.abs(luma[-1]-luma[-2])>15)<24))


def original_safe(row,lo,hi):
    """Protect even a brief action that returns to its initial pose."""
    change = local_change(row,lo,hi)
    if change is None or change['peak_cells']>=95:
        return False
    # A localized insert, such as a raised object or a glance that returns,
    # can be absent at both the first and last sampled frames.
    return not (change['peak_cells']>=15 and change['settled_cells']<=4)


def priority(item):
    index,_,beat,_,_,_,joins = item
    heard_text = beat['heard']
    if beat.get('split_kind'):
        rank = 2
    elif DETAIL.search(heard_text) or IDENTITY.search(heard_text):
        rank = 0
    elif TURN.search(heard_text+beat.get('action_before','')+beat['speaker']) or beat.get('listener'):
        rank = 1
    else:
        rank = 3
    return (rank, -int(bool(beat.get('movement',{}).get('response'))),
            -min((j['composition_distance'] for j in joins if j),default=0), index, beat['line'])


def distinct_beats(candidates):
    """First pass covers different turns. Reusing a rejected angle elsewhere
    would spend the entire quota on the same image with different dialogue."""
    primary, backup, later = [], [], []
    seen, turns = set(),set()
    for item in sorted(candidates,key=priority):
        _,parts,beat = item[:3]
        key = (parts[1]['path'],tuple(beat['donor_shot']))
        if key in seen:
            continue
        turn = beat['scene'],beat['line']
        if turn in turns:
            later.append((key,item))
            continue
        primary.append(item)
        seen.add(key)
        turns.add(turn)
    for key,item in later:
        if key not in seen:
            backup.append(item)
            seen.add(key)
    return primary,backup


def evidence_reason(verdict,beat):
    """Apply only with a separate timed cause and positive evidence of value."""
    note = verdict.get('note','')
    if (not isinstance(note,str) or _UNCLEAR.search(note) or
            any(verdict.get(k)!=v for k,v in (('original','safe'),('entry','clear_cut'),('exit','clear_cut'),
                   ('axis','coherent'),('lips','silent'),('reveal','known')))):
        return '原表演、口型、视线、空间或揭示顺序未获确认'
    cause = clean(verdict.get('cause',''))
    if not 2<=len(cause)<=16 or not any(cause in clean(beat[k]) for k in ('heard','prior')):
        return '触发词在切入前没有完整的原声依据'
    # A future onscreen action or amount may not be borrowed from the next turn.
    established = clean(beat['prior']+beat['heard'])
    if any(clean(t) not in established for t in _FUTURE.findall(note)):
        return '新增画面包含尚未交代的结果或数字'
    fact = clean(verdict.get('visible_text',''))
    if fact and fact not in established:
        return '插镜中文字尚未在原声中交代'
    if verdict.get('choice')=='reaction' and verdict.get('subject')=='listener':
        if not beat.get('listener') or verdict.get('reference')!='match':
            return '没有同场另一位发言者的画面可核对听者'
        if not beat.get('movement',{}).get('response') or not _MOTION.search(note):
            return '只有静态听者或缺少可定位的表情、姿态变化'
        if cause not in clean(beat['heard']) and not beat.get('prior_recent'):
            return '上句离当前反应过远'
    elif verdict.get('choice')=='detail' and verdict.get('subject')=='object':
        if (verdict.get('reference')!='object' or not DETAIL.search(cause)
                or cause not in clean(note) or cause not in clean(beat['heard'])
                or len(clean(note).replace(cause,''))<4):
            return '物名、原声和实际特写无法相互印证'
        if _DISPLAY.search(note+cause):
            if len(fact)<2 or fact==cause:
                return '屏幕内容不可辨、没有新增细节或尚未说出'
    else:
        return '未证明有明确增益，保留原剪'
    return ''


def verify_cues(cues,original,clip,beat):
    """These are speech anchors. Display padding must not move the spoken words."""
    if not cues:
        return ''
    located = False
    for cue in cues:
        first = cue.get('speech_start_frame')
        stop = cue.get('speech_end_frame')
        if first is None or stop is None:
            if 'start_s' not in cue or 'end_s' not in cue:
                return '缺少可核验的字幕时码'
            first,stop = round(cue['start_s']*25),round(cue['end_s']*25)
        if not isinstance(first,(int,float)) or not isinstance(stop,(int,float)) or not first<stop:
            return '原声字幕边界不完整'
        at_release = (cue.get('line')==beat['line'] and cue.get('source')==original['path']
                      and 0<=start(clip)-stop<=4)
        if first>=end(clip) or (stop<=start(clip) and not at_release):
            continue
        if cue.get('line')!=beat['line'] or cue.get('source')!=original['path']:
            return '会覆盖其他台词或字幕来源不同'
        seconds = cue.get('source_seconds')
        if (not isinstance(seconds,(tuple,list)) or len(seconds)!=2
                or not all(isinstance(s,(float,int)) and math.isfinite(s) for s in seconds)
                or not seconds[0]<seconds[1]
                or seconds[0]<original['source_in_s']-1e-6 or seconds[1]>original['source_out_s']+1e-6
                or any(abs((s-original['source_in_s'])*25+start(original)-f)>1.01
                       for s,f in zip(seconds,(first,stop)))):
            return '字幕字音和原声接回时基不一致'
        located = True
    return '' if located else '未找到本句对应的字幕时间锚点'


def verify_return(item, cuts, by_path, cues, occupied):
    """Check the assembled V1 range, preserving the untouched speech clock."""
    from story_edit import _distinct_join
    index,parts,beat = item[:3]
    original = cuts[index]
    before,clip,after = parts
    if len(before)!=1 or len(after)!=1 or not original.get('has_audio'):
        return '没有完整的原声或接回镜头'
    left,right = before[0],after[0]
    own,donor = by_path[original['path']],by_path[clip['path']]
    if (left['path']!=original['path'] or right['path']!=original['path']
            or start(left)!=start(original) or end(left)!=start(clip) or end(clip)!=start(right)
            or end(right)!=end(original) or min(left['record_length_frames'],right['record_length_frames'])<14
            or (index and end(cuts[index-1])!=start(left))
            or (index+1<len(cuts) and end(right)!=start(cuts[index+1]))):
        return '组装后相邻剪点或原声总时长不一致'
    for part,row in ((left,own),(clip,donor),(right,own)):
        lo,hi = native_range(part,row)
        if not 0<=lo<hi<=row['n'] or frame_count(row,hi-lo)!=part['record_length_frames']:
            return '源帧和实际记录长度不一致'
    a,b = native_range(clip,donor)
    if (spoken(donor,a,b) or any(p==clip['path'] and x<b and y>a for p,x,y in occupied)
            or not beat['donor_shot'][0]<=a<b<=beat['donor_shot'][1]):
        return '插镜含原声、跨镜或回用了已选画面'
    lo,hi = native_range(original,own)
    first,depart = native_range(left,own)
    back,last = native_range(right,own)
    if ((lo,hi)!=(first,last) or not lo<depart<back<hi
            or abs((back-lo)*25/own['fps']-(start(right)-start(original)))>1+1e-6
            or not original_safe(own,depart,back)):
        return '原镜动作受遮挡或回到同期声的位置有误'
    if not all(_distinct_join(seam(a,b,by_path),own is donor) for a,b in ((left,clip),(clip,right))):
        return '组装后切入或接回不连续'
    return verify_cues(cues,original,clip,beat)
