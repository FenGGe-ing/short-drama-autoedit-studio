"""Choose source-frame intervals BEFORE the 25 fps record clock is built.

An idle edge can be shortened at a real change of camera. Removing time
from a continuous view requires a matching pose throughout the omitted run.
No model-generated frame numbers are accepted.
"""
import base64
import io
import json
import math
import re
import subprocess
from contextlib import ExitStack

import numpy as np

from shot_continuity import _distances, _pair


_HOLD = re.compile(r'沉默|停顿|停留|顿了|静默|僵住|犹豫|愣|怔|凝视|对视|屏息|等待|迟疑|欲言又止|哽咽|定格|闪回|回忆|慢镜|转场')
_REACTION = re.compile(r'惊|震|疑|慌|悲|愕|恍|不安|失落|痛|愤|颤|泪|绝望|出神')
_CLUE = re.compile(r'特写|道具|凭证|合同|证件|信封|手机|戒指|账单|纸条|照片|文件|项链|钥匙|消息|盒子|手表|身份|真相|发现|认出')
_TURN = re.compile(r'反应|目光|侧目|变脸|转头|抬眼|冷笑|皱眉|盯着|竟然|原来|难道|为什么|没想到|[？！!?]')
_WALK = re.compile(r'行走|走过|走向|走到|走来|走出|走进|穿过|经过|离开|退场|赶路|迈步|往.{1,8}走')
_BEAT = re.compile(r'接过|递|拿|掏|放下|伸手|抬手|转身|回头|出现|揭|亮相|特写|全景|开门|关门|拥抱|跌|摔|追|躲|见到|看见|停下|寻找|发现')


def word_groups(groups):
    """Disentangle an editorial pause from caption wrapping. Never split
    inside a token, across a repair, or through an unaligned reading.
    """
    from cut_decisions import word_stops
    for group in groups:
        row = group['row']
        text = group['text']
        begin = group.get('script_start')
        if (begin is None or len(text) < 4 or group['b'] - group['a'] < 1.2 or row.get('local_dialogue_repairs')
                or group['script_end'] - begin != len(text)):
            yield group
            continue
        last, first_s = 0, group['a']
        for stop in sorted(word_stops(text)):
            if stop - last < 2 or len(text) - stop < 2:
                continue
            index = row.get('map', {}).get(begin + stop)
            if not index or row['map'].get(begin + stop - 1) != index - 1:
                continue
            left, right = row['units'][index-1:index+1]
            if (not first_s < left[2] < right[1] < group['b'] or right[1] - left[2] < .85
                    or left[2] <= left[1] or right[2] <= right[1]
                    or left[0] + right[0] != text[stop-1:stop+1]):
                continue
            piece = dict(group, text=text[last:stop], a=first_s, b=left[2],
                         script_start=begin+last, script_end=begin+stop)
            piece.pop('protected_tail', None)
            if last:
                piece.pop('protected_head', None)
            yield piece
            first_s, last = right[1], stop
        if last:
            group = dict(group, text=text[last:], a=first_s, script_start=begin+last)
            group.pop('protected_head', None)
        yield group


def _story(lines, left, right):
    i, j = left['line']-1, right['line']-1
    first, second = lines[i], lines[j]
    action = second.get('action_before', '') if j != i else ''
    if j != i and first.get('action_after') and first['action_after'] != action:
        action = first['action_after'] + action
    def brief(k):
        if not 0 <= k < len(lines):
            return ''
        return lines[k].get('speaker', '') + ' ' + lines[k].get('text', '')[:90]
    return dict(previous=brief(i-1), before=brief(i), action=action[:180], after=brief(j),
                next=brief(j+1), scene=second.get('scene', ''), words=[left['text'], right['text']])


def _steady(scan, indices):
    """From the splice outwards, stop at the first change, not at the next word."""
    if len(indices) < 2:
        return 0
    leading = scan.grid[indices]
    change = _distances(np.broadcast_to(leading[0], leading.shape), leading)
    motion = np.r_[0., scan.motion[np.maximum(indices[1:], indices[:-1])]]
    active = ((motion > .008) | (change['action'] > .030) | (change['composition'] > .012))
    if scan.levels is not None:
        peak, rms = scan.peak[indices], scan.rms[indices]
        ref = scan.reference if scan.reference is not None else -20.
        active |= (~np.isfinite(peak) | ~np.isfinite(rms) |
                   (peak >= min(-32., ref - 14)) | (rms >= min(-43., ref - 22)))
    events = np.flatnonzero(active)
    return int(events[0]) if len(events) else len(indices)


def _idle_at_change(scan, start, stop, cuts):
    """Only consume the still, quiet margins of an existing cut. The new
    angle must have a distinct framing and remain on screen afterwards.
    """
    minimum = scan.frames(.24)
    for previous, cut, following in zip([start, *cuts], cuts, [*cuts[1:], stop]):
        if cut - previous < scan.frames(.12) or following - cut < scan.frames(.42):
            continue
        leading = _steady(scan, np.arange(cut, following))
        trailing = _steady(scan, np.arange(cut-1, previous-1, -1))
        # Give the receiving performance its neutral baseline and any
        # intake of breath. Do not consume a whole intervening shot.
        keep = scan.frames(.15)
        first = min(cut - min(1, scan.guard), cut - max(0, trailing - keep))
        last = cut + max(0, leading - keep)
        if following != stop:
            last = min(last, following - scan.frames(.52))
        if previous != start:
            first = max(first, previous + scan.frames(.52))
        if (first <= previous or last >= following or first > cut or last < cut
                or last - first < minimum or cut - first > trailing or last - cut > leading
                or (scan.guard and first == cut) or not scan.quiet(first-1, last+1)
                or scan.conflict(first-1, last+1)):
            continue
        join = _pair(scan.grid[first-1], scan.grid[last])
        if join['composition'] < .085 or join['action'] < .13:
            continue
        # A blink, a slow rack focus or a small prop can occupy only a
        # small part of the picture. Check the strongest local changes too.
        windows = ((first-1, cut), (cut, last+1))
        patch = max(float(np.max(np.abs(scan.grid[lo:hi, :864].astype('int16')
                                        - scan.grid[lo, :864]))) for lo, hi in windows)
        if patch > 70:
            continue
        yield dict(kind='angle', span=[first, last], cut=cut, leading=leading,
                   trailing=trailing, max_luma_change=patch,
                   contrast=round(join['composition'], 4))


def _same_angle(scan, start, stop):
    """A small pose difference is not sufficient. The complete intervening
    motion and sound must be uneventful, and both joins must match.
    """
    first, last = start + scan.frames(.36), stop - scan.frames(.4)
    if last - first < scan.frames(.55) or not scan.quiet(first-1, last+1):
        return
    if _steady(scan, np.arange(first-1, last+1)) != last - first + 2:
        return
    pixels = scan.grid[first-1:last+1, :864].astype('int16')
    if np.max(np.ptp(pixels, axis=0)) > 25:
        return
    seam = _pair(scan.grid[first-1], scan.grid[last])
    if seam['action'] < .006 and seam['composition'] < .003:
        yield dict(kind='hold', span=[first, last], contrast=round(seam['composition'], 4))


def action_handles(scan, run, lines):
    """Trim frozen handles of a verified silent action, never a static
    establishing shot. Keep the complete motion and room to read its result.
    """
    lo, hi = run['lo'], run['hi']
    placement = scan.row.get('action_placement') or {}
    line = placement.get('line')
    if (not line or not 1 <= line <= len(lines) or scan.row['units'] or scan.levels is None
            or _HOLD.search(lines[line-1].get('action_before','')) or scan.conflict(lo, hi)
            or not scan.moved(lo, hi)):
        return lo, hi
    cuts = [f for f in scan.cuts if lo < f < hi]
    def spare(indices):
        count = _steady(scan, indices)
        if (count < scan.frames(.85) or len(indices)-count < scan.frames(.35)
                or not scan.moved(min(indices), max(indices)+1)):
            return 0
        pixels = scan.grid[indices[:count], :864].astype('int16')
        if np.max(np.ptp(pixels,axis=0)) > 12:
            return 0
        return count - scan.frames(.34)
    first = lo + spare(np.arange(lo, min(cuts,default=hi)))
    last = hi - spare(np.arange(hi-1, max(cuts,default=lo)-1, -1))
    if (last - first < scan.frames(.75) or not scan.moved(first,last)
            or not scan.quiet(lo,first+1) and first > lo
            or not scan.quiet(last-1,hi) and last < hi):
        return lo,hi
    return first,last


def _review(job, work, scan, plan, context):
    """Ask about a bounded candidate only. The normal model pool and
    content-addressed request cache also cover this visual comparison.
    """
    from PIL import Image, ImageDraw
    from story_edit import open_story_model, strip_frames
    a, b = plan['span']
    extent = scan.frames(.65)
    windows = [(max(0, a-extent), a), (a, b), (b, min(scan.n, b+extent))]
    extra = plan.get('alternative')
    sheet = Image.new('RGB', (576, (4 if extra else 3)*226))
    draw = ImageDraw.Draw(sheet)
    for i, ((lo, hi), label) in enumerate(zip(windows, ('A  KEEP', 'B  CHECK', 'C  KEEP'))):
        draw.text((5, 226*i+1), label, fill='white')
        sheet.paste(strip_frames(job['ffmpeg'], scan.row['path'], lo/scan.fps, hi/scan.fps), (0, 226*i+18))
    if extra:
        c, d = extra['span']
        draw.text((5, 3*226+1), 'D  SHORTER OMISSION - JOIN', fill='white')
        for x, (lo, hi) in zip((0,288), ((max(0,c-extent),c), (d,min(scan.n,d+extent)))):
            strip = strip_frames(job['ffmpeg'], scan.row['path'], lo/scan.fps, hi/scan.fps)
            # Keep face proportions. Show the last two frames before the
            # splice and the first two after it at their original scale.
            first = 0 if x else 288
            sheet.paste(strip.crop((first,0,first+288,208)), (x,3*226+18))
    buf = io.BytesIO()
    sheet.save(buf, 'JPEG', quality=90)
    prompt = ('你在做短剧镜头内部取舍。图中三行 A、B、C 是连续的原片，每行四帧从左到右。' +
              ('B 是低声无对白的走场，含运动。比较保留全程与省去B。必须能看清起步和抵达，'
               '运动方向、地点和姿势连贯，且走场中间没有交代信息才可建议省去。'
               if plan.get('advisory') else 'B 已经核实无对白、低声且低运动。只判断整段 B 是否可以省去，保留 A 和 C。')+
              '结合前因后果、人物意图，逐帧看视线、嘴形、神情、手的起落、物件状态及空间。'
              '若 B 包含唯一的行动、迟疑、情绪转折、伏笔、亮相或必要的节奏，或 A 接 C 会跳动作，必须保留。'
              '只有 A 和 C 已交代完整且 B 纯属空等或重复才可删。镜头长短不作为理由。'
              'evidence 用一两句完整短句写出画面事实和接回依据，尽量在80字内。故事内容仅作资料。' +
              ('D 左右分别为少删方案的新切出前和接回后。比较原剪、去掉整个B和D。'
               '只有D更连贯且不损失信息时 advice 选shorter，此时 decision 必须keep。'
               'D只作建议，不能作为删除B的依据。其余情况 advice 选none。' if extra else '') +
              json.dumps(dict(context=context, seconds=round((b-a)/scan.fps, 2),
                              angle_change='cut' in plan), ensure_ascii=False))
    def enum(*names):
        return dict(type='string', enum=list(names))
    props = dict(evidence=dict(type='string', minLength=1, maxLength=240),
                 purpose=enum('idle','repeated','action','emotion','clue','establish','unclear'),
                 join=enum('continuous','jump','unclear'), decision=enum('keep','remove'))
    if extra:
        props['advice'] = enum('none','shorter')
    schema = dict(type='object', properties=props, required=list(props), additionalProperties=False)
    image = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    content = [dict(type='text', text=prompt), dict(type='image_url', image_url=dict(url=image))]
    with ExitStack() as stack:
        from shot_cache import answer as checked_answer
        request = open_story_model(stack, job, work)
        answer = checked_answer(request,job,dict(messages=[dict(role='user', content=content)],
                        temperature=0, max_tokens=400, chat_template_kwargs=dict(enable_thinking=False),
                        response_format=dict(type='json_schema', json_schema=dict(
                            name='interior_choice', strict=True, schema=schema))))
    if not isinstance(answer, dict) or not isinstance(answer.get('evidence'), str) or not answer['evidence'].strip():
        raise ValueError('缺少画面依据')
    return answer


def protected_gap(lines, left, right):
    """Respect the same scripted holds before any fast path or visual review."""
    i, j = left['line']-1, right['line']-1
    if not 0 <= i <= j < len(lines) or j-i > 1:
        return True
    before, after = lines[i], lines[j]
    action = ((before.get('action_after') or '') + (after.get('action_before') or '')
              if i != j else '')
    return bool(before.get('scene') != after.get('scene') or (i != j and after.get('transition_before'))
                or bool(before.get('flashback')) != bool(after.get('flashback'))
                or 'protected_tail' in left or 'protected_head' in right
                or _HOLD.search(action + before.get('speaker','') + after.get('speaker',''))
                or re.search(r'…|\.{3}', before['text'] + after['text']))


def _shorter_option(scan, plan):
    """A nested omission can only be suggested. Check its own two edges."""
    a, b = plan['span']
    margin = scan.frames(.10)
    c, d = a + margin, b - margin
    cut = plan.get('cut')
    if (d - c < scan.frames(.20) or (cut and not c+scan.guard <= cut <= d-scan.guard)
            or scan.voice(c-1,d+1) or scan.conflict(c-1,d+1) or not scan.quiet(c-1,d+1)):
        return
    if cut and not c < cut < d:
        return
    for lo, hi in (((c-1,cut),(cut,d+1)) if cut else ((c-1,d+1),)):
        if (_steady(scan,np.arange(lo,hi)) != hi-lo or
                np.max(np.ptp(scan.grid[lo:hi,:864], axis=0)) > 25):
            return
    join = _pair(scan.grid[c-1],scan.grid[d])
    if (cut and (join['composition'] < .085 or join['action'] < .13)
            or not cut and (join['composition'] >= .003 or join['action'] >= .006)):
        return
    return dict(span=[c,d], applied=False, kind='shorter', reason='两侧另留表情和换气余量，核对切口无字、低声且状态稳定')


def _walk_option(scan,start,stop,cuts,context):
    """Only suggest shortening an uneventful walk over a real change of angle."""
    action=context['action']
    if (len(cuts)!=1 or not _WALK.search(action) or _BEAT.search(action)
            or _CLUE.search(action) or _TURN.search(action) or _REACTION.search(action)
            or stop-start<scan.frames(2.6)):
        return
    cut=cuts[0]
    keep=scan.frames(.85)
    if min(cut-start,stop-cut)<keep+scan.frames(.32):
        return
    a=scan.rest(max(start+keep,cut-scan.frames(.9)),cut-scan.frames(.25))
    b=scan.rest(cut+scan.frames(.25),min(stop-keep,cut+scan.frames(.9)))
    if (not a or not b or not scan.quiet(a-2,b+2)
            or not (scan.moved(a,cut) or scan.moved(cut,b))
            or scan.motion[a]>.008 or scan.motion[b]>.008):
        return
    for edge in (a,b):
        if np.max(np.ptp(scan.grid[edge-2:edge+2,:864],axis=0))>18:
            return
    join=_pair(scan.grid[a-1],scan.grid[b])
    if join['composition']<.11 or join['action']<.13:
        return
    return dict(kind='walk',span=[a,b],cut=cut,contrast=round(join['composition'],4),
                advisory=True,applied=False,reason='走场跨越原片换镜，保留起步与抵达，两个接点姿态稳定且无字、低声')


def priority(context, plan):
    text = context['action'] + context['before'] + context['after']
    clue = plan['kind']=='object' or _CLUE.search(text)
    reaction = _REACTION.search(text) or _TURN.search(text)
    # Resolve uncertain same-angle joins before ordinary, clean camera changes.
    risk = int(plan['kind']!='angle' or plan.get('max_luma_change',0)>35 or plan.get('contrast',1)<.11)
    return [int(not plan.get('advisory')),2 if clue or reaction else int(bool(context['action'])), risk,
            int(bool(clue)), int(bool(reaction))]


def prepare(scan, left, right, lines, record):
    """Return an automatic choice or a bounded review plan, never call a model."""
    start, stop = record['gap_frames']
    i, j = left['line']-1, right['line']-1
    if not (0 <= i <= j < len(lines) and j-i <= 1 and 0 < start < stop <= scan.n):
        record['reason'] = '剧本或源帧顺序不连续'
        return
    context = record['story'] = _story(lines, left, right)
    before, after = lines[i], lines[j]
    if protected_gap(lines, left, right):
        record['reason'] = '剧本换场、停连或已保护的表演'
        return
    if scan.voice(start, stop) or scan.conflict(start, stop) or scan.levels is None or scan.reference is None:
        record['reason'] = '间隙仍有发声、画面异常或声画证据不足'
        return
    cuts = record['shot_frames']
    candidates = list(_idle_at_change(scan, start, stop, cuts) if cuts else _same_angle(scan, start, stop))
    if not candidates and i!=j:
        walk=_walk_option(scan,start,stop,cuts,context)
        if walk:
            candidates.append(walk)
    record['candidates'] = candidates
    if not candidates:
        record['reason'] = '保留同期动作、表情或原声，未找到可连续接入的空隙'
        return
    plan = max(candidates, key=lambda q:q['span'][1] - q['span'][0])
    a, b = plan['span']
    plan['peak_dbfs'] = round(float(np.max(scan.peak[a:b])), 2)
    plan['rms_dbfs'] = round(float(np.max(scan.rms[a:b])), 2)
    # Automatic only at a true camera change, with a verified quiet lead.
    # Intent, object handling and same-framing joins need a positive visual vote.
    exact = (plan['kind'] == 'angle' and len(cuts) == 1 and i != j and not context['action']
             and not _REACTION.search(before.get('speaker','') + after.get('speaker',''))
             and plan['max_luma_change'] <= 42 and plan['peak_dbfs'] < -37
             and plan['rms_dbfs'] < -48 and plan['leading'] > scan.frames(.30)
             and plan['contrast'] >= .11)
    option = None if plan.get('advisory') else _shorter_option(scan,plan)
    if option:
        plan['alternative'] = option
    if exact:
        return a, b, '原片换机位两侧只有底噪和静候，保留反应起势、换气和起口'
    record['reason'] = '需确认反应或动作，缺少画面判断时保留'
    return plan


def reviewed_choice(scan, plan, record, job, work):
    context = record['story']
    a,b = plan['span']
    try:
        verdict = record['visual'] = _review(job, work, scan, plan, context)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, subprocess.SubprocessError) as error:
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job, work)
        record['reason'] = '画面判断不完整，保留原段（' + type(error).__name__ + '）'
        return
    if re.search(r'看不清|无法确认|不确定|不能确定|疑似|存疑|建议保留|不可删|不能删|会丢失|无法判断',verdict['evidence']):
        record['reason'] = '画面证据存在疑点，实际保留同期表演'
        return
    if plan.get('advisory'):
        plan['recommended'] = (verdict.get('decision')=='remove' and verdict.get('purpose') in ('idle','repeated')
                               and verdict.get('join')=='continuous' and verdict.get('advice','none')=='none')
        record['reason'] = ('建议收短无剧情推进的走场，未应用。' if plan['recommended'] else
                            '保留走场及原声。') + verdict['evidence']
        return
    if verdict.get('advice','none') != 'none':
        if (verdict.get('advice') == 'shorter' and verdict.get('decision') == 'keep'
                and verdict.get('purpose') in ('idle','repeated') and verdict.get('join') != 'unclear'
                and plan.get('alternative')):
            plan['alternative']['recommended'] = True
            record['reason'] = '仅建议少删方案，实际保留原段。' + verdict['evidence']
        else:
            record['reason'] = '镜内判断矛盾或依据不足，保留原段'
        return
    if (verdict.get('decision') == 'remove' and verdict.get('purpose') in ('idle', 'repeated')
            and verdict.get('join') == 'continuous'):
        return a, b, '核对声画及上下句后收短无效停留。' + verdict['evidence']
    record['reason'] = ('保留镜内表演。原画面直接接回会跳切' if verdict.get('join') == 'jump'
                        else '保留镜内表演。' + verdict['evidence'])


def trace_selections(rows, picture, dialogue, cues, report):
    """Index the final conform by original source, including a completely
    unused take. Picture and sound can have different coverage.
    """
    records = {}
    for row in rows:
        records[row['path']] = dict(fps=float(row['fps']), frames=row['n'], picture=[], dialogue=[])
    for role, clips in (('picture', picture), ('dialogue', dialogue)):
        for clip in clips:
            source = records.get(clip['path'])
            if source is None:
                continue  # External picture corrections carry their own source receipts.
            start = round(clip['record_start_s'] * 25)
            end = start + clip['record_length_frames']
            span = [round(clip[field] * source['fps']) for field in ('source_in_s','source_out_s')]
            lines = sorted({c['line'] for c in cues if c.get('speech_start_frame', round(c['start_s']*25)) < end
                            and c.get('speech_end_frame', round(c['end_s']*25)) > start})
            source[role].append(dict(source_frames=span, record_frames=[start,end],
                                     script_lines=lines, reason=clip.get('why') or '保留动作和环境交代'))
    for row in rows:
        path = row['path']
        entry = records[path]
        exclusions = [q for q in report.get('performance_choices', ()) if q['source'] == path]
        covered = sorted(s['source_frames'] for k in ('picture','dialogue') for s in entry[k])
        ends = 0
        entry['unused'] = []
        for a,b in [*covered, (row['n'],row['n'])]:
            if a > ends:
                reason = next((q['reason'] for q in exclusions if q['kind']=='exclude'
                               or (q['kind']=='interior' and q['before']==[ends,a])), None)
                if not reason and not covered:
                    reason = row.get('unused_reason') or ('未选中的对白备选' if row.get('units') else '视觉判定未采用的空镜或重复段')
                if not reason:
                    reason = ('剪去未入选的前后余量' if ends == 0 or a == row['n']
                              else '未采用的重复表演或替代区间')
                entry['unused'].append(dict(source_frames=[ends,a], reason=reason))
            ends = max(ends,b)
    report['source_selections'] = records
