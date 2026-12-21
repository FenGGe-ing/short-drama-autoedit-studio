"""One external score decision over the retained edit, with local evidence checks."""
from dataclasses import replace
import json
import re

from music_sections import _ground, _record, _section_schema


_GUIDE = """按观众当下所知给整集配乐，素材文字仅作资料。全片25帧/秒，rows 每行是[结束帧,场景(null沿用),角色,来源,证据]。证据键 F起始帧/类型，D实录对白，C仅字幕，P说话状态，A动作，V画面，T转场，N无直接证据。字幕、语气、估计剪点不能定重拍。画面不提前借后文动作或对白。prior仅作前情，foreshadow仅提示呼应。
first 判首行。通读至片尾，核对铺垫、推进、决定与结果。turns 按序列出改变后续走向的首处证据。同场同情绪也可分乐段，目标从试探转为决定、表演从克制转为爆发或事情已有结果时，用 enter 标出起点，按表演标强弱。短表情、反打和重复解释不另起。同一变化只列一次，无变化可空。e 复制完整证据键，r 简述处境。
neutral日常交代，warmth亲近照护，melancholy真实失落，light轻松喜悦，suspense隐秘计划或暗流，menace可信威胁或强制，argument当面质问反击，danger正在发生的险情，action实际肢体对抗，reveal新事实改变认知，aftermath制止或余波，silence仅限明确停乐指令。命令、拍桌、转述往事不等于实际对抗或险情。看双方实际诉求，交锋中的客套、熟人称呼、对第三人示好不能单独证明和解或亲近。若从逼迫转为对质、核实，也要标出目的变化。
i 为剧情强度 soft/steady/firm/peak，peak仅限当下危机或追打。b 决定音乐处理，连续铺到尾帧。room克制铺底仍标转折，carry反打、短反应或同一冲突延续，enter真实换场或新事实、关系、目标改变后续方向，beat仅限新强冲突必须命中的一拍。"""

# The job's path, picture handles, media, and measured voice data have no
# representation here. Discard path-bearing free text *before* truncating it.
_PRIVATE = re.compile(r'(?i)[a-z]:[\\/]|\\\\|//|(?<!\w)/[^\s/]|data:[^,\s]*;base64,')
_TEXT = ('scene', 'speaker', 'text', 'delivery', 'action', 'observation', 'transition')


def _safe_anchor(anchor):
    omit = {field: '' for field in _TEXT if _PRIVATE.search(getattr(anchor, field))}
    return replace(anchor, **omit) if omit else anchor


def _context(job, records, anchors):
    rows = []
    scene = None
    for row in records:
        label = row['scene'] if scene != row['scene'] else None
        scene = row['scene']
        source = row['basis'] if row['voice'] == 'picture' else row['voice']
        rows.append([row['to'], label, row['speaker'], source, row['evidence']])
    data = dict(rows=rows)
    if job.get('_score_neighbors') and str(job.get('_score_episode')) in (job.get('_script_scope') or ()):
        from episode_context import music_background
        # Only a verified, unambiguous link inside the selected episodes.
        notes = music_background(dict(job, _delivery={}), anchors)
        prior = [[line['actor'], line['text']] for line in notes.get('prior', ())]
        keywords = [term for term in notes.get('foreshadow', ()) if isinstance(term, str)]
        for key, values in (('prior', prior), ('foreshadow', keywords)):
            if values and not _PRIVATE.search(json.dumps(values, ensure_ascii=False)):
                data[key] = values
    return data


def episode_music(job, work, anchors, receipt):
    import api_episode as ae

    safe = [_safe_anchor(anchor) for anchor in anchors]
    records = [_record(anchor) for anchor in safe]
    if not any(value for row in records for value in row['evidence'].values()):
        return {}, set(), dict(receipt, reason='没有保留的叙事证据可供判断')
    context = _context(job, records, safe)
    guide = _GUIDE if len(records) > 1 else _GUIDE + '\n本次只有首行，只返回 first。'
    prompt = guide + '\n' + json.dumps(context, ensure_ascii=False, separators=(',', ':'))
    result = ae.ask(job, work, 'episode_music', prompt, _section_schema(records, len(records) - 1))
    decisions, rejected = _ground([result['first'], *result.get('turns', [])], records, safe, 0, len(records))

    # If a proposed turn has no local support, stop carrying the previous
    # decision until the next grounded one. Never resubmit a broken interval.
    rejected_keys = set(rejected)
    covered = set()
    trusted = False
    for index, row in enumerate(records):
        if rejected_keys.intersection(row['evidence']):
            trusted = False
        elif index in decisions:
            trusted = True
        if trusted:
            covered.add(index)

    complete = len(covered) == len(records) and not rejected
    window = dict(first_frame=anchors[0].at, last_frame=anchors[-1].at, anchor_count=len(anchors),
                  first_only=len(records)>1 and 0 in decisions and not result.get('turns'),
                  accepted=[records[i]['id'] for i in decisions], rejected=rejected, complete=complete)
    if len(context) > 1:
        window['reference_counts'] = {key: len(value) for key, value in context.items() if key != 'rows'}
    receipt['scope'] = 'episode'
    receipt['windows'].append(window)
    if decisions:
        receipt.update(mode='api_context' if complete else 'api_context_with_fallback',
                       model_used=True, model=job['model_profile'].get('label') or job['model_profile'].get('model'))
    else:
        receipt['reason'] = '全片配乐判断没有可核对的落点，沿用已选片段证据'
    return decisions, covered, receipt
