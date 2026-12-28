"""Strict camera decisions and a bounded, evidence-only check of a native crop."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from . import model_answer, model_policy
else:
    import model_answer
    import model_policy


PROMPT = (
    '每格标有源帧 F，按时间从左到右、从上到下。H 在所选对白起音附近，T 在尾音附近，'
    'M 是中间补帧，W 是无对白锚点的全段抽样。不同格可能跨切镜、跳过动作。'
    '只看 H 判断 start、只看 T 判断 end。明确入场、动作未完、必要交代或关键反应选 hold，'
    '明确空等或动作已完选 tight，其余 normal。M 用于判断上下文，不拿中间动作代替头尾。'
    'silent_use 仅对 W 判断，相关表演或道具选 keep，确定整段明显重复或空镜才选 drop，'
    '证据不足选 uncertain。有对白时填 keep。note 用 8 至 16 个字写一句完整的话记录直接可见的衣着、站位或动作。'
    '对白、剧情和语气只供理解，不能据此推断画面事实。'
    'review 默认 []。仅当某格表情 expression、文字 text 或道具 prop 看不清，且会改变剧情理解 story、'
    '镜头取舍 edit 或音效判断 sound，才提交需核对的细节。填该格 F 源帧号、画面内九宫格方位 region、'
    '是否模糊 unclear、影响 impact 及具体问题 question。普通商标或品牌模糊不影响镜头使用，'
    '只有对白或剧本明确把品牌当关键线索时才用 brand。认不出品牌不能作为弃镜或缩短头尾的理由。不要猜测答案。'
)
DETAIL_PROMPT = (
    '第一张是同一源帧的完整画面，第二张是从该帧原始像素直接截取的局部。'
    '只按画面核查指定问题。明确可辨时填 visible，在 fact 写一句可见事实。'
    '确实有需保留的动作、线索或表情才填 protect=true。模糊、遮挡、无法核实、'
    '或需要前后帧才能断定时填 unclear。不要靠问题猜答案。'
)
_REGIONS = ('top_left', 'top', 'top_right', 'left', 'center', 'right', 'bottom_left', 'bottom', 'bottom_right')
_BRAND = re.compile(r'品牌|商标|牌子|牌名|厂牌|logo|brand|trademark', re.I)
_CLUE = re.compile(r'线索|关键|认出|认定|证明|识破|揭穿|揭示|身份|真伪|真假|伏笔|证据|物主')
_UNCLEAR = re.compile(r'看不清|不清楚|不确定|认不出|不明|难辨|无法(?:确认|确定|判断|辨认|识别|看清)|难以(?:看清|辨认)|疑似|模糊|unclear|unknown', re.I)
_BUDGET = {'camera_decision': 384, 'camera_detail': 192}


class ReviewNeeded(ValueError):
    """Only fixed, local diagnostics from visual checks may enter the report."""


def authorized_sources(job):
    """Use the job selector again when the planner supplies pre-gathered rows."""
    scope = model_policy.cache_scope(job)[1]
    if scope is not None and str(job.get('episode', '')) not in scope:
        raise ReviewNeeded('本集不在外接授权范围内。')
    media = Path(job['media']).resolve() if job.get('media') else None
    files = {Path(p).resolve() for p in job['media_files']} if 'media_files' in job else None

    def allowed(path):
        source = Path(path).resolve()
        if files is not None:
            return source in files and (media is None or media in source.parents)
        return media is not None and source.parent == media

    return allowed


def _object(**fields):
    return dict(type='object', additionalProperties=False, required=list(fields), properties=fields)


def _choice(*values):
    return dict(type='string', enum=list(values))


def decision_schema(samples, mode):
    edges = _choice('tight', 'normal', 'hold')
    item = _object(frame=dict(type='integer', enum=[frame for frame, _ in samples]),
                   region=_choice(*_REGIONS), kind=_choice('expression', 'text', 'prop', 'brand'),
                   unclear=dict(type='boolean'), impact=_choice('none', 'story', 'edit', 'sound'),
                   question=dict(type='string', minLength=1, maxLength=48))
    return _object(start=edges, end=edges, silent_use=_choice('keep', 'drop', 'uncertain'),
                   note=dict(type='string', minLength=1, maxLength=30),
                   review=dict(type='array', items=item, maxItems=2 if mode == 'ultra' else 1))


def detail_schema(frame):
    return _object(frame=dict(type='integer', enum=[frame]), status=_choice('visible', 'unclear'),
                   fact=dict(type='string', minLength=1, maxLength=30), protect=dict(type='boolean'))


def _settings(name, schema):
    return dict(temperature=0, max_tokens=_BUDGET[name],
                response_format=dict(type='json_schema', json_schema=dict(name=name, strict=True, schema=schema)))


def ask(request, name, text, schema, images, profile):
    content = [dict(type='text', text=text)]
    for media, data in images:
        uri = 'data:image/' + media + ';base64,' + base64.b64encode(data).decode('ascii')
        content.append(dict(type='image_url', image_url=dict(url=uri)))
    payload = dict(messages=[dict(role='user', content=content)], **_settings(name, schema))
    result = request('/v1/chat/completions', payload)
    check = model_answer.assess(result, model_policy.prepare_request(profile, payload))
    if not check['reusable']:
        if (name == 'camera_decision' and check['valid'] and not check['truncated']
                and not check['at_token_limit'] and check['suspect_fields'] == ['note']
                and check['field_limits'] == {'note': 1}):
            raise ReviewNeeded('画面说明达到字数上限，可能没有写完，本次判断未采用。')
        raise ReviewNeeded('画面判断缺失、被拒绝或未完整返回。')
    return json.loads(result['choices'][0]['message']['content'])


def _brand(item):
    return item['kind'] == 'brand' or bool(_BRAND.search(item['question']))


def requests_for_details(items, context):
    """A model's own mention of a brand is not evidence of its plot relevance."""
    seen = set()
    for item in items:
        if not item['unclear'] or item['impact'] == 'none':
            continue
        question = item['question'].strip()
        if not question or len(question) == 48 and not question.endswith(('？', '?', '。')):
            raise ReviewNeeded('细节问题不完整。')
        brand = _brand(item)
        if brand:
            if item['impact'] != 'story' or not any(
                    _BRAND.search(line) and _CLUE.search(line) and
                    not re.search(r'无关|不重要|不是线索|无需|不用|不影响', line)
                    for line in re.split(r'[。！？\n]', context)):
                continue
        # Even ultra may not send two crops for the same target or chase a logo.
        key = (item['frame'], item['region'])
        topic = 'brand' if brand else question
        if key not in seen and topic not in seen:
            seen.update((key, topic))
            yield item


def native_views(row, ffmpeg, item):
    """Two lossless views from one decode, before any contact sheet resizing or padding."""
    from PIL import Image
    frame = item['frame']
    if type(frame) is not int or not 0 <= frame < row['n']:
        raise ValueError('局部复核源帧超出范围')
    raw = subprocess.check_output([
        ffmpeg, '-v', 'error', '-xerror', '-nostdin', '-i', row['path'], '-map', '0:V:0', '-an', '-sn', '-dn',
        '-vf', f'select=eq(n\\,{frame})', '-fps_mode', 'passthrough', '-frames:v', '1',
        '-pix_fmt', 'rgb24', '-c:v', 'png', '-threads:v', '1', '-f', 'image2pipe', 'pipe:1'])
    with Image.open(io.BytesIO(raw), formats=('PNG',)) as original:
        y, x = divmod(_REGIONS.index(item['region']), 3)
        width, height = original.size
        # Overlap adjacent regions so a word or an object can straddle a boundary.
        w, h = [min(1024, max(1, round(d * 2 / 3))) for d in original.size]
        left, top = x * (width - w) // 2, y * (height - h) // 2
        part = original.crop((left, top, left + w, top + h))
        original.thumbnail((480, 560), Image.Resampling.LANCZOS)
        views = []
        for image in (original, part):
            output = io.BytesIO()
            image.save(output, format='PNG')
            views.append(('png', output.getvalue()))
        return views


def context_for(job, groups, script, cuts, external):
    if not groups:
        return f'本段切镜源帧 {cuts}。本集剧本节选（供参考）\n{script[:1000]}'
    first, last = groups[0], groups[-1]
    text = f'切镜源帧 {cuts}。所选首句「{first["text"]}」。末句「{last["text"]}」。'
    if not external:
        # The local scene reference may contain prosody. Never send it to an API.
        scenes = job.get('_scene_context') or {}
        refs = [scenes.get(g.get('line'), '') for g in (first, last)]
        text += '\n'.join(dict.fromkeys(ref for ref in refs if ref))
    return text


def _digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf8')
    return hashlib.sha256(raw).hexdigest()


def cache_file(job, row, model, source, decoder, samples, schema, context):
    # Both phases share one receipt. Never persist an unresolved first pass.
    settings = [model_policy.prepare_request(job['model_profile'], _settings(name, shape))
                for name, shape in [('camera_decision', schema), ('camera_detail', detail_schema(-1))]]
    identity = [5, source, row['n'], str(row['fps']), decoder, samples, model, str(job.get('episode', '')),
                model_policy.cache_scope(job), PROMPT, context, DETAIL_PROMPT, settings]
    return Path(row['cache']) / f'vision_v5_{_digest(identity)}.json'


def receipt(path, decision, details):
    return dict(decision=decision, details=details, sha256=_digest([path.name, decision, details]))


def valid_receipt(path, cached, valid_decision):
    if not (isinstance(cached, dict) and valid_decision(cached.get('decision'))
            and isinstance(cached.get('details'), list)):
        return False
    try:
        return cached == receipt(path, cached['decision'], cached['details'])
    except (ValueError, TypeError, RecursionError):
        return False


def decide(request, shot, schema, samples, context, get_views, profile):
    """A detail can protect a relevant edge but never authorize a tighter cut."""
    first = ask(request, 'camera_decision', PROMPT + context, schema, [('jpeg', shot)], profile)
    items = first.pop('review')
    targets = list(requests_for_details(items, context))
    details = []
    labels = dict(samples)
    for item in targets:
        frame = item['frame']
        question = f' 源帧 F{frame}，核查问题「{item["question"]}」'
        result = ask(request, 'camera_detail', DETAIL_PROMPT + question, detail_schema(frame), get_views(item), profile)
        fact = result['fact'].strip()
        if (result['status'] != 'visible' or not fact or _UNCLEAR.search(fact)
                or len(fact) == 30 and not fact.endswith(('。', '！', '.', '!'))):
            raise ReviewNeeded('原帧局部仍无法确认。')
        details.append(dict(frame=frame, region=item['region'], kind=item['kind'],
                            impact=item['impact'], fact=fact, protect=result['protect']))
        if result['protect']:
            edge = {'H': 'start', 'T': 'end'}.get(labels[frame])
            if edge:
                first[edge] = 'hold'
            if labels[frame] == 'W':
                first['silent_use'] = 'keep'
            first['note'] = fact
    brand_only = _BRAND.search(first['note']) and _UNCLEAR.search(first['note'])
    if not first['note'].strip() or (_UNCLEAR.search(first['note']) and not brand_only):
        raise ReviewNeeded('画面仍有疑问。')
    if 'W' in labels.values() and first['silent_use'] == 'drop' and (
            brand_only or any(_brand(item) and item['unclear'] and item not in targets for item in items)):
        raise ReviewNeeded('未辨认品牌不能作为弃镜依据。')
    if 'W' not in labels.values() and brand_only and 'tight' in (first['start'], first['end']):
        raise ReviewNeeded('未辨认品牌不能作为缩短镜头的依据。')
    if 'W' in labels.values() and first['silent_use'] == 'uncertain':
        raise ReviewNeeded('无对白画面依据不足。')
    if 'W' not in labels.values():
        first['silent_use'] = 'keep'
    return first, details
