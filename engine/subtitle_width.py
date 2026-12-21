"""Read screenplay terms and measure glyph widths in the selected native style."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

from resolve_components.scripts import subtitle_layout as layout

ATTACH_LEFT = {'了', '着', '过', '们', '的', '地', '得', '吧', '呢', '吗', '嘛', '啊'}
ATTACH_RIGHT = {'的', '地', '得', '把', '被', '跟', '与', '和', '对', '向', '从', '给', '在', '将', '那', '这'}


@lru_cache(maxsize=4)
def _script_context(path, digest):
    """Parse a screenplay once across an episode batch, keyed by its actual bytes."""
    from resolve_components.scripts.script_subtitles import script_paragraphs
    paragraphs = script_paragraphs(path)
    roles = set()
    for paragraph in paragraphs:
        cast = re.match(r'^\s*【([\u3400-\u9fff]{2,12})】', paragraph)
        speaker = re.match(r'^\s*([\u3400-\u9fff]{2,12})(?:[（(][^）)]*[）)])?\s*[：:]', paragraph)
        if cast or speaker:
            roles.add((cast or speaker)[1])
    if hashlib.sha256(path.read_bytes()).digest() != digest:
        raise ValueError('剧本在读取字幕词表期间发生变化，请重新提交任务')
    return frozenset(roles), '\n'.join(paragraphs) if paragraphs else None


def screenplay_terms(job, lines, texts, stops):
    """Protect credited names and strongly bound adjacent words attested in varied script contexts."""
    roles = {re.split(r'[（(]', line.get('speaker',''))[0].strip() for line in lines}
    corpus = None
    if job.get('script') and Path(job['script']).is_file():
        path = Path(job['script']).resolve()
        cast, corpus = _script_context(path, hashlib.sha256(path.read_bytes()).digest())
        roles.update(cast)
    roles.difference_update({'人物', '场景', '时间', '地点', '角色', '字幕', '画面', '音效', '剧名'})
    terms = {role:'character' for role in roles if len(role)>=2}
    if corpus is None:
        corpus = '\n'.join(line['text'] for line in lines)
    count = lru_cache(None)(corpus.count)
    for text in set(texts):
        boundaries = sorted({0,len(text)} | stops(text))
        for a,b,c in zip(boundaries,boundaries[1:],boundaries[2:]):
            left, right, term = text[a:b], text[b:c], text[a:c]
            if not 3<=len(term)<=8 or left in ATTACH_RIGHT | ATTACH_LEFT or right in ATTACH_RIGHT | ATTACH_LEFT:
                continue
            hits = count(term)
            if hits<3 or hits<.60*min(count(left),count(right)) or term in terms:
                continue
            positions = [m.start() for m in re.finditer(re.escape(term),corpus)]
            if len({corpus[max(0,i-1):i] for i in positions})>=2 and len({corpus[i+len(term):i+len(term)+1] for i in positions})>=2:
                terms[term]='repeated_script_term'
    return terms


def read_widths(selected, texts):
    style = layout.read_template_style(selected['drt'], 'domestic', template_sha256=selected['drt_sha256'])
    canvas = selected['drt_format']
    if (canvas['width'], canvas['height']) != (1080, 1920):
        raise layout.LayoutUnavailable('模板分辨率缺少字形测量依据')
    available = 2 * min(style['center_x'], 1 - style['center_x']) * canvas['width']
    safe = available - canvas['width'] * (1 - layout.SAFE_WIDTH_FRACTION)
    texts = sorted(set(texts))
    metrics = layout.windows_glyph_widths(texts, style, None, bind_installed_font=True)
    widths = dict(zip(texts, metrics))
    return style, metrics[0]['font_sha256'], available, safe, widths
