"""Select a bounded sample before decoding. Keep acoustic scores independent of the sample size."""
from functools import lru_cache
import re
import unicodedata


# Number of recordings, including both rounds. Alternative offsets on the same
# recording do not consume another slot. No additional model is needed.
AUDITION_LIMITS = {'balanced': (12,24), 'thorough': (12,48), 'ultra': (24,48)}


def limits(job, kind):
    from model_api import is_api
    mode = job.get('analysis_mode')
    if mode == 'ultra' and not is_api(job.get('model_profile')):
        mode = 'thorough'
    if mode not in AUDITION_LIMITS:
        # An older job without an analysis profile retains its original sampling.
        return 'legacy', (16,28) if kind == 'conflict' else (12,20)
    return mode, AUDITION_LIMITS[mode]


def weak_reason(match):
    """Low confidence alone for an untagged but acoustically good bed is normal."""
    costs=match.get('score_components') or {}
    if costs.get('setting_style',0)>=.12 or costs.get('setting_texture',0)>=.14:
        return '现代事务对白中，首批配乐的题材或前景重音偏强'
    if match.get('business_tags') and match.get('kind')=='argument':
        features=match['features']
        if features['drive']<.44 and features['low_motion']<.05:
            return '事务交锋中，首批乐段的持续推进较弱'
    distance = match.get('acoustic_score')
    if distance is not None and distance > .20:
        return '乐段声学特征偏离目标'
    if match.get('confidence',1.) < .60:
        return '乐段匹配置信度低'
    if (match.get('score',0.) > .15 and
            (distance is None or distance > .12 or match.get('speech_masking_proxy',0.) > .23)):
        return '乐段与剧情起伏匹配偏弱'
    return ''


# Hints for allocating sample slots only. These are never reported as detected
# instruments or used to change the score of an excerpt.
_HINTS = {key:re.compile(pattern,re.I) for key,pattern in (
    ('keys',r'钢琴|鋼琴|键盘|piano|keys\b'),
    ('strings',r'弦乐|提琴|弦樂|strings?|violin|cello'),
    ('plucked',r'吉他|尤克里里|竖琴|古筝|琵琶|古琴|guitar|ukulele|harp'),
    ('wind',r'管乐|号角|笛|箫|唢呐|萨克斯|brass|flute|winds?|saxophone'),
    ('electronic',r'电子|合成器|synth|electro'),
    ('percussion',r'打击|鼓点|鼓组|战鼓|drums?|percussion'),
    ('sparse',r'稀疏|极简|独奏|轻钢琴|minimal|solo'),
    ('ensemble',r'管弦|交响|乐队|室内乐|orchestr|symphon|ensemble|chamber'),
    ('ambient',r'氛围|空灵|ambient|soundscape'),
    ('slow',r'慢节奏|舒缓|慢板|slow\b|adagio'),
    ('fast',r'快节奏|急促|快板|快速|fast\b|allegro'),
    ('pulse',r'律动|节拍|节奏感|groove|puls(?:e|ing)|beats?\b'),
    ('build',r'渐强|递进|推进|层层|rising|crescendo|build[- ]?up'),
)}


@lru_cache(maxsize=4096)
def _identity(stem, description):
    # The same title is often filed under several albums with minor suffixes.
    title = unicodedata.normalize('NFKC',stem).casefold()
    title = re.sub(r'(?:[_ ]h|[（(]\d+[）)])$','',title)
    title = re.sub(r'[\W_]+','',title)
    hints = frozenset(key for key,pattern in _HINTS.items() if pattern.search(description))
    return title,hints


def _sample(row):
    return _identity(row['path'].stem, str(row['description']))


def spread(rows, count, earlier):
    """Preserve high ranked choices and vary instrumentation, pulse and arrangement.

    Look at metadata for at most twice the quota, in the current relevance group.
    Prior results, cache warmth and file enumeration timing never break ties.
    """
    if len(rows)<=count:
        return rows
    seen,styles = set(),set()
    for row in earlier:
        title,hints = _sample(row)
        seen.add(title)
        styles.update(hints)
    pending = [(row,*_sample(row)) for row in rows]
    chosen = []
    for index in range(count):
        prefer_new_style = index>=max(1,count//2)
        def priority(item):
            row,title,hints=item
            return (title in seen, row['previous'], prefer_new_style and not hints.difference(styles))
        best=min(range(len(pending)),key=lambda i:priority(pending[i]))
        row,title,hints=pending.pop(best)
        chosen.append(row)
        seen.add(title)
        styles.update(hints)
    return chosen
