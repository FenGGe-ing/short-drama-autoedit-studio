"""Match a timed dramatic beat to a measured excerpt of a recording."""
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np

from music_features import analysis_identity, analyze, _excerpt_pulse


ALIASES = dict(zip(
    ('克制铺底','温情释然','悲伤失落','轻松喜悦','悬念疑虑','压迫威胁','紧张对峙','行动爆发','坚定决断','暧昧心动'),
    ('neutral','warmth','melancholy','light','suspense','menace','argument','action','reveal','romance'),
))

# These are library descriptions. Screen action and dialogue are evaluated by
# the spotting pass. Broad folders are weaker evidence than specific tags.
SPECIFIC_TAGS = {
    'neutral': r'铺底|过场|环境氛围|叙事背景|日常|underscore|background bed',
    'warmth': r'温情|温暖|温馨|释然|治愈|舒缓|亲情|亲子|照护|照料|慈爱|母爱|父爱|团聚|关系回暖|warm|gentle|tender|caregiving|family reunion',
    'romance': r'爱情|愛情|爱恋|愛戀|恋爱|戀愛|恋曲|初恋|心动|甜爱|甜蜜|暧昧|浪漫|告白|表白|求婚|婚礼|蜜月|情侣|情歌|亲吻|我爱你|爱我吗'
               r'|romance|romantic|first love|in love|love song|love theme|weddings?|honeymoon|flirt(?:ing)?',
    'melancholy': r'悲伤|悲情|伤感|失落|绝望|催泪|哀伤|愧疚|sad|grief|sorrow|melancholy',
    'light': r'喜剧|欢快|轻松|俏皮|欢乐|诙谐|搞笑|调皮|轻快日常|comedy|playful|cheerful|quirky',
    'suspense': r'悬疑|疑云|谜团|暗流|调查|线索|诡异|mystery|suspense|suspicious',
    'menace': r'压迫|压抑|威压|威胁|阴谋|阴冷|诡谲|menace|ominous|sinister',
    'argument': r'争执|争吵|对峙|质问|唇枪舌剑|口角|argument|confrontation|dispute',
    'danger': r'危险|迫近|危机|倒计时|逃亡|警报|danger|peril|countdown|urgent',
    'action': r'实战|打斗|战斗|追击|追逐|追杀|围捕|追车|动作|武打|爆发|激战|突袭|枪战|action|battle|combat|chase|pursuit|gunfight|raid|warfare|attack',
    'reveal': r'揭晓|反转|真相|宣判|胜利|凯旋|高光|救场|reveal|discovery|triumph',
    'aftermath': r'余波|尾声|平息|收束|回落|事后|aftermath|resolution|epilogue',
}
TAGS = {kind:re.compile(r'(?<![a-z])(?:'+terms+r')(?![a-z])') for kind,terms in SPECIFIC_TAGS.items()}
LOSS_TAG = re.compile(r'离[别別婚异異]|離[别別婚异異]|别离|別離|失[恋戀]|分手|[诀訣][别別]|告[别別]|[遗遺]憾|痛失|形同陌路|旧[爱愛]难续'
                      r'|(?<![a-z])(?:heart[ _-]?breaks?|heartbroken|broken hearts?|break[ _-]?ups?|divorc(?:e|ed)|'
                      r'farewells?|parting|goodbye|regrets?|lost love|separation)(?![a-z])')
FAMILY_TAG = re.compile(r'亲情|親情|亲子|親子|照护|照料|慈爱|父[爱愛]|母[爱愛]|妈妈|爸爸|父母|母亲|母親|父亲|父親|'
                        r'父[子女]|母[子女]|家人|家庭|(?<![a-z])(?:family|parental|caregiving)(?![a-z])')
LYRICAL_TAG = re.compile(r'抒情|感情|感性|柔美|(?<![a-z])(?:lyrical|ballad)(?![a-z])')
ROCK_STYLE = re.compile(r'摇滚|搖滾|重金属|重金屬|(?<![a-z])(?:rock (?:band|music)|(?:heavy|death|black|thrash) metal)(?![a-z])')
ROCK_GENRE = re.compile(r'摇滚|搖滾|重金属|重金屬|(?<![a-z])(?:rock|metal)(?![a-z])')
CONFLICT_TAG = re.compile(r'紧张|冲突|惊悚|恐怖|(?<![a-z])(?:tense|tension|conflict|thriller|dark)(?![a-z])')
OPEN_CONFLICT_TAG = re.compile(r'冲突|对峙|火药味|公开对抗|confrontation|conflict|wrath')
ORCHESTRAL_TAG = re.compile(r'古典|交响|管弦|弦乐|弦樂|室内乐|小提琴|orchestr|classical|chamber|baroque|vivaldi|beethoven|mozart|strings')
CLOWNING_TAG = re.compile(r'反派搞笑|滑稽|搞笑|喜剧|诙谐|恶搞|comedy|comedic|quirky|slapstick')
_PLAYFUL_BED = re.compile(r'俏皮|搞怪|童趣|童真|萌宠|欢天喜地|欢乐|婚庆|天真|纯真|恋爱|蜜月|亲情|'
                          r'childlike|carefree|cute|playful|honeymoon|whimsical|jolly')
_PERIOD_TAG = re.compile(r'武侠|仙侠|古风|古装|宫廷|江湖|剑客|剑侠|门派|盟主|少侠|王爷|丞相|'
                         r'将军|侠客|帝王|朝堂|皇宫|后宫|沙场|乱世|水墨|国风|wuxia|xianxia')
_TRADITIONAL_TAG = re.compile(r'民族乐器|民乐|国乐|古筝|古琴|琵琶|洞箫|笛箫|竹笛|曲笛|梆笛|笛子|'
                              r'唢呐|二胡|京胡|箜篌|扬琴|葫芦丝|埙曲|戏腔|戏曲|锣鼓|'
                              r'\b(?:dizi|guzheng|guqin|erhu|pipa|suona)\b')
_PLAIN_TAG = re.compile(r'钢琴|弦乐|极简|电子|低音铺底|合成器|piano|strings?|minimal|synth')
PHYSICAL_SCORE = re.compile(r'追车|逃亡|追杀|枪战|武打|打斗|战斗|作战|car chase|gunfight|combat|battlefield|pursuit')
MARTIAL_SCORE = re.compile(r'(?:战神|英雄|霸气|王者)(?:出场|登场)|战鼓|战歌|军乐|军队进行曲'
                           r'|(?<![a-z])(?:(?:war|battle)[ _-]?(?:drums?|march|chant)|military[ _-]march)(?![a-z])')
SUBTLE_TAG = re.compile(r'慢紧张|氛围紧张|在压力下|低沉|担心|quiet tension|slow burn')
RISING_TAG = re.compile(r'紧张进阶|快节奏紧张|气势上升|氛围上升|rising tension|escalation')
MISSION_TAG = re.compile(r'特种(?:作战|行动|任务)|潜行任务|潜入行动|秘密行动|军事任务|渗透任务|特工行动'
                         r'|(?<![a-z])(?:(?:special|covert|black)[ _-]+(?:ops|operations?|forces)'
                         r'|(?:stealth|infiltration)[ _-]+(?:ops|missions?|operations?)|infiltration)(?![a-z])')
IMMINENT_TITLE = re.compile(r'危险|危机.{0,3}(?:来临|迫近|倒计时)|(?<![a-z])(?:danger|peril|countdown)(?![a-z])')
INSTRUMENTAL_TAG = re.compile(r'[纯純]音[乐樂]|[无無]人[声聲]|[无無]主唱|[无無]歌[词詞]|不含人[声聲]|伴奏'
                              r'|instrumental|no[ _-]*vocals?|karaoke')
VOCAL_TAG = re.compile(r'人[声聲]版|女[声聲]|男[声聲]|演唱|合唱|有歌[词詞]|有人[声聲]|原唱|翻唱|歌曲版|人[声聲]素材'
                       r'|(?<![a-z])(?:vocals?|sung|vocal version|singer-songwriter|spoken word|a[ _-]?cappella)(?![a-z])')
EFFECT_TITLE = re.compile(r'鬼哭|鬼叫|鬼笑|尖叫|尖嚎|(?:哭泣|哭喊|抽泣|啜泣|哀[号號]|喊叫|嘶吼|笑|喘息|嚎叫|[说說][话話])[声聲]'
                          r'|恐怖的[声聲]音|[声聲][响響]素材|[拟擬]音素材|[环環]境[声聲]素材|对白[录錄]音|循[环環](?:[拟擬]音|[环環]境[音声聲])'
                          r'|(?:[风風雨雷浪水]|[车車]流|人群|施工)[声聲].{0,7}循[环環]|循[环環].{0,7}(?:白噪音|雨[声聲]|[风風][声聲])'
                          r'|(?<![a-z])(?:sound effects?|foley|sfx|room tone|ambience loop|ambient noise|'
                          r'field recording|screams?|screaming|crying sounds?|laughter|voice lines?|'
                          r'soundscape generator|white noise)(?![a-z])')
EFFECT_FOLDERS = frozenset(('音效','声效','聲效','拟音','擬音','环境声','環境聲','环境音','環境音','场景音效',
                           '循环拟音','循環擬音','sound effects','sound effect','foley','sfx','ambience loops'))
RELATED = {
    'neutral': ('warmth','aftermath'), 'warmth': ('neutral','aftermath'),
    'romance': ('warmth',), 'melancholy': ('aftermath',), 'light': ('warmth',),
    'suspense': ('menace','reveal','argument'), 'menace': ('suspense',),
    'argument': ('suspense','menace'), 'danger': ('suspense','menace','action','argument'),
    'action': ('danger',), 'reveal': ('suspense',),
    'aftermath': ('neutral','warmth','melancholy'),
}
TENSE_KINDS = {'suspense','menace','argument','conflict','danger','action','reveal'}
QUIET_KINDS = {'neutral','warmth','romance','melancholy','aftermath'}


def _description(value):
    return unicodedata.normalize('NFKC',str(value or '')).casefold()


@lru_cache(maxsize=32768)
def _known_tags(text):
    return frozenset(label for label,tag in TAGS.items() if tag.search(text))


def _asset_role(source,description,embedded=None):
    labels = embedded or {}
    title = _description(source.stem)
    named = ' '.join((title,*(_description(labels.get(k)) for k in ('title','album','genre','description'))))
    if EFFECT_TITLE.search(named) or any(_description(part) in EFFECT_FOLDERS for part in source.parent.parts):
        return '素材标注为音效、拟音或环境声。'
    if INSTRUMENTAL_TAG.search(named) or INSTRUMENTAL_TAG.search(description):
        return ''
    if labels.get('has_lyrics') or VOCAL_TAG.search(named) or VOCAL_TAG.search(description):
        return '素材标注带演唱或人声，容易与原声对白争抢。'
    return ''


def _care_mismatch(kind,title):
    if kind != 'warmth':
        return ''
    if LOSS_TAG.search(title) or TAGS['melancholy'].search(title):
        return '素材曲名明确表达离别、关系破裂或哀伤，与这段亲情照护错配。'
    if TAGS['romance'].search(title) and not FAMILY_TAG.search(title):
        return '素材曲名明确表达恋爱或浪漫关系，与这段亲情照护错配。'
    return ''


def _pressure_mismatch(section,title):
    """A broad 'daily', dramatic series or album label cannot override the actual track title."""
    purpose=_field(section,'requested_kind') or _field(section,'kind')
    formal = _field(section,'formal_context') or _field(section,'business_context')
    if not (formal or purpose in ('argument','conflict','menace','suspense','danger')):
        return ''
    name=re.sub(r'《[^》]+》','',title)
    if formal and re.search(r'抒情日常|日常抒情|甜蜜|纯爱|温馨|暖心|温情|浪漫|治愈|轻松日常|温柔日常|团聚|团圆|romantic|heartwarming',name):
        return '曲名明确指向温馨抒情或浪漫轻松，与正在交涉的商务场景不符。'
    if CLOWNING_TAG.search(name) or _PLAYFUL_BED.search(name):
        return '曲名指向逗趣、亲昵或童真，与仍在进行的交涉或紧张处境不符。'
    return ''


_HISTORY_HINT = re.compile(r'^历史分类提示:([^\s]+)(?:\s+|$)')


def _split_history_hint(text):
    match = _HISTORY_HINT.match(text)
    return (text[match.end():],match[1]) if match else (text,'')


def metadata_fit(description,kind,*,intensity=None):
    """Signed relevance in [-1, 1]. Unlabelled music has zero metadata cost."""
    kind = ALIASES.get(kind,kind)
    strength = _intensity(intensity) if kind=='light' else None
    return _metadata_fit(str(description or ''),kind,strength is not None and strength<.5)


@lru_cache(maxsize=131072)
def _metadata_fit(description,kind,soft_light=False):
    # A following episode may rank the same catalogue again. Cache only
    # text and mood evidence, never paths, reservations, tie order or picks.
    title,hint = _split_history_hint(_description(description))
    tag = _title_fit(title,kind,soft_light)
    if tag or not hint:
        return tag
    return _history_fit(hint,kind,soft_light)


@lru_cache(maxsize=1024)
def _history_fit(hint,kind,soft):
    # A migrated folder (e.g. 温情·浪漫) groups different uses. It can
    # nominate an unlabelled track for audition, never veto its real title.
    return .18 if any(_title_fit(part,kind,soft) > 0 for part in hint.split('·')) else 0.


def _title_fit(text,kind,soft_light=False):
    hits = _known_tags(text)
    if kind=='conflict':
        if CLOWNING_TAG.search(text) or PHYSICAL_SCORE.search(text) or MISSION_TAG.search(text):
            return -.91
        if hits & (QUIET_KINDS|{'light'}):
            return -.82
        if OPEN_CONFLICT_TAG.search(text):
            return .99 if ORCHESTRAL_TAG.search(text) else .83
        if ORCHESTRAL_TAG.search(text):
            return .52
        if RISING_TAG.search(text):
            return .56
        return .16 if CONFLICT_TAG.search(text) else 0.
    if 'action' in hits and kind not in ('action','danger'):
        return -.88
    if MISSION_TAG.search(text):
        return {'danger':.74,'action':.45,'suspense':.18}.get(kind,-.88)
    if kind=='light':
        # A secondary cheerful tag can also describe a martial entrance.
        # Broad library folders alone do not identify how the recording sounds.
        if MARTIAL_SCORE.search(text):
            return -.88
        if soft_light:
            # A show name in the catalog is not a second mood annotation.
            local = re.sub(r'《[^》]+》','',text)
            hits = _known_tags(local)
            if ('light' in hits and len(hits)>1 and hits <= {'light','neutral','warmth'}
                    and not CLOWNING_TAG.search(local)):
                return .96
    if kind == 'warmth':
        if LOSS_TAG.search(text) or 'melancholy' in hits:
            return -.90
        if 'romance' in hits and not FAMILY_TAG.search(text):
            return -.58
    if kind == 'melancholy' and LOSS_TAG.search(text):
        return .86
    if kind in QUIET_KINDS|{'suspense'} and ROCK_STYLE.search(text) and not INSTRUMENTAL_TAG.search(text):
        return -.50
    if kind in hits:
        return .86 if hits <= {kind,*RELATED.get(kind,())} else .60
    if kind == 'action' and hits & (QUIET_KINDS|{'light'}):
        return -.88
    if hits.intersection(RELATED.get(kind,())):
        return .27
    if kind in ('suspense','reveal') and 'danger' in hits:
        return -.20
    if hits:
        return -.52
    if SUBTLE_TAG.search(text) and kind in ('suspense','menace'):
        return .34
    if RISING_TAG.search(text) and kind in ('argument','danger','reveal'):
        return .32
    if CONFLICT_TAG.search(text):
        return .15 if kind in TENSE_KINDS else -.12
    if kind in ('warmth','romance','melancholy') and LYRICAL_TAG.search(text):
        return .10
    return 0.


# Preferred ranges for drive, impact, bass sustain and spectral balance. Drive
# combines motion and repeated accents. Impact focuses on forceful attacks
# across bands rather than either a fast beat or a loud recording by itself.
RANGES = {
    'neutral':     ((.12,.37),(.00,.28),(.12,.75),(.035,.18)),
    'warmth':      ((.12,.40),(.00,.33),(.00,.49),(.060,.23)),
    'romance':     ((.14,.43),(.00,.35),(.00,.56),(.055,.24)),
    'melancholy':  ((.12,.39),(.00,.32),(.05,.67),(.045,.21)),
    'light':       ((.39,.76),(.15,.65),(.00,.44),(.120,.33)),
    'suspense':    ((.18,.49),(.00,.34),(.13,.88),(.025,.14)),
    'menace':      ((.14,.40),(.00,.30),(.38,1.0),(.015,.11)),
    'argument':    ((.30,.70),(.05,.53),(.10,.90),(.035,.19)),
    'conflict':    ((.61,.86),(.40,.69),(.13,.86),(.024,.22)),
    'danger':      ((.42,.74),(.10,.60),(.12,.90),(.025,.21)),
    'action':      ((.61,1.0),(.43,1.0),(.20,.93),(.055,.35)),
    'reveal':      ((.20,.61),(.00,.55),(.05,.82),(.035,.23)),
    'aftermath':   ((.09,.35),(.00,.26),(.00,.72),(.030,.19)),
}
WEIGHTS = (1.40,1.25,.47,1.05)


def _field(section,name,default=None):
    return section.get(name,default) if isinstance(section,dict) else getattr(section,name,default)


def _fraction(value,default):
    try:
        number = float(value)
    except (ValueError,TypeError):
        return default
    return min(1.,max(0.,number)) if np.isfinite(number) else default


def dialogue_weight(section):
    """Use the same speech prior for excerpt matching and final ranking."""
    kind = _field(section,'kind')
    default = .85 if ALIASES.get(kind,kind) in ('argument','conflict') else .55
    return _fraction(_field(section,'dialogue_density'),default)


def _intensity(value):
    if type(value) is int:
        return _fraction(value/4,None)
    return _fraction(value,None)


def _range_cost(value, span):
    low, high = span
    return max(0.,low-value,value-high)+.12*abs(value-(low+high)/2)


class ExcerptMeasurements:
    def __init__(self,profile):
        rows = profile['windows']
        self.times = np.array([row['at'] for row in rows])
        self.durations = np.array([row['duration'] for row in rows])
        self.columns = {key:np.array([row[key] for row in rows]) for key in (
            'rms_db','activity','brightness','bass','bass_floor','speech_band','entropy',
            'flux','attack_rate','attack_strength','layered_rate','low_motion')}
        col = self.columns
        self.audible_floor = max(-76.,float(np.quantile(col['rms_db'],.9))-38.)
        self.drive = (.51*col['activity'] + .23*np.clip(col['attack_strength']/1.55,0,1)
                      + .13*np.clip(col['attack_rate']/4,0,1) + .13*np.clip(col['low_motion']/.09,0,1))
        # Dense, forceful attacks in the upper band add a stronger action layer.
        # Upper-band motion alone also occurs in playful music and sparse piano.
        self.impact = (.43*np.clip(col['layered_rate']/2.5,0,1)
                       + .37*np.clip(col['attack_strength']/1.55,0,1)
                       + .20*np.clip((col['flux']-.6)/2,0,1))
        self.edges = np.r_[0.,self.times+self.durations]
        self.drive_area = np.r_[0.,np.cumsum(self.drive*self.durations)]
        self.impact_area = np.r_[0.,np.cumsum(self.impact*self.durations)]

    def measure(self,start,duration):
        return self.measure_many([start],duration)[0]

    def measure_many(self,starts,duration):
        """Batch equal-width slices without padding, dropping offsets or changing summation order."""
        starts = np.asarray(starts,dtype=float)
        first = np.maximum(0,np.searchsorted(self.times,starts,side='right')-1)
        widths = np.searchsorted(self.times,starts+duration)-first
        results = [None]*len(starts)
        for width in np.unique(widths):
            if width < 1:
                continue
            rows = np.flatnonzero(widths==width)
            # Limit scratch space even for long passages in a 15-minute source.
            batch = max(1,65536//int(width))
            for begin in range(0,len(rows),batch):
                group = rows[begin:begin+batch]
                indices = first[group,None]+np.arange(width)
                self._measure_group(starts[group,None],duration,indices,group,results)
        return results

    def _measure_group(self,starts,duration,indices,group,results):
        times = self.times[indices]
        overlaps = np.maximum(0,np.minimum(times+self.durations[indices],starts+duration)-np.maximum(times,starts))
        audible = self.columns['rms_db'][indices]>self.audible_floor
        weights = overlaps*audible
        totals = weights.sum(axis=1)
        coverage = totals/duration
        valid = (coverage>=.80) & audible[:,0] & audible[:,-1]
        # Check each actual run of silence including its fractional edge bins.
        for i in np.flatnonzero(valid & ~audible.all(axis=1)):
            breaks = np.flatnonzero(np.diff(np.r_[False,~audible[i],False])).reshape(-1,2)
            if any(overlaps[i,a:b].sum()>=.8 for a,b in breaks):
                valid[i] = False
        if not valid.any():
            return
        indices = indices[valid]
        weights = weights[valid]/totals[valid,None]

        vecdot = getattr(np,'vecdot',None)

        def weighted(values):
            if vecdot is not None:
                return vecdot(values,weights)
            return np.array([np.dot(row,w) for row,w in zip(values,weights)])

        rms,drive,impact = self.columns['rms_db'][indices],self.drive[indices],self.impact[indices]
        result = {key:weighted(values[indices]) for key,values in self.columns.items()}
        mean_level = result['rms_db']
        width = indices.shape[1]
        edge = max(1,min(width//2,width//4+1))
        level_change = rms[:,-edge:].mean(axis=1)-rms[:,:edge].mean(axis=1)
        drive_change = drive[:,-edge:].mean(axis=1)-drive[:,:edge].mean(axis=1)
        arc = .56*np.clip(level_change/10,-1,1)+.44*np.clip(drive_change/.32,-1,1)
        force = .65*drive+.35*impact
        late_push = np.median(force[:,-edge:],axis=1)-np.median(force[:,:max(1,width*3//5)],axis=1)
        result.update(drive=weighted(drive),impact=weighted(impact),
                      heavy_share=weighted(impact>.64),coverage=coverage[valid],
                      dynamic_std_db=np.sqrt(weighted((rms-mean_level[:,None])**2)),
                      rise=arc,late_push=late_push,entry_peak_db=np.maximum(0.,rms[:,0]-mean_level),
                      attack_coverage=weighted(self.columns['attack_rate'][indices]>0),
                      speech_risk=weighted(self.columns['speech_band'][indices]*(.70+.30*impact)))
        fields = tuple(result)
        values = zip(*(column.tolist() for column in result.values()))
        for row,features in zip(group[valid],values):
            results[row] = dict(zip(fields,features))

    def outline(self,start,bounds):
        durations = bounds[:,1]-bounds[:,0]
        source_edges = np.asarray(start)[...,None]+bounds.ravel()

        def average(area):
            values = np.interp(source_edges,self.edges,area)
            return (values[...,1::2]-values[...,::2])/durations

        return np.stack((average(self.drive_area),average(self.impact_area)),axis=-1)


def _section_shape(section,length):
    phases = []
    for row in _field(section,'section_shape',[]) or []:
        if not isinstance(row,dict):
            continue
        begin,end = row.get('start_offset_frame'),row.get('end_offset_frame')
        kind = row.get('kind')
        if (type(begin) is not int or type(end) is not int or kind not in RANGES
                or not 0<=begin<end<=round(length*25)+1 or end-begin<25):
            continue
        strength = _intensity(row.get('intensity'))
        target = sum(RANGES[kind][0])/2+(.14*(strength-.5) if strength is not None else 0.)
        phases.append((begin,end,kind,target))
    if len(phases)<2:
        return None
    phases.sort()
    bounds = np.array([(begin/25,end/25) for begin,end,_,_ in phases])
    return phases,bounds,np.diff([phase[3] for phase in phases])


def _shape_cost(outline,changes):
    measured = np.diff(.70*outline[...,0]+.30*outline[...,1])
    # Sustained cues may vary phrasing. Penalize movement in the wrong
    # direction more than a smaller rise over the same dramatic transition.
    moving = np.abs(changes)>=.043
    mismatch = np.where(moving,np.maximum(0.,np.abs(changes)*.65-np.sign(changes)*measured),
                        np.maximum(0.,np.abs(measured)-.18)*.45)
    return .39*mismatch.mean(axis=-1)


def _shape_receipt(measurements,start,shape):
    if not shape:
        return []
    return [dict(start_offset_frame=begin,end_offset_frame=end,kind=role,
                 drive=round(float(drive),5),impact=round(float(impact),5))
            for (begin,end,role,_),(drive,impact) in zip(shape[0],measurements.outline(start,shape[1]))]


def _setup_bounds(section,length):
    """Compare the neutral introduction with the first reply, not the far end of the song."""
    pickup=_field(section,'opening_pickup') or {}
    if pickup.get('basis')!='spoken_setup' or _field(section,'kind') not in ('argument','menace','conflict'):
        return None
    at=(pickup['frame']-_field(section,'render_start',0))/25
    if at<1. or at+2.>length:
        return None
    return np.array([[0.,at],[at,min(at+6.,length)]])


def _setup_cost(outline,kind):
    (drive,impact),(reply,attack)=outline
    ordinary=RANGES['neutral']
    # Allow tension to be audible before the confrontation, leaving the
    # stronger attacks and acceleration for the documented speech change.
    excess=max(0.,drive-ordinary[0][1])+max(0.,impact-ordinary[1][1])
    rise=.65*(reply-drive)+.35*(attack-impact)
    target=(sum(RANGES[kind][0])-sum(ordinary[0]))/6
    return float(.48*excess+.76*max(0.,target-rise))


def _action_timing(section,length):
    """Keep picture anchors relative to the actual source trim, including its pickup."""
    action=_field(section,'activity_phrase') or {}
    if _field(section,'kind')!='action' or action.get('activity')!='combat':
        return None
    keys=('entry_frame','confirmed_frame','release_frame','stop_frame')
    if not all(type(action.get(k)) is int for k in keys):
        return None
    origin=_field(section,'render_start',0)
    entry,accent,release,stop=((action[key]-origin)/25 for key in keys)
    stop=min(length,stop)
    if 0<=entry<accent<release<=stop:
        return entry,accent,release,stop
    return None


def _action_attacks(profile):
    """Strong measured bass attacks can support a picture cut even without a stable BPM."""
    from music_features import _peaks
    if not isinstance(profile.get('low_onset_series'),list):
        return np.array([])
    series=np.asarray(profile['low_onset_series'],dtype=float)
    hop=profile.get('pulse_hop_seconds',.01)
    peaks=_peaks(series,hop)
    if not len(peaks):
        return np.array([])
    strength=series[peaks]
    threshold=max(.22,float(np.median(strength))*1.16,float(np.quantile(strength,.75)))
    return profile.get('pulse_origin_seconds',.032)+hop*peaks[strength>=threshold]


def _action_cost(outline):
    """A strong first phrase followed by relief beats a louder, unchanging loop."""
    drive,impact=outline[0]
    cost=max(0.,.70-drive)+.80*max(0.,.54-impact)
    if len(outline)>1:
        later,tail=outline[1]
        drop=.65*(drive-later)+.35*(impact-tail)
        cost+=.85*max(0.,.20-drop)+.60*max(0.,tail-.38)+.33*max(0.,later-.55)
    if len(outline)>2:
        # A quiet last chord must not disguise a second burst after the
        # outcome. Leave a short decay for the final impact itself.
        answer,attack=outline[2]
        cost+=.45*max(0.,answer-drive+.10)+.45*max(0.,attack-impact+.10)
    return float(cost)


def _business_tags(source,embedded,history_hint=''):
    """Style hints for dialogue scenes. They never assert detected instruments."""
    title=' '.join(_description(t) for t in (source.stem,embedded.get('title'),embedded.get('genre')))
    album=_description(embedded.get('album'))
    # Only nearby collection labels count. A mixed classical catalogue or
    # the name of an arbitrary user directory is not a style determination.
    collection=any(re.fullmatch(r'(?:古风|古装|武侠|仙侠|国风)(?:配乐|影视及游戏原声|影视原声|音乐|原声)?',p)
                   for p in source.parent.parts[-2:])
    period=bool(_PERIOD_TAG.search(title))
    album_period=bool(_PERIOD_TAG.search(album))
    instrument=bool(_TRADITIONAL_TAG.search(title)
                    or (period or album_period or collection) and re.search(r'(?<![长竖木警汽鸣])笛|箫',title))
    plain=bool(_PLAIN_TAG.search(title))
    other=bool(re.search(r'欢快|搞笑|温情|浪漫|虐心|悲伤|童趣',history_hint))
    return dict(period_title=period,period_collection=collection or album_period,contrasting_hint=other,
                traditional_instrument_hint=instrument,plain_arrangement_hint=plain)


def _business_cost(features,kind,tags,arc='steady'):
    """Avoid florid foreground scoring while keeping genuine confrontations forceful."""
    if tags['traditional_instrument_hint']:
        style=.34
    elif tags['period_title']:
        style=.14
    elif tags['period_collection'] and not tags['plain_arrangement_hint']:
        style=.045
    else:
        style=0.
    limits={'conflict':(.70,.52,.27),'argument':(.53,.33,.13)}
    drive,impact,heavy=limits.get(kind,(.44,.25,.08))
    texture=(.48*max(0.,features['drive']-drive)+.60*max(0.,features['impact']-impact)
             +.35*max(0.,features['heavy_share']-heavy)+.70*max(0.,features['speech_risk']-.16))
    if kind in ('argument','menace','suspense'):
        # A dramatic title alone can nominate a lament or a free, lyrical
        # solo. Check a contrary collection hint against the actual pulse.
        if tags['contrasting_hint'] and features['low_motion']<.045 and features['impact']<.31:
            style+=.09
        texture+=.025*max(0.,features['dynamic_std_db']-5.5)
    if kind=='argument':
        texture+=(.42*max(0.,.48-features['drive'])+.48*max(0.,.60-features['attack_coverage'])
                  +.90*max(0.,.05-features['low_motion']))
        if arc=='build':
            # For a sustained escalation, turning up the same relaxed tempo
            # is not enough. Prefer a measured increase of rhythmic pressure.
            texture+=.82*max(0.,.15-features['late_push'])
            texture+=.55*max(0.,sum(RANGES[kind][0])/2-features['drive'])
            if tags['contrasting_hint'] and features['low_motion']<.05:
                style=max(style,.045)
    return style,texture


def measure_excerpt(job,path,start_s,duration_s,work,*,section=None):
    """Measure a fixed source interval for an audit or a user-provided reference."""
    profile = analyze(job,path,work)
    if start_s < 0 or duration_s <= 0 or start_s+duration_s > profile['analyzed_seconds']+.001:
        raise ValueError('试听选段不在已分析音频范围内')
    measurements=ExcerptMeasurements(profile)
    result = measurements.measure(start_s,duration_s)
    if result is None:
        raise ValueError('试听选段缺少连续可听内容')
    if section is not None:
        result['section_shape']=_shape_receipt(measurements,start_s,_section_shape(section,duration_s))
    return dict(result,**_excerpt_pulse(profile,start_s,duration_s))


@lru_cache(maxsize=128)
def _acoustic_targets(kind,intensity):
    targets = RANGES[kind]
    if intensity is None:
        return targets
    shift = (intensity-.5)*.14
    drive = tuple(float(np.clip(value+shift,0,1)) for value in targets[0])
    return (drive,*targets[1:])


def _acoustic_fit(features,kind,intensity,arc,dialogue):
    drive, impact = features['drive'], features['impact']
    targets = _acoustic_targets(kind,intensity)
    costs = {key:_range_cost(value,span)*weight for key,value,span,weight in zip(
        ('drive','impact','bass_floor','brightness'),
        (drive,impact,features['bass_floor'],features['brightness']),targets,WEIGHTS)}
    heavy = features['heavy_share']
    if kind in QUIET_KINDS or kind in ('suspense','menace'):
        costs['forceful_hits'] = heavy*.39
    elif kind=='light' and intensity is not None and intensity<.5:
        # Keep a playful pulse but prefer fewer forceful accents for gentle exchanges.
        costs['forceful_hits'] = heavy*.39*(1-2*intensity)
    elif kind == 'argument':
        # Heated public confrontations can build in place while leaving
        # room for dialogue. Penalize bursts that dominate the whole interval.
        allowed = .32 if arc == 'build' and features['rise']>.16 else .22
        costs['forceful_hits'] = max(0.,heavy-allowed)*.48
    elif kind == 'danger':
        costs['forceful_hits'] = max(0.,heavy-.42)*.25
    rise = features['rise']
    if arc == 'build':
        costs['shape'] = max(0.,.20-rise)*.19 + max(0.,.06-features['late_push'])*.35
    elif arc == 'release':
        costs['shape'] = max(0.,.17+rise)*.24
    elif arc == 'steady':
        costs['shape'] = max(0.,abs(rise)-.22)*.20
    costs['speech_band'] = dialogue*max(0.,features['speech_risk']-.19)*.49
    if kind in ('suspense','reveal') and dialogue > .55:
        costs['foreground_conflict'] = (dialogue-.55)*(.90*max(0.,impact-.30)+.63*max(0.,heavy-.13))
    costs['entry'] = min(12.,features['entry_peak_db'])*(.004 if kind == 'action' else .013)
    costs['continuity'] = (1-features['coverage'])*.32
    return sum(costs.values()), costs


def _mismatch(features,kind,tag,score,arc='steady',duration=0.,dialogue=0.):
    drive, impact, heavy = features['drive'], features['impact'], features['heavy_share']
    if kind=='conflict':
        if (drive<.58 or impact<.38 or features['attack_coverage']<.72
                or (features['layered_rate']<.45 and heavy<.16)):
            return '选段没有足够连贯的快节奏推进和跨频带重音，激烈对峙需要更有推动的乐段。'
        if impact>.84 or (dialogue>.55 and features['speech_risk']>.26):
            return '持续冲击或对白带能量过高，容易掩过正面交锋。'
    if kind == 'action':
        if (drive < .56 or impact < .38 or heavy < .12 or features['attack_coverage'] < .53
                or (features['bass_floor'] < .21 and features['low_motion'] < .067)):
            return '选段缺少持续重击、低频支持或动作推进，暂缓使用。'
        if tag < -.75:
            return '素材明确标注为抒情或俏皮，动作型冲击证据不足。'
    if kind == 'danger' and (drive < .29 or (drive < .39 and features['rise'] < .14)):
        return '选段没有足够的节奏推进或渐强。'
    if kind == 'menace' and (drive > .56 or impact > .48 or heavy > .32):
        return '选段冲击或推进太强，压迫段需要持续低沉、较少重击的织体。'
    if kind in QUIET_KINDS|{'suspense'} and (impact > .60 or heavy > .43):
        return '选段的重击覆盖太高，容易把对话或观察拍成身体行动。'
    if (kind in ('suspense','reveal') and dialogue >= .65
            and (impact > .51 or (heavy > .31 and drive > .61))):
        return '这段对白较密，候选的冲击已接近动作层级。'
    if kind == 'argument' and (impact > .65 or heavy > .62):
        return '选段持续出现强烈跨频带冲击，超过真人言语冲突所需的推进。'
    if kind == 'argument' and drive < .24:
        return '选段缺少支撑言语较劲的克制推动。'
    # A locked groove can pass the average argument ranges. For a long build,
    # require a distinct late change when attacks already fill most of the cue.
    if (kind == 'argument' and arc == 'build' and duration >= 24 and impact > .34
            and features['attack_coverage'] > .85 and features['late_push'] < .12
            and (features['rise'] < .24 or features['dynamic_std_db'] < 2.8)):
        return '选段从头到尾维持密集拍组，后段缺少清楚的加压空间。'
    if score > .49 or (tag < -.72 and score > .23):
        return '声学属性与当前剧情段落的差距过大。'
    return ''


def _unavailable(reason,metadata=0.,*,duration=0.,unreadable=False):
    return dict(mode='unavailable',start_s=0.,duration_s=duration,score=9.,acoustic_score=None,
                features={},appropriate=False,confidence=0.,reason=reason,metadata_fit=metadata,
                unreadable=unreadable)


def _valid_cached_match(saved,seconds):
    """Check every source interval that a later vocal or continuity retry may use."""
    def number(value):
        return type(value) in (int,float) and np.isfinite(value)

    if (not isinstance(saved,dict) or saved.get('unreadable') is True
            or not isinstance(saved.get('features'),dict) or not isinstance(saved.get('reason'),str)
            or not number(saved.get('duration_s')) or saved['duration_s']<0):
        return False
    duration=saved['duration_s']
    if saved.get('mode')=='unavailable':
        if saved.get('appropriate') is not False:
            return False
    elif (saved.get('mode')!='measured_excerpt' or duration<=0
          or abs(duration-float(seconds))>.00201):
        return False
    elif saved['features'] or 'metadata_fit' in saved:
        if (not all(number(saved.get(k)) for k in ('metadata_fit','acoustic_score','confidence','speech_masking_proxy'))
                or not 0<=saved['confidence']<=1 or not 0<=saved['speech_masking_proxy']<=1.001
                or not all(number(saved['features'].get(k)) for k in ('drive','impact','speech_risk','coverage'))
                or saved.get('same_recording') is not None):
            return False
    available=saved.get('analyzed_seconds')
    alternatives=saved.get('alternatives',[])
    if not isinstance(alternatives,list) or (available is not None and not number(available)):
        return False
    return all(isinstance(row,dict) and type(row.get('appropriate')) is bool
               and number(row.get('score')) and number(row.get('start_s')) and row['start_s']>=0
               and (available is None or row['start_s']+duration<=available+.00001)
               for row in (saved,*alternatives))


def match_excerpt(job,path,seconds,section,work,*,description=None):
    """Return the best source window and report when evidence supports leaving it unscored."""
    from local_evidence import cache_path, cached_json, save

    cache = None
    if job.get('evidence_cache'):
        try:
            identity = analysis_identity(job,path)
            plan = [_field(section,name) for name in ('kind','intensity','dialogue_density','arc','section_shape')]
            supplied = description if description is not None else _field(section,'description')
            key = [identity, float(seconds), None if supplied is None else _description(supplied), plan]
            role = ALIASES.get(plan[0],plan[0])
            purpose = _field(section,'requested_kind') or role
            if _field(section,'business_context') and not job.get('_single_requested_music'):
                key.append(['business-setting-v6',_business_tags(Path(path),{})])
            setup=_setup_bounds(section,seconds)
            if setup is not None:
                key.append(['spoken-setup-v1',setup.tolist()])
            action=_action_timing(section,seconds)
            if action:
                key.append(['action-phrase-v2',*action])
            if not job.get('_single_requested_music') and (_field(section,'formal_context')
                    or purpose in ('argument','conflict','menace','suspense','danger')):
                key.append(['pressure-title-v3',purpose,bool(_field(section,'formal_context'))])
            if role=='light':
                key.append('light-intensity-v1')
            elif role=='neutral' and plan[-1]:
                key.append('neutral-section-tags-v1')
            cache = cache_path(job,'music-match-v2',key)
            saved = cached_json(cache)
            if _valid_cached_match(saved,seconds):
                return saved
        except (OSError,TypeError,ValueError):
            # A failed cache lookup is allowed to use the normal analysis.
            cache = None
    result = _match_excerpt(job,path,seconds,section,work,description=description)
    if cache and result.get('unreadable') is not True:
        try:
            if analysis_identity(job,path) == identity:
                save(cache,result)
        except (OSError,TypeError,ValueError):
            pass
    return result


def match_continuation(job,path,seconds,section,work,*,description,turn):
    """Reuse the acoustic profile, never another window's unconstrained winner."""
    return _match_excerpt(job,path,seconds,section,work,description=description,turn=turn)


def match_reprise(job,path,seconds,section,work,*,description,used):
    """A returning theme must fit a different source passage, including its handles."""
    return _match_excerpt(job,path,seconds,section,work,description=description,used=used)


def _match_excerpt(job,path,seconds,section,work,*,description=None,turn=None,used=()):
    kind = _field(section,'kind','neutral')
    kind = ALIASES.get(kind,kind)
    if kind == 'silence':
        return _unavailable('当前段落安排保留原声。')
    kind = kind if kind in RANGES else 'neutral'
    if not np.isfinite(seconds) or seconds < .96:
        return _unavailable('配乐段太短，无法可靠判断织体和接续。')
    source = Path(path)
    supplied = description if description is not None else _field(section,'description')
    text = _description(supplied if supplied is not None else f'{source.parent.name} {source.stem}')
    tag = metadata_fit(text,kind,intensity=_field(section,'intensity'))
    text,history_hint = _split_history_hint(text)
    title = _description(source.stem)
    if not job.get('_single_requested_music') and (reason:=_pressure_mismatch(section,title)):
        return _unavailable(reason,min(tag,-.78))
    if kind=='light' and (MARTIAL_SCORE.search(text) or MARTIAL_SCORE.search(title)):
        return _unavailable('素材标注为战鼓、军乐或强势登场，不适合轻松段落。',-.88)
    care_reason = _care_mismatch(kind,title)
    if care_reason:
        return _unavailable(care_reason,min(tag,-.88))
    if kind=='conflict' and (CLOWNING_TAG.search(text) or CLOWNING_TAG.search(title)
                             or PHYSICAL_SCORE.search(text) or MISSION_TAG.search(text)):
        return _unavailable('该曲标注为荒诞喜剧、追逐战斗或任务行动，不适合严肃对抗。',tag)
    if kind not in ('action','danger','conflict') and (TAGS['action'].search(text) or TAGS['action'].search(title)):
        return _unavailable('素材明确标注追逐、打斗或其他身体行动。',tag)
    if kind in ('argument','menace') and (MISSION_TAG.search(text) or MISSION_TAG.search(title)
                                          or IMMINENT_TITLE.search(title)):
        return _unavailable('素材标注为任务行动或迫近危险，当前段落适合真人对话的压力。',tag)
    role = _asset_role(source,text)
    if role:
        return _unavailable(role,tag)
    try:
        profile = analyze(job,source,work)
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        return _unavailable(f'配乐素材无法完成声学分析：{str(error)[:160]}',tag,unreadable=True)
    embedded = profile.get('embedded_labels') or {}
    if not job.get('_single_requested_music') and (reason:=_pressure_mismatch(section,_description(embedded.get('title')))):
        return _unavailable(reason,min(tag,-.78))
    role = _asset_role(source,text,embedded)
    if role:
        return _unavailable(role,tag)
    care_reason = _care_mismatch(kind,_description(embedded.get('title')))
    if care_reason:
        return _unavailable(care_reason,min(tag,-.88))
    embedded_genre = _description(embedded.get('genre'))
    described_music = ' '.join((text,*(_description(embedded.get(k)) for k in ('title','genre','description'))))
    if kind=='light' and MARTIAL_SCORE.search(described_music):
        return _unavailable('录音内嵌标注为战鼓、军乐或强势登场，不适合轻松段落。',-.88)
    orchestral = bool(ORCHESTRAL_TAG.search(described_music))
    if kind=='conflict':
        if CLOWNING_TAG.search(described_music) or PHYSICAL_SCORE.search(described_music):
            return _unavailable('记录的作品风格是喜剧或明确身体行动，与严肃对抗错配。',tag)
        if orchestral and tag>=0:
            tag = min(1.,tag+.19)
    if (kind in QUIET_KINDS|{'suspense'} and ROCK_GENRE.search(embedded_genre)
            and not INSTRUMENTAL_TAG.search(described_music)):
        tag = min(tag,-.50)
    available = float(profile['analyzed_seconds'])
    length = min(float(seconds),available)
    if seconds-length > .002:
        return dict(_unavailable('素材可分析时长不足以覆盖当前段落。',tag,duration=length),can_join_phrase=True)
    measurements = ExcerptMeasurements(profile)
    intensity = _intensity(_field(section,'intensity'))
    dialogue = dialogue_weight(section)
    shape = _section_shape(section,length)
    setup = _setup_bounds(section,length)
    business=(_business_tags(source,embedded,history_hint) if _field(section,'business_context')
              and not job.get('_single_requested_music') else None)
    if kind=='neutral' and 0<tag<.86 and shape and intensity is not None and intensity<.5:
        # For a gentle scene, another mood explicitly present in this cue is
        # corroboration, not a conflicting tag. Never assume this across a dispute.
        moods = {phase[2] for phase in shape[0]}
        labels = _known_tags(re.sub(r'《[^》]+》','',text))
        if ((moods|labels)<={'neutral','warmth','light','romance'}
                and 'neutral' in labels and (moods & labels)-{'neutral'}
                and not (CLOWNING_TAG.search(text) or MARTIAL_SCORE.search(text))):
            tag = .86
    default_arc = {'danger':'build','aftermath':'release','reveal':'build'}.get(kind,'steady')
    arc = _field(section,'arc',default_arc)
    if arc not in ('build','release','steady'):
        arc = default_arc
    # Keep a small decoding margin when the source exit nearly coincides with
    # the end of the recording. WAV export still checks the full frame count.
    last = max(0.,available-length-.012)
    step = max(.5,np.ceil(last/380)*.5)
    starts = [*np.arange(0,last,step),last]
    action=_action_timing(section,length)
    if action:
        entry,accent,release,stop=action
        bounds=[[entry,release]]
        if stop-release>=2:
            bounds.append([release,stop])
        if stop-release>=4:
            bounds.append([release+.6,release+4])
        bounds=np.array(bounds)
        attacks=_action_attacks(profile)
        # Keep the cut and both fades intact. Audition source offsets that put
        # an actual transient on the confirming shot, in addition to the grid.
        onsets=attacks[(attacks>=accent)&(attacks<=last+accent)]-accent
        if len(onsets) and turn is None:
            starts=sorted(set(starts).union(np.round(onsets[::max(1,(len(onsets)+95)//96)],5)))
    if turn is not None:
        from music_turn import source_options
        starts=list(source_options(profile,starts,length,turn))
    elif used:
        # Include the exact exit of each used passage. A half-second search
        # grid can miss the only available interval at the end of a track.
        starts=sorted({round(float(p),5) for p in (*starts,*(hi for _,hi in used))
                       if 0<=p<=available-length
                       and all(p>=hi or p+length<=lo for lo,hi in used)})
    candidates = []
    features_by_start = measurements.measure_many(starts,length)
    if shape:
        shape_costs = _shape_cost(measurements.outline(starts,shape[1]),shape[2])
    if setup is not None:
        setup_outlines = measurements.outline(starts,setup)
    if action:
        action_outlines = measurements.outline(starts,bounds)
    for index,(start,features) in enumerate(zip(starts,features_by_start)):
        if features is None:
            continue
        distance,costs = _acoustic_fit(features,kind,intensity,arc,dialogue)
        mismatch = _mismatch(features,kind,tag,distance,arc,length,dialogue)
        score = distance-.155*tag
        if shape:
            costs['section_shape'] = float(shape_costs[index])
            score += costs['section_shape']
        if setup is not None:
            costs['spoken_setup']=_setup_cost(setup_outlines[index],kind)
            score+=costs['spoken_setup']
        if action:
            costs['action_arc']=_action_cost(action_outlines[index])
            delta=float(np.min(np.abs(attacks-start-accent))) if len(attacks) else 1.
            costs['action_attack']=.12*min(1.,delta/.12)
            score+=costs['action_arc']+costs['action_attack']
        if business:
            costs['setting_style'],costs['setting_texture']=_business_cost(features,kind,business,arc)
            score+=costs['setting_style']+costs['setting_texture']
        candidates.append((bool(mismatch),score,float(start),mismatch,distance,costs,features))
    if not candidates:
        return dict(_unavailable('未找到覆盖段落且内外连续可听的选段。',tag,duration=length),can_join_phrase=True)
    candidates.sort(key=lambda item:item[:3])
    transition={}
    if business:
        transition['business_tags']=business
    if turn is not None:
        from music_turn import choose_section
        selected=choose_section(turn,profile,measurements,candidates,length,tag)
        if selected is None:
            return _unavailable('原曲没有同时满足情绪、可听时长和衔接要求的乐段。',tag,duration=length)
        chosen,proof=selected
        # A generic next-best offset has not passed the beat and reuse tests.
        # If vocals or continuity fail here, let the normal catalogue take over.
        transition['same_recording']=proof
    else:
        chosen=candidates[0]
    mismatch,score,start,reason,distance,costs,features = chosen
    confidence = float(np.clip(.82-distance*.8+tag*.13,0,.93))
    if length < 4. or abs(tag)<.20:
        ceiling = .64 if kind in QUIET_KINDS|{'light'} else .72
        confidence = min(ceiling,confidence)
    if mismatch:
        confidence = min(.37,confidence)
    if not reason:
        arc_note = {'build':'蓄势', 'release':'回落', 'steady':'延续'}.get(arc)
        reason = (f'按{arc_note}选取可连续使用的段落，织体推进 {features["drive"]:.2f}，'
                  f'跨频带冲击 {features["impact"]:.2f}，对白频带风险 {features["speech_risk"]:.2f}。')
    pulse = _excerpt_pulse(profile,start,length)
    shape_receipt = _shape_receipt(measurements,start,shape)
    features = {key:round(value,5) for key,value in features.items()}
    features.update({key:pulse[key] for key in ('low_transient','low_pulse_strength','pulse_rate_hz')})
    return dict(mode='measured_excerpt',start_s=round(start,5),duration_s=round(length,5),score=round(score,6),
                appropriate=not mismatch,confidence=round(confidence,3),reason=reason,kind=kind,arc=arc,
                metadata_fit=tag,acoustic_score=round(distance,6),features=features,
                score_components={key:round(value,6) for key,value in costs.items()},section_shape=shape_receipt,
                bpm=pulse['bpm'],bpm_confidence=pulse['bpm_confidence'],bpm_status=pulse['bpm_status'],
                pulse_count=pulse['pulse_count'],dynamic_std_db=features['dynamic_std_db'],
                speech_masking_proxy=features['speech_risk'],candidate_windows=len(candidates),
                orchestral_style_metadata=orchestral,
                analyzed_seconds=available,analysis_truncated=profile['truncated'],
                **transition,alternatives=[] if turn is not None else [dict(start_s=round(alt[2],5),score=round(alt[1],6),appropriate=not alt[0])
                              for alt in candidates[1:4]],
                limitation='音频特征和素材分类用于估计选段契合度。BPM 只报告可复核的低频脉冲，织体、人声风险和音乐情绪仍需试听确认。')


def match_phrase(job,path,seconds,section,work,*,description=None):
    """Try a substantial contiguous passage of the same recording after full-length auditions."""
    source = Path(path)
    profile = analyze(job,source,work)
    rows = profile['windows']
    floor = ExcerptMeasurements(profile).audible_floor
    longest = run = 0.
    for row in rows:
        run = run + row['duration'] if row['rms_db']>floor else 0.
        longest = max(longest,run)
    # Leave a margin for frame-accurate join points and for encoder silence.
    maximum = min(32*25,int((longest-.12)*25),int(seconds*25)-1)
    for count in dict.fromkeys((maximum,min(maximum,16*25),min(maximum,8*25),min(maximum,4*25))):
        if count<4*25:
            break
        result = match_excerpt(job,source,count/25,section,work,description=description)
        if result.get('appropriate'):
            return dict(result,mode='measured_phrase',source_passage_frames=count,duration_s=seconds,
                        reason=result['reason']+'。用同一录音的连续乐句接满安排的时长。')
    return _unavailable('素材没有足够长且与本段匹配的连续可听乐句。')
