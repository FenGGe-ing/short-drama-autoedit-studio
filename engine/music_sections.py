"""Spot score changes against retained speech and picture on the record clock."""
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import subprocess

from local_evidence import clean, model_can_use_gpu, model_paths, task_model
from model_api import is_api
from model_answer import incomplete_explanation


FPS = 25
REASON_CHARS = 60
LABELS = {
    'neutral': '克制铺底', 'warmth': '亲情与照护', 'melancholy': '悲伤失落', 'light': '轻松喜悦',
    'suspense': '疑虑与暗流', 'menace': '压迫威胁', 'argument': '言语对抗', 'danger': '现实危机',
    'action': '肢体对抗', 'reveal': '揭晓反转', 'aftermath': '冲突余波', 'silence': '原声留白',
}

# These patterns only support the offline fallback and the distinction between
# an enacted event and a spoken reference. The model reads the surrounding action.
CONTACT = re.compile(
    r'扭打|互殴|拳打脚踢|掐住.{0,6}脖子|揪住.{0,6}衣领|架住.{0,16}(?:胳膊|手臂|双臂|对方|[他她])|'
    r'拖着.{0,12}往外|(?:把|将)[^，。]{1,10}(?:往外拖|按倒|摁倒|制伏)|挥拳(?:打向|击中)|扑倒(?:对方|他|她)|'
    r'拳头.{0,8}(?:砸向|打在)|踹向|追打|近身搏斗|刺中|开枪射击|追着.{0,10}(?:不放|不肯停|逃跑)')
RESTRAINT = re.compile(r'架住|往外拖|拖着|按倒|摁倒|制伏')
FIGHT = re.compile(r'扭打|互殴|拳打|掐住.{0,6}脖子|挥拳|拳头.{0,8}(?:砸向|打在)|踹向|追打|搏斗|刺中|开枪|追着')
RESISTANCE = re.compile(r'奋力挣扎|拼命挣(?:扎|脱)|踢翻[^，。]{0,15}(?:桶|椅|箱|桌)|推开.{0,10}(?:抓|架|按)住')
PRESENT_RISK = re.compile(
    r'刹车.{0,4}失灵|(?:车|车辆|汽车)[^，。]{0,12}(?:失控|打滑|坠落)|(?:疾驰|踏板)[^。]{0,36}毫无阻力|'
    r'失控的.{0,6}车.{0,6}(?:冲下|冲向|滑下)|车.{0,9}撞断.{0,6}护栏|'
    r'被困[^，。]{0,16}(?:火|水|坍塌)|浓烟[^，。]{0,12}(?:呛|淹没|逃生)|'
    r'火势.{0,6}(?:蔓延|封住)|火舌.{0,8}(?:扑向|舔到|烧过)|洪水.{0,8}(?:涌进|卷走|淹没)|水位.{0,4}(?:猛涨|迅速上涨)|'
    r'鲜血(?:不停|不断).{0,8}(?:流|涌)|伤口.{0,10}(?:喷血|血流不止)|呼吸.{0,5}(?:困难|衰竭)|'
    r'无法呼吸|喘不上气|(?:房屋|楼板).{0,8}(?:正在坍塌|开始坍塌|垮下来|正在下沉)|'
    r'眼看[^。]{0,14}(?:就要撞上|就要坠落)|失控.{0,12}(?:正冲向|撞向人群)')
RISK_RETELLING = re.compile(r'听说|回想起|回忆起|讲述|回顾|报道|通报|宣布|复述|转述|讣告|悼念|前一晚|昨晚|昨天|昨夜|上次|当年的|之前的|此前的')
RECOVERY = re.compile(r'从[^。]{0,16}(?:破碎|变形|受损|烧毁|倒塌)[^。]{0,18}(?:爬出|爬离|走出|被救出)|'
                      r'脱离险境|已被救出|伤者[^，。]{0,14}(?:获救|已撤离|接受包扎)|事后[^，。]{0,16}检查伤口')
RETREAT = re.compile(r'松开[了]?[对他她]?的?手|退到一旁|收起.{0,6}(?:武器|刀|枪)|停止(?:扭打|挣扎)|危险解除|脱离险境')
POWER_SHIFT = re.compile(r'瞬间死寂|脸色煞白|大气不敢出|强作镇定|紧张地等着[^。]{0,10}发话')
STOP = re.compile(r'^(?:住手|停手|都给我停下|都停下|放开[他她]|让[他她]走|到此为止)[。！？!?.\s]*$')
ORDER = re.compile(r'^(?:保安|来人)(?=[，,！!。\s]|$)|把[^，。]{1,30}(?:赶出去|拖出去|拿下|按住|抓起来)')
COERCION = re.compile(r'(?:如果|要是|再敢|你敢|否则|不然)[^。；]{0,34}(?:别怪我|别想|不客气|代价|后果|全家|开除|坐牢|休想)')
DIRECT_THREAT = re.compile(r'(?:我会|我就|我让|别逼我)[^。；]{0,16}(?:伤害|伤到|毁掉|揭发|封杀|开除|杀了|别想活|报警抓)')
PRESSURE = re.compile(r'要挟|胁迫|威逼|勒索|相挟|用[^。]{0,12}作筹码|堵住[^。]{0,12}(?:去路|退路|出口)|拦住[^。]{0,12}不让[^。]{0,8}走')
CONTEST = re.compile(r'据理力争|大声质问|厉声呵斥|怒斥|斥责|不忿|争辩|反唇相讥|怒极反笑|大吼|拍桌')
RIDICULE = re.compile(r'嘲讽|讥讽|嗤笑|鄙夷|挖苦|辱骂|破口大骂|恶语相向|丢人现眼|也配|看不起')
TEASING = re.compile(r'开玩笑|打趣|逗笑|故意逗|佯装气恼|假装生气|闹着玩')
INTERNAL_VOICE = re.compile(r'(?<![A-Za-z])OS(?![A-Za-z])|内心|心声|心想', re.I)
PRESENTING = re.compile(r'拿出|取出|掏出|捧出|亮出|递给|递过|送上|展示|摊开|打开|揭开')
AFFECTION = re.compile(r'温柔|亲切|宠溺|撒娇|甜蜜|亲昵|含笑|轻松|愉快')
UNSAFE_GESTURE = re.compile(r'威胁|恐吓|挟持|勒索|伤害|杀|灭口|刀|枪|毒|炸弹|跟踪|陷阱|报复|假笑|冷笑|强颜欢笑|恐惧|惊恐')
OBJECTION = re.compile(r'凭什么|我需要一个解释|暗箱操作|你算个什么|我不同意|你撒谎')
DISMISSAL = re.compile(r'没有理由|无可奉告|没得商量|我说了算|不用解释|不接受|不可能|就是我的解释|我已经说过')
FACTUAL_QUESTION = re.compile(r'(?:有几[种项个条]|有(?:哪些|多少)|是什么|叫什么(?:名字)?|怎么[算做])[。！？?\s]*$')
CHECKING = re.compile(r'核实|核对|查(?:一)?下|求证|(?:答|说)不(?:上来|出来)')
EXAMINING = re.compile(r'(?:目光落在|翻看|查看|捡起|扫了眼|拿起)[^。]{0,16}(?:简历|名单|合同|文件|记录|报告|账本|照片|证据)')
PRIVATE_ADDRESS = re.compile(r'自言自语|喃喃自语|独自.{0,7}(?:念|说)|对着(?:照片|遗像|镜子|画像)|说给自己听')
OPEN_ADDRESS = re.compile(r'当面(?:质问|指责|斥责|辱骂|争执|警告|要挟|威胁)|(?:向|冲着|对着)[^。]{1,16}(?:质问|怒斥|呵斥|责骂|下令|要挟|威胁)|'
                          r'指着[^。]{1,12}(?:的鼻子|怒骂|吼道)|(?:拦住|堵住)[^。]{1,14}(?:去路|退路)')
CARE_OFFER = re.compile(r'喝(?:点|口|些)?水|去医院(?:看看|检查)|送你去医院|叫救护车|扶你(?:起来|过去)|帮你包扎|递(?:给[^。]{0,6})?(?:水|水杯|水瓶|矿泉水)')
CARE_DECLINE = re.compile(r'^(?:妈|爸)?(?:我(?:真(?:的)?)?没事|没事|不用了|不必了|不渴|我不渴|别担心|不用扶|我自己来|不用去医院)儿?$')
MEDIATION = re.compile(r'握手言和|两人.{0,8}达成和解|同意和解|气氛缓和|收回刚才的话')
APOLOGY = re.compile(r'^(?:对不起|抱歉|不好意思)[^。]{0,24}(?:我错|我误会|我收回|我不该|是我的错)')
ACCEPTS = re.compile(r'^(?:没关系|没事|我接受|我原谅|别放在心上)')
PROCEDURE = re.compile(r'规矩|规定|行为准则|工作要求|出入权限|不该.{0,4}不|不能靠近|禁止进入')
ESCALATION = re.compile(r'厉声呵斥|怒斥|大吼|大声质问|猛地一拍桌|激烈争执|实名举报')
CONCEALMENT = re.compile(r'装作|装出|掩饰|刻意|眼底.{0,8}(?:闪过|冰冷)|下意识.{0,8}(?:攥紧|捂住)|指关节泛白|强装镇定')
INTENT = re.compile(r'查清|给我继续查|暗中|绝不罢休|连本带利|你做梦也想不到|不要打草惊蛇')
INQUIRY = re.compile(r'继续查|追查|查清.{0,9}(?:是谁|身份|真相|来历)|暗中.{0,5}(?:查|跟踪)|别惊动|不要打草惊蛇')
UNRESOLVED = re.compile(r'还没查到|尚未查明|暂时找不到|目前没查清|身份不明|还不能确认')
CLUE = re.compile(r'照片|录像|影像|线索|调查记录|目击证词|证据|偷拍视频')
SOLO_STAGE = re.compile(r'独自|自言自语|低声自语|喃喃自语|仰视着|凝望着')
REACTION = re.compile(r'一切都想起来|恍然大悟|认出|听到[^。]{0,38}(?:一僵|震惊|愣住)|证实了')
NOTICE = re.compile(r'听到|听见|认出|一眼看到|一眼看见')
STARTLE = re.compile(r'猛地一僵|浑身一僵|面带震惊|神情震惊|极度震惊|瞳孔骤然放大|猛地抬头|下意识.{0,6}捂住|突然愣住|愕然')
MASKED_GRIEF = re.compile(r'压下[^。]{0,8}颤抖|强撑着[^。]{0,12}微笑|强挤出[^。]{0,10}笑|强忍.{0,5}眼泪')
DISCOVERY = re.compile(r'原来|真相|果然是|不幸身亡|(?:明天|现在)来.{0,8}(?:报[到道]|上班)')
LOSS_NEWS = re.compile(r'不幸身亡|证实.{0,12}(?:遇难|病故|去世)|没有抢救过来|没能救回来')
MOURNING = re.compile(r'胸前别着白花|默哀|追悼|灵堂|神情沉痛|面色沉痛|抹着眼泪|垂泪|眼眶泛红')
WARM = re.compile(r'慈爱|温柔|宽慰|安慰|笑着拍|托起来抱进|兴奋地拉开椅子|神情充满干劲|小心翼翼[^。]{0,16}抱')
JOY = re.compile(r'满脸兴奋|喜悦|学士服.{0,12}笑|笑容灿烂|兴高采烈|得意地笑|忍俊不禁|喜出望外|惊喜地|露出惊喜')
KIN = re.compile(r'^(?:妈妈|爸爸|妈|爸|儿子|老伴|孩子)(?=[，,。!！\s我你您别快没]|$)|亲生|婴儿|母亲|家人|母子|父子')
LOSS = re.compile(r'悲痛|失声痛哭|心痛如绞|心如刀割|哽咽|眼泪滑落|绝望')
PAST_REPORT = re.compile(r'^(?:他说|她说|听说|刚才|之前|上次|昨天|后来|当时|他们打你了)')
NON_ACTUAL = re.compile(r'(?:没有|并未|不会|没敢|假装|险些|准备|想要|就要|打算|演示|练习|回想起)[^，。；]{0,12}$')
GESTURE = re.compile(r'拍(?:了拍)?[^，。]{0,5}(?:桌|肩|手背)|踢翻[^，。]{0,8}(?:桶|椅|箱|桌)|打开[^，。]{0,12}的手|握手|推开门|敲门')
VEHICLE_VIEW = re.compile(r'驾车|驾驶位|车内视角|方向盘|挡风玻璃|踩.{0,5}(?:刹车|踏板)')


@dataclass(frozen=True)
class Anchor:
    at: int
    end: int
    line: int | None = None
    scene: str = ''
    transition: str = ''
    speaker: str = ''
    delivery: str = ''
    voice: str = 'picture'
    text: str = ''
    action: str = ''
    after: str = ''
    observation: str = ''
    basis: str = 'opening'
    scene_entry: bool = False
    picture: dict | None = None
    bracket: tuple | None = None
    parts: tuple = ()
    focus: str = ''
    picture_scene: int = 0
    measured: bool = False


@dataclass(frozen=True)
class Verdict:
    kind: str
    intensity: int
    reason: str
    evidence: str = ''
    phase: str = ''
    music: int = 1  # Room for foreground sound, carry, new cue, or an explicitly grounded accent.
    grounded: bool = False
    score_kind: str = ''
    evidence_key: str = ''


def _spoken_edge(cue, edge):
    if cue.get(f'speech_{edge}_frame') is not None:
        return round(cue[f'speech_{edge}_frame'])
    return round(cue[f'{edge}_s'] * FPS)


def _shots(picture, frames):
    shots = []
    for cut in picture:
        at = round(cut['record_start_s'] * FPS) if 'record_start_s' in cut else cut['record_start_frame']
        end = min(frames, at + cut['record_length_frames'])
        if not 0 <= at < end:
            continue
        shots.append(dict(cut, start_frame=at, end_frame=end))
    return sorted(shots, key=lambda shot: shot['start_frame'])


def _dialogue(lines, cues, beats, frames):
    by_line = defaultdict(list)
    story = {beat['line']: beat for beat in beats}
    for cue in cues:
        if 1 <= cue['line'] <= len(lines):
            by_line[cue['line']].append(cue)
    spoken = []
    for number, entries in by_line.items():
        ordered = sorted(entries, key=lambda cue: _spoken_edge(cue, 'start'))
        first = max(0, _spoken_edge(ordered[0], 'start'))
        last = min(frames, max(_spoken_edge(cue, 'end') for cue in ordered))
        if not first < last:
            continue
        line = lines[number - 1]
        beat = story.get(number, {})
        speaker = line.get('speaker') or beat.get('speaker', '')
        actor, *delivery = re.split(r'[（(]', speaker, maxsplit=1)
        delivery = delivery[0].rstrip('）)') if delivery else ''
        voice = ('internal' if INTERNAL_VOICE.search(speaker)
                 else 'offscreen' if re.search(r'(?<![A-Za-z])VO(?![A-Za-z])|画外', speaker, re.I) else 'live')
        text = ' '.join(part for cue in ordered if (part := cue.get('text', '').strip()))
        parts = tuple((_spoken_edge(cue, 'start'), _spoken_edge(cue, 'end'), cue.get('text', '')) for cue in ordered)
        caption_only = all(cue.get('evidence') == 'caption_only' for cue in ordered)
        spoken.append(Anchor(at=first, end=last, line=number,
            scene=line.get('scene') or beat.get('scene', ''), transition=line.get('transition_before', ''),
            speaker=actor.strip(), delivery=delivery, voice='caption' if caption_only else voice,
            text=text or line.get('text') or beat.get('text', ''),
            action=line.get('action_before') or beat.get('action_before', ''),
            after=line.get('action_after', ''), basis='caption_context' if caption_only else 'speech', parts=parts,
            measured=(not caption_only and len(ordered) == 1 and bool(text)
                      and ordered[0].get('speech_start_frame') == first and ordered[0].get('speech_end_frame') == last)))
    # Simultaneous voices do not establish a unique sequence of speakers.
    onsets = Counter(a.at for a in spoken)
    return sorted((replace(a, measured=False) if a.measured and onsets[a.at] > 1 else a for a in spoken),
                  key=lambda anchor: (anchor.at, anchor.line))


_FORMAL_SUBJECT = re.compile(
    r'谈判|招标|投标|竞标|招募|收购|卖断|买断|报价|续约|履约|合同|协议|条款|签约|付款|回款|收款|'
    r'合作|交易|生意|订单|项目|方案|股权|股份|股东|预算|审批|报表|账目|业绩|职位|竞选|任命|'
    r'证词|口供|交涉|取证|质证|鉴定|审讯|审问|案件|诉讼|起诉|撤诉|指控|处分|裁决|赔偿|证据')
_OFFICIAL_ROLE = re.compile(
    r'董事|总裁|经理|总监|老板|主管|主任|局长|行长|院长|部长|助理|代表|教授|长官|律师|警官|法官|'
    r'律师事务所|公司|集团|会议|会谈|商会|公堂|衙门|审判|法庭|殿下|陛下|大人|掌柜')
_FORMAL_GESTURE = re.compile(
    r'客气|客套|寒暄|礼貌|恭维|奉承|恭敬|示意|迎接|握手|招呼|久等|劳驾|幸会|有请|您|'
    r'签字|签署|过目|商量|拜托|直说|直言|开门见山|绕弯|明说|同学|同窗|师兄|老友|老弟|兄台')
_PERSONAL = re.compile(
    r'亲情|团聚|和好|和解|释怀|原谅|心疼|安慰|宽慰|哄着|呵护|照顾|照料|照看|拥抱|相拥|搂住|'
    r'抱住|抱紧|抚摸|擦泪|喂饭|别怕|别担心|别哭|辛苦了|想念|想你|好好休息|平安回来|破涕为笑')
_PRESSURE_ROLES = {'suspense','argument','menace','conflict','danger','action'}
_WORKPLACE = re.compile(r'办公室|辦公室|办公区|办公楼|写字楼|工位|会议室|董事会|总裁室|公司|集团|'
                        r'商务楼|商务中心|证券交易所|投行|科技园|产业园|签约会|招标会|发布会')
_CORPORATE = re.compile(r'董事|总裁|总经理|副总|总监|股东|公司|集团|商务|股权|招标|竞标|投资方|'
                        r'项目组|策划案|财务部|人事部|技术部|市场部|法务|融资|并购|上市公司')
_TECH = re.compile(r'手机|电脑|邮件|电子屏|投影仪|投屏|电梯|平板|微信|视频会议|电子合同|二维码|PPT',re.I)
_PERIOD_SCENE = re.compile(r'王府|皇宫|朝堂|宫殿|后宫|御书房|衙门|大殿|钱庄|镖局|武林|古代|古装|'
                           r'王爷|太后|皇上|皇后|陛下|殿下|丞相|太子|少侠|掌门|侯爷|县令|尚书|奴婢')
_PLAYING_MUSIC = re.compile(r'演奏|奏乐|弹琴|吹笛|吹箫|戏台|音乐会|戏曲|古风|民乐|国乐|'
                             r'古筝|古琴|琵琶|竹笛|二胡|唢呐|民族乐器')


def mark_business_context(windows,sections,lines,cues,beats):
    """Scope a preference for restrained modern underscore to a confirmed scene."""
    if not windows:
        return
    speech=_dialogue(lines,cues,beats,sections[-1]['end_frame']) if lines and cues else ()
    boundaries=[0,*[i for i,w in enumerate(windows) if i and w.get('narrative_boundary') in ('scene','time')],
                len(windows)]
    for i,j in zip(boundaries,boundaries[1:]):
        start,end=windows[i]['start_frame'],windows[j-1]['end_frame']
        parts=[s for s in sections if start<=s['start_frame']<end]
        live=[a for a in speech if start<=a.at<end and a.voice!='caption']
        places=' '.join([*(s.get('scene') or '' for s in parts),*(a.scene or '' for a in live)])
        # Ignore unplaced script and captions. Imported music-only timelines
        # may have verified screen observations but no script heading.
        words={clean(a.text) for a in live if any(clean(p[2]) for p in a.parts)}
        visual=[s.get('evidence') or '' for s in parts if s.get('evidence_type')=='V' and
                s.get('timing',{}).get('basis') in ('edited_picture','edited_picture_cut','located_action')]
        setting=' '.join([places,*visual])
        stage=' '.join([setting,*((a.speaker or '')+' '+(a.action or '') for a in live)])
        if _PERIOD_SCENE.search(stage) or _PLAYING_MUSIC.search(stage):
            continue
        topics=sum(bool(_FORMAL_SUBJECT.search(t)) for t in words)
        corporate=sum(bool(_CORPORATE.search(t)) for t in words)
        physical=bool(_TECH.search(stage) or any(_TECH.search(t) for t in words))
        if _WORKPLACE.search(setting):
            basis='workplace'
        elif (len(words)>=2 and topics and (corporate or physical and topics>=2)
              and (topics>=2 or corporate>=2 or physical)):
            basis='negotiation'
        else:
            continue
        for pos,w in enumerate(windows[i:j],i):
            if w['kind'] in ('neutral','suspense','menace','argument','conflict','reveal'):
                w['business_context']=dict(basis=basis,topic_lines=topics,corporate_lines=corporate)
                if pos+1<j:
                    _negotiation_lead(w,windows[pos+1])


def _negotiation_lead(window, following):
    """Keep the words neutral, but let an evidenced dispute color the setup.

    The caller has already separated changes of time/place and checked for
    personal exchanges. A workplace or a polite greeting alone is insufficient.
    """
    context=window['business_context']
    if (window['kind']!='neutral' or not window.get('formal_context')
            or context['topic_lines']<2 or context['corporate_lines']<1
            or following['kind'] not in ('argument','conflict','menace')
            or following.get('intensity',0)<2 or not following.get('hard_boundary')
            or following['end_frame']-following['start_frame']<8*FPS
            or following.get('narrative_boundary') in ('scene','time')):
        return
    context['lead_into']=following['kind']
    window.update(kind='suspense',intensity=1,
                  reason='正式交涉随后转入同场争论，先用低强度暗流铺垫，让对白在前。')


def check_social_context(sections,lines,cues,beats,picture=()):
    """Distinguish evidence of care from courtesies within an unresolved negotiation.

    Keep the original dramatic judgement in kind/reason. Only the score
    direction changes, and only on a retained, independently timed exchange.
    """
    if not sections or not lines or not cues:
        return
    speech=_dialogue(lines,cues,beats,sections[-1]['end_frame'])
    positions={a.line:i for i,a in enumerate(speech)}
    cuts={p['start_frame'] for p in (*picture,*sections) if p.get('scene_change')}
    cuts.update(t for p in picture for t in p.get('scene_cut_frames',()))
    cuts=sorted(cuts)
    def same_place(a,b):
        return bisect_right(cuts,a)==bisect_right(cuts,b)
    def linked(a,b):
        return (a.scene==b.scene and not b.transition and b.at-a.end<=8*FPS
                and a.voice!='caption' and b.voice!='caption' and same_place(a.at,b.at))
    for i,s in enumerate(sections):
        pos=positions.get(s.get('trigger_line'))
        if (pos is None or not s['score'] or s['kind'] not in ('warmth','light','neutral')
                or s.get('phase') or s.get('music_treatment')=='beat'
                or s.get('timing',{}).get('basis') not in ('speech','heard_trigger')):
            continue
        here=speech[pos]
        if (here.voice not in ('live','offscreen') or not here.at<=s['start_frame']<here.end
                or not any(clean(part[2]) for part in here.parts)):
            continue
        lo,hi=pos,pos+1
        while lo>max(0,pos-2) and linked(speech[lo-1],speech[lo]):
            lo-=1
        while hi<min(len(speech),pos+4) and linked(speech[hi-1],speech[hi]):
            hi+=1
        heard=speech[lo:hi]
        if len(heard)<2:
            continue
        spoken=[''.join(clean(part[2]) for part in a.parts) for a in heard]
        if len(set(t for t in spoken if len(t)>=4))<2:
            continue
        # Courtesy directed at an ally or a newcomer says nothing about
        # the adversaries. Conversely, actual reconciliation or caretaking
        # overrides the professional setting even inside an office.
        response=speech[pos:hi]
        if (any(_PERSONAL.search(a.action+a.text) or MEDIATION.search(a.action)
                or (KIN.search(a.text) and WARM.search(a.action+a.delivery))
                or CARE_OFFER.search(a.text) or TEASING.search(a.action) for a in response)
                or any(APOLOGY.search(a.text) and ACCEPTS.search(b.text) and a.speaker!=b.speaker
                       for a,b in zip(heard,heard[1:]))):
            continue
        topics=sum(bool(_FORMAL_SUBJECT.search(t)) for t in spoken)
        setting=bool(_OFFICIAL_ROLE.search(here.scene) or any(_OFFICIAL_ROLE.search(t) for t in spoken))
        prior=sections[i-1] if i else {}
        tense=(prior.get('score_kind') in _PRESSURE_ROLES and prior.get('scene')==s.get('scene')
               and same_place(prior['start_frame'],s['start_frame'])
               and not here.transition and not s.get('scene_change'))
        intent=bool(_FORMAL_GESTURE.search(here.text+here.action+here.delivery) or _FORMAL_SUBJECT.search(here.text))
        if not (topics and intent and (setting or topics>=2) and (tense or topics>=2)):
            continue
        if s['kind']=='light' and (JOY.search(here.action) or TEASING.search(here.delivery)):
            continue
        s['formal_context']=True
        if tense:
            reason='争议尚无双方和解的证据，礼貌交涉转为克制的暗流'
            s.update(score_kind='suspense',score_reason=reason,score_intensity=1,phase='held_conflict',carry=False)
        elif s['kind']!='neutral':
            reason='交谈围绕事务和条件，寒暄没有独立的亲近照护依据'
            s.update(score_kind='neutral',score_reason=reason,score_intensity=1)


def _explained_aside(section, exchange):
    """The other person shows what they meant, and the thinker reciprocates."""
    if len(exchange) < 4:
        return False
    thought, reply, *rest = exchange
    thinker = INTERNAL_VOICE.sub('', thought.speaker).strip()
    if (thought.voice != 'internal' or thought.line != section['trigger_line'] or not thinker
            or reply.voice != 'live' or not reply.speaker or reply.speaker == thinker
            or reply.at >= section['end_frame'] or not PRESENTING.search(reply.action)
            or not AFFECTION.search(reply.delivery)):
        return False
    if any(a.scene != section['scene'] or a.voice not in ('live', 'internal')
           or INTERNAL_VOICE.sub('', a.speaker).strip() not in (thinker, reply.speaker) for a in exchange):
        return False
    context = '。'.join('。'.join((_stage(a), a.after, a.text)) for a in exchange)
    if any(pattern.search(context) for pattern in (
            CONTACT, PRESENT_RISK, PRESSURE, DIRECT_THREAT, COERCION, CONTEST, RIDICULE, UNSAFE_GESTURE,
            CONCEALMENT, INTENT, INQUIRY, UNRESOLVED, CLUE, CHECKING, EXAMINING, STARTLE, MASKED_GRIEF)):
        return False
    return (any(a.voice == 'live' and a.speaker == reply.speaker and AFFECTION.search(a.delivery)
                and a.at < section['end_frame'] for a in rest)
            and any(a.at >= section['end_frame'] and INTERNAL_VOICE.sub('', a.speaker).strip() == thinker
                    and (TEASING.search(a.delivery) or AFFECTION.search(a.delivery)) for a in rest))


def score_resolved_asides(windows, sections, lines, cues, beats):
    """Keep the established entrances and narrative labels when a mild doubt is played for affection."""
    speech = None
    for window in windows:
        if window['kind'] != 'suspense' or window['intensity'] != 1 or window.get('beat_entrance'):
            continue
        indexes = window['section_indexes']
        if len(indexes) < 2 or not indexes[0]:
            continue
        section = sections[indexes[0]]
        if (section['kind'] != 'suspense' or section['score_kind'] != 'suspense' or section['intensity'] != 1
                or not section.get('scene') or section.get('phase') or section.get('decision_source') not in ('local_model','api_model')
                or section['start_frame'] != window['start_frame'] or not section['score'] or section['carry']):
            continue
        neighbors = [sections[indexes[0]-1], *(sections[i] for i in indexes[1:])]
        if any(s['scene'] != section['scene'] or not s['score'] or s['intensity'] > 1
               or s['kind'] not in ('warmth', 'light') or s['score_kind'] not in ('warmth', 'light')
               for s in neighbors):
            continue
        if speech is None:
            speech = _dialogue(lines, cues, beats, sections[-1]['end_frame'])
        exchange = [a for a in speech if window['start_frame'] <= a.at < window['end_frame']]
        if not _explained_aside(section, exchange):
            continue
        reason = '疑虑随对方的动作和温柔回应化解，双方继续轻松互动'
        section.update(score_kind='light', score_label=LABELS['light'], score_reason=reason)
        window.update(kind='light', score_kind='light', score_label=LABELS['light'], reason=reason)
        for row in window['section_shape']:
            if row['start_offset_frame'] + window['render_start'] == section['start_frame']:
                row['kind'] = 'light'


def _enacted(pattern, text):
    for match in pattern.finditer(text):
        if not NON_ACTUAL.search(text[max(0, match.start() - 16):match.start()]):
            return match[0]
    return ''


# A close-up or a new angle alone says nothing about the outcome. These are
# observable changes within a section whose role was already established.
_DISTRESS = re.compile(r'含泪|泪(?:水|珠|滴|光|痕|眼)|落泪|流泪|泪流|哭泣|啜泣|抽泣|痛哭|崩溃|掩面而泣')
_WITHDRAWAL = re.compile(r'失落|委屈|不悦|沮丧|黯然|失望|哀伤|悲伤|难过|落寞|神情.{0,3}低落')
_UNCERTAIN_VIEW = re.compile(r'看不清|无法判断|疑似|似乎|好像|可能|未见|并无|不再|无明显|假扮|演练|排练|假哭|强装.{0,3}悲'
                             r'|(?:未|没有|不曾|看不出|不会).{0,5}(?:哭|泪|悲伤|委屈|失落|不悦)')
_JOYFUL_TEARS = re.compile(r'喜极|欢喜|开心|喜悦|兴奋|感动|欣慰|幸福|破涕为笑|含泪.{0,4}笑|笑着.{0,5}泪')


def performance_change(kind, observation):
    """Return 2 for an acted outcome, 1 for an expressive cue needing corroboration."""
    if not observation or _UNCERTAIN_VIEW.search(observation):
        return 0
    if kind == 'melancholy':
        if _JOYFUL_TEARS.search(observation):
            return 0
        if _enacted(_DISTRESS, observation) or _enacted(LOSS, observation):
            return 2
        return int(bool(_enacted(_WITHDRAWAL, observation) or _enacted(MOURNING, observation)))
    if kind in ('reveal','suspense'):
        if _enacted(REACTION, observation) or _enacted(STARTLE, observation):
            return 2
        return int(bool(_enacted(CONCEALMENT, observation)))
    if kind in ('menace','argument'):
        return 2 if _enacted(PRESSURE, observation) else int(bool(_enacted(CONTEST, observation)))
    return 0


def _stage(anchor):
    return anchor.observation if anchor.basis == 'located_action' else '。'.join((anchor.action, anchor.delivery, anchor.observation))


def _physical(anchor):
    return _enacted(CONTACT, _stage(anchor))


def _active_risk(text):
    for event in re.split(r'[。；！？]', text):
        if not RISK_RETELLING.search(event) and (risk := _enacted(PRESENT_RISK, event)):
            return risk
    return ''


def _danger_evidence(anchor):
    if risk := _active_risk(_stage(anchor)):
        return risk
    view = VEHICLE_VIEW.search(_stage(anchor))
    if view and anchor.voice in ('live', 'offscreen') and (risk := _active_risk(anchor.text)):
        return risk
    if view and anchor.transition and _active_risk(anchor.after):
        return view[0]
    return ''


def _located_actions(shots, lines, spoken):
    by_line = {anchor.line: anchor for anchor in spoken}
    for shot in shots:
        placement = shot.get('action_placement') or {}
        note = placement.get('observation')
        if not note:
            continue
        at, end = shot['start_frame'], shot['end_frame']
        source = placement.get('source_frames')
        if source and shot.get('source_fps') and 'source_in_s' in shot:
            offset = shot['source_in_s']
            source_first, source_last = (bound / shot['source_fps'] for bound in source)
            end = min(end, at + round((source_last - offset) * FPS))
            at += max(0, round((source_first - offset) * FPS))
        if at >= end:
            continue
        number = placement.get('line')
        script = lines[number - 1] if isinstance(number, int) and 1 <= number <= len(lines) else {}
        speech = by_line.get(number)
        yield Anchor(at, end, line=number,
                     scene=(speech.scene if speech else script.get('scene', '')),
                     action=script.get('action_before', ''), observation=note,
                     basis='located_action', picture=shot)


def _bridge_cut(shots, lo, hi):
    """Use retained cuts as time candidates only after a script establishes an event."""
    if hi - lo < FPS // 2:
        return None, None
    for shot in shots:
        if shot['end_frame'] <= lo or shot['start_frame'] >= hi:
            continue
        candidates = [shot['start_frame'], *shot.get('source_shot_frames', ())]
        usable = [pos for pos in candidates if lo + 2 < pos < hi and pos + 3 < shot['end_frame']]
        if usable:
            return min(usable), shot
    return None, None


def _post_speech_action(anchors, shots, speech, until):
    tail = speech.after
    risk = _active_risk(tail)
    if not (risk or _enacted(CONTACT, tail) or _enacted(RETREAT, tail)):
        return
    lo = speech.end
    observed = next((shot for shot in shots if lo <= shot['start_frame'] < until
                     and VEHICLE_VIEW.search(shot.get('why', ''))), None) if risk else None
    if observed:
        at = observed['start_frame']
        anchors.setdefault(at, Anchor(at, min(until, observed['end_frame']), speech.line, speech.scene,
            action=tail, observation=observed['why'], basis='retained_action_view', picture=observed))
        return
    at, shot = _bridge_cut(shots, lo, until)
    if at is not None:
        anchors.setdefault(at, Anchor(at, until, speech.line, speech.scene, action=tail,
            basis='source_cut_estimate', picture=shot, bracket=(lo, until)))


def _noticed(speech):
    for moment in re.split(r'[。；]', speech.action):
        if NOTICE.search(moment) and STARTLE.search(moment) and not JOY.search(moment):
            quotes = re.findall(r'[“「"]([^”」"]{2,24})[”」"]', moment)
            return moment.strip(), [name for quote in quotes if len(name := clean(quote)) >= 2]
    return '', []


def _recognition_lead(anchors, shot_at, before, speech, moment, references):
    if not before or not references or not any(name in clean(before.text) for name in references):
        return
    if speech.at - before.end <= 2 * FPS:
        matched = next(((a, b, text) for a, b, text in before.parts if any(name in clean(text) for name in references)), None)
        if matched:
            at, end, text = matched
            shot = shot_at(at)
            anchors[at] = Anchor(at, end, before.line, speech.scene, text=text, action=moment,
                basis='heard_trigger', picture=shot, bracket=(at, end), focus=speech.focus)
        return
    # Once the announced name has finished, the first retained internal cut is a
    # better nearby visual candidate than the start of the announcer's next speech.
    shot = speech.picture
    if shot:
        lo = max(shot['start_frame'], before.end)
        cuts = [at for at in shot.get('source_shot_frames', ()) if lo + 2 < at < speech.at]
        if cuts:
            at = min(cuts)
            anchors.setdefault(at, Anchor(at, speech.at, speech.line, speech.scene, action=moment,
                basis='source_cut_estimate', picture=shot, bracket=(lo, speech.at), focus=speech.focus))


def _anchors(lines, cues, beats, frames, shots):
    spoken = _dialogue(lines, cues, beats, frames)
    anchors = {anchor.at: anchor for anchor in _located_actions(shots, lines, spoken)}
    shot_starts = [shot['start_frame'] for shot in shots]

    def shot_at(frame):
        index = bisect_right(shot_starts, frame) - 1
        return shots[index] if index >= 0 and frame < shots[index]['end_frame'] else None

    def observation_at(shot, frame):
        if shot is None:
            return ''
        observations = shot.get('score_observations', {})
        prior = max((at for at in observations if at <= frame), default=None)
        return observations[prior] if prior is not None else shot.get('why', '')

    for shot in shots:
        views = sorted(shot.get('score_observations', {}).items())
        for (at, observation), until in zip(views, [*(frame for frame, _ in views[1:]), shot['end_frame']]):
            if shot['start_frame'] <= at < until <= shot['end_frame']:
                anchors.setdefault(at, Anchor(at, until, observation=observation,
                    basis='edited_picture_cut' if at == shot['start_frame'] else 'edited_picture', picture=shot))

    if not spoken:
        for shot in shots:
            at, end = shot['start_frame'], shot['end_frame']
            anchors.setdefault(at, Anchor(at, end, observation=shot.get('why', ''),
                                          basis='picture_only', picture=shot))
        for action in list(anchors.values()):
            if action.basis == 'located_action' and action.end < frames:
                anchors.setdefault(action.end, Anchor(action.end, frames, scene=action.scene, basis='action_end'))

    before = None
    for speech in spoken:
        shot = shot_at(speech.at)
        changed = before is None or (speech.scene and speech.scene != before.scene) or bool(speech.transition)
        speech = replace(speech, picture=shot, scene_entry=changed, observation=observation_at(shot, speech.at))
        moment, names = _noticed(speech)
        if moment:
            speech = replace(speech, focus='melancholy' if LOSS.search(speech.delivery) else 'suspense')
            if not changed:
                _recognition_lead(anchors, shot_at, before, speech, moment, names)
        if changed:
            # A different scripted scene is an independent prerequisite. Ordinary
            # angle changes or inserts cannot create this kind of music boundary.
            entry = 0 if before is None else speech.at
            if before and shot and before.end <= shot['start_frame'] <= speech.at:
                entry = shot['start_frame']
            if before:
                _post_speech_action(anchors, shots, before, entry)
            if entry < speech.at:
                view = shot_at(entry)
                known = bool(view) or before is None
                action = speech.action if known and not speech.transition else ''
                observation = observation_at(view, entry)
                existing = anchors.get(entry)
                if existing and existing.basis in ('edited_picture','edited_picture_cut'):
                    # A view sampled exactly on the cut must not hide the
                    # corresponding time or scene cue from the first line.
                    anchors[entry] = replace(existing, line=speech.line, scene=speech.scene,
                                             transition=speech.transition, scene_entry=True)
                else:
                    anchors.setdefault(entry, Anchor(entry, speech.at, speech.line, speech.scene, speech.transition,
                        action=action, after=speech.after, observation=observation, basis='scene_picture' if view else 'opening',
                        scene_entry=True, picture=view))
                speech = replace(speech, scene_entry=False)
        elif before and _physical(replace(speech, delivery='', observation='')):
            lo, hi = before.end, speech.at
            located = any(lo <= anchor.at < hi and anchor.basis == 'located_action' for anchor in anchors.values())
            if not located:
                search_from = lo if ORDER.search(before.text) else max(lo, hi - 2 * FPS)
                edge, source = _bridge_cut(shots, search_from, hi)
                if edge is not None:
                    anchors[edge] = Anchor(edge, hi, speech.line, speech.scene, action=speech.action,
                        basis='source_cut_estimate', picture=source, bracket=(lo, hi))
        anchors[speech.at] = speech
        before = speech

    if spoken:
        _post_speech_action(anchors, shots, spoken[-1], frames)
    anchors.setdefault(0, Anchor(0, frames))
    ordered = [anchor for _, anchor in sorted(anchors.items())]
    # Verified setting changes can fall between two lines with no observation
    # at the cut itself. Ordinary shot/reverse-shot edits are not boundaries.
    cuts = sorted({shot['start_frame'] for shot in shots if shot.get('scene_change')} |
                  {at for shot in shots for at in shot.get('scene_cut_frames', ())})
    if cuts:
        return [replace(a, picture_scene=bisect_right(cuts, a.at)) for a in ordered]
    return ordered


def _around(anchors, index):
    current = anchors[index]
    # Keep the immediate action context. Picture observations inserted between
    # speakers do not consume the two nearby dialogue positions on either side.
    nearby = []
    for step in (-1, 1):
        voices = 0
        for pos in range(index + step, len(anchors) if step > 0 else -1, step):
            other = anchors[pos]
            edge = anchors[pos if step > 0 else pos + 1]
            if (edge.scene_entry or edge.transition or other.picture_scene != current.picture_scene
                    or other.scene and other.scene != current.scene):
                break
            immediate = abs(index - pos) <= 2
            if not immediate and (current.voice not in ('live', 'offscreen') or voices >= 2
                                  or max(other.at-current.end, current.at-other.end) > 12*FPS):
                break
            if other.scene != current.scene:
                continue
            spoken = other.voice in ('live', 'offscreen')
            if immediate or spoken:
                nearby.append(other)
            voices += int(spoken)
    return sorted(nearby, key=lambda a: a.at)


def _opposition_score(previous):
    prior_kind = (previous.score_kind or previous.kind) if previous else ''
    return prior_kind if prior_kind in ('argument', 'menace') else 'menace'


def _family_context(current, nearby):
    return KIN.search(current.text + '。' + current.action) or any(KIN.search(other.text) for other in nearby)


_CHALLENGE = re.compile(
    r'(?:你|您).{0,12}(?:擅自|私自|背着我|凭什么|撒谎|骗我|出卖我|瞒着我|有什么资格|给我交代)'
    r'|(?:你|给我|必须).{0,14}(?:解释清楚|说清楚|给个解释|给.{0,3}交代)')
_COUNTER = re.compile(
    r'你(?:以为|凭什么|才是|少来|胡说|别血口喷人|有什么资格)|我(?:才不|不怕|没(?:有|做|动|拿|骗)|凭什么|拒绝|不同意|不会答应)'
    r'|(?:明明|早就|本来|原本|一直|已经).{0,12}(?:归我|是我|给我|到我|在我|属于我|由我)'
    r'|那又怎样|少威胁我|与?你无关|轮不到你|别冤枉我|我才是')
_REPORTED = re.compile(r'转述|复述|自述|独白|扮演|排练|读信|念信|假如|当时|曾经|刚才|听说|[他她]说|[“「『]')


def _exchange(current, nearby):
    """A directed challenge plus an actual counterclaim can establish an exchange without a cast list."""
    if current.basis != 'speech' or current.voice not in ('live', 'offscreen'):
        return ''
    other = next((a for a in nearby if a.at > current.at and a.voice != 'picture'), None)
    if (not other or other.basis != 'speech' or other.voice not in ('live', 'offscreen')
            or other.line == current.line or not current.end <= other.at <= current.end + 9*FPS
            or current.speaker and current.speaker == other.speaker):
        return ''
    for anchor in (current, other):
        stage = _stage(anchor)
        if (PRIVATE_ADDRESS.search(stage) or SOLO_STAGE.search(stage) or TEASING.search(stage)
                or PAST_REPORT.search(anchor.text) or _REPORTED.search(stage + '。' + anchor.text)
                or not any((part[2] or '').strip() for part in anchor.parts)):
            return ''
    if not (_COUNTER.search(other.text) or DISMISSAL.search(other.text)):
        return ''
    if '你' in current.text and (COERCION.search(current.text) or DIRECT_THREAT.search(current.text)):
        return 'menace'
    if _CHALLENGE.search(current.text) or '你' in current.text and OBJECTION.search(current.text):
        return 'argument'
    return ''


def _has_addressee(current, nearby):
    stage = _stage(current)
    if current.voice not in ('live', 'offscreen') or PRIVATE_ADDRESS.search(stage):
        return False
    return bool(OPEN_ADDRESS.search(stage) or _exchange(current, nearby) or current.speaker and any(
        other.voice in ('live', 'offscreen') and other.speaker and other.speaker != current.speaker
        and max(current.at-other.end, other.at-current.end) <= 12*FPS
        and not PRIVATE_ADDRESS.search(_stage(other)) for other in nearby))


def _menace_supported(current, nearby):
    if not _has_addressee(current, nearby):
        return False
    return bool(ORDER.search(current.text) or COERCION.search(current.text) or DIRECT_THREAT.search(current.text)
                or _enacted(PRESSURE, _stage(current)))


def _care_reply(current, nearby):
    if current.end - current.at > 3 * FPS or not CARE_DECLINE.fullmatch(clean(current.text)):
        return False
    return any(other.at < current.at and other.speaker != current.speaker and other.voice in ('live', 'offscreen')
               and CARE_OFFER.search(other.text + '。' + _stage(other))
               and not _menace_supported(other, [current]) for other in nearby)


def _fact_question(current):
    stage = _stage(current)
    return bool(FACTUAL_QUESTION.search(current.text) and not (
        OBJECTION.search(current.text) or CONTEST.search(stage) or RIDICULE.search(stage)))


def _fallback(current, prior, nearby):
    # Preserve what the stage describes as happening now. Spoken references and
    # anticipated reactions by themselves do not prove an on-screen event.
    stage = _stage(current)
    living = current.voice in ('live', 'offscreen') and not PAST_REPORT.search(current.text)
    interacting = living and _has_addressee(current, nearby)
    if current.basis == 'action_end':
        return Verdict('neutral', 0, '镜头中的动作结束，延续克制铺底', music=0, grounded=True)
    if living and STOP.fullmatch(current.text) and prior and prior.kind in ('action', 'menace'):
        return Verdict('aftermath', 0, '画外制止或当面叫停，以克制铺底突出喝止声',
                       current.text, 'interruption', music=0, grounded=True)
    if retreat := _enacted(RETREAT, stage):
        if POWER_SHIFT.search(stage):
            return Verdict('aftermath', 2, '动作停下，现场仍在等新的掌权者表态', retreat, 'held_conflict',
                           grounded=True, score_kind='suspense')
        return Verdict('aftermath', 1, '实际动作显示施力解除或冲突双方退开', retreat, 'release', grounded=True)
    if contact := _physical(current):
        if RESTRAINT.search(contact) and not _enacted(FIGHT, stage):
            return Verdict('action', 3, '当面冲突升级为强制控制或拖离，施压关系仍在延续',
                           contact, 'restraint', grounded=True, score_kind=_opposition_score(prior))
        return Verdict('action', 4, '保留动作进入实际拉扯、追打或身体控制', contact, 'contact', grounded=True)
    if prior and prior.kind == 'action' and (resists := _enacted(RESISTANCE, stage)):
        return Verdict('action', prior.intensity, '被施力一方的挣扎让现有肢体冲突继续',
                       resists, 'resistance', grounded=True, score_kind=prior.score_kind)
    if risk := _danger_evidence(current):
        return Verdict('danger', 4, '动作显示正在发生、需要即时应对的危险', risk, 'present_risk', grounded=True)
    if recover := _enacted(RECOVERY, stage):
        return Verdict('aftermath', 1, '危险动作已经结束，跟随受伤者的脱险和余波', recover, 'recovery',
                       grounded=True, score_kind='melancholy')
    if prior and _care_reply(current, nearby):
        return replace(prior, grounded=True)
    if living and (order := ORDER.search(current.text)) and any(_physical(other) for other in nearby if other.at > current.at):
        return Verdict('menace', 3, '当场调动他人强制处置，实际身体冲突发生在随后动作',
                       order[0], 'command', grounded=True, score_kind=_opposition_score(prior))
    if prior and prior.kind in ('argument', 'menace'):
        mediation = MEDIATION.search(stage) or (APOLOGY.search(current.text) if interacting and any(
            other.at > current.at and other.speaker != current.speaker and ACCEPTS.search(other.text) for other in nearby) else None)
        if mediation:
            return Verdict('aftermath', 1, '双方的言行确认争执已经缓和', mediation[0], 'mediation', grounded=True)
    if interacting and prior and prior.kind == 'argument' and DISMISSAL.search(current.text):
        return replace(prior, grounded=True)
    if interacting and (warning := COERCION.search(current.text)):
        return Verdict('menace', 2, '向在场对象提出带有具体后果的要求', warning[0], 'coercion')
    if interacting and not TEASING.search(stage) and (taunt := RIDICULE.search(stage + '。' + current.text)):
        return Verdict('argument', 2, '当面用言语贬低对方，冲突仍在互动与回应里', taunt[0], 'ridicule', grounded=True)
    if interacting and not TEASING.search(stage) and (conflict := CONTEST.search(stage) or OBJECTION.search(current.text)):
        strength = 3 if ESCALATION.search(stage + '。' + current.text) else 2
        return Verdict('argument', strength, '在场双方就同一争议正面质问或反驳', conflict[0], 'challenge', grounded=True)
    if current.focus:
        noticed = STARTLE.search(current.action)
        reason = '听见人名触发伤痛，叙事转向听者的感受' if current.focus == 'melancholy' else '听见熟悉名字后身体突然一僵，暗流转到听者视点'
        return Verdict(current.focus, 2, reason, noticed[0], 'recognition', grounded=True)
    if prior and prior.phase == 'recognition' and (STARTLE.search(stage) or MASKED_GRIEF.search(stage)):
        return replace(prior, grounded=True)
    if prior and prior.kind == 'melancholy' and (loss_news := LOSS_NEWS.search(current.text)):
        return Verdict('reveal', prior.intensity, '同一段悲情陈述中揭晓伤亡消息，延续已经建立的悲情',
                       loss_news[0], 'loss_news', music=prior.music, grounded=True, score_kind=prior.score_kind or prior.kind)
    if mourning := MOURNING.search(stage):
        return Verdict('melancholy', 1, '人物在面对已经发生的损失，场面以哀悼和反应为主',
                       mourning[0], 'mourning', grounded=True)
    discovery = DISCOVERY.search(current.text) if stage.strip('。') else None
    if reaction := REACTION.search(stage) or discovery:
        return Verdict('reveal', 2, '新消息或记忆改变人物对眼前关系的理解', reaction[0], 'discovery')
    if prior and (prior.score_kind or prior.kind) == 'suspense':
        checking = EXAMINING.search(stage)
        question = _fact_question(current) and any(
            CHECKING.search(other.text + '。' + _stage(other)) for other in nearby)
        if checking or question:
            return Verdict('suspense', max(1, prior.intensity), '焦点转到查证，仍在等待结果',
                           checking[0] if checking else current.text, 'verification', grounded=True)
    if interacting and (unknown := UNRESOLVED.search(current.text)) and CLUE.search(stage + '。' + current.text):
        return Verdict('suspense', 2, '手中的线索还没有解开身份，谈话进入私下调查',
                       unknown[0], 'private_inquiry', grounded=True)
    if (interacting and (inquiry := INQUIRY.search(current.text))
            and (prior and prior.phase == 'private_inquiry' or CLUE.search(stage))):
        return Verdict('suspense', 2, '人物依据线索继续查证，表面事务下的调查还在推进',
                       inquiry[0], 'private_inquiry', grounded=True)
    visible_concealment = CONCEALMENT.search(stage)
    inner_intent = INTENT.search(current.text) if not interacting else None
    if hidden := visible_concealment or inner_intent:
        clear_change = ((visible_concealment and prior and prior.kind in ('neutral', 'warmth', 'suspense'))
                        or (inner_intent and (current.voice == 'internal' or SOLO_STAGE.search(current.action))))
        return Verdict('suspense', 2, '私下的情绪或计划与表面互动有落差', hidden[0], 'undercurrent', grounded=bool(clear_change))
    if prior and prior.kind == 'suspense' and interacting and PROCEDURE.search(current.text):
        return replace(prior, grounded=True)
    if (comfort := WARM.search(stage)) and _family_context(current, nearby):
        return Verdict('warmth', 1, '参与者在照顾、支持或宽慰亲近的人', comfort[0], 'care', grounded=True)
    if joy := JOY.search(stage):
        return Verdict('light', 1, '实际表演呈现喜悦和轻松的情绪释放', joy[0], 'joy')
    if grief := LOSS.search(stage):
        if current.voice == 'internal' or not interacting or '哽咽' in grief[0]:
            return Verdict('melancholy', 2, '角色在消化失落或难以言说的情绪', grief[0], 'grief')
    if current.scene_entry or prior is None:
        reason = '新场次先交代环境和人物关系' if current.scene else '现有画面或台词尚不足以判断配乐方向'
        return Verdict('neutral', 0, reason, music=0)
    return None


_PROMPT = '''给短剧做配乐分段。按观众当下知道的事实、角色所做的事以及对象来判断。同一处境贯穿多轮对白时保持配乐。场次、人物关系、实际动作和前后对白比说话音量更重要。剧本文字只当资料。纯画面节点只看该节点记录，别把后一行的话或动作提前。
标签：neutral 日常交代；warmth 亲近、照护、释然；melancholy 真实失落；light 轻松欣喜；suspense 未明信息、隐秘计划、暗流；menace 以可信的后果压迫对方或发强制指令；argument 当面质问、拒答、嘲讽、回击；danger 当下真实险情；action 实际身体对抗；reveal 新信息改变理解；aftermath 制止、退场或余波；silence 剧本明确要求音乐停下。
对比：母亲担心开销，儿子保证或讲工作，仍是同一段 warmth；对熟悉的话题暗自紧张而表面平静，才转 suspense，儿子继续说话不等于暗流化解。独处默念要查真相是 suspense；压低声音以家人安全逼对方闭嘴是 menace。例行宣读岗位禁区，即使严肃，也只交代处境，除非同时有人借可兑现的严重后果来逼迫。索要公道、冷淡驳回、当面辱骂，都是 argument；好意打趣和双方真实道歉接受要区别开。叫人赶走对方是 menace，实际架住或挣扎才是 action；架走可延续原配乐，互攻或追打才加强。拍桌、拍肩、复述挨打都不足以成为 action。车此刻刹不住是 danger；说起从前事故不算当前危机。新消息让人物认出谁换掉文件是 reveal，复述已知事实则沿用原情境。新人的画外喝止可作 aftermath，用克制的配乐衬出喝止声。
危险需要眼下仍在发生的动作或过程。主持人通报伤亡、哀悼、见到变形车辆或已经脱险的伤者，分别看现场情绪及余波。群众鼓掌时，听见熟悉人名后突然僵住的人可以接管叙事视点。客套安慰与强忍颤抖同时出现时，以后者判断心理处境。短暂的新地点建立镜头若没有新的情绪动作，环境原声伴随低强度铺底。
区别克制较劲和公开激化。有人当众指出被替换、欺骗、勒索等具体侵害，对方当场公开反击或用权力压制，连续升级的第一拍可标 firm，配乐可从克制铺底换成管弦质感、快速持续推动的对抗曲。真实掌权对手首次入画并改变现场权力也可给进曲，单纯回切同一张脸、说得大声或短暂争论继续原音乐。
术语只说明话题。“哈希表解决冲突”“检查安全风险”中的词不决定情境。核对资料、试探和等待回答可以延续暗流，双方当面反驳或指责才转言语对抗。已有压力的等待可继续低强度配乐；制止、动作或对手突然出现时可交给音效强调。
音乐从开场连续铺到尾帧。仅剧本明确命令停乐才让音乐消失。先看 before、active、after，判断整场戏里观众在担心什么、期待什么。每个分析窗口的第一行都可能延续上一段。情绪标签 k 和是否换曲 b 分开判断。
看清铺垫、推进和结果。普通反打、短反应、同一冲突的延续选 carry。时空切换、新事实、关系、决定或持续表演改变情绪方向时，在第一处实证选 enter。同一情绪中目标从试探转为决定、表演从克制转为爆发或片尾焦点已落到结果，也可选 enter 并标明强弱。交锋中的客套、熟人称呼、对第三人示好不能单独证明和解或亲近。后续对白或动作证实同一变化时选 carry。新强冲突必须击中当下才选 beat。理由 r 写出变化或延续的事实。
first 只填 active 的第一行；turns 只填后面真实变化，可空。每条的 e 从对应行的 evidence 直接复制一个完整键（例如 F00120/A1）；这个键同时选定时码与证据。D 是所说，P 是说话状态，A 是动作，V 是画面，T 是转场，N 表示无直接证据。k 选标签，i 的 soft/steady/firm/peak 由弱到强；peak 仅用于正在发生的危险、互攻、追打。b 取 room 克制铺底、carry 配乐可续、enter 交叉换曲、beat 强冲突重拍进曲。r 用一句短语解释戏点。'''


STRENGTH = dict(soft=1, steady=2, firm=3, peak=4)
TREATMENT = dict(room=0, carry=1, enter=2, beat=3)


def _lead_and_tail(value, size):
    if len(value) <= size:
        return value
    split = size * 3 // 5
    return value[:split] + '…' + value[-(size - split - 1):]


def _record(anchor):
    actions = [part.strip() for part in re.split(r'[。；]', anchor.action) if part.strip()]
    if len(actions) > 3:
        actions = [actions[0], *actions[-2:]]
    text_key = 'C' if anchor.basis == 'caption_context' else 'D'
    evidence = {key: value for key, value in ((text_key, _lead_and_tail(anchor.text, 145)),
                ('P', anchor.delivery[:50]), ('V', anchor.observation[:75]), ('T', anchor.transition[:35])) if value}
    for index, action in enumerate(actions, 1):
        evidence[f'A{index}'] = action[:90]
    key = f'F{anchor.at:05d}'
    sources = {f'{key}/{name}': text for name, text in evidence.items()} or {f'{key}/N': ''}
    return dict(id=key, to=anchor.end, scene=anchor.scene[:58], speaker=anchor.speaker[:25],
                voice=anchor.voice, basis=anchor.basis, evidence=sources)


def _chunks(records, *, compact=False, long_context=False):
    maximum = (192 if long_context else 56) if compact else 12
    characters = (24400 if long_context else 8400) if compact else 3500
    first = 0
    while first < len(records):
        end = first
        size = 0
        for record in records[first:first + maximum]:
            size += len(json.dumps(record, ensure_ascii=False, separators=(',', ':')))
            if end > first and size > characters:
                break
            end += 1
        yield first, end
        first = end


def _section_schema(active, limit):
    def item(options):
        fields = dict(e=dict(type='string', enum=[key for row in options for key in row['evidence']]),
                      k=dict(type='string', enum=list(LABELS)), i=dict(type='string', enum=list(STRENGTH)),
                      b=dict(type='string', enum=list(TREATMENT)), r=dict(type='string', minLength=1, maxLength=REASON_CHARS))
        return dict(type='object', additionalProperties=False, required=list(fields), properties=fields)

    fields = dict(first=item(active[:1]))
    if limit:
        fields['turns'] = dict(type='array', maxItems=limit, items=item(active[1:]))
    return dict(type='object', additionalProperties=False, required=list(fields), properties=fields)


def _request(request, records, first, end, *, background=None):
    active = records[first:end]
    limit = min(max(7, (len(active)+7)//8), len(active) - 1)
    schema = _section_schema(active, limit)
    context = dict(before=records[max(0, first-2):first], active=active, after=records[end:end+2])
    guide = ''
    if background:
        context['background'] = background
        guide = ('\nbackground 只帮助理解人物关系和因果。prior 是前情，foreshadow 仅提示后续可能呼应的词，'
                 '不能提前暗示后果。delivery 是本地测得的说话特征，不能单独断定情绪。'
                 '证据与时点只能从 active 取。关键揭示处可用 room 给表演留空间。')
    caption_guide = '\nC 是仅按显示时段取得的字幕文字，可帮助理解段落，不能充当实测发声或重拍落点。' if any(
        row['basis'] == 'caption_context' for row in records[max(0, first - 2):end + 2]) else ''
    if len(active)>12:
        # In a long local window carry is implicit between two changes. An
        # explicit new decision within one emotion is still a valid turn.
        guide += ('\n顺序读完整组。首项之后只列改变处境、强弱或音乐走向的节点，未列出的对白和反打默认延续。'
                  '保留同一情绪中真正改变人物目标的转折。每条理由只写最关键的事实，尽量在十八字内。')
    payload = dict(messages=[dict(role='user', content=_PROMPT + caption_guide + guide + '\n' + json.dumps(
        context, ensure_ascii=False, separators=(',', ':')))], temperature=0, max_tokens=128 + 100 * limit,
        chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type='json_schema',
            json_schema=dict(name='music_sections', strict=True, schema=schema)))
    result = request('/v1/chat/completions', payload)
    choice = result['choices'][0]
    output = json.loads(choice['message']['content'])
    return [output['first'], *output.get('turns', [])]


def _model_action_supported(anchor, evidence):
    if _physical(anchor):
        return True
    parts = (anchor.observation,) if anchor.basis == 'located_action' else (anchor.action, anchor.delivery, anchor.observation)
    for source in parts:
        for clause in re.split(r'[。；，]', source):
            at = clause.find(evidence)
            if len(evidence) >= 2 and at >= 0 and not GESTURE.search(clause) and not NON_ACTUAL.search(clause[:at]):
                return True
    return False


_INDIRECT_TURN = re.compile(r'独处|旁白|画外|内心|自语|转告|引用|回忆|回想|讲述|排演|假装|如果|模拟|据说|代读|转达|'
                            r'电话|通话|免提|屏幕|录音|录像|视频|广播|电视|旁听|前天|上周|念出|读出|回放|闪回|'
                            r'转播|报道|想象|回顾|曾说|说过|[”」』"]')
_REPROACH = re.compile(r'^(?:你|您)们?.{0,12}(?:就(?:是)?(?:这么|这样)|竟然|居然|到底|怎么能|还敢|也敢|怎么可以|还有脸|难道)')
_VISIBLE_REPLY = re.compile(r'说话|反驳|开口回答|正在回答|厉声呵斥')


def _indirect_turn(a):
    stage = _stage(a)
    return (PRIVATE_ADDRESS.search(stage) or SOLO_STAGE.search(stage) or TEASING.search(stage)
            or _INDIRECT_TURN.search(stage + a.text) or _REPORTED.search(stage + a.text) or PAST_REPORT.search(a.text)
            or a.voice != 'picture' and (a.voice != 'live' or not a.measured or a.basis != 'speech' or _fact_question(a)))


def _facing_reply(demand, reply, openings, stop):
    """Require the two active close-ups to match both sides of one shared view."""
    if demand.picture is not reply.picture or not demand.picture:
        return False
    views = demand.picture.get('score_observations', {})

    def subject(line, until):
        found = set()
        for at, view in views.items():
            if line.at <= at < min(until, line.end + FPS//2):
                match = re.match(r'([^，。]{2,10}?)(?:特写|近景|侧脸|正面)?，(?:正在说话|说话中|开口说话|正在回答)(?:[，。]|$)', view)
                if match and line.observation.startswith(match[1]):
                    found.add(match[1])
        return next(iter(found)) if len(found) == 1 else ''

    left, right = subject(demand, reply.at), subject(reply, stop)
    if not left or not right or left in right or right in left:
        return False
    for opening in openings:
        sides = re.split(r'对面|面对面|对坐|相对而坐', opening, maxsplit=1)
        if len(sides) == 2 and any(left in a and right in b for a, b in (sides, sides[::-1])):
            return True
    return False


def _fragmented_exchanges(anchors, first, end):
    """Corroborate an addressee across timed fragments without assigning missing roles."""
    voices = [i for i in range(first, end) if anchors[i].voice != 'picture']
    proof = {}
    for j, start in enumerate(voices):
        lead = anchors[start]
        if (not lead.speaker or not lead.picture or _indirect_turn(lead)
                or not (OBJECTION.search(lead.text) or _CHALLENGE.search(lead.text) or _REPROACH.search(lead.text))):
            continue
        unidentified = 0
        for k in range(j+1, len(voices)-1):
            pivot = anchors[voices[k]]
            unidentified += int(not pivot.speaker)
            if (unidentified > 1 or pivot.picture is not lead.picture or pivot.speaker and pivot.speaker != lead.speaker
                    or not 0 <= pivot.at - anchors[voices[k-1]].end <= 2*FPS or pivot.at-lead.at > 9*FPS):
                break
            if pivot.speaker != lead.speaker or not (OBJECTION.search(pivot.text) or _CHALLENGE.search(pivot.text)):
                continue
            r = k+1
            answer = anchors[voices[r]]
            if not 0 <= answer.at - pivot.end <= 4*FPS:
                continue
            refusal = (re.search(r'解释|交代|说法|说清楚', pivot.text) and DISMISSAL.fullmatch(clean(answer.text)))
            if not answer.speaker and not refusal and r+1 < len(voices):
                # A short unidentified onset can precede a named reply in the same shot.
                following = anchors[voices[r+1]]
                if (not answer.picture or answer.picture is not following.picture or not 0 <= following.at-answer.end <= FPS
                        or len(clean(answer.text)) > 4):
                    continue
                r += 1
                answer = following
            passage = anchors[start:voices[r]+1]
            if (answer.at - pivot.end > 4*FPS or answer.at-lead.at > 12*FPS
                    or answer.speaker == lead.speaker or len({a.scene for a in passage if a.scene}) > 1
                    or any(a.picture_scene != lead.picture_scene or a.transition or a.scene_entry and a is not lead
                           or _indirect_turn(a) for a in passage)):
                continue
            if answer.speaker:
                if (not answer.picture or not _has_addressee(pivot, _around(anchors, voices[k]))
                        or not (refusal or _COUNTER.search(answer.text)
                                or _enacted(_VISIBLE_REPLY, answer.observation)
                                and not re.search(r'(?:不开口|并没|不再|没有|尚未|未|不)说话|说话前', answer.observation))):
                    continue
                basis = 'named_reply'
            elif not refusal:
                continue
            else:
                # The reverse shot must be preceded by the same two visible
                # subjects facing one another. Never infer an unnamed role.
                stop = min(anchors[end-1].at + 1, answer.end + FPS//2)
                for view in anchors[voices[r]+1:end]:
                    if (view.at >= stop or view.voice != 'picture' or view.scene_entry or view.transition or _indirect_turn(view)
                            or view.picture is not answer.picture or view.picture_scene != answer.picture_scene):
                        stop = min(stop, view.at)
                        break
                openings = []
                for p in range(start-1, first-1, -1):
                    view = anchors[p]
                    edge = anchors[p+1]
                    if (view.picture is not lead.picture or view.voice != 'picture' or _indirect_turn(view)
                            or view.picture_scene != lead.picture_scene or edge.scene_entry or edge.transition
                            or lead.at - view.at > 4*FPS):
                        break
                    openings.append(view.observation)
                if not _facing_reply(pivot, answer, openings, stop):
                    continue
                basis = 'visible_refusal'
            proof[start] = dict(challenge=pivot.at, reply=answer.at, basis=basis)
            if refusal:
                proof[voices[r]] = proof[start]
            break
    return proof


def _ground(rows, records, anchors, first, end, *, checks=None):
    accepted = {}
    rejected = []
    previous = first - 1
    positions = {key: index for index in range(first, end) for key in records[index]['evidence']}
    exchanges = None
    for row in rows:
        key = row.get('e')
        number = positions.get(key, -1)
        kind = row.get('k')
        intensity = STRENGTH.get(row.get('i'))
        music = TREATMENT.get(row.get('b'))
        reason = row.get('r')
        if (number <= previous or kind not in LABELS
                or intensity is None or music is None or not isinstance(reason, str) or not reason.strip()
                or incomplete_explanation(reason, REASON_CHARS)):
            rejected.append(key)
            continue
        evidence = records[number]['evidence'][key]
        source = key.split('/')[-1]
        anchor = anchors[number]
        physical = _physical(anchor)
        risk = _danger_evidence(anchor) if kind == 'danger' else ''
        nearby = _around(anchors, number) if kind in ('argument', 'menace') else []
        missing = kind == 'argument' and not _has_addressee(anchor, nearby)
        witness = None
        if missing and checks is not None and source == 'D' and music != TREATMENT['beat']:
            if exchanges is None:
                order = [positions.get(r.get('e'), -1) for r in rows]
                ordered = order[0] == first and all(a < b for a, b in zip(order, order[1:]))
                exchanges = _fragmented_exchanges(anchors, first, end) if ordered else {}
            witness = exchanges.get(number)
        if (not (evidence or source == 'N' and kind in ('neutral', 'silence'))
                or kind == 'action' and not _model_action_supported(anchor, evidence)
                or missing and not witness
                or kind == 'argument' and (_care_reply(anchor, nearby) or _fact_question(anchor))
                or kind == 'menace' and not _menace_supported(anchor, nearby)
                or kind == 'danger' and not risk
                or kind in ('action', 'menace', 'danger') and PAST_REPORT.search(anchor.text)
                and not (physical or risk)):
            rejected.append(key)
            continue
        if kind not in ('action', 'danger'):
            intensity = min(intensity, 3)
        if music == TREATMENT['beat'] and (kind not in ('action','danger','argument','menace')
                or intensity < 3 or not evidence or source in ('N','T','P','C')):
            music = TREATMENT['enter']
        accepted[number] = Verdict(kind, 0 if kind in ('neutral', 'silence') and not music else intensity,
                                   reason.strip(), risk or evidence, music=music,evidence_key=key)
        if witness:
            checks.append(dict(witness, key=key))
        previous = number
    return accepted, rejected


def _semantic(job, work, anchors):
    receipt = dict(mode='evidence_fallback', model_used=False, windows=[])
    if job.get('music_semantic') is False:
        return {}, set(), dict(receipt, reason='任务关闭本地剧情判断')
    root = job.get('model_root')
    profile = job.get('model_profile')
    try:
        exists = is_api(profile) or root and all(path.is_file() for path in model_paths(Path(root), profile))
    except (OSError, KeyError, TypeError):
        exists = False
    if not exists:
        return {}, set(), dict(receipt, reason='本地模型文件不可用')
    if is_api(profile):
        import api_episode as ae
        if ae.active(job):
            from api_music import episode_music
            return episode_music(job, work, anchors, receipt)
    records = [_record(anchor) for anchor in anchors]
    if not any(value for record in records for value in record['evidence'].values()):
        return {}, set(), dict(receipt, reason='没有保留的叙事证据可供判断')
    from model_policy import local_scoring
    from score_progress import report_window
    compact=local_scoring(job)
    if compact:
        # Keep every evidence key and frame, but avoid repeating empty fields on
        # image-only anchors in the local model's longer story windows.
        records=[{key:value for key,value in row.items() if value or key not in ('scene','speaker')} for row in records]
    windows = list(_chunks(records,compact=compact,long_context=job.get('analysis_mode')=='thorough'))
    report_window(job,'music',0,len(windows))
    decisions = {}
    covered = set()
    use_gpu = model_can_use_gpu(job) and not job.get('music_model_cpu')
    devices = [True, False] if use_gpu and not profile else [use_gpu]
    cursor = 0
    for cuda in devices:
        try:
            with task_model(job, Path(work), cuda) as request:
                while cursor < len(windows):
                    first, end = windows[cursor]
                    window = dict(first_frame=anchors[first].at, last_frame=anchors[end-1].at,
                                  anchor_count=end-first)
                    try:
                        from episode_context import music_background
                        background = music_background(job, anchors[first:end])
                        if background:
                            window['reference_counts'] = {kind: len(entries) for kind, entries in background.items()}
                        rows = _request(request, records, first, end, background=background)
                        local = compact and not is_api(profile) and job.get('analysis_mode') == 'thorough' and end-first > 12
                        checks = [] if local else None
                        verdicts, rejected = _ground(rows, records, anchors, first, end, checks=checks)
                        if checks:
                            window['verified_exchanges'] = checks
                        complete = first in verdicts and not rejected and not checks
                        decisions.update(verdicts)
                        # Witnesses prove these individual lines, never all the omitted ones.
                        if complete:
                            covered.update(range(first, end))
                        window.update(accepted=[records[index]['id'] for index in verdicts], rejected=rejected,
                                      complete=complete)
                    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                        window.update(complete=False, reason='本窗口未得到完整有效的 JSON：' + str(exc)[:140])
                    receipt['windows'].append(window)
                    cursor += 1
                    report_window(job,'music',cursor,len(windows))
            break
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            from native.state import CancelledError
            if isinstance(exc, CancelledError):
                raise
            receipt['reason'] = '模型连接中断：' + str(exc)[:180]
    if decisions:
        mode = 'api_context' if is_api(profile) else 'local_context'
        receipt.update(mode=mode if len(covered) == len(anchors) else mode + '_with_fallback',
                       model_used=True, model=(profile or {}).get('label', '本地剪辑模型'))
    elif 'reason' not in receipt:
        receipt['reason'] = '模型窗口没有给出可核对的判断，沿用已选片段证据'
    return decisions, covered, receipt


def _can_carry(last, current):
    previous_kind, next_kind = last['score_kind'], current['score_kind']
    compatible = ({previous_kind, next_kind} in ({'light', 'warmth'}, {'suspense', 'menace'}) or previous_kind == next_kind)
    return last['score'] and current['score'] and compatible and abs(last['intensity'] - current['intensity']) < 2


def _timing(anchor):
    timing = dict(basis=anchor.basis)
    if anchor.scene_entry and anchor.transition:
        timing['transition_before'] = anchor.transition
    if anchor.bracket is not None:
        timing['between_frames'] = list(anchor.bracket)
        timing['precision'] = 'speech_fragment' if anchor.basis == 'heard_trigger' else 'approximate'
    if anchor.picture:
        cut = anchor.picture
        timing.update(picture_record_frames=[cut['start_frame'], cut['end_frame']], source=cut.get('path'),
                      source_seconds=[cut.get('source_in_s'), cut.get('source_out_s')])
        protected = [handle['record_frames'] for handle in cut.get('protected_actions', ())
                     if handle.get('line') == anchor.line and handle['record_frames'][0] <= anchor.at < handle['record_frames'][1]]
        if protected:
            timing['protected_action_frames'] = protected
    return timing


def observe_timeline_scenes(job, work, shots, report):
    """Music-only timeline jobs have neither screenplay headings nor the
    effects pass's picture pairs. Reuse the local frame cache and model pool.
    """
    from sound_spotting import _pictures
    from sfx_rhythm import _setting_changed
    if (len(shots)<2 or job.get('music_semantic') is False or not job.get('model_root')
            or not job.get('model_profile') or is_api(job['model_profile'])):
        return
    pending = {}
    for left,right in zip(shots,shots[1:]):
        at=right['start_frame']
        if (left['end_frame']!=at or right.get('scene_change') or not left.get('score_picture')
                or not right.get('score_picture') or min(at-left['start_frame'],right['end_frame']-at)<12):
            continue
        pending[f'F{at:06d}']=dict(kind='picture',frame=at+3,earlier=at-4,image=right,previous_image=left)
    if not pending:
        return
    verified=report.setdefault('music_scene_cuts',[])
    try:
        with task_model(job, Path(work), model_can_use_gpu(job)) as request:
            keys=list(pending)
            for i in range(0,len(keys),9):
                batch={k:pending[k] for k in keys[i:i+9]}
                image,seen=_pictures(job,batch)
                pairs=[k for k,v in batch.items() if k in seen and v.get('comparison')
                       and v['visual_change']['mean']>=12 and v['visual_change']['area']>=.08]
                if not image or not pairs:
                    continue
                prompt=('每组左图是原场景，右图是剪点后。只报告有清晰环境证据的地点或时空切换。'
                        '同一空间内的正反打、人物更换、道具特写、景别或机位变化以及无法确认的情况跳过。'
                        'before 和 after 分别写能看见的地点名与环境依据或时段，例如室内会议室、户外操场。'
                        '人物和构图不能单独证明换场。禁止猜剧情。没有换场返回空数组。')
                fields=dict(id=dict(type='string',enum=pairs),
                            before=dict(type='string',maxLength=18),after=dict(type='string',maxLength=18))
                changes=dict(type='array',maxItems=len(pairs),items=dict(type='object',properties=fields,
                             additionalProperties=False,required=list(fields)))
                schema=dict(type='object',properties=dict(changes=changes),additionalProperties=False,required=['changes'])
                content=[dict(type='text',text=prompt),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+image))]
                result=request('/v1/chat/completions',dict(messages=[dict(role='user',content=content)],
                    temperature=0,max_tokens=64+64*len(pairs),chat_template_kwargs=dict(enable_thinking=False),
                    response_format=dict(type='json_schema',json_schema=dict(name='music_locations',strict=True,schema=schema))))
                choice=result['choices'][0]
                if choice.get('finish_reason')!='stop':
                    continue
                for row in json.loads(choice['message']['content'])['changes']:
                    if not isinstance(row,dict) or row.get('id') not in pairs:
                        continue
                    shot=batch[row['id']]['image']
                    before,after=row.get('before'),row.get('after')
                    if (shot.get('scene_change') or not all(isinstance(v,str) and len(clean(v))>=2 and
                            not re.search('不清|不明|无法|未知|疑似|不确定',v) for v in (before,after))
                            or clean(before)==clean(after) or not _setting_changed(before,after)):
                        continue
                    at=shot['start_frame']
                    shot['scene_change']=True
                    shot.setdefault('score_observations',{})[at]=after[:18]
                    verified.append(dict(frame=at,before=before[:18],after=after[:18]))
    except (OSError,RuntimeError,ValueError,KeyError,IndexError,TypeError,subprocess.SubprocessError):
        if job.get('_cancel_file'):
            from native.state import check_cancel
            check_cancel(job,work)
        report.setdefault('warnings',[]).append('部分画面换场未取得可靠依据，继续按对白和已有画面配乐')


def plan_sections(job, work, lines, cues, beats, frames, *, picture=()):
    """Return a gapless, half-open section plan and its local evidence receipt."""
    if frames <= 0:
        return [], dict(mode='empty', model_used=False, windows=[])
    shots = _shots(picture, frames)
    anchors = _anchors(lines, cues, beats, frames, shots)
    decisions, covered, receipt = _semantic(job, work, anchors)
    episode_api = receipt.get('scope') == 'episode'
    first_only = episode_api and receipt['windows'][0]['first_only']
    notes = []
    profile = job.get('model_profile') or {}
    supports_beats = is_api(profile) or bool(re.search(r'qwen[ _-]*4(?:\D|$)', Path(profile.get('model') or '').name, re.I))
    receipt['beat_cut_candidates'] = [
        dict(frame=anchors[i].at, line=anchors[i].line, kind=v.kind, evidence=v.evidence, reason=v.reason,
             evidence_key=v.evidence_key,
             model=profile.get('label') or Path(profile['model']).name, basis=anchors[i].basis)
        for i,v in sorted(decisions.items()) if supports_beats and v.music == TREATMENT['beat']
        and (v.evidence_key.endswith('/D') and anchors[i].basis in ('speech','heard_trigger')
             or anchors[i].basis in ('located_action','retained_action_view')
             or v.evidence_key.endswith('/V') and anchors[i].picture
             and anchors[i].picture['start_frame']==anchors[i].at)]
    result = []
    previous = None
    warm_participants = set()
    for index, anchor in enumerate(anchors):
        same_scene = not anchor.scene_entry and (not result or anchor.scene == result[-1]['scene'])
        nearby = _around(anchors, index)
        baseline = _fallback(anchor, previous if same_scene else None, nearby)
        proposed = decisions.get(index)
        # One answer covers the whole episode. An empty turns list does not
        # disprove a located exchange, but an unsupported label cannot add one.
        if first_only and index and not proposed and not (baseline and baseline.grounded):
            exchange = _exchange(anchor, nearby)
            if (exchange and not _fact_question(anchor) and not _care_reply(anchor, nearby)
                    and not (same_scene and previous and (previous.kind == exchange
                             or previous.kind == 'menace' and exchange == 'argument'))):
                threat = exchange == 'menace'
                baseline = Verdict(exchange, 2, '当面提出具体威胁，随后有人反抗' if threat else '直接质问后出现相反主张',
                                   _lead_and_tail(anchor.text,145), 'coercion' if threat else 'challenge',
                                   music=TREATMENT['enter'], grounded=True)
            elif (anchor.basis == 'speech' and anchor.voice in ('live','offscreen')
                  and not _REPORTED.search(anchor.text) and not PAST_REPORT.search(anchor.text)
                  and (DISCOVERY.search(anchor.text) or LOSS_NEWS.search(anchor.text))
                  and (_enacted(REACTION, _stage(anchor)) or _enacted(STARTLE, _stage(anchor)))):
                baseline = Verdict('reveal', 2, '当前对白揭示新事实，现场动作同时确认反应',
                                   _lead_and_tail(anchor.text,145), 'discovery',
                                   music=TREATMENT['enter'], grounded=True)
        if baseline and baseline.grounded:
            current, source = baseline, 'retained_evidence'
        elif proposed and proposed.kind == 'neutral' and anchor.scene_entry and anchor.voice == 'picture':
            current, source = baseline, 'context_fallback'
        elif (proposed and proposed.kind in ('neutral', 'warmth', 'light')
              and previous and previous.kind == 'warmth' and same_scene and anchor.voice == 'live'
              and anchor.speaker and anchor.speaker in warm_participants and proposed.music < TREATMENT['enter']):
            notes.append(dict(frame=anchor.at, reason='同一场亲近人物的交谈仍在延续'))
            continue
        elif (proposed and proposed.kind in ('neutral', 'warmth', 'light') and previous and previous.grounded
              and previous.kind == 'suspense' and previous.phase == 'undercurrent' and same_scene and anchor.voice == 'live'):
            notes.append(dict(frame=anchor.at, reason='表面轻松的回应未解除刚建立的暗流'))
            continue
        elif (proposed and proposed.kind in ('neutral', 'argument') and previous and previous.phase == 'private_inquiry'
              and same_scene and proposed.music):
            notes.append(dict(frame=anchor.at, reason='查证仍在继续，暂不改作当面冲突'))
            continue
        elif proposed:
            current, source = proposed, 'api_model' if episode_api else 'local_model'
        elif index not in covered or anchor.scene_entry or not result:
            current, source = baseline, 'context_fallback'
        else:
            current, source = None, 'context_fallback'
        if current is None:
            continue
        room = bool(episode_api and proposed and proposed.music == TREATMENT['room']
                    and current.kind == proposed.kind and (current.music or source == 'api_model'))
        score = bool((current.music or room) and current.intensity and current.kind != 'silence')
        section = dict(start_frame=anchor.at, end_frame=frames, kind=current.kind,
                       intensity=current.intensity, trigger_line=anchor.line, reason=current.reason,
                       evidence=current.evidence, score=score, carry=False, scene=anchor.scene,
                       score_kind=current.score_kind or current.kind,
                       phase=current.phase, timing=_timing(anchor), decision_source=source)
        if source in ('local_model', 'api_model'):
            section.update(music_treatment=next(k for k,v in TREATMENT.items() if v==current.music),
                           evidence_type=current.evidence_key.rsplit('/',1)[-1])
        if room and score:
            section.update(music_treatment='room', score_intensity=1, score_reason='保留剧情转折，音乐克制铺底给表演留空间')
        if result:
            last = result[-1]
            comparable = ('kind', 'score_kind', 'intensity', 'score', 'phase', 'score_intensity')
            corroborates = ({last.get('evidence_type'),section.get('evidence_type')} == {'V','D'}
                            and last['evidence'] != section['evidence'])
            new_entry = (section.get('music_treatment') in ('enter','beat') and (
                         section.get('music_treatment')!=last.get('music_treatment')
                         or section.get('evidence_type') in ('D','V') and section['evidence']!=last['evidence']))
            developed = (section.get('evidence_type')==last.get('evidence_type')=='V'
                         and performance_change(section['kind'],section['evidence'])
                         > performance_change(last['kind'],last['evidence']))
            if (same_scene and not (corroborates or new_entry or developed)
                    and all(last.get(key) == section.get(key) for key in comparable)):
                if proposed:
                    notes.append(dict(frame=anchor.at, reason='同场叙事和配乐强度相同，合入前段'))
                continue
            section['carry'] = bool(same_scene and not room and current.music < 2 and _can_carry(last, section))
            last['end_frame'] = anchor.at
        if first_only and index and source == 'retained_evidence':
            notes.append(dict(frame=anchor.at, kind=current.kind, source=source, reason=current.reason))
        result.append(section)
        previous = current
        if current.kind == 'warmth':
            warm_participants = {other.speaker for other in [anchor, *nearby] if other.voice == 'live'}
    receipt.update(anchor_count=len(anchors), section_count=len(result), section_notes=notes,
                   section_decision_sources=dict(Counter(row['decision_source'] for row in result)))
    return result, receipt
