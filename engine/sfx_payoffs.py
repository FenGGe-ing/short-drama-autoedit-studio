"""Resolve complete spoken disclosures before spacing either sound workflow.

Only the retained speech stream is evidence. Script text, explanatory prose,
subtitle duration and a point's position in the episode cannot add a sound.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import re

from local_evidence import clean
from sfx_rhythm import FPS, _CASUAL, _speech_issue
from sfx_story import _actor


# Allow both a spoken bare amount and a whole amount with smaller units. A
# duration immediately following a unit price belongs to the next clause.
_VALUE=re.compile(r'(?:[0-9零〇一二三四五六七八九十百千两点]{1,14}[万亿]'
                  r'(?:[0-9零〇一二三四五六七八九十百千两万]{1,12}(?![年月天期]))?'
                  r'|[1-9][0-9]{4,11})(?:人民币|美元|港元|元|块钱?)?(?!人|名|条|次|份|个|件|套|台|股|公里|[0-9])')
_MONEY=re.compile(r'金额|总[价款额]|合计|共计|总计|欠[债款]|负债|赔偿|赎金|账[单款]|酬金|[付货尾定]款|'
                  r'费用|工资|薪[水资]|[年月底]薪|损失|盗取|侵占|骗|忽悠|坑|贿|回扣|偷走|感谢费|[美港]元|元|块钱')
_DEAL=re.compile(r'合同|订单|协议|交易|续约|签约|租约|长约|竞标|中标|标的')
_SETTLED=re.compile(r'签[下了]|签[署订](?!流程|手续|条件|方式|步骤|指南|日期)|签约成功|签好字|敲定|'
                    r'成交(?!价)|生效|中标(?!价)|拿下|改[成为]|延长至|提高到|上调至')
_QUOTE=re.compile(r'估价|询价|起价|参考价|报价[单表]|暂定|意向|拟定|草案|[吗吧呢]$|每人|样例|预算|'
                  r'早就|早已|去年|当年|上次|重申|重复|再说一遍|介绍|流程|假定|尚待|正准备|准备签|还没|计划书')
_TERM=re.compile(r'年限|期限|合同期|合约期|长约|续约|签约|改[成为]|延长至|提高到|上调至|[0-9一二两三四五六七八九十]+年')
_TOTAL=re.compile(r'(?:合计|共计|总计|一共|总共|总额|总价|总金额|成交价|合同金额)(?:金额|为|是|达|共|人民币){0,3}$')
_INSTALLMENT=re.compile(r'分期|首期|预付|首付|定金|每[年季月天期笔份人]|每个[月季度]|[年日月]均|单价|第[一二三四五六七八九0-9]期')
_SEPARATE=re.compile(r'另[一外有]|第二[份笔项]|除此之外|违约金|保证金|赔偿|罚款|解除|终止|取消|但是|反而|却')
_HYPOTHESIS=re.compile(r'如果|假[如设装]|(?:要|若)是|只要|一旦|倘若|(?<![0-9零一二三四五六七八九十百千两])万一|估计|预计|打算|计划|或许|可能|也许|'
                       r'建议|考虑|据说|听说|传言|说过|以为|比如|举例|假话|演练|模拟|玩笑|是否|能否|会不会|'
                       r'是不是|谁说|凭什么|怎么能|差点|险些|原本|本来|曾经|未必|大概|声称|宣称|[吗么呢]$')
_NEGATIVE=re.compile(r'没有|并非|并未|不是|尚未|从未|不(?:会|许|能|想|敢|必|要|该|再|准)|拒绝|否认|取消|别再|暂缓|'
                    r'(?:没|未|不|别|勿|无须|无需)(?:再|曾|能|敢|去|是|打算|正式|立即|马上|直接|已经|把.{1,8})?$')
_RECORDED=re.compile(r'旁白|录音|录制|转述|心声|独白|内心|回忆|闪回|画外|[ov]s|vo',re.I)
_CHARGE=re.compile(r'偷走|偷了|盗走|窃取|侵占|挪用|贪污|诈骗|伪造|私吞|骗[了走取]|坑[了害]?|敲诈|收受')
_PROOF=re.compile(r'证[据人词物言]|铁证|物证|书证|人证|录音|录像|监控|赃物|赃款|举报材料|凭证')
_SCORN=re.compile(r'羞辱|恶毒|鄙[夷视]|嘲[笑弄讽]|讥[笑讽]|轻蔑|刻薄|不屑|怒[斥骂]|愤怒')
_REBUFF=re.compile(r'请[你您]们?(?:马上|立刻)?(?:出去|离开|回去)|请(?:出去|离开|回去|回吧)|赶出去|滚出去|别再来')
_DISDAIN=re.compile(r'穷光蛋|穷鬼|废物|窝囊废|白眼狼|没出息|没用的东西|吃软饭|不知好歹|不自量力|'
                    r'连.{1,13}(?:也|都)?(?:住|买|用|付|吃|穿|交|掏|养|看)不起')
_RELATION=re.compile(r'爸|妈|母亲|父亲|孩子|儿子|女儿|亲人|家人|老婆|丈夫|妻子|老公')


@dataclass
class _Turn:
    marks: list
    keys: list
    text: str
    shown: str
    chars: list   # character onset on the planner and native clocks, and owning cue
    complete: bool=True

    @property
    def actor(self):
        return _actor(self.marks[0])

    @property
    def speaker(self):
        return self.marks[0].get('speaker','')

    def offset(self,spot):
        if spot.get('kind')!='speech' or spot.get('id') not in self.keys:
            return None
        at=spot['frame']
        return next((i for i,(t,_,k) in enumerate(self.chars)
                     if t==at and self.keys[k]==spot['id']),None)


def _turns(blocks,speech,cuts):
    from sound_spotting import _connected_words,_score_clock_valid
    keys={id(m):key for b in blocks for key,m in b['points'].items() if m['kind']=='speech'}
    turns=[]
    current=None
    missing=set()
    for mark in speech:
        timed=mark.get('timed_characters')
        if timed is None:
            timed=[(c,t,None) for token,t in mark.get('char_frames',()) for c in clean(token)]
        elif not _score_clock_valid(mark):
            timed=[]
        text=''.join(c for c,_,_ in timed)
        shown=clean(mark['words'])
        if (not mark.get('source') or not timed or not shown or
                any(type(t) is not int or not mark['frame']<=t<mark['end'] for _,t,_ in timed)
                or any(a[1]>b[1] for a,b in zip(timed,timed[1:]))):
            missing.add(mark['line'])
            current=None
            continue
        last=current.marks[-1] if current else None
        # A continued term/total can span script lines. Never carry a deal
        # across another speaker or into a separately introduced subject.
        continuation=(last and _actor(mark) and _DEAL.search(current.text) and _TERM.search(current.text)
                      and not _TOTAL.search(current.text) and not _SEPARATE.search(text)
                      and re.match(r'合同金额|总计|共计|总价|总额|合计|总金额|每年|其中|一共|总共',text))
        same=(last and last['source']==mark['source'] and _actor(last)==_actor(mark)
              and (last['line']==mark['line'] or _actor(mark) and 'timed_characters' in mark or continuation)
              and _connected_words(last,mark,cuts))
        if not same:
            current=_Turn([],[],'','',[])
            turns.append(current)
        index=len(current.keys)
        current.chars.extend((t,native,index) for _,t,native in timed)
        current.text+=text
        current.shown+=shown
        current.keys.append(keys[id(mark)])
        current.marks.append(mark)
    for turn in turns:
        turn.complete=all(m['line'] not in missing for m in turn.marks)
    return turns


def _end(turn,last,rows,dialogue,clock):
    """Return a verified exclusive end. Never interpolate from caption length."""
    onset,native,index=turn.chars[last]
    mark=turn.marks[index]
    # A cue has a measured end even if it contains several syllables.
    stop=mark['end']
    if last+1<len(turn.chars) and turn.chars[last+1][2]==index:
        # Inside a cue only the actual final syllable's source stop is valid.
        bounds=mark.get('source_seconds')
        if not bounds or len(bounds)!=2:
            return
        low,high=bounds
        units=[(clean(c),a,b) for c,a,b in rows.get(mark['source'],{}).get('units',())
               if low-.02<=a<high and b<=high+.02 and clean(c)]
        text=''.join(c for c,_,_ in units)
        segment=''.join(c for c,(_,_,k) in zip(turn.text,turn.chars) if k==index)
        if text!=segment:
            return
        offset=sum(1 for _,_,k in turn.chars[:last] if k==index)
        spans=[(a,b) for c,a,b in units for _ in c]
        a,b=spans[offset]
        if not a<b<=spans[offset+1][0]+1e-6:
            return
        ends={round(clip['record_start_s']*FPS)+math.ceil((b-clip['source_in_s'])*FPS-1e-6)
              for clip in dialogue if clip['path']==mark['source'] and clip['source_in_s']<=a<b<=clip['source_out_s']
              and abs((clip['record_start_s']+a-clip['source_in_s'])*FPS-onset)<=1.01}
        if len(ends)!=1:
            return
        stop=ends.pop()
        if stop>min(mark['end'],turn.chars[last+1][0]+1):
            return
    if not 0<stop-onset<=12:
        return
    if native is None:
        return stop,None
    # Source and time-line frames are not interchangeable, especially at 29.97.
    try:
        first,limit=clock['native_picture_frames']
        rate=Fraction(clock['native_fps'])
        finish=first+math.ceil(stop*rate/FPS)
        if (clock.get('planner_fps')==FPS and rate>0 and first<=native<finish<limit and
                abs(first+onset*rate/FPS-native)<=1+rate/FPS):
            return stop,finish
    except (KeyError,ValueError,TypeError,ZeroDivisionError):
        return


def _eligible(turn):
    return turn.complete and not (_RECORDED.search(turn.speaker) or _CASUAL.search(turn.speaker) or
                turn.marks[0].get('transition_before') or len(turn.text)!=len(turn.shown))


def _usable_lead(turn):
    # An untimed sentence-final particle cannot carry a payoff. A fully
    # measured question before it can still corroborate the next speaker.
    if _eligible(turn):
        return True
    return (turn.complete and not _RECORDED.search(turn.speaker) and not _CASUAL.search(turn.speaker)
            and not turn.marks[0].get('transition_before') and turn.shown[:-1]==turn.text
            and turn.shown[-1:] in ('的','啊','呀','吗','呢','吧'))


def _certain(text):
    return not (_HYPOTHESIS.search(text) or _NEGATIVE.search(text) or
                re.search(r'未[曾能敢被]|还没|别把|没把|没被|既没|并不|[他她]说|转述|有人说|听人说|恐怕|开玩笑|谣言',text))


def _changes(turn,before,continuation):
    """Require an independent second fact, a changed position or a live reply."""
    text=turn.text
    if re.search(r'转述|复述|[他她]说|有人说|假[如设装]|听说|据说|演练|扮演|传言|玩笑|谣言',text):
        return
    # The first piece of evidence is a completed act. Its stated cost,
    # sanction or measured answer supplies a second, independent fact.
    for value in _VALUE.finditer(text):
        left=text[:value.start()]
        if (_certain(left+value[0]) and not re.match(r'左右|上下|不到|[吗吧]|还不够|的话',text[value.end():])
                and _CHARGE.search(left[-12:]) and
                (_CHARGE.search(left[:-12]) or len(_CHARGE.findall(left))>=2 or
                 re.search(r'你.{0,8}(?:竟|居然|居然敢|胆敢|竟敢)|查明|查实|证实|发现',left))):
            yield value,'shock_line','当面指证并说出具体损失，等完整数额说完'
            break
        if (not left and before and re.search(r'多少[钱元]?|(?:什么|具体|确切)(?:数额|金额)',before)
                and re.search(r'侵占|挪用|贪污|损失|骗|欠|赎金|亏损|赔偿',before)
                and not re.search(r'估|大约|可能|如果|要是|假设|听说|建议|没有|并未|否认|未曾',before+text)
                and not re.match(r'左右|上下|不到|[吗吧]|还不够',text[value.end():])):
            yield value,'shock_line','前句追问损失，回答首次说清实际金额'
            break
    # A live reversal has two speakers. A solitary denial, request, or
    # repetition of a name cannot stand in for the disagreement.
    if before and not _HYPOTHESIS.search(text):
        if (re.search(r'商量|说好|约好|答应|同意|承诺|约定|谈妥',before)
                and (refusal:=re.search(r'(?:商量|签|定|答应|承诺|同意)的不是我(?:们)?$|我(?:们)?(?:可|从来|根本)?没(?:有)?(?:答应|同意|签字|承诺)',text))
                and re.search(r'(?:那|这)是[你他她]|[你他她].{0,8}(?:商量|签|定|答应|同意)',text[:refusal.start()])
                and not re.search(r'并非|否认|没说|传言|转述|听说',text)):
            yield refusal,'key_line','对方主张已有约定，当事人当面否认自己同意过'
        if (re.search(r'独自|一个人|独立',before) and re.search(r'不是我一个人|并非我独自|不只我一个人',text)
                and (joint:=re.search(r'(?:大家|所有人|我们|整个).{0,9}(?:一起|共同|合力|联手)',text))):
            yield joint,'key_line','对方归功个人，本人明确纠正为共同完成'
        if (re.search(r'帮忙|求[情求]|找.{0,5}(?:领导|关系)|安排.{0,8}(?:工作|职位)|塞进|通融|走后门',before)
                and (refusal:=re.search(r'(?:不收|不招|拒收|不要|不留|不接纳).{0,8}(?:关系户|走后门的|靠关系的)|'
                                         r'绝不(?:会)?(?:徇私|通融|开后门)',text))
                and not re.search(r'没说|谁说|并非|不[是能].{0,3}不|不敢',text)):
            yield refusal,'key_line','请托后当面拒绝破例，保留拒绝的完整对象'
        if (re.search(r'住不起|付不起|瞧不起|受罪|死工资|丢人|没用|饿死|没出息|书呆子|废物|穷鬼',before)
                and (out:=_REBUFF.search(text)) and re.search(r'[你您]们?|[他她]们',text)
                and not re.search(r'不[能要敢]|别|没说|不是|打算|开玩笑',text)):
            yield out,'key_line','受贬低后明确要求对方离开，反击已经说出口'
    if _SCORN.search(turn.speaker) and re.search(r'你(?:们|个|家|来|这|一个|连|也)',text):
        if insult:=_DISDAIN.search(text):
            if not re.search(r'如果|要是|也许|可能|难道|你说|谁说|不是|不会|并非|别说|没有|还好|以为',text):
                yield insult,'shock_line','直接贬低对方处境，轻点当面羞辱的结果'
    if (re.search(r'病|抢救|急诊|昏迷|送医|意识|输液|治疗|遵医嘱',text)
            and (safe:=re.search(r'(?:病情|生命体征|伤情|情况)(?:已经|暂时|终于)?(?:转危为安|平稳|稳定|好转)了?|脱离(?:了)?危险',text))
            and _certain(text[:safe.end()]) and not _NEGATIVE.search(text[:safe.start()])
            and not re.match(r'吗|了吗|才|的话|以后|之前|之后',text[safe.end():])
            and re.search(r'急|送医|晕倒|抢救|手术|住院|治疗|输液|遵医嘱',text[:safe.start()]+before)):
        yield safe,'key_line','急救后的明确好转，留给听者松一口气'
    if not _certain(text):
        return
    # The response changes what a prior assessment meant. A routine review,
    # old date, or a specification without that contrast is insufficient.
    if (re.search(r'觉得|评价|意见|怎么样|有问题|有缺陷',before)
            and re.search(r'但是|可是|然而|没想到|只可惜',text)
            and re.search(r'关键|核心|致命|重大',text)
            and (finding:=re.search(r'(?:严重|明显|重大|致命)(?:的)?(?:缺失|漏洞|隐患|缺陷|错误|造假|损坏)',text))):
        yield finding,'shock_line','对方请求评判，答复从肯定转为指出关键问题'
    if (_DEAL.search(text) and _VALUE.search(text) and re.search(r'已经|刚刚|刚才|正式|当场',text)
            and (signed:=re.search(r'签好字|签署完毕|签约成功|签字生效|盖好章|正式生效',text))
            and not _NEGATIVE.search(text[:signed.start()]) and not _QUOTE.search(text)
            and _VALUE.search(text).end()<=signed.start()):
        yield signed,'key_line','先报的是合同条件，真正改变局势的是确认已经签妥'
    if (re.search(r'监管|董事|股东|高层|管理层',text)
            and re.search(r'联合|联手|串通|拉拢|伙同|合谋',text)
            and (claim:=re.search(r'越权.{0,5}(?:签署|签订|处置|挪用|转让)|违规.{0,5}(?:签署|挪用|转让)|'
                                  r'逼宫|罢免|篡夺|弹劾|夺权',text))
            and not _NEGATIVE.search(text[:claim.start()])):
        yield claim,'shock_line','多方联手发难，明确说出追责的事由或行动'
    if (re.search(r'饶|救我|求[您你]|放过|宽大|原谅',text)
            and re.search(r'慌|焦急|绝望|惊恐|恳求|痛哭|崩溃',turn.speaker)
            and (plea:=re.search(r'我(?:真的|知道|知)?错了|我认罪|我认错|我全招',text))):
        yield plea,'inner_drop','求救后主动认错，转为克制的心理声'
    if (act:=re.search(r'(?:停职|开除|撤职|辞退|解雇|免职|罢免|除名){1,2}',text)):
        if (_CHARGE.search(text[:act.start()]) and re.search(r'被|当场|已经|即刻|立刻',text[:act.start()])
                and not _NEGATIVE.search(text[:act.start()])):
            yield act,'shock_line','说清违规原因后确认已经受到处置'
    if (act:=re.search(r'(?:移交|提交|交给|交到|递交|送交|上交)(?:给)?(?:警方|公安机关|公安局|检察院|司法机关|纪委|法院)',text)):
        if ((_PROOF.search(text) or _PROOF.search(continuation[-32:]) and _certain(continuation))
                and re.search(r'现在|立即|我会|正式|马上|一并|全部|当场|原件|原封|直接',text[:act.start()])
                and not _NEGATIVE.search(text[:act.start()])):
            yield act,'key_line','物证和接收方均已明确，现场决定移交追责'
    if (act:=re.search(r'(?:执行|批准)?(?:拘留(?:手续)?|拘捕|逮捕|收押|刑拘|批捕)',text)):
        if (re.search(r'已(?:经)?|现在|正式|依法|当场',text[:act.start()]) and
                re.search(r'带回|带走|执行|批准|抓捕|拘留证|逮捕令',text)
                and not re.search(r'准备|打算|即将|待批|请求|申请|考虑|[未没不别].{0,5}$',text[:act.start()])):
            yield act,'key_line','强制措施已生效并明确执行，区别于案情陈述'
    if (re.search(r'合作|代理|授权|签约|项目|交接|委托',text)
            and (exclusive:=re.search(r'(?:从今[日起后]|从现在起|以后|今后|往后)(?:我[们]?|咱们)?'
                                      r'(?:就)?只(?:认|信任|委托|授权|接受|交给)(?:你|您)(?:一人|一个人|这个人)?',text))):
        yield exclusive,'key_line','后续合作明确改为只认一人，关系转向落在承诺说完处'
    if (_PROOF.search(text) and (record:=re.search(r'(?:全[部都]?|统统|都|已经)录(?:了|下来了?|好了?)',text))
            and re.search(r'拦|威胁|强迫|贿|要挟|敲诈|骗|证据|串通|收钱|栽赃|勒索',text)):
        yield record,'shock_line','不当行为已有录音，当事人第一次亮明证据'
    if ((charge:=re.search(r'(?:回扣|贿赂|好处费|封口费|赃款)',text)) and
            re.search(r'(?:没少|私[下自]|收[了取贿]|吃[了下]?|拿了).{0,12}$',text[:charge.start()])
            and re.search(r'股份|股东|利益|采购|合同|项目|内应|共谋|勾结',text)):
        yield charge,'shock_line','点明利益关联和实际收受的财物，揭露新的利害关系'
    if (re.search(r'失职|疏忽|过失|委屈|受累|连累|辜负',text)
            and re.search(r'我(?:们)?(?:今天|现在|在此|本人|亲自|特意)',text)
            and (apology:=re.search(r'赔礼道歉|郑重道歉|当面道歉',text))):
        yield apology,'inner_drop','明确说出造成的伤害后亲自赔礼道歉，轻点态度变化'
    if (re.search(r'自责|愧疚|内疚|哽咽|心疼|痛哭|懊悔',turn.speaker) and _RELATION.search(text)
            and re.search(r'对不起|亏欠|没能|辜负',text) and
            (fault:=re.search(r'(?:忽视|忽略|冷落|辜负|委屈|亏欠|疏忽|失职|没能照顾)[你您]?了?',text))):
        yield fault,'inner_drop','向亲人道歉并说出自己的过失，轻点自责'


def _proposal(turn,match,kind,why,speech):
    from sound_spotting import _unsupported
    i,j=match.span()
    quote=match[0]
    if (turn.text.count(quote)!=1 or turn.shown[i:j]!=quote or turn.shown.count(quote)!=1
            or turn.chars[i][0]>=turn.chars[j-1][0] or
            any(b[0]-a[0]>18 for a,b in zip(turn.chars[i:j-1],turn.chars[i+1:j]))):
        return
    at,native,index=turn.chars[i]
    mark=turn.marks[index]
    key=turn.keys[index]
    if any(m['frame']<=at<m['end'] and m not in turn.marks for m in speech):
        return
    proof=turn.text
    point=dict(mark,words=proof,heard=proof,speaker=turn.speaker,actions='')
    if _unsupported(kind,point,dict(q=quote,proof=proof)):
        return
    event=dict(id=key,beat=key,kind='speech',effect=kind,family='drop' if kind=='inner_drop' else 'hit',
               quote=quote,focus_word=quote,words=mark['words'],proof=proof,source=mark['source'],
               line=mark['line'],scene=mark.get('scene',''),actor=turn.actor,frame=at,end=turn.marks[turn.chars[j-1][2]]['end'],
               reason=why,priority=1,strength=1,origin='measured_turn',corroboration='spoken_consequence',
               evidence='spoken',evidence_ids=list(turn.keys))
    if native is not None:
        event['native_frame']=native
    if not _speech_issue(event,point,speech):
        return event


def _transaction(turn,values):
    """A term plus a binding change and a distinct, final consideration."""
    text=turn.text
    if not (_DEAL.search(text) and _TERM.search(text) and values):
        return
    totals=[m for m in values if _TOTAL.search(text[:m.start()])]
    if len(totals)==1:
        amount=totals[0]
    elif len(values)==1 and not _INSTALLMENT.search(text) and re.search(r'金额|签[下订了]|成交价|中标价|总价',text):
        amount=values[0]
    else:
        return
    lead=text[:amount.start()]
    term=_TERM.search(lead)
    if not term or not _DEAL.search(lead) or _SEPARATE.search(lead[term.start():]):
        return
    return min(term.start(),_DEAL.search(lead).start()),amount


def resolve_dialogue(grounded,blocks,speech,cuts,rows,dialogue,frames,report,receipt,*,allow_new):
    """Use real cue IDs and final clocks for both the primary and standby pool."""
    from sound_spotting import _count_density
    turns=_turns(blocks,speech,cuts)
    clock=report.get('score_evidence') or {}
    previous=None
    heard=set()
    for turn in turns:
        first=turn.marks[0]
        prior=previous.marks[-1] if previous else None
        previous_text=continuation=''
        if (prior and _usable_lead(previous) and _eligible(turn) and previous.actor and turn.actor and
                first['line']==prior['line']+1 and 0<=first['frame']-prior['end']<=FPS*2 and
                (first['source']==prior['source'] or first.get('scene') and first['scene']==prior.get('scene')) and
                not (first.get('scene') and prior.get('scene') and first['scene']!=prior['scene']) and
                not any(prior['frame']<t<=first['frame'] and ok for t,ok in cuts.items())):
            if previous.actor==turn.actor:
                continuation=previous.text
            else:
                previous_text=previous.text
        previous=turn
        candidates=[s for s in grounded if s.get('kind')=='speech' and s['id'] in turn.keys
                    and s['effect'] in ('key_line','shock_line') and not s.get('reaction_after')]
        values=[m for m in _VALUE.finditer(turn.text) if m[0] in turn.shown and
                (turn.text==m[0] or _MONEY.search(turn.text) or _DEAL.search(turn.text) or _MONEY.search(previous_text[-24:]))]
        deal=_transaction(turn,values)

        def offer(match,kind,why):
            if not allow_new or not _eligible(turn) or match[0] in heard:
                return
            start=turn.chars[match.start()][0]
            last=turn.chars[match.end()-1][0]
            if any(start<=s['frame']<=last for s in candidates):
                return
            event=_proposal(turn,match,kind,why,speech)
            if not event:
                return
            if kind=='key_line' and previous_text and re.search(r'拒收|不收|不招|绝不|不是我|没答应|请出去',match[0]):
                event['direct_response']=why
            candidates.append(event)
            grounded.append(event)

        if deal:
            _,amount=deal
            lead=turn.text[:amount.start()]
            if (_SETTLED.search(lead) and _certain(turn.text) and _certain(turn.shown)
                    and not _QUOTE.search(turn.text)
                    and ('报价' not in lead or re.search(r'按(?:照)?.{0,16}报价',lead)
                         and re.search(r'改[为成]|签下|正式签|敲定',lead) and _TOTAL.search(lead))
                    and not re.search(r'(?:未|没|别|不)(?:曾|要|能|会|再)?(?:签|改|决定|成交|中标)',lead)):
                offer(amount,'shock_line','交易已明确改约或成交，只在最终金额说完时轻点')
        if allow_new and _eligible(turn):
            for match,kind,why in _changes(turn,previous_text,continuation):
                offer(match,kind,why)
        heard.update(m[0] for m in values)
        related=[]
        for spot in candidates:
            pos=turn.offset(spot)
            if pos is None:
                continue
            word=clean(spot.get('focus_word') or spot.get('quote',''))
            if word and turn.text.count(word)==1 and turn.chars[turn.text.index(word)][0]==spot['frame']:
                pos=turn.text.index(word)
            extent=pos+len(word) if turn.text.startswith(word,pos) else pos+1
            matches=[m for m in values if pos<m.end() and m.start()<extent]
            value=matches[0] if len(matches)==1 else None
            if deal:
                start,total=deal
                if (pos<total.end() and extent>start and (value or _TERM.search(word) or _DEAL.search(word)
                                               or _TOTAL.search(word))):
                    related.append(spot)
                    if value==total:
                        spot['final_disclosure']=True
            # Existing action commands keep their onset. Newly grounded facts
            # and amounts are complete only after the operative phrase.
            if value:
                last=value.end()-1
            elif spot.get('origin')=='measured_turn':
                last=extent-1
            else:
                continue
            ending=_end(turn,last,rows,dialogue,clock)
            if (not ending or ending[0]>=frames or
                    any(m['frame']<=ending[0]<m['end'] and m not in turn.marks for m in speech)):
                receipt['rejected'].append(dict(id=spot['id'],fx=spot['effect'],family=spot['family'],
                    q=spot['quote'],frame=spot['frame'],reason='未核实完整末字或下一人已开口，避免提前重击'))
                grounded.remove(spot)
                continue
            at,native=ending
            if spot.get('origin')=='measured_turn':
                spot['word_onset']=spot['frame']
            else:
                spot.setdefault('model_anchor_frame',spot['frame'])
            spot.update(frame=at,spoken_end=at,end=max(at+1,spot.get('end',at)))
            if native is not None:
                spot['native_frame']=native
            if value:
                spot['focus_word']=value[0]
            if spot.get('origin')=='measured_turn':
                _count_density(receipt,'confirmed',at)
        if related:
            # This key groups only the linked reveal, not other decisions by
            # the same speaker. Independent sanctions can survive in the turn.
            group=turn.keys[turn.chars[deal[1].start()][2]]
            for spot in related:
                spot['disclosure_id']=group
