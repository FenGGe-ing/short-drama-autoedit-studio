"""Choose one accent for a dramatic change, across request and track boundaries."""
import re

from local_evidence import clean


FPS = 25
# Included in the actual prompt or its JSON data so both request caches are
# invalidated without invalidating ASR, picture, waveform or music evidence.
SPOT_POLICY = 'narrative-design-v4'
IMPACTS = frozenset(('hit', 'drum', 'whoosh_hit'))
IMPACT_FOLEY = frozenset(('door_slam','table_hit','object_impact','body_hit','slap','ceramic_break'))
_KINDS = {
    'entrance':'drum','shock_line':'hit','pressure_hit':'hit','key_line':'hit','reveal':'hit',
    'reaction_turn':'whoosh','visual_transition':'whoosh','clue_ding':'ding',
    'inner_drop':'drop','internal_reaction':'drop','phone_notification':'ding',
}
_NATIVE_LABELS={'轻击':'hit','重击':'hit','揭晓重音':'hit','出场鼓':'drum','扫风重击':'whoosh_hit',
                '轻扫风':'whoosh','强扫风':'whoosh','线索叮':'ding','内心反应':'drop','内心落点':'drop'}
_RESPONSE = re.compile(
    r'(?:(?:我|你|他|她|这|那|你们|他们|真的|根本|当然|才|就|都|真|可|也|又|肯定|再|绝对|是)*'
    r'(?:没有|没[有做说]|不是[我你他她]?|不对|不信|没有这回事|不可能|怎么可能|别(?:再)?(?:瞎|乱|胡)说|'
    r'胡说|少来|别闹|才怪|怎么会|你说什么|(?:到底)?什么(?:关系|意思|情况|事情|人)|为什么|怎么办|怎么回事|'
    r'是吗|不会吧|行了|明白|知道了|随便|算了|好[的吧]?|'
    r'(?:现在|然后|还有|后来|接下来|那|这|你|我)呢)[吧呢呀了啊啦嘛吗的哦哈]*)+')
_CALL = re.compile(r'(?:[大小二三表堂干亲]?(?:哥哥?|姐姐?|弟弟?|妹妹?|爸爸?|妈妈?|儿子|女儿|嫂子|叔叔|阿姨|爷爷|奶奶)|'
                   r'先生|同学|学长|小姐|老板|[一-龥]{1,3}(?:总|总监|老师|主任|医生|助理))[啊呀哎呢]*')
_CASUAL = re.compile(r'打趣|调侃|开玩笑|戏谑|嬉笑|说笑|玩笑话|逗趣|双关')
_REPORT = re.compile(r'季度|营收|毛利|同比|环比|财务汇报|业绩|增幅|收益|汇报工作|预算表|员工.{0,5}(?:薪水|工资|绩效)')
_UNCERTAIN = re.compile(r'(?:还?以为|误以为|恐怕|大概|也许|要是|假如|估计|听说|有望|预计|(?:可能性|把握).{0,4}[高大小])')
_NEW_ACTION = re.compile(r'实施|宣布|揭穿|公开|揭露|当面指[控责]|当场揭|指认|威胁|报警|决定|突然得知|确认身份|立刻|现在就|必须')
_DECISION = re.compile(r'取消|终止|到此为止|撤回|解除|拒绝|解约|退出|留下|签字|出庭|作证|退婚|断绝|销毁|报警|不再|'
                       r'接任|出任|兼任|继任|接掌|接管|继承|取代|卸任|撤职|免职|罢免|开除|辞退|解雇|辞职')
_ROUTINE = re.compile(r'约[你他她我]|吃[饭完]|喝[茶酒]|[早午晚]饭|明天见|晚安|早安|再见|一起去|见面|接你|回头再')
_SERVICE = re.compile(r'开(?:具|一张|张|份)?(?:收据|发票|单据|票据|凭证)|查收|核对(?:账单|明细)|请(?:您)?(?:收好|慢用|稍等)')
_EMOTIONAL = re.compile(r'我信|相信你|舍不得|别怕|原谅|谢谢|对不起|后悔|来不及|想你|不怪|不恨|我错|别走|等我|'
                        r'委屈|心疼|心酸|哽咽|释然|泪|内疚|愧疚|崩溃|难过|遗憾|失望|悲伤|绝望|如释重负')
_NEW_USE = re.compile(r'生效|转让|作废|签下|撕[掉毁]|销毁|当证据|交还|归还|交接|移交|易主|暴露|拆穿|证实|解锁|'
                      r'新(?:的)?(?:消息|内容|提示|证据|照片)|切换到|付款成功|到账')
_SHOCK = re.compile(r'瞪|睁.{0,3}[大圆]|呆|惊|吓|震|骇|僵|猛[地然]|急[停退]|后退|退开|跌坐|怔|愣|骤|瞳孔|色变|变色|扑过去')
_MOTION = re.compile(r'甩镜|猛推|急[速转]|冲[出入]|横移|飞[出入]|掠过|撞[上开]|追逐|扫过|疾驰|挣脱|甩开|推开|'
                     r'(?:猛[然地]?|急忙|迅速|突然|快速|用力|一把).{0,5}(?:转[身头]|推|甩|抡|夺|抽|拽|扯|挥|抬[手头])')
_PHYSICAL = re.compile(r'翻(?:动|开|过|阅)?(?:纸|书|页)|纸张|纸页|(?:推开|拉开|关上?|开|敲|摔)(?:房|车|大)?门|'
                       r'脚步|走路|走过|迈步|行走|走动|跑步|喝水|水杯|水瓶|倒水|擦桌|敲键盘|整理衣|'
                       r'鼓掌|掌声|雨声|下雨|雷声|风声|鸟鸣|车流|海浪|环境音')
_MUNDANE = re.compile(r'(?:带|陪|跟|送|领|叫|接)(?:上|着)?[你您我他她咱]们?.{0,3}(?:去|到|回|来)|'
                      r'出门|散步|走[吧啊]|(?:过来|过去|进来|回去|坐下|喝点水|休息一下)[吧啊呀]?$|'
                       r'(?:今天|外面|这几天|明天|这边).{0,3}(?:天气|下雨|刮风|好热|好冷|真冷|真热)|'
                       r'(?:时间|天色)不早了|(?:请|麻烦).{0,5}(?:看一下|签收|登记|稍等|排队|往里走|让一让)|'
                      r'欢迎.{0,5}(?:光临|来到|莅临)|(?:大家|各位|同学们)(?:早上|下午|晚上)?好|'
                      r'听.{0,6}(?:致辞|讲话|发言)|请.{0,4}(?:开门|关门|入座|就座|上车|进来|进屋|喝茶|落座)')
_POLITE = re.compile(r'(?:好的?|对的?|没事|没问题|知道了|明白了|我来了|来了|行|是的|就是|可以|随便|'
                      r'稍等|等一下|谢谢(?:你|您)?|不用谢|不客气|麻烦了|辛苦了|你好|早上好|再见|晚点|收到|'
                      r'我知道了|我明白了|我听到了|我这就来|请坐|没事的|回头见|慢走)[啊吧呢哦啦呀]*')
_CONSEQUENCE = re.compile(r'身亡|去世|死亡|病危|昏迷|遇难|丧生|失灵|遇险|中毒|流产|绝症|绑架|判刑|'
                          r'背叛|出卖|陷害|调包|冒名|顶替|伪造|下毒|盗用|灭口|欺骗|骗了|冒领|转让|撤诉|'
                          r'偿命|付出代价|血债|报仇|讨回|夺回|奉还|承担|救命|小心|爆炸|起火|着火|危险')
_NEGATED_ORDER = re.compile(r'(?:没有|并未|不会|不曾|不能|不许|不可|不想|不再|并非|并不|不要|别|未能|没|不)[再去敢能会要想]*$')
_CHALLENGE_TURN = re.compile(r'你们?(?:确定|还敢|竟敢|敢不敢|想清楚|算什么|也配)|敢不敢|谁敢|凭什么|后果|活命|'
                             r'当众|赶走|拦在|挡在|威胁|最后一次|代价|当面说|谁给.{1,4}胆|敢.{0,6}试试')


HONORIFIC = re.compile(r'[^的你您我他她是](?:总|董|工|导|律|队|局|院|先生|女士|小姐|老师|师傅|师父|医生|教授|'
                       r'主任|校长|老板|总监|总裁|经理|队长|警官|董事长|工程师|总经理)')
_RANK = re.compile(r'(?:[一二三]把手|头把交椅|掌门人|负责人|创始人|合伙人|话事人|领头人|总裁|董事长|'
                   r'总经理|总监|经理|主管|老板|主任|院长|校长|局长|厂长|队长|总工|总工程师|教授|董事|股东)'
                   r'(?:本人|了|啊|呀|呢|吧)?$')
_NEW_ROLE = re.compile(r'原来(?!的)|其实|竟[然是]|没想到|居然|真正的|才是|并非|不是.{0,10}(?:而|却|才)是|冒充|假冒|'
                       r'顶替|接任|任命|就任|接替|升任|出任|当选|罢免|撤职|免职|辞退|开除|从(?:今天|现在|即日)起')
_REQUEST_DETAIL = re.compile(r'(?:怎么|如何|怎样)(?:来|去|做|进行)?(?:计算|处理|操作|实现|解决|定义|解释|'
                             r'使用|完成|设计|安排|填写|制定|确定|分配|执行|理解|衡量|区分|判断)(?:的|呢|啊|呀|吗)*$|'
                             r'(?:具体流程|步骤|定义|原理|方法|含义|用途)(?:是|有)什么[呢呀啊]?$')
_EVALUATION = re.compile(r'(?:根本|压根|完全|一点|什么|什么也|什么都|一窍)?(?:都|也)?(?:不[懂会行]|没用|没本事|'
                         r'没能力|一无是处|一窍不通|不够格|不称职|没水平)')
_NOTICE = re.compile(r'别[怪逼]我(?:们)?|否则|不然|要不然|休怪我(?:们)?')
_REPLACEMENT = re.compile(r'另[请聘找选]|换掉|换人|取消|终止|解除|停止合作|不再合作|撤回|断绝|收回|辞退|开除|解约')


def family_of(row):
    kind=row.get('effect') or row.get('event_type') or row.get('type')
    declared=row.get('effect_family') or row.get('family')
    if declared:
        return declared
    if kind in IMPACT_FOLEY:
        return 'hit'
    if kind in IMPACTS or kind in ('whoosh','ding','drop'):
        return kind
    label=(row.get('display_name') or '').partition('·')[0].strip()
    return _KINDS.get(kind) or _NATIVE_LABELS.get(label)


def _scene_is_ambiguous(change):
    """A script heading may cover the current room as well as a later flashback."""
    def first_place(text):
        text=re.sub(r'^(?:第\s*)?\d+\s*[-－—_.]\s*\d+\s*','',text.strip())
        return clean(re.split(r'[，、,／/。;；\s]',text)[0])
    before,after=change.get('before_scene',''),change.get('after_scene','')
    if not re.search(r'[，、,;；]',after) or re.search(r'回忆|闪回|回到当|转回|梦境|现实',after):
        return False
    a,b=first_place(before),first_place(after)
    return len(a)>=2 and len(b)>=2 and (a in b or b in a or
        len({a[i:i+2] for i in range(len(a)-1) if a[i:i+2] in b})>=2)


_SETTINGS=tuple(re.compile(pattern) for pattern in (
    r'车内|车厢|驾驶室|驾驶座',r'街[道头边上]|马路|公路|人行道|车道',r'公园|草地|树林|山林|河边|湖边|海边',
    r'卧室|床边|床头',r'客厅|起居室',r'厨房|灶台',r'浴室|卫生间|洗手间',r'办公室|办公区|办公桌|工位',
    r'会议室|会议厅',r'包厢|餐厅|饭店|宴会厅|餐桌|酒席',r'医院|急诊|病房|手术室|病床|诊室',
    r'教室|课堂|课桌|讲台',r'校园|操场|校门|教学楼',r'走廊|过道|长廊',r'机场|火车站|候车厅',r'法庭|审判庭',
    r'商场|超市|商店|店铺|货架',r'仓库|工地|工厂|车间',r'庭院|院子|花园',r'停车场|车库',
    r'码头|港口|渡口|船舱',r'酒店大堂|宾馆前台',r'天台|楼顶',r'电梯内|电梯间',r'墓地|陵园'))


_INTERIOR=re.compile(r'室内|屋内|房间内|病房|车厢内|车内|卧室|客厅|厨房|办公室|会议室|教室|'
                     r'(?:躺|卧|睡|闭眼).{0,12}(?:床|枕|被[褥子上面]|盖被)|(?:床上|床头|枕头).{0,10}(?:躺|卧|睡|闭眼)')
_LANDSCAPE=re.compile(r'山[脉峦谷林]|远山|群山|村[庄落]|田野|江面|湖面|海面|海岸|楼群|街道|城市|天际线|车流|高楼|公路')
_DISTANT=re.compile(r'窗外|户外|室外|外景|航拍|俯瞰|全景|远景|远眺|空镜')
_SCENERY=re.compile(r'夜[景幕色]|灯[火光]|霓虹|日[出落]|夕阳|晨曦|清晨|暮色|天光|晚霞|雪景')
_INSET=re.compile(r'屏幕|(?:电视|手机)(?:里|中|上|播放|显示|画面)|海报|画框|照片|壁画|倒影|投影|背景板|似乎|看不清|无法确认|疑似')
_VENUE=re.compile(r'发布会|记者会|会场|演播厅|礼堂|宴会厅|剧院|剧场|典礼现场|演讲台|舞台')
_OPEN_AIR=re.compile(r'野外|荒野|荒郊|户外|露天|室外|林间|山林|山谷|山坡|郊外|海滩|河滩|旷野|荒地|峡谷')
_CABIN=re.compile(r'车内|车厢|驾驶室|驾驶座|副驾')
_ROOM=re.compile(r'室内|屋内|房间里|办公室|会议室|卧室|客厅|病房|教室|大厅')


def _venue_exterior(before,after):
    return bool((_VENUE.search(before) or _ROOM.search(before)) and not _OPEN_AIR.search(before)
                and _OPEN_AIR.search(after) and not (_VENUE.search(after) or _ROOM.search(after))
                and not re.search(r'窗外|透过|看向|望向|(?:背景|身后).{0,5}'+r'(?:'+_OPEN_AIR.pattern+r')',after))


def _establishing_insert(before,after):
    """An exterior establishing view can punctuate a scene without moving the actors."""
    if not before or not after or _INSET.search(before+after):
        return False
    if (_venue_exterior(before,after) and (re.search(r'空镜|风景|全景|远景|航拍|山水|夜景|山谷|旷野|野外',after)
                                           or _LANDSCAPE.search(after) or _SCENERY.search(after))
            and not re.search(r'残骸|事故|翻车|坠|爆炸|伤|血|起火|火场|倒地|倒塌|奔跑|人|男子|女子',after)):
        return True
    if (not _INTERIOR.search(before) or _LANDSCAPE.search(before) or _INTERIOR.search(after)
            or re.search(r'背景|身后|特写|近景|脸|人物|男人|女人|[男女]子|男孩|女孩|老人|窗[边前旁]|望向|看向',after)):
        return False
    return bool(_DISTANT.search(after) and _LANDSCAPE.search(after) and
                (_SCENERY.search(after) or len(set(_LANDSCAPE.findall(after)))>=2))


def _setting_changed(before,after):
    """A cut plus a place_change label can be a shot/reverse shot in the same room."""
    if not before or not after or _INSET.search(before+after):
        return False
    if _establishing_insert(before,after):
        return True
    if _venue_exterior(before,after):
        return True
    # Both places are in the same observation during a dissolve. The origin
    # must agree with a real preceding view, and the destination must differ.
    split=re.split(r'(?:叠化|溶解|淡化|渐变|叠印|叠换)(?:切换)?(?:到|至|成|为|进入)',after,maxsplit=1)
    if len(split)==2:
        if re.search(r'未|没有|仿佛|即将|准备|窗外|车窗',after):
            return False
        origin,destination=split
        for start,end in ((_CABIN,_ROOM),(_ROOM,_CABIN)):
            if (start.search(before) and start.search(origin) and end.search(destination)
                    and not start.search(destination) and not end.search(origin)):
                return True
        if not any(p.search(before) and p.search(origin) for p in (*_SETTINGS,_ROOM,_VENUE)):
            return False
        after=destination
    if re.search(r'窗外|背景|身后',after) and re.search(r'特写|近景|侧脸|正脸|脸部|看向|望向',after):
        return False
    for a,b in ((r'室内|屋内',r'室外|户外|露天'),
                (r'白天|日间|阳光明媚|清晨|早晨|白昼|日出',r'夜晚|深夜|夜间|夜色|夜景|晚上|黑夜|夜幕')):
        if re.search(a,before) and re.search(b,after) or re.search(b,before) and re.search(a,after):
            return True
    left,right=({i for i,pattern in enumerate(_SETTINGS) if pattern.search(text)}
                for text in (before,after))
    return bool(left and right and left.isdisjoint(right))


def _gentle_handoff(spot,context,speech):
    """A reverse shot can exaggerate motion during a quiet offer and response."""
    if context.get('label') not in ('剪入镜头起点','实际剪点') or spot.get('evidence')=='impact':
        return False
    action=clean(spot.get('proof','')+spot.get('reason','')+context.get('seen',''))
    if not re.search(r'递[出给向过来上]|交给|接[过住下]|送[到上]|推[回开]|放[下到]|拿[走过]',action):
        return False
    # Use only speech actually aligned to this exchange. Script directions can
    # describe a much more violent take than the one used in the edit.
    at=spot['frame']
    before=[]
    after=[]
    for mark in speech:
        if (not at-4*FPS<=mark['frame']<=at+2*FPS or
                spot.get('source') and mark.get('source')!=spot['source']):
            continue
        words=''.join(clean(c) for c,_ in mark.get('char_frames',()))
        if words and words==clean(mark.get('words','')):
            (before if mark['frame']<=at else after).append(words)
    if not before or not after:
        return False
    offer=''.join(before[-2:])
    reply=after[0]
    if not (re.search(r'喝[点口杯些]|吃[点口些]|尝[一尝点]|先拿着|拿好|给[你您]|擦擦|披[上着]|穿上|收好',offer)
            and re.search(r'没事|不要紧|好多了|不用|不必|不想[吃喝]|谢谢|多谢|辛苦|我自己来|不客气',reply)):
        return False
    return not re.search(r'争抢|抢[过夺走回]|夺[走下回过]|撕扯|挣脱|挥[手臂]打|砸|打翻|摔碎|碰撞|击[中倒]|'
                         r'救命|救人|急救|抢救|救护车|快[跑走躲逃救送]|醒醒|住手|别碰|危险|小心|当心|有毒|'
                         r'别[喝吃]|不能[吃喝]|报警|昏倒|窒息|流血',action+offer+reply)


def _picture_issue(spot,context,speech=()):
    from sound_spotting import FOCUS_OBJECT,PROP_NAME,RELEASE_OR_REVERSAL,VISIBLE_IMPACT
    kind=spot['effect']
    proof=clean(spot.get('proof',''))
    change=context.get('visual_change') or {}
    # A physical detail can identify a real action. It cannot justify an
    # audible copy of the action. Require a *different* narrative change.
    target=re.split(r'右(?:图|画面)|后一帧',proof)[-1]
    seen=clean(context.get('seen',''))
    if kind in ('reaction_turn','inner_drop','clue_ding') and _PHYSICAL.search(target+seen):
        if not (_SHOCK.search(target) or _EMOTIONAL.search(target) or _CONSEQUENCE.search(target)
                or RELEASE_OR_REVERSAL.search(re.sub(r'推开.{0,2}门','',target))
                or _NEW_USE.search(target) or re.search(r'证据|物证|真相|暴露|揭晓|血迹|泪痕|武器',target)
                or kind=='clue_ding' and PROP_NAME.search(spot.get('quote','')) and FOCUS_OBJECT.search(target)
                and not _PHYSICAL.fullmatch(spot['quote'])):
            return '仅见日常动作、环境或道具自然声，没有独立的剧情变化'
    if kind in ('inner_drop','reaction_turn') and family_of(spot)=='drop':
        if any(-2<=m['frame']-spot['frame']<=8 for m in speech):
            return '心理轻响会和下一句开口挤在一起，保留完整字头'
        if (re.search(r'点头|握手|微笑|招手|挥手|颔首|摆手',target) and not
                re.search(r'僵住|变僵|收起|消失|骤变|止住|一怔|勉强|强颜|苦笑|释然|失落|泪|抽泣|哽咽|松了口气',target)
                and not (_SHOCK.search(target) or _EMOTIONAL.search(target+context.get('speaker','')))):
            return '日常回应、点头或微笑，未核实新的情绪变化'
        if spot.get('evidence')=='reaction':
            from sound_spotting import _NEW_FEELING,_STRONG_REACTION,VISIBLE_RESONANCE
            seen=context.get('seen','')
            if (re.search(r'抬头|转头|转身|抬眼|回头|转脸',seen) and
                    not any(p.search(seen) for p in (_EMOTIONAL,_SHOCK,_STRONG_REACTION,_NEW_FEELING,
                                                     VISIBLE_RESONANCE,RELEASE_OR_REVERSAL))):
                return '实帧只有视线或朝向变化，未证实情绪转折'
        if (re.search(r'闭眼|低头|垂眼|叹气|叹息|疲惫|无奈',proof)
                and not _EMOTIONAL.search(proof+context.get('heard','')+context.get('speaker',''))
                and not _SHOCK.search(proof)):
            return '仅低头、闭眼或叹气，缺乏新的情绪转折，保留原有气声'
    if kind=='clue_ding':
        if re.search(r'(?:付款|支付|扣款|转账|交易|验证)(?:失败|未成功|被拒)|余额不足|无法支付|未到账',proof):
            return '失败或拒付画面不使用表示发现或成功的明亮提示音'
        now,*later=re.split(r'随后|之后才|将要|接着|稍后',proof,maxsplit=1)
        if later and not FOCUS_OBJECT.search(now):
            return '描述中的交付或展示还未发生，当前画格只是持有或佩戴'
        name=clean(spot['quote'])
        if (re.search(r'[的了呢吗吧啊呀嘛]|我|你|他|她|已|刚|还|要|是|在这|看过',name)
                and not PROP_NAME.fullmatch(re.sub(r'^(?:我|你|他|她)的','',name))):
            return '引文是口头陈述，没有给出明确可见的道具名称'
    if kind=='clue_ding' and context.get('display_frame') is not None:
        spot.update(model_anchor_frame=spot['frame'],frame=context['display_frame'],
                    reclassified='同镜头内实际显示变化早于对白，已取局部画面改变的起点')
        return ''
    if change and change['mean']<6 and change['area']<.02:
        if kind in ('clue_ding','visual_transition','pressure_hit','reaction_turn'):
            return '相邻实帧变化很小，未确认新的可见动作'
        if kind=='inner_drop' and not (_EMOTIONAL.search(context.get('heard','')) or
                re.search(r'落泪|眼泪|泪水|哽咽|长叹|叹气|松了口气',proof)):
            return '没有测到新的表情变化，普通低头或闭眼不足以说明情绪转折'
    if kind=='visual_transition' and spot.get('evidence') in ('place_change','time_change'):
        if 'native_frame' in spot and type(spot['native_frame']) is not int:
            return '缺少实际剪点原生时码'
        if not _setting_changed(context.get('previous_view'),context.get('seen')):
            return '前后实帧没有共同证实地点或时间变化，切脸、景别变化不配扫风'
    elif kind=='visual_transition' and spot.get('evidence')=='motion_cut':
        seen=context.get('seen','')
        if not _MOTION.search(seen) or re.search(r'没有|并未|似乎|即将|准备|看不清',seen):
            return '实际剪点未观察到快速动作，普通反打不配扫风'
    elif kind=='visual_transition' and not spot.get('evidence'):
        if _scene_is_ambiguous(context.get('scene_change') or {}):
            return '场次同时包含原地点和其他地点，不能用场号代替实际转场'
        if not context.get('scene_change') and not _MOTION.search(proof):
            return '未核实新的时空或明确的动作接切'
    if kind=='reaction_turn' and family_of(spot) in IMPACTS:
        if not context.get('measured_activation') and not any(p.search(proof) for p in (_SHOCK,VISIBLE_IMPACT,RELEASE_OR_REVERSAL)):
            return '画面只有一般动作，没有足以使用重击的惊变或反制'
    if kind=='reaction_turn' and family_of(spot) in ('whoosh','whoosh_hit'):
        if _gentle_handoff(spot,context,speech):
            return '反打前后是日常递接和回应，镜头变化不足以证明剧烈动作'
        if not (_MOTION.search(proof) or RELEASE_OR_REVERSAL.search(proof)):
            return '只有普通转身、迈步或切脸，没有需要扫风的动作速度'
    if kind=='reaction_turn' and change and (spot.get('comparison') or spot.get('evidence')):
        # In a new cut, comparison frames have passed the visual checks but
        # do not carry the score-workspace's explicit "impact" label.
        if VISIBLE_IMPACT.search(proof) or RELEASE_OR_REVERSAL.search(proof):
            spot['action_change']=True
        elif _SHOCK.search(proof) and spot.get('strength',2)>=2:
            at=spot['frame']
            spoken=[(m['frame'],m['end']) for m in speech if type(m.get('end')) is int]
            if (any(b<=at for _,b in spoken) and any(a>at for a,_ in spoken) and
                    not any(a-2<=at<b+2 for a,b in spoken)):
                spot['reaction_in_gap']=True
    return ''


def _asking_for_person(heard,q):
    """A proposed surname may be only the middle of a roll-call question."""
    ask=re.fullmatch(r'(?:请问|我问你们?)?(?:(?:[你他她]们?|咱们|贵|我们)(?:公司|单位|家|集团|这边)?的?)?'
                     r'(?:副|代理|常务|执行)?(?P<who>[一-龥]{2,10}?)(?:人呢|呢|在哪[里儿]?|去哪[里儿]了|怎么没来|来了没有?|到了吗)',heard)
    if not ask or q not in heard:
        return False
    subject=ask['who']
    return bool(_RANK.fullmatch(subject) or HONORIFIC.fullmatch(subject) or
                any(_RANK.fullmatch(subject[:-n]) and not re.search(r'[是否被没了不才又]',subject[-n:])
                    for n in range(2,5)))


_DAILY_PLAN=re.compile(
    r'(?P<act>(?:回|返|来|去|到)(?:家里?|屋里?|房间|宿舍|酒店|学校|公司|办公室|楼上|楼下|去|来)(?:一趟)?|'
    r'下班|收工|出发|睡觉|休息|散步|见面|碰面|逛逛|约个?会|说[一两几]句话|(?:接|陪陪)[我你](?:一下)?|'
    r'(?:待|呆|留|住|坐|等|聊|玩|歇|睡|相处|陪陪?[你我他她]?)(?:上|个)?'
    r'(?:一?会儿?|一下|一阵子?|[一两二三四五六七八九十几半]+个?(?:天|晚|夜|周|月|钟头|小时|分钟)))'
    r'(?:好不好|行不行|好[吗么]|行吗|可以吗|[吧呗啦嘛呀啊哦呢吗])*$')
_ASK_GENTLY=re.compile(r'要不(?!是|然)|不如|能不能|可不可以|能否|可否|(?:我|咱)们?(?:只|还|也|真|就)?(?:想|希望)|'
                       r'(?:能|可以|愿意|方便).{1,12}吗$|好不好|行不行|好[吗么]|可以吗|行吗|[吧呗嘛][呀啊]?$')
_LAST_CHANCE=re.compile(r'只剩|最后|永别|来不及|时间不多|再也不|下辈子|入狱|出狱|坐牢|死刑|葬礼|遗言|临终')


def _daily_request(spot,context,heard,q):
    """Only the quoted plan itself is routine. A gentle delivery need not be."""
    if (spot.get('corroboration') or spot.get('direct_response') or spot.get('identity_correction')
            or context.get('name_response') or context.get('orientation_pair') or spot.get('action_change')):
        return False
    plan=_DAILY_PLAN.search(heard)
    at=heard.find(q)
    if not plan or at<0 or at>=plan.end('act') or at+len(q)<=plan.start('act'):
        return False
    recorded=''.join(clean(c) for c,_ in context.get('char_frames',()))
    if recorded and recorded!=clean(context.get('words','')):
        return False
    from sfx_story import _HOSTILE,_OUTBURST,_ASIDE_TONE,_PLAYFUL,_BOND_CHANGE,_PERSONAL_COST,_quoted_change
    from sound_spotting import POWER_ACTION,REVEAL_WORDS,KEY_INFORMATION
    tone=''.join(re.findall(r'[（(]([^）)]*)[）)]',context.get('speaker','')))
    nearby=heard[max(0,plan.start()-14):]
    if not (_ASK_GENTLY.search(nearby) or _PLAYFUL.search(tone) and re.search(r'早|晚|多|再|先|一起|一块',nearby)):
        return False
    # Asking someone to stay is not evidence that they agreed to do it.
    facts=re.sub(r'(?:能不能|可不可以|能否|要不要|不如|要不|想|希望)(?:[你我]们?)?(?:再|先)?留下来?', '',heard)
    return not (any(p.search(tone) for p in (_HOSTILE,_OUTBURST,_ASIDE_TONE,_EMOTIONAL))
                or any(p.search(facts) for p in (POWER_ACTION,REVEAL_WORDS,KEY_INFORMATION,_NEW_ACTION,_DECISION,
                                                _CHALLENGE_TURN,_CONSEQUENCE,_BOND_CHANGE,_PERSONAL_COST,_LAST_CHANCE))
                or _quoted_change(heard,q))


def _speech_issue(spot,context,speech=()):
    from sound_spotting import ENFORCED,KEY_INFORMATION,POWER_ACTION,REVEAL_WORDS

    kind=spot['effect']
    q=clean(spot['quote'])
    heard=clean(context.get('heard') or context.get('words') or q)
    words=clean(context.get('words') or q)
    if not spot.get('script_link') and kind=='pressure_hit':
        order=POWER_ACTION.search(words)
        if order and (_NEGATED_ORDER.search(words[:order.start()]) or
                      re.search(r'(?:谁(?:说|让|允许|同意|准|批准)|难道|怎么能|凭什么|会不会|能不能|是否|听说|可能|也许).{0,6}$',
                                words[:order.start()])):
            return '原话否定或猜测处置，没有当场施压'
    if spot.get('model_anchor_id'):
        words_timed=''.join(clean(word) for word,_ in context.get('char_frames',()))
        if not q or words_timed.count(q)!=1:
            return '画面提名的对白缺少唯一可核对的实际发声'
    if kind=='pressure_hit':
        if _CASUAL.search(context.get('speaker','')+spot.get('reason','')) and not ENFORCED.search(heard):
            return '玩笑口吻没有在场实施处置，不用施压重击'
        if (q.endswith('吗') and q not in clean(spot.get('proof','')) and
                not ENFORCED.search(heard) and not re.search(r'怒斥|呵斥|威胁|羞辱|当众|公开|下令|强迫',
                                                          context.get('speaker','')+spot.get('proof',''))):
            return '反问只有表情描述，缺少在场采取行动或公开施压的证据'
        return ''
    if kind in ('reaction_turn','inner_drop') and family_of(spot) in ('whoosh','whoosh_hit'):
        return '对白字音不能代替扫风所需的实际动作画格'
    if not q or re.fullmatch(r'[啊嗯呃哎哟呀哦欸唉噢这那你我他她是吗好]+',q):
        return '语气、应答或未说完整的字音不能独立承担戏点'
    # A title can be a verified correction. Neither quoted proof of the rank
    # nor a model calling it a surprise proves that anyone's status changed.
    role_change=_NEW_ROLE.search(heard.partition(q)[0][-14:]+q)
    if (kind in ('shock_line','key_line') and not (spot.get('identity_correction') or context.get('name_response')
            or role_change or any(p.search(heard) for p in (POWER_ACTION,REVEAL_WORDS,_DECISION,_CONSEQUENCE)))
            and _asking_for_person(heard,q)):
        return '只是按职务或姓名询问对方去向，没有发生身份确认或揭晓'
    # A short honorific can be spelled exactly like an unrelated word, such
    # as the verbs for starting or resuming work. Require a form of address.
    address=HONORIFIC.fullmatch(q) and (q==heard or re.search(r'是|这位|那位|[您你他她]叫|的$',heard.partition(q)[0]))
    if (kind in ('shock_line','key_line','reaction_turn') and (_RANK.search(q) or address)
            and not (spot.get('identity_correction') or context.get('name_response')
                     or role_change or REVEAL_WORDS.search(q) or _DECISION.search(q))):
        return '介绍职务或强调地位，没有实测的身份反转或当场任免'
    if isinstance(spot.get('identity_correction'),dict) and spot['identity_correction'].get('kind')=='recognition':
        return ''
    if spot.get('corroboration')=='emergency_dispatch' and spot.get('direct_response'):
        return ''
    if (kind=='shock_line' and not (context.get('name_response') or spot.get('identity_correction')) and
            (_EVALUATION.fullmatch(q) or (_REQUEST_DETAIL.search(heard) and
             not (REVEAL_WORDS.search(q) or _CONSEQUENCE.search(q) or _DECISION.search(q))))):
        return '评断能力或询问做法并未证实新事实，不把推测的后果提前作揭示'
    if _POLITE.fullmatch(words) or (_MUNDANE.search(words) and not any(
            p.search(heard) for p in (_CONSEQUENCE,POWER_ACTION,REVEAL_WORDS,_DECISION))):
        return '礼貌接话、普通去向或日常指引，未改变人物处境'
    explicit=any(p.search(heard) for p in (POWER_ACTION,REVEAL_WORDS,KEY_INFORMATION))
    if _CALL.fullmatch(q) and not (explicit or _NEW_ACTION.search(heard) or context.get('name_response')
                                    or role_change and (HONORIFIC.fullmatch(q) or _RANK.search(q))):
        return '称呼本身没有揭示新的身份或处置'
    if (_RESPONSE.fullmatch(q) or _RESPONSE.fullmatch(words) and not spot.get('script_link')) and not explicit:
        return '否认、追问或应答未增加新事实，留给原有表演'
    # A verified pair can change the meaning of an otherwise ordinary line.
    # It still has to land on a recorded word and pass the shared spacing rules.
    if spot.get('script_link'):
        link=spot['script_link']
        if (link.get('feeling_issue') and not spot.get('direct_response') and not explicit and not _NEW_ACTION.search(heard)
                and not _DECISION.search(heard) and not _CHALLENGE_TURN.search(heard)
                and not any(p.search(heard) for p in (_CONSEQUENCE,_EMOTIONAL,_SHOCK))):
            return '配对情绪与原话不符，缺乏独立的质问、决定、反击或处境变化'
        at=spot.get('model_anchor_frame',spot['frame'])
        if q not in heard or not any(frame==at for _,frame in context.get('char_frames',())):
            return '剧情音效没有可复核的实测字音'
        if spot.get('reaction_after') and not (
                at<spot['reaction_after']<=spot['frame']<spot['following_speech']-4 and
                spot['frame']-spot['reaction_after']<=5):
            return '反应空隙不足，保留原声'
        return ''
    if (kind=='inner_drop' and context.get('timed_characters') and re.search(r'哭|泪',q)
            and re.search(r'(?:没有|没|不曾|并未|假装|装作|别|不要).{0,3}(?:哭|流泪|落泪|掉眼泪)',words)):
        return '原话否定或劝止哭泣，不能直接推断为新的伤感落点'
    if kind=='inner_drop' and not _EMOTIONAL.search(context.get('speaker','')+heard):
        if context.get('feeling_frame') is None:
            return '所引对白没有足够的情绪转折依据'
        if any(-2<=m['frame']-spot['frame']<=8 and m.get('line')!=spot.get('line') for m in speech):
            return '情绪轻响与另一句开口相撞，保留原始字头'
    if kind not in ('key_line','shock_line','reaction_turn'):
        return ''
    if kind=='shock_line' and context.get('orientation_pair'):
        return ''
    if family_of(spot)=='hit' and _daily_request(spot,context,heard,q):
        return '只是在商量日常安排或请求陪伴，没有可核实的决定、关系变化或后果'
    if (kind=='shock_line' and q==words and len(q)<=4 and re.search(r'人名|姓名|名字|点名|称呼',spot.get('reason',''))
            and not (explicit or context.get('name_response') or _SHOCK.search(context.get('speaker','')))):
        return '单独报出姓名，未看到新的反应或身份揭示'
    if kind=='shock_line' and len(q)==1 and not explicit and not (
            re.search(r'被(?:人|别人|他|她|对方)'+re.escape(q),words) and
            re.search(r'当众|公开|揭穿|指控|曝光|质疑',spot.get('reason',''))):
        return '单个字没有独立揭示新事实'
    if _CASUAL.search(context.get('speaker','')+spot.get('reason','')) and not explicit:
        return '打趣或双关，没有实际生效的决定或反转'
    if not explicit and not _NEW_ACTION.search(heard) and not _DECISION.search(heard):
        if (kind=='key_line' and re.search(r'不能|不可|不得|需要|必须|总不能|没有办法|总要',words)
                and not _CONSEQUENCE.search(words) and not _CHALLENGE_TURN.search(words)
                and not re.search(r'你|我|他|她|请|立刻|马上|否则|现在|今天|当场|绝对|立即',words)):
            return '原句只陈述必要性，尚未揭晓实际决定或执行动作'
        if kind=='shock_line':
            if (re.search(r'小时候|从小|儿时|早年|年轻时|上学时',heard) and
                    re.search(r'还|后来|以前|曾经|当年|第一个',heard) and
                    not re.search(r'真相|骗|被迫|欺负|被打|失去|换了|原来|其实|没想到|居然|竟然',heard)):
                return '补充早年经历或履历，未颠覆此前说法'
            if re.search(r'(?:也?太|真|特别|好|这么|那么)(?:精致|漂亮|好看|好用|可爱|美|帅|棒|精美)(?:了|啊|呢|吧|呀|嘛)*$',heard):
                return '仅称赞外观或体验，物件名称没有独立的揭示，保留原有反应'
            if re.search(r'在.{1,6}(?:眼里|眼中|看来|心目中).{0,6}(?:像|是|当|算)',heard):
                return '主观感受或评价没有揭示新事实，留给对白的情绪'
            if re.search(r'(?:^|这|那|岂|还)不(?:就|正)?是.{2,9}(?:吗|嘛|么)$',heard):
                return '反问在评价已发生的事，没有新的处置或后果'
            if (claim:=re.fullmatch(r'是(.{3,12})的',q)) and re.search(
                    r'(?:(?:跟|关|与).{1,4}(?:没|无|什么)(?:关|事)|不关.{1,3}事|不是[我他她])',heard):
                for earlier in speech:
                    if (spot['frame']-20*FPS<=earlier['frame']<spot['frame'] and
                            earlier.get('end',spot['frame']+1)<=spot['frame']):
                        timed=''.join(clean(c) for c,_ in earlier.get('char_frames',()))
                        if claim.group(1) in timed:
                            return '推脱责任时再次引用已听清的说法，不重复强调'
        if words.endswith('吗') and re.search(r'要(?:不要|让|帮)|需要|是否|能不能|可以|方便',words):
            return '征求意见，尚未决定或执行'
        if re.fullmatch(r'(?:全|都|全部|全都|送)?给[你您他她][吧了啊]?',q):
            return '一般交付，没有改变后续的决定'
        if kind=='shock_line' and re.search(r'(都|很|真|挺|太)喜欢|送.{0,6}喜欢',heard):
            return '日常喜好或答谢，未见推翻已有认知的证据'
        if kind=='shock_line' and _EMOTIONAL.search(q) and not _SHOCK.search(context.get('speaker','')):
            return '一般的情绪表达没有实证的剧烈反转，保留说话语气'
        if kind=='shock_line' and q not in clean(spot.get('proof','')) and not (
                re.search(r'[万亿].{0,4}[元块]',q) and re.search(r'消费|欠款|付款|负债|损失|账单',heard)):
            return '没有逐字支持新事实的对白，表情描述不能替代对白证据'
        if _SERVICE.search(words):
            return '常规服务流程，未发生实质变故'
        if _ROUTINE.search(words) and not re.search(r'没钱|买单|欠|付款|记.{0,5}账|挂.{0,5}(?:账|名下|[你他她]的)',words):
            return '日常邀约或传话，不构成需要重音的承诺'
        if re.search(r'(?:你说什么|怎么回事|没告诉|难道|合着|凭什么|[又也]要).{0,16}[吗呢啊呀]$',heard):
            return '反问或揭晓前的铺垫，不抢先打点'
        if re.search(r'(?:刚才|之前|方才).{0,12}(?:帮|带|救|送|给|找).{0,8}(?:谢谢|感谢|道谢|还给|谢他)',heard):
            return '回顾刚才已见的动作，没有新的揭示'
        if (re.search(r'还(?:要|想|得|敢)',heard) and re.search(r'反问|追问|质问|惊讶|首次意识|刚得知',spot.get('reason',''))
                and not re.search(r'当场揭|揭穿|指控|证实',spot.get('reason',''))):
            return '复述已经发生的事，未给出新的动作后果'
        if re.search(r'^(?:明明|本来|这)?是你.{0,9}(?:说要|说好|提议|答应过)',words):
            return '争执中追溯先前的提议，未见实质后果'
        if re.search(r'(?:明明|本来|本身)就?是.{1,12}(?:怎么|还|为什么|哪|何必)',heard):
            return '用已知身份进行反问，未揭示新身份'
        if re.fullmatch(r'[0-9零〇一二三四五六七八九十两]{1,4}岁?',q) and re.search(
                r'(?:年纪|年仅|才|岁|生日|年龄)',heard) and not REVEAL_WORDS.search(heard):
            return '介绍年龄的数字没有独立的反转依据'
        if _REPORT.search(heard) and not re.search(r'损失|亏损|暴跌|造假|伪造|偷|挪用|隐瞒',heard):
            return '例行情况汇报，未出现例外事实或局势突变'
        if _UNCERTAIN.search(heard) and not re.search(r'原来|其实|没想到|竟然',heard):
            return '猜测、误认的转述或尚未发生的预判'
        if re.search(r'(?:你就|难道|为什么|凭什么|是不是).{0,18}[吗呢啊呀]$|为什么还|凭什么还',heard):
            return '反问没有改变事实或局势'
        if re.search(r'几[万亿].{0,6}吧$',words) and not re.search(r'下单|成交|签[了下约订]|支付|转账',heard):
            return '尚未确认的预估价格，不能代替实际成交结果'
        # A short first-person severance can itself be the decision. Do not
        # elevate an unconfirmed question or pretend breakup in a light scene.
        if (kind=='key_line' and q in ('分手','绝交')
                and re.fullmatch(r'(?:我们|咱们|咱俩)(?:还是|就|正式)?'+q+r'[吧了]?',heard)
                and re.search(r'决绝|坚决|郑重|严肃|坚定|果断|痛苦|绝望',context.get('speaker',''))
                and q in ''.join(clean(c) for c,_ in context.get('char_frames',()))):
            return ''
        if kind=='key_line' and spot.get('corroboration')!='spoken_exclusion' and len(q)<=3 and not re.search(
                r'要|得|会|去|有|到|走|给|别|停止|交|还|换|救|拿|签|查|[0-9]',heard):
            return '简短评价缺少能核实的决定、警告或新信息'
    return ''


def operative_span(q,kind,heard):
    """Offset and exact spoken text, independent of ASR subtitle boundaries."""
    from sound_spotting import (DEAL_VALUE,FIRM_DECISION,KEY_INFORMATION,MONEY_AMOUNT,
                                POWER_ACTION,REVEAL_WORDS,SETTLED_DEAL)
    passive=re.match(r'被(?:人|他|她|别人|对方)(.+?)[了吧吗呢呀]*$',q)
    if passive:
        return passive.start(1),passive.group(1)
    if len(q)<3:
        return None
    patterns=(MONEY_AMOUNT,REVEAL_WORDS,_CONSEQUENCE,FIRM_DECISION,POWER_ACTION)
    if kind=='pressure_hit':
        notice=_NOTICE.search(q)
        if notice and (action:=_REPLACEMENT.search(q,notice.end())):
            return action.start(),action.group()
        patterns=(POWER_ACTION,)
    elif kind=='key_line':
        patterns=(FIRM_DECISION,*patterns,KEY_INFORMATION)
    elif kind=='shock_line' and SETTLED_DEAL.search(q) and (verb:=re.search(r'签[了下订]|生效|取消|作废|违约',q)):
        if not DEAL_VALUE.search(q) and not re.search(r'不|没|并非|尚未',q[:verb.start()]):
            return verb.start(),verb[0]
    if SETTLED_DEAL.search(heard):
        patterns=(DEAL_VALUE,*patterns)
    for pattern in patterns:
        match=pattern.search(q)
        if match and q.find(match[0])==q.rfind(match[0]):
            # An explicit denial is heard at the negative, not at the
            # subsequent word which would mean the opposite in isolation.
            negative=re.search(r'(?:不是|并非|没有|从未|不再|绝不|未曾|不会|不肯|不愿|未|没|不)$',q[:match.start()])
            offset=negative.start() if negative else match.start()
            return offset,q[offset:match.end()]
    if q==heard and (predicate:=re.search(r'(?:竟然是|原来是|就是|是)([^的]{2,5})$',q)):
        if not re.search(r'不$|并非$',q[:predicate.start()]):
            return predicate.start(1),predicate.group(1)
    return None


def _focus(spot,context):
    """Keep the chosen quote. Move only to a verified onset inside that quote."""
    if spot.get('script_link') or spot['effect'] not in ('shock_line','key_line','pressure_hit'):
        return
    q=clean(spot['quote'])
    if spot['effect']=='pressure_hit' and _NOTICE.search(q) and _REPLACEMENT.search(q):
        # A stated intention to replace a counterparty has not yet taken effect.
        spot['strength']=spot['priority']=min(2,spot.get('strength',2))
    focus=operative_span(q,spot['effect'],clean(context.get('words','')))
    if not focus:
        return
    chars=context.get('timed_characters')
    if not chars:
        chars=[(ch,at,None) for word,at in context.get('char_frames',()) for ch in clean(word)]
    timed=''.join(c for c,_,_ in chars)
    if not q or timed.find(q)<0 or timed.find(q)!=timed.rfind(q):
        return
    offset,word=focus
    _,at,native=chars[timed.index(q)+offset]
    if at>spot['frame'] and (spot.get('native_frame') is None or type(native) is int):
        spot.update(model_anchor_frame=spot['frame'],frame=at,focus_word=word)
        if native is not None:
            spot['native_frame']=native


def _enforced_action(spot):
    """A present order or action changes the situation beyond merely stating an intention."""
    if spot['effect']!='pressure_hit' or spot.get('kind')!='speech':
        return False
    from sound_spotting import ENFORCED,INSULT,POWER_ACTION,VISIBLE_IMPACT

    q=clean(spot.get('quote',''))
    proof=clean(spot.get('proof',''))
    if (not q or q not in proof and q not in clean(spot.get('words','')) or
            INSULT.search(q) or not POWER_ACTION.search(q)):
        return False
    conditional=_UNCERTAIN.search(proof) or re.search(r'如果|一旦|(?:你再|否则|再敢).{0,12}就',proof)
    return bool(not conditional and (VISIBLE_IMPACT.search(proof) or ENFORCED.search(proof)))


def _turn(spot):
    """A grounded change of situation, independent of volume and occurrence order."""
    link=spot.get('script_link') or {}
    return bool(spot.get('evidence')=='impact' or spot.get('action_change') or spot.get('identity_correction') or
                spot.get('total_observation') or spot.get('award_response') or spot.get('direct_response') or
                link.get('relation')=='payoff' and link.get('feeling') in ('反转','反击','揭露','决裂') or
                spot['effect']=='key_line' and _DECISION.search(spot.get('quote','')))


def _importance(spot):
    """Prefer a new fact or a real action to its conversational echo."""
    rank={'clue_ding':7,'pressure_hit':7,'entrance':7,'shock_line':7,'key_line':6,
          'reaction_turn':4,'visual_transition':3,'inner_drop':3}.get(spot['effect'],3)
    if spot.get('final_disclosure'):
        rank=10
    elif spot.get('turn_cue') or _enforced_action(spot):
        rank=10
    elif _turn(spot):
        rank=9
    elif spot.get('reaction_in_gap'):
        rank=6
    elif spot.get('kind')=='speech' and _RESPONSE.fullmatch(clean(spot.get('words',''))):
        rank=3
    if spot.get('kind')=='picture' and _SHOCK.search(spot.get('proof','')):
        rank+=1
    # A later, louder proposal is not a better first sight of the same prop.
    priority=2 if spot['effect']=='clue_ding' else spot.get('strength',2)
    return rank,priority,-spot['frame']


def placement_order(spot):
    """For independent props, reserve a scarce sound for the more telling use."""
    rank,_,at=_importance(spot)
    if (spot.get('script_link') or {}).get('relation')=='setup' and not _turn(spot):
        rank-=1
    return rank,spot.get('strength',2),at


def worth_retrying(spot):
    """Only retry a supported change. A quiet setup is allowed to remain quiet."""
    return bool(spot.get('turn_cue') or _turn(spot) or
                _importance(spot)[0]>=6 and spot.get('strength',2)>=2 and
                (spot.get('script_link') or {}).get('relation')!='setup')


def _same_prop(a,b):
    names=[clean(item.get('quote','')) for item in (a,b)]
    if not all(names):
        return False
    small,big=sorted(names,key=len)
    if small not in big:
        return False
    earlier,later=sorted((a,b),key=lambda row:row['frame'])
    old=set(_NEW_USE.findall(earlier.get('proof','')))
    return not set(_NEW_USE.findall(later.get('proof','')))-old


def _same_change(a,b):
    dt=abs(a['frame']-b['frame'])
    if a.get('disclosure_id') and a['disclosure_id']==b.get('disclosure_id'):
        return '同一次揭晓的条件、金额与听者反应只强调一次'
    if not dt or a.get('id') and a['id']==b.get('id'):
        return '同一画格或同一对白锚点只强调一次'
    if a.get('beat') and a['beat']==b.get('beat'):
        return '同一戏点已由更明确的落点承担'
    same_scene=not (a.get('scene') and b.get('scene') and a['scene']!=b['scene'])
    if same_scene and a['effect']==b['effect']=='clue_ding' and (
            dt<20*FPS or a.get('scene') and a.get('scene')==b.get('scene')) and _same_prop(a,b):
        return '同一道具重现，未见用途改变'
    if same_scene and dt<=8*FPS:
        if {a['effect'],b['effect']}=={'shock_line','clue_ding'}:
            clue,line=(a,b) if a['effect']=='clue_ding' else (b,a)
            if (re.search(r'账单|清单|明细|欠条|账目|余额|金额|欠款|小票|收据',clue.get('proof','')) and
                    re.search(r'[万亿千百零一二三四五六七八九十0-9]+[元块]',line.get('quote',''))):
                return '金额已由原话或对应凭据揭示，避免同一信息二次打点'
        q=clean(a.get('quote',''))
        proof=clean(a.get('proof',''))
        # The same short citation can name two different acts. Require a
        # distinct verified change as well as different supporting evidence.
        different=(_turn(a)!=_turn(b) or a.get('evidence')==b.get('evidence')=='impact') and a.get('line')!=b.get('line') and (
            proof and b.get('proof') and proof!=clean(b['proof']))
        if (q and q==clean(b.get('quote','')) and not different or proof and proof==clean(b.get('proof',''))):
            return '同一引文或同一画面变化已被强调'
        if (a['effect']==b['effect']=='pressure_hit' and a.get('actor') and a.get('actor')==b.get('actor')
                and abs(a.get('line',0)-b.get('line',0))<=1):
            from sound_spotting import INSULT
            if INSULT.search(proof) and INSULT.search(b.get('proof','')):
                return '同一人物连续羞辱，保留一次'
    if same_scene and dt<=5*FPS and 'reaction_turn' in (a['effect'],b['effect']):
        first,second=sorted((a,b),key=lambda row:row['frame'])
        if ((first.get('kind')!=second.get('kind') or second['effect']=='reaction_turn')
                and not _turn(second) and not _NEW_ACTION.search(second.get('quote',''))):
            return '对白与随后反应属于同一次变化'
    return ''


def _duplicate(a,b):
    if same:=_same_change(a,b):
        return same
    dt=abs(a['frame']-b['frame'])
    if {family_of(a),family_of(b)}<=IMPACTS and dt<4*FPS:
        return '相邻重音过密，换音色仍是连续重击'
    if dt<FPS:
        return '相邻起音之间没有足够的听觉间隙'
    return ''


def _intervening_guess(spot,grounded):
    """A private guess is not a second revelation between a setup and its reply."""
    if (spot['effect']!='shock_line' or spot.get('kind')!='speech' or
            not re.search(r'(?:OS|内心|心声|心理活动)',spot.get('actor',''),re.I)):
        return
    for reply in grounded:
        arc=reply.get('script_link') or {}
        if (arc.get('relation')=='payoff' and arc.get('feeling') in ('反转','反击','揭露') and
                arc.get('episode')==arc.get('other_episode') and spot.get('scene')==reply.get('scene') and
                arc.get('other_line',0)<spot.get('line',0)<arc.get('line',0) and
                0<reply['frame']-spot['frame']<=6*FPS):
            return reply


def _visible_turn(prop,grounded):
    """A newly visible prop can deliver a nearby spoken reversal on its own."""
    if (prop.get('kind')!='picture' or prop['effect']!='clue_ding' or not prop.get('source')
            or not prop.get('comparison') or not prop.get('line')):
        return
    name=clean(prop.get('quote',''))
    if len(name)<2 or name not in clean(prop.get('proof','')):
        return
    for line in grounded:
        link=line.get('script_link') or {}
        if (line.get('kind')!='speech' or link.get('relation')!='payoff' or link.get('feeling')!='反转' or
                line.get('line')!=prop['line'] or line.get('source')!=prop['source'] or
                abs(line['frame']-prop['frame'])>=FPS):
            continue
        word=clean(line.get('focus_word') or line.get('quote',''))
        if any(name[i:i+2] in word for i in range(len(name)-1)):
            return dict(id=line['id'],frame=line['frame'],word=word)


def distinct_events(chosen,rejected=None,*,speech=(),scene_cuts=None,evidence_only=False,standby=None,dialogue_pass=None):
    def reject(item,reason,other=None):
        if rejected is not None:
            record=dict(id=item.get('id'),fx=item['effect'],family=family_of(item),q=item.get('quote',''),
                        proof=item.get('proof',''),frame=item['frame'],reason=reason)
            if other:
                record.update(kept_id=other.get('id'),kept_frame=other['frame'])
            rejected.append(record)

    grounded=[]
    anticipations={}
    for raw in chosen:
        spot=dict(raw)
        context=spot.pop('_support',None)
        if context is not None:
            if spot['kind']=='speech':
                issue=_speech_issue(spot,context,speech)
                if not issue:
                    _focus(spot,context)
                    if context.get('later_decision'):
                        anticipations[id(spot)]=context['later_decision']
            else:
                issue=_picture_issue(spot,context,speech)
                # Decide once on picture evidence, before any audio ranking,
                # duplicate or spacing veto. Repeated nominations share a cut.
                if (scene_cuts is not None and spot['effect']=='visual_transition'
                        and spot.get('evidence') in ('place_change','time_change')
                        and type(spot.get('frame')) is int):
                    at=spot['frame']
                    scene_cuts[at]=scene_cuts.get(at,False) or not issue
                    if not issue and not evidence_only:
                        seen=context.get('seen','')
                        if _establishing_insert(context.get('previous_view'),seen) and not _MOTION.search(seen):
                            issue='已核实外景空镜，画面平静，保留换场依据并省去扫风'
                        elif any(-2<=m['frame']-at<=8 for m in speech):
                            issue='已核实换场，扫风会遮挡紧接的对白字头'
            if issue:
                reject(spot,issue)
                continue
        grounded.append(spot)
    if evidence_only:
        return []
    # All model and story candidates have passed their own checks. Resolve
    # spoken endings before spacing, so neither a reserve nor the mix can
    # reinstate the onset of a number or a second point for the same reveal.
    if dialogue_pass is not None:
        dialogue_pass(grounded)
    for spot in grounded:
        if turn:=_visible_turn(spot,grounded):
            spot['turn_cue']=turn
    accepted=[]
    decisions={s['id']:s for s in grounded if s.get('corroboration')=='measured_resolve'}
    for spot in sorted(grounded,key=_importance,reverse=True):
        if decision:=decisions.get(anticipations.get(id(spot))):
            reject(spot,'提名理由借用了后句才说出的决定，短答与反问合在同段，保留真正表态',decision)
            continue
        payoff=_intervening_guess(spot,grounded)
        if payoff:
            reject(spot,'内心猜测即将被现场回应推翻，把重音留给实际揭晓',payoff)
            continue
        for other in accepted:
            reason=_duplicate(spot,other)
            if reason:
                # A spacing veto depends on the *actual* placement. A failed
                # evidence check, repeated fact or guess is never a reserve.
                if (standby is not None and worth_retrying(spot) and not any(
                        _same_change(spot,s) and not (s.get('turn_cue') and s['turn_cue']['id']==spot.get('id'))
                        for s in (*accepted,*standby))):
                    standby.append(dict(spot,blocked_by=dict(id=other.get('id'),frame=other['frame'],
                                                             reason=reason)))
                else:
                    reject(spot,reason,other)
                break
        else:
            accepted.append(spot)
    return sorted(accepted,key=lambda row:row['frame'])
