"""Quiet diegetic layers for independent scoring. All frames are relative, at 25 fps."""
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess

import numpy as np

from audio_mix_preview import (FPS, SAMPLES_PER_FRAME, effect_mix_window, effect_peak,
                               matching_waveform, original_effect_pcm, safe_accent_gain)
from local_evidence import file_state
from native.state import check_cancel
from original_effect import reference, selected_preview
from sfx_spacing import protected_ranges, protected_window, recording_id


# Observations decide whether an event exists. Asset labels are only consulted afterwards.
# Entry: name, asset, incompatible asset, minimum usable frames, typical release, peak, rms.
_RULES = {
    'rain': ('雨声', r'雨声|下雨|[大暴细阵小中]雨|^雨\d*($|[ (])|\brain\b',
             r'雷|鸟|人声|脚步|音乐|雨伞|雨刷|thunder|bird', 40, 110, -17, -33),
    'birds': ('鸟声', r'鸟鸣|鸟叫|鸟啼|森林鸟|百鸟|鸟声|\bbirds?\b',
              r'雨|夜|乌鸦|翅膀|创意|人群|人声|脚步|车站|rain|night|voice|crowd|train', 40, 95, -17, -34),
    'crowd': ('人群议论', r'人群.{0,5}(?:嘈杂|交谈|议论)|(?:多人|聚会)议论|crowd.{0,8}(?:murmur|walla)',
              r'欢呼|掌声|叫喊|惨叫|怒吼|鼓掌|拍手|cheer', 22, 65, -23, -36),
    'applause': ('掌声', r'掌声|鼓掌|applause', r'体育场|球场|嘘声|雷鸣|stadium|booing', 15, 49, -12, -28),
    'heartbeat': ('心跳', r'心跳|heart\s?beat', r'仪|监护|胎儿|医疗|心电|停止|死亡|呼吸|monitor', 16, 59, -16, -30),
    'thunder': ('雷声', r'打雷|雷声|雷鸣|^雷\d*($|[ (])|\bthunder\b',
                r'掌声|雨|鸟鸣|音乐|applause|rain', 10, 63, -14, -28),
    'brake': ('急刹', r'急刹|汽车.*刹车|brak(?:e|ing)|tire.{0,4}screech',
              r'车祸|碰撞|失灵|摩托|卡带|撞车|撞击|crash|collision', 8, 37, -14, -26),
    'steps': ('脚步', r'脚步|footsteps?', r'军队|多人|跺脚|奔跑|跑步|马蹄|沙子|鸟|水中|雪地|楼梯|医院|推轮椅|病床|城市氛围|running|crowd|ambience|snow',
              8, 29, -15, -31),
    'luggage': ('拉箱', r'(?:行李箱|拉杆箱|旅行箱).{0,5}(?:轮|拖行|拉动|滚动)|(?:拖行|拖动|拉动)(?:行李箱|拉杆箱|旅行箱)|(?:suitcase|luggage).{0,8}(?:wheels?|roll)',
                r'跌|砸|摔|掉落|拉链|跑步|脚步|开箱', 8, 30, -18, -34),
    'door_open': ('开门', r'开(?:木|房|屋|卧室)?门|门.{0,3}打开|door[ _-]*open',
                  r'关|踹|砸|撞|摔|跑|咣|冰箱|开灯|车|电梯|城堡|机关|恐怖|金属|风铃|钥匙|刷卡|铁门|推拉门|轮椅|car|close|slam', 6, 31, -16, -32),
    'door_close': ('关门', r'关(?:木|房|屋|卧室)?门|门关上|door[ _-]*clos',
                   r'开|踹|砸|撞|摔|跑|咣|冰箱|车|电梯|机关|恐怖|金属|风铃|铁门|推拉门|鼓|drum|car|open|slam|rusty|ambience|airplane|aircraft|garage', 5, 23, -16, -32),
    'door_knock': ('敲门', r'敲门|door[ _-]*knock', r'踹|撞|砸|急促|用力|门铃|车门|玻璃门', 5, 26, -16, -32),
    'dish_pass': ('餐具交接', r'(?:递|传|接)(?:过|住)?(?:碗|盘子|碟子)|碗碟轻碰|瓷器轻碰',
                  r'摔|砸|破|碎|掉|敲|丢|打翻', 4, 14, -21, -36),
    'dish_place': ('放餐具', r'放(?:下)?(?:碗|盘子|碟子)|(?:碗|盘子|碟子)(?:落桌|放下)|bowl[ _-]*(?:set|put)',
                   r'摔|砸|破|碎|掉|敲|丢|打翻|重重', 4, 17, -18, -34),
    'dish_contact': ('餐具轻碰', r'(?:碗|盘|碟|瓷器|餐具).{0,5}(?:轻碰|相碰|碰撞|磕碰)|(?:ceramic|dishes|plate).{0,6}clink',
                     r'摔|砸|破|碎|掉|敲|丢|打翻|重重|金属|锅|喧闹|crash|break', 4, 14, -21, -36),
    'toast': ('碰杯', r'碰杯|glasses[ _-]*clink', r'摔|碎|砸|掉|欢呼|笑声', 4, 15, -18, -34),
    'fabric': ('布料翻动', r'布料摩擦声|衣物摩擦声|衣服抖动|布料.{0,6}展开|cloth[ _-]*rustl',
               r'挣扎|撕|打斗|脚步|甩袖|风中|跳|闪躲|摔倒|点穴|hard|whoosh', 6, 20, -20, -35),
    'chair': ('拖椅', r'拉椅子|椅子(?:拖动|拉开)|chair[ _-]*drag', r'摔|倒地|砸|坐下|撞', 6, 22, -18, -34),
    'drawer': ('拉抽屉', r'拉(?:开)?抽屉|抽屉滑动|drawer[ _-]*slide', r'砸|撞|掉|摔', 6, 22, -18, -34),
    'page': ('翻页', r'翻书声|翻页声|纸张翻动|paper[ _-]*flip', r'撕|风吹|过渡|转场', 4, 15, -20, -36),
    'pour': ('倒水', r'倒水声|倒茶声|pour[ _-]*water', r'水箱|泼|水桶|马桶|水池|洗澡|瀑布|古风', 8, 30, -20, -35),
}
_BEDS = {'rain', 'birds', 'crowd'}
_BAD_VIEW = re.compile(r'无法确认|看不清|不确定|似乎|疑似|可能|仿佛|好像|并未|未见|没有|未在|不再|并没|并无|未出现|听说|提到|说起|写着|字幕显示|台词|要求|准备|即将|将要|打算|如果')
_WET = re.compile(r'雨中|冒雨|淋雨|雨幕|雨线|雨丝|下着雨|下雨|雨(?:水|滴|点).{0,6}(?:落|打|淋|飘|洒|飞溅)|[大小暴细骤]雨|雨夜|雨势|电闪雷鸣')
_INDOOR = re.compile(r'室内|房间|屋内|厅内|车内|卧室|办公室|窗外|窗内|病房|餐厅|室中|画中|照片|屏幕中|墙上')
_STORM_END = re.compile(r'雨停|雨后|雨过|雨已停|不下雨|无雨|晴天|艳阳')
_NIGHT = re.compile(r'夜晚|夜色|夜景|深夜|黑夜|夜间|黄昏|傍晚|昏暗|夜幕|路灯|暮色|月光|夜里|夜空')
_NATURE = re.compile(r'树林|树木|绿树|绿植|草地|草坪|山林|丛林|森林|花园|园林|公园|林间|枝头|树枝|树下|山谷|郊外|村庄|庭院|院子|树丛|林荫')
_DAY = re.compile(r'日光|阳光|晴朗|晴天|白天|清晨|早晨|午后|蓝天|白昼|日间|晨光|日外|明亮户外|户外明亮|户外.{0,6}绿树|室外.{0,6}绿树')
_CROWD = re.compile(r'人群|众人|多人|宾客|来宾|围观者|观众|台下|周围的人|路人|几人|大家')
_OUTDOOR = re.compile(r'室外|户外|露天|外景|野外|郊外|林间|街头|路边|街道|广场|公园|河畔|湖畔|庭院|山路|操场|林荫')
_NO_BIRDS = re.compile(r'雨|雷电|下雪|雪地|暴风|夜间|天黑|黑暗|屋里|教室|室内|大厅|礼堂|会场内|车厢|屏幕|大屏|电视|投影|海报|布景|绿幕|盆栽|显示器|监控画面')
_NEW_SCENE = re.compile(r'时间跳转|地点变化|换场|转场|切入回忆|闪回|多年后|次日|另一个场景|切换至另一')


_NO_ACTION = re.compile(
    r'字幕|台词|传言|提及|表示|说(?!话)|自述|想象|回忆起|喊话|提醒|旁白|听到|听见|声响|的声音|有声|照片|海报|屏幕|电视|投影|画中|镜中画面|定格|静帧|静止'
    r'|一幅|图案|图画|壁画|的画(?:[，。；]|$)|是否|很难|严禁|不可以|不准|不许|已经|早已|一直敞开|后的景象'
    r'|好似|似在|疑为|像是|看似|或许|想要|正要|试图|欲|将会|差点|还没|并不|不曾|尚未|未能|拒绝|禁止|不要|不能|别再|不敢|停止|停下|停住|原地不动'
    r'|写有|显示着|似要|看不出|正想|未(?:走|行走|开|拉|推|关|敲|移动|动|见|迈|递|放|翻)|[没不别](?:有|再|要)?(?:走|行走|开门|拉|推|关门|敲|移动|动|迈|递|放|翻|碰|倒水)|走向不明')
_DOOR_OTHER = re.compile(r'车门|车厢|电梯|冰箱|柜门|抽屉门|橱门|玻璃门|铁门|卷帘门|自动门|推拉门|踹门|砸门|摔门|撞门|踢开|猛地|重重')
_PERSON = r'(?:女子|男子|男人|女人|妇女|人|夫妇|男女|母女|父子|女孩|男孩|老人|孩子|男生|女生|年轻女性|背影|他|她|大家|二者|行者|旅客|行客|乘客|顾客|医生|护士|学生|警察)'
_DOOR = r'(?:一扇|一道)?(?:木|房|屋|卧室|办公室|客厅|大|正|后|侧|前)?门(?!铃|口|把手|锁|牌|卡|外|内|楼)'
_BOWL = r'(?:一只|一个|一副)?(?:白瓷|瓷|汤|饭|茶|小|大)?(?:碗|碟子|盘子|餐盘|瓷盘|瓷碟)'
_DISH_PAIR = re.compile(
    r'(?:碗|碟|盘)(?:子|沿|边|口|底)?(?:轻轻|轻|相互|互相)?(?:碰|磕|撞)(?:了|着|上|到)?(?:旁边的|另一只|另一侧的)?'+_BOWL+
    r'|(?:碗碟|餐具|瓷器|两只(?:碗|盘子|碟子)|'+_BOWL+r'(?:与|和)'+_BOWL+r')(?:轻轻|轻)?(?:相碰|碰在一起|互碰|相撞)')
_CASE = r'(?:行李箱|拉杆箱|旅行箱|皮箱)'
_STOP_MOTION = re.compile(r'停住|停下|停止|站定|站立|静止|坐下|原地不动|放下行李|停在')


def _action_text(text):
    """Only positive, present-tense observations can introduce on-screen foley."""
    if _NO_ACTION.search(text) or _BAD_VIEW.search(text):
        return ''
    return text


def _actions(view):
    if not view:
        return
    if not _DOOR_OTHER.search(view):
        if re.search(r'(?:敲(?:了敲|响|打)?|叩(?:响)?)' + _DOOR, view):
            yield 'door_knock'
        elif re.search(r'(?:推开|拉开|打开|开启|开了|转身开|伸手开)' + _DOOR +
                       r'|' + _PERSON + r'(?:正在|慢慢|轻轻)?开门(?:$|[进出，。；])' +
                       r'|推门(?:进入|而入|进来|出去)|门(?:被|正|慢慢|缓缓|逐渐|突然)+(?:推开|拉开|打开|开启)', view):
            yield 'door_open'
        elif re.search(r'(?:关上|合上|掩上|带上|关了|伸手关|转身关)' + _DOOR +
                       r'|' + _PERSON + r'(?:正在|慢慢|轻轻)?关门(?:$|[进出，。；])' +
                       r'|门(?:被|正|慢慢|缓缓|逐渐|突然)+(?:关上|合上|关闭)', view):
            yield 'door_close'
    if not re.search(r'打碎|摔|扔|砸|掉落|打翻|碎裂', view):
        if _DISH_PAIR.search(view) and not re.search(r'未碰|没碰|未相碰|并未|差点|险些|快要|将要|猛烈|用力|重重', view):
            yield 'dish_contact'
        elif re.search(r'(?:放下|搁下|摆下)' + _BOWL + '|' + _BOWL + r'(?:轻轻)?(?:搁|放|摆)(?:在|到|上|下)(?:了)?(?:餐桌|桌|台|案|茶几)', view):
            yield 'dish_place'
        elif re.search(r'(?:双手|伸手|两手|手中|一只手).{0,4}(?:接过|接住|接)' + _BOWL +
                       r'|(?:递给|递出|递过|交给|传递).{0,4}' + _BOWL + r'.{0,12}(?:接住|接过|接到手)', view):
            yield 'dish_pass'
        if re.search(r'碰杯|(?:酒杯|杯子|玻璃杯).{0,4}(?:相碰|碰在一起)', view):
            yield 'toast'
    if re.search(r'(?:拉|拖)(?:着|动|起)?(?:一只|一个)?(?:[黑白红蓝灰黄棕银粉绿色深浅]{1,3})?' + _CASE +
                 r'|' + _CASE + r'.{0,4}(?:轮子滚动|拖行|拉动)', view) and not re.search(r'拉链|拉杆伸|拉手|提起|提着|停在|放在|拉开', view):
        if re.search(r'行走|同行|前行|向.{0,7}走|走近|走过|走出|走进|拖行|滚动|移动|拉动|走向', view):
            yield 'luggage'
    if re.search(r'(?:展开|抖开|掀开|掀起|甩开|抖动|铺开)(?:了|一床|一件|手中的)?(?:[白红蓝黄色黑灰深浅]{1,3})?(?:被子|薄被|棉被|床单|毯子|毛毯|外套|布料|衣服|大衣|窗帘)', view):
        yield 'fabric'
    if re.search(r'(?:拖动|拉开|拉出|挪动|推开)(?:了一把|一把|了)?(?:木|靠背)?(?:椅子|凳子|座椅)', view):
        yield 'chair'
    if re.search(r'(?:拉开|抽出|拉出)(?:了|桌子下的)?抽屉', view):
        yield 'drawer'
    if re.search(r'翻(?:动|开|过|了)?(?:一页|书页|书本|纸页|文件|页)|书页(?:被)?翻动', view):
        yield 'page'
    if re.search(r'(?:往|向|对着).{0,6}(?:杯|碗).{0,4}(?:倒|注入)(?:水|茶)|(?:水|茶).{0,3}(?:倒入|注入|流入).{0,3}(?:杯|碗)', view):
        yield 'pour'
    walking = re.search(r'迈(?:开|出|着|步)|踏出|走上前|快步走|缓步走|踱步|一步步|脚步向|朝.{1,5}走来|(?:鞋|脚|双腿).{0,5}(?:走动|行走|落地|迈向|迈进)|(?:继续|正|向前|并肩|向镜头|转身).{0,4}(?:行走|走近|走来|走向|往前走)|加快步子|走向.{1,8}(?:门|室|屋|车|楼)', view)
    motion = re.search(_PERSON + r'[^，。；]{0,12}(?:行走|迈步|步行(?!街|道|区)|走进|走入|走出|走过|走近|走来|走到|走向|走上|走下|走去|走远|并肩前行|继续前行|(?:向|沿|往|朝)[^，。；]{1,8}走(?:$|[，。；]))', view)
    departing = re.search(_PERSON + r'.{0,6}(?:背向镜头|转身)，(?:朝|向|往)[^，]{1,8}走', view)
    if (walking or motion or departing) and not re.search(r'轮椅|骑车|开车|驾车|奔跑|跑步|飞行|走向不明|赤脚|光脚|脚步声|原地踏步|站着不动|行走的照片|被扶走|被抬走', view):
        yield 'steps'


def _visible(text):
    """Observe visible causes, excluding quotations, titles and inferred off-screen sounds."""
    text = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"|《[^》]*》', '', text)
    clauses = [s for s in re.split(r'[。；;，,！!？?\n]', text) if not _BAD_VIEW.search(s)]
    view = '，'.join(clauses)
    wet = _WET.search(view) and not _STORM_END.search(text)
    if wet:
        yield 'rain'
    if re.search(r'电闪雷鸣|雷电划过|闪电.{0,5}(?:划|照|劈|闪)|(?:天空|窗外|夜空|云层).{0,6}闪电', view):
        yield 'thunder'
    if (not _blocked('birds', text) and
            (_NATURE.search(view) and _DAY.search(view) or re.search(r'(?:鸟儿|飞鸟|麻雀|小鸟).{0,6}(?:枝|树|飞|鸣)', view))):
        yield 'birds'
    if _CROWD.search(view) and re.search(r'窃窃私语|交头接耳|低声议论|议论纷纷|互相交谈|纷纷议论|小声议论|围在一起议论', view):
        yield 'crowd'
    if re.search(r'(?:正在|纷纷|开始|带头|热烈|不断|一齐|双手|齐声|集体|众人|宾客|观众|台下|大家|人群|多人|学生们)(?:地|一起)?(?:鼓掌|拍手)|鼓起掌|拍手叫好|双手反复拍合', view):
        yield 'applause'
    if (re.search(r'(?:捂|按|攥|抓|抚|紧扣).{0,5}(?:胸口|心口|胸前|额头|太阳穴)|胸口.{0,4}起伏|身体.{0,3}(?:踉跄|颤抖|摇晃|僵住)|双手.{0,4}(?:抱头|捂头|抱住头|按住头部)', view)
            and re.search(r'惊|恐|紧张|慌|喘|急促|剧烈|痛苦|痛楚|大口呼吸|瞪大|不安', view)):
        yield 'heartbeat'
    if re.search(r'(?:汽车|轿车|车辆|车子|车轮|车身|卡车|越野车).{0,12}(?:急刹|紧急制动|骤停|猛然停|突然刹停|紧急刹车)|猛踩.{0,3}刹车', view):
        yield 'brake'
    yield from _actions(_action_text(text))


def _door_change(before, after):
    """An open door alone is not evidence of an opening sound."""
    if not _action_text(before) or not _action_text(after) or _DOOR_OTHER.search(before + after):
        return None
    if re.search(r'[“「"《]', before + after):
        return None
    closed = r'门(?:紧闭|闭合|关着|关上了)|门缝|门半掩|门虚掩'
    opened = r'门(?:开着|敞开|大开|打开了|开了|开(?:[，。；]|$))'
    if re.search(closed, before) and re.search(opened, after) and not re.search(opened, before):
        return 'door_open'
    if re.search(opened, before) and re.search(closed, after) and '门缝' not in after and not re.search(closed, before):
        return 'door_close'
    return None


def _blocked(kind, text):
    if kind == 'rain':
        return _STORM_END.search(text) or _INDOOR.search(text) and not _WET.search(text)
    if kind == 'birds':
        return _NO_BIRDS.search(text) or _WET.search(text) or _NIGHT.search(text) or _INDOOR.search(text)
    if kind == 'crowd':
        return re.search(r'人群散|安静下来|鸦雀无声|独自一人|鼓掌', text)
    return False


def _applause_gesture(text, at, cues, left):
    """A heard call for applause can disambiguate a visible collective hand movement."""
    if _BAD_VIEW.search(text) or re.search('不要|不用|别|不必|停止|结束|不鼓掌', text):
        return None
    explicit = re.search(r'(?:席上|坐席|坐着|起身|正在|继续|观众|台下|男子|女子|学生)(?:微笑|笑着)?(?:鼓掌|拍手)', text)
    if not explicit and not (_CROWD.search(text) and re.search(
            r'双手.{0,4}(?:胸前|拍合|抬起|举起)|抬起双手|举起双手|拍掌', text)):
        return None
    # A host may introduce a guest between asking for applause and the audience cut.
    # Longer introductions require an explicit visible clap, not raised hands alone.
    window = (15 if explicit else 6) * FPS
    for cue in cues:
        if cue.get('evidence') not in ('asr', 'caption_and_asr'):
            continue
        words = cue.get('timed_characters') or ()
        heard = ''.join(w[0] for w in words if left <= w[1] <= at and at - w[1] < window)
        if re.search(r'(?:掌声(?:欢迎|有请|送给)|请大家鼓掌)', heard) and not re.search(r'不要|不用|别|不必', heard):
            return cue.get('line')
    return None


def _daylit_canopy(rgb):
    """Look for broad, finely textured overhead foliage with sunlight between leaves."""
    rgb = np.asarray(rgb, dtype=np.float32)
    light = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    # Portrait crops can have vertical or horizontal letterboxing.
    rows, cols = light.max(axis=1) > 8, light.max(axis=0) > 8
    if rows.sum() < 48 or cols.sum() < 48:
        return False
    rgb, light = rgb[rows][:, cols], light[rows][:, cols]
    if np.median(light) < 56 or np.percentile(light, 95) < 148:
        return False
    top = len(light) // 3
    r, g, b = rgb[:top].transpose(2, 0, 1)
    luma = light[:top]
    leaves = (g >= r + 3) & (g >= b + 12) & (g > 26)
    if leaves.mean() < .24 or sum(p.mean() >= .16 for p in np.array_split(leaves, 4, axis=1)) < 3:
        return False
    detail = np.abs(np.diff(luma, axis=0))[:, 1:] + np.abs(np.diff(luma, axis=1))[1:]
    dappled = leaves[1:, 1:] & (detail > 25)
    highlights = (luma > 160) & (np.abs(r - b) < 35)
    return bool(dappled.mean() > .10 and highlights.mean() > .018)


def _cached_canopy(job, clip, at):
    """Read only an existing sound_spotting PNG. Never fall back to source decoding."""
    from local_evidence import asset_identity, cache_path
    from PIL import Image
    from score_evidence import picture_time

    clip = clip.get('clip', clip)
    if not clip.get('score_picture'):
        return None
    try:
        _, local = picture_time(clip, at)
        usec = math.floor(local * 1_000_000)
        moment = f'{usec//1_000_000}.{usec%1_000_000:06}'
        key = [asset_identity(clip['path']), asset_identity(job['ffmpeg']), moment]
        path = cache_path(job, 'sound-frame-v1', key, '.png')
        with Image.open(path) as image:
            if image.size == (144, 216) and image.mode == 'RGB' and _daylit_canopy(image):
                return path
    except (KeyError, OSError, ValueError, ZeroDivisionError):
        pass
    return None


def _canopies(job, picture, views, shots, cuts):
    if not (job and job.get('evidence_cache') and job.get('ffmpeg') and picture):
        return {}
    if not (Path(job['evidence_cache']).parent / 'sound-frame-v1').is_dir():
        return {}
    found = {}
    edges = sorted(shots | cuts | {f for f, s in views if _blocked('birds', s)})
    for left, right in zip(edges, edges[1:]):
        seen = [(at, text) for at, text in views if left <= at < right]
        if not seen or any(_blocked('birds', text) for _, text in seen):
            continue
        setting = next((text for _, text in seen if _OUTDOOR.search(text) and not _BAD_VIEW.search(text)), None)
        if not setting:
            continue
        # A cut from the establishing view to a close-up in the same outdoor scene
        # needn't re-show the tree. Do not bridge an unobserved shot or a scene cut.
        previous = next((event for event in found.values() if event['scene_end'] == left), None)
        if previous and left not in cuts:
            overlap = set(_OUTDOOR.findall(setting)) & set(_OUTDOOR.findall(previous['outdoor_view']))
            if overlap - {'户外', '室外', '露天', '外景', '野外'} or re.search(r'同一|仍在|同场', setting):
                previous['scene_end'] = right
                continue
        if len(seen) < 2:
            continue
        clip = next((p for p in picture if p['start_frame'] <= left < p['end_frame']), None)
        if clip is None:
            continue
        support = {}
        for at, _ in seen:
            evidence = _cached_canopy(job, clip, at)
            if evidence:
                support.setdefault(evidence, at)
        if len(support) >= 2:
            anchors = sorted(set(support.values()))
            if len(anchors) >= 2:
                found[anchors[0]] = dict(canopy_frames=anchors, outdoor_view=setting, scene_end=right)
    return found


def _events(spots, picture, frames, cues=(), *, job=None):
    cuts = {0, frames, *spots.get('verified_scene_cuts', ())}
    shots = {0, frames}
    intervals = []
    for clip in picture:
        a, b = clip['start_frame'], clip['end_frame']
        intervals.append((a, b))
        shots.update((a, b, *clip.get('source_shot_frames', ())))
        if clip.get('scene_change'):
            cuts.add(a)
        cuts.update(clip.get('scene_cut_frames', ()))
        cuts.update(clip.get('time_cut_frames', ()))
    views = sorted({(r['frame'], r['text']) for r in spots.get('picture_observations', ())
                    if type(r.get('frame')) is int and 0 <= r['frame'] < frames
                    and isinstance(r.get('text'), str)
                    and (not intervals or any(a <= r['frame'] < b for a, b in intervals))})
    cuts.update(f for f, s in views if _NEW_SCENE.search(s))
    canopies = _canopies(job, picture, views, shots, cuts)
    groups, recent = [], {}
    boundaries = sorted(shots | cuts)
    for index, (at, text) in enumerate(views):
        kinds = list(_visible(text))
        corroboration = None
        if index and '门' in text and not any(k.startswith('door_') for k in kinds):
            prev, note = views[index - 1]
            if 0 < at - prev <= FPS and not any(prev < b <= at for b in boundaries):
                corroboration = _door_change(note, text)
                if corroboration:
                    kinds.append(corroboration)
        if at in canopies and 'birds' not in kinds:
            kinds.append('birds')
        invitation = None if 'applause' in kinds else _applause_gesture(text, at, cues, max(n for n in cuts if n <= at))
        if invitation is not None:
            kinds.append('applause')
        for kind in kinds:
            prior = recent.get(kind)
            canopy = canopies.get(at) if kind == 'birds' else None
            stop = canopy['scene_end'] if canopy else at + _RULES[kind][4]
            # Adjacent samples of one walk may be two seconds apart. Join only
            # within the same shot, never past a stop or a missing segment.
            continuing = (kind in ('steps', 'luggage') and prior and at < prior['limit']
                          and at - prior['last'] <= 2 * FPS)
            if prior and (continuing or prior['start'] <= at < prior['end']):
                prior['last'] = max(prior['last'], at)
                if canopy:
                    prior.setdefault('canopy_frames', []).extend(canopy['canopy_frames'])
                    prior['outdoor_view'] = canopy['outdoor_view']
                    prior['last'] = prior['canopy_frames'][-1]
                prior['end'] = min(prior['limit'], max(prior['end'], stop))
                continue
            bed = kind in _BEDS
            # A hard change of location ends the bed. A reverse shot does not.
            left = max(n for n in shots | cuts if n <= at)
            limit = min(n for n in (cuts if bed else shots | cuts) if n > at)
            if kind in ('steps', 'luggage'):
                limit = min([limit] + [f for f, s in views if at < f < limit and _STOP_MOTION.search(s)])
            start = max(left, at - FPS) if bed else at
            if bed:
                limit = min([limit] + [f for f, s in views if at < f < limit and _blocked(kind, s)])
                start = max([start] + [f + 1 for f, s in views if start <= f < at and _blocked(kind, s)])
            event = dict(type=kind, start=start, end=min(limit, stop),
                         frame=at, last=at, limit=limit, evidence=text)
            if kind == corroboration:
                event.update(previous_frame=prev, previous_evidence=note)
            if canopy:
                event.update(canopy_frames=canopy['canopy_frames'], outdoor_view=canopy['outdoor_view'],
                             last=canopy['canopy_frames'][-1])
            if kind == 'applause' and invitation is not None:
                event['invitation_line'] = invitation
            groups.append(event)
            recent[kind] = event
    return groups


def _candidates(job, kind):
    _, pattern, exclude, *_ = _RULES[kind]
    if job.get('sfx_file'):
        rows = [dict(path=job['sfx_file'])]
    else:
        rows = job.get('sfx_candidates') or ()
        if job.get('_sfx_index'):
            from sound_library import catalog_family
            rows = [*rows, *catalog_family(job['_sfx_index'], pattern)]
    found = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get('path'):
            continue
        p = Path(row['path'])
        # Directory names group many unrelated sounds. Never classify by a parent folder.
        if re.search(exclude, p.stem, re.I) or not re.search(pattern, p.stem, re.I):
            continue
        if re.search(r'歌曲|配乐|背景音乐|伴奏|对白|台词|解说|voiceover|music|bgm', p.stem, re.I):
            continue
        found.setdefault(p, row)
    history = job.get('_batch_sfx_history') or ()
    used = {os.path.normcase(str(row['library_source'])) for row in history
            if row.get('status') == 'added' and row.get('library_source')}
    hashes = {(row.get('library_provenance') or {}).get('sha256') for row in history
              if row.get('status') == 'added'} - {None, ''}
    # Prefer a generic recording over a very specific shoe, floor or weather intensity.
    def rank(p):
        special = re.search('木板|高跟|靴|碎石|打斗|暴雨|大雨|沙漠|激烈', p.stem)
        reused = os.path.normcase(str(p)) in used or found[p].get('sha256') in hashes
        return bool(special), reused, len(p.stem), p.suffix.lower() != '.wav', str(p)
    return [found[p] for p in sorted(found, key=rank)]


def _interval(row):
    lo = round(row['record_start_s'] * FPS)
    length = row.get('record_length_frames')
    if length is None:
        length = round((row['source_out_s'] - row['source_in_s']) * FPS)
    return lo, lo + length


def _window(event, protected, effects, frames, lanes):
    kind, at = event['type'], event['frame']
    low, high = protected_window(protected, at, frames, kind)
    start, end = max(low, event['start']), min(high, event['end'])
    beds = kind in _BEDS
    occupied = []
    for row in effects:
        lo, hi = _interval(row)
        if row.get('event_type') == kind or re.search(_RULES[kind][1], Path(row.get('path', '')).stem, re.I):
            if lo < end + FPS and start < hi + FPS:
                return None, '附近已有同类声音'
        if lo < end and start < hi:
            other_bed = row.get('event_type') in _BEDS
            if beds == other_bed:
                return None, '已有同时段的环境声' if beds else '已有同时段的动作或强调音'
            occupied.append((lo, hi))
    # Each new interval must fit a whole lane, including when a second effect begins later.
    if lanes < 1 or any(sum(a <= f < b for a, b in occupied) >= lanes for f in
                        [start, *(lo for lo, hi in occupied if lo > start)]):
        return None, '现有音效占满可用音轨'
    if not start <= at < end or end - start < _RULES[kind][3]:
        return None, '保留原声、尾帧或场景边界前可用时长不足'
    return (start, end), ''


def _speech(cues, start, end):
    for cue in cues:
        a = cue.get('speech_start_frame', round(cue.get('start_s', 0) * FPS))
        b = cue.get('speech_end_frame', round(cue.get('end_s', 0) * FPS))
        if a < end + 2 and b > start - 2:
            yield a, b


def _select(job, asset, kind, start, end, at):
    path = Path(asset['path']).resolve(strict=True)
    state = file_state(path)
    # Limit the decoded prefix. Don't loop a short sample, stretch it, or extrapolate its tail.
    raw = original_effect_pcm(job, path, seconds=min(32, math.ceil((end - start) / FPS) + 1))
    blocks = len(raw) // SAMPLES_PER_FRAME
    peak = np.max(np.abs(raw[:blocks * SAMPLES_PER_FRAME]).reshape(blocks, -1), axis=1)
    active = np.flatnonzero(peak > max(.001, .025 * peak.max()))
    if not len(active):
        raise ValueError('素材静音')
    first = int(active[0])
    if first == 1:
        # Preserve a single quiet head frame rather than relying on a one-tick trim.
        first = 0
    length = min(end - start, int(active[-1]) + 1 - first, blocks - first - 1)
    if length < max(_RULES[kind][3], at - start + 1):
        raise ValueError('原件有效长度不足')
    bed = kind in _BEDS
    if bed and np.count_nonzero(peak[first:first + length] > .001) < .32 * length:
        raise ValueError('素材缺少连续环境声')
    fades = dict(fade_in=min(12, length // 5) if bed else 1,
                 fade_out=min(18 if bed else 7, length // 4))
    choice = dict(first=start, stop=start + length, library_first=first / FPS, state=state,
                  recording_id=recording_id(raw), native_fades=fades,
                  measured=dict(audible_frames=[0, length], source_frames=[first, first + length]))
    spec = reference(path, choice)
    digest = spec['sfx_source_version']['sha256']
    registry = (job.get('_virtual_audio') or {}).get('sfx')
    if (asset.get('sha256') and digest != asset['sha256'] or registry is not None
            and digest != registry.get(os.path.normcase(str(path)), (None,))[0]):
        raise ValueError('本机原件与已登记的素材库校验值不一致')
    return spec, selected_preview(raw, choice)


def _mix(job, kind, pcm, start, dialogue, tracks, speech):
    end = start + len(pcm) // SAMPLES_PER_FRAME
    peak = effect_peak(pcm)
    rms = 10 * math.log10(max(1e-12, float(np.mean(pcm ** 2))))
    _, _, _, _, _, target, average = _RULES[kind]
    nominal = min(12., target - peak, average - rms) - (3 if speech else 0)
    base = effect_mix_window(job, dialogue, start, end)
    if kind not in _BEDS and dialogue and not any(a - 3 <= start < b + 3 for a, b in speech):
        # A strong sync transient in a speech gap may already carry this physical action.
        onset = base[:min(5, len(pcm) // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME]
        if np.max(np.abs(onset)) > .25 and np.mean(onset ** 2) > .0016:
            return None, '同期声已有清晰动作起音'
    if tracks:
        base += effect_mix_window(job, tracks, start, end)
    match = matching_waveform(base[::6].mean(axis=1), pcm[::6].mean(axis=1), 0)
    if match and match['matched']:
        return None, '原声或混音已包含同一录音'
    # Check the same editable clip gain against both channels. Windows overlap so filter
    # endpoints never carry the entire decision for a long rain or birdsong bed.
    frames = len(pcm) // SAMPLES_PER_FRAME
    gain = nominal
    for offset in range(0, frames, 3 * FPS):
        block = slice(max(0, offset - 1) * SAMPLES_PER_FRAME, (offset + 3 * FPS + 1) * SAMPLES_PER_FRAME)
        if np.abs(pcm[block]).max() > .0001:
            gain = min(gain, safe_accent_gain(base[block], pcm[block], nominal_db=nominal))
    if gain < nominal - 9 or rms + gain < -53:
        return None, '保留对白和总线余量后声音过弱'
    return dict(gain_db=gain, sfx_peak_dbfs=round(peak + gain, 2), layer_rms_dbfs=round(rms + gain, 2)), ''


def render_layers(job, work, lines, cues, frames, report, *, dialogue, tracks, picture=(), rows=()):
    """Return original media specs and receipts without writing files or making model calls."""
    if not job.get('_score_workspace'):
        return [], []
    spots = report.get('editorial_sound_spots') or {}
    protected = protected_ranges(job, frames)
    existing = list(job.get('_sfx_existing_effects') or ())
    protected.extend(_interval(row) for row in existing)
    effects = [row for row in tracks if row.get('role') == 'sfx' or row.get('sfx_reference')]
    lanes = min(2, job.get('_sfx_lane_count', 2))
    result, receipts, shortlist = [], [], {}
    for event in _events(spots, picture, frames, cues, job=job):
        check_cancel(job, work)
        kind, at = event['type'], event['frame']
        name = _RULES[kind][0]
        receipt = dict(kind='ambience' if kind in _BEDS else 'foley', type=kind, status='skipped',
                       record_frame=at, evidence_frame=at, evidence=event['evidence'],
                       evidence_type='picture_observation', evidence_end_frame=event['last'])
        receipts.append(receipt)
        if 'previous_frame' in event:
            receipt.update(evidence_type='picture_state_change', previous_frame=event['previous_frame'],
                           previous_evidence=event['previous_evidence'])
        if event.get('canopy_frames'):
            receipt.update(evidence_type='outdoor_and_cached_canopy', canopy_frames=event['canopy_frames'],
                           outdoor_view=event['outdoor_view'])
        if 'invitation_line' in event:
            receipt.update(evidence_type='picture_and_asr', invitation_line=event['invitation_line'])
        window, reason = _window(event, protected, [*effects, *result], frames, lanes)
        if not window:
            receipt['reason'] = reason
            continue
        start, end = window
        speech = list(_speech(cues, start, end))
        if kind not in _BEDS and any(abs(a - at) <= 2 or abs(b - at) <= 2 for a, b in speech):
            receipt['reason'] = '保护对白的起音和尾字'
            continue
        try:
            if kind not in shortlist:
                shortlist[kind] = _candidates(job, kind)
            candidates = shortlist[kind]
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            receipt['reason'] = f'无法读取音效素材库，{exc}'
            continue
        rejected = []
        for asset in candidates[:5]:
            check_cancel(job, work)
            try:
                spec, pcm = _select(job, asset, kind, start, end, at)
                if any(row.get('recording_id') == spec['recording_id'] or row.get('path') == spec['path']
                       for row in (*existing, *effects, *result) if abs(_interval(row)[0] - start) < FPS * 15):
                    raise ValueError('邻近已用同一录音')
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                rejected.append(dict(filename=Path(asset['path']).name, reason=str(exc)[:130]))
                continue
            try:
                level, reason = _mix(job, kind, pcm, start, dialogue, [*tracks, *result], speech)
            except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                receipt['reason'] = f'无法核实同期声与混音余量，{exc}'[:170]
                break
            if level is None:
                receipt.update(reason=reason, status='source_retained' if '已有' in reason or '同一录音' in reason else 'skipped')
                break
            spec.update(level, display_name=f"{name} · {Path(spec['path']).stem}", event_type=kind,
                        sfx_editorial=False, scene_layer=True)
            result.append(spec)
            receipt.update(level, status='added', record_frame=start, end_frame=_interval(spec)[1],
                           display_name=spec['display_name'], library_source=spec['library_source'],
                           library_seconds=[spec['source_in_s'], spec['source_out_s']],
                           native_fades=spec['native_fades'],
                           reason='户外画面与多帧树冠纹理、光照支持轻鸟声' if event.get('canopy_frames')
                           else f'实帧支持{name}，按同期声和现有混音留出余量')
            break
        if rejected:
            receipt['rejected'] = rejected
        receipt.setdefault('reason', '候选原件未通过核验' if candidates else '本机可用音效中没有匹配的原件')
    return result, receipts
