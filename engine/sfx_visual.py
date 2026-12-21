"""Locate real changes in the edited picture and check the adjacent observations."""
import re
import subprocess

_STAGED=re.compile(r'图案|照片中|屏幕[中内上]|电视[里上]|海报|画中|模型|玩具|演习|表演|模拟|即将|准备|将要|'
                   r'尚未|还没|并未|没有|并无|没能|想象|似乎|疑似|看不清|继续|依然|仍在|一直|保持')
_CRASH=re.compile(r'撞(?:上|到|击|倒|翻|毁|飞|断|碎|护栏|墙|树)|相撞|碰撞|侧翻|翻车|翻滚坠落')
_VEHICLE=re.compile(r'汽车|轿车|客车|卡车|摩托|货车|车辆|大巴|机车|小车|越野车|赛车|救护车|车身|车头')
_VEHICLE_BEFORE=re.compile(r'车内|驾驶|方向盘|行驶|疾驰|刹车|开车|迎面驶来|行车|高速驶')
_DISTRESS=re.compile(r'泪光|含泪|流泪|眼泪|泪水|眼眶.{0,4}(?:红|湿|泪)|落泪|瞳孔骤缩|猛然怔住')
_CLENCH=re.compile(r'握[紧拳]|攥(?:紧|拳)|指[节尖].{0,3}(?:泛白|发白|收紧)|双手颤抖|捂住嘴|掩面|咬紧牙|跌坐')
_REVEAL=re.compile(r'照片|相片|合影|相框|遗像|遗书|诊断|病历|鉴定|检查结果|化验单|遗嘱|判决|通知书|结婚证|离婚证|欠条')


def visible_collision(previous,now,proof=None):
    """A newly seen collision can carry a design accent. Ignore an existing wreck."""
    if not previous or not now or _STAGED.search(previous+now) or _CRASH.search(previous):
        return False
    if not _VEHICLE_BEFORE.search(previous) or not _VEHICLE.search(now) or not _CRASH.search(now):
        return False
    if re.search(r'残骸|事后|痕迹|事故现场|已经|早已|停在|停放|停靠|倒在|遗留|示意|画着',now):
        return False
    return proof is None or bool(_CRASH.search(proof) and not _STAGED.search(proof))


def visible_distress(before,now,later):
    """Point at the first distressed reaction, corroborated by a later gesture."""
    if not before or not now or not later or _STAGED.search(before+now+later):
        return False
    return bool(_REVEAL.search(before) and re.search(r'特写|近景|展示|露出|看清|打开',before)
                and not _DISTRESS.search(before) and _DISTRESS.search(now) and _CLENCH.search(later)
                and not re.search(r'喜悦|微笑|欢笑|喜极|开心|破涕|笑容|高兴|庆祝|欢呼',now+later))


def across_shots(mark):
    """Changes between camera angles are not measurements of an actor's motion."""
    if mark.get('kind')!='picture':
        return False
    if mark.get('cut') or mark.get('label') in ('剪入镜头起点','实际剪点','场次转换'):
        return True
    image=mark.get('image') or {}
    at=mark['frame']
    earlier=mark.get('earlier',at)
    return (earlier<image.get('start_frame',earlier)
            or any(earlier<t<=at for t in image.get('source_shot_frames',())))


_EMITTERS=(re.compile(r'拳|手掌|掌心|手心|指尖|手臂|前臂|腕部|护腕'),
           re.compile(r'武器|兵器|枪口|剑|刀|刃|法杖|弓箭|弩|炮口'),
           re.compile(r'护甲|装甲|铠甲|战甲|机甲|胸甲|盔甲|护盾|法阵|能量核心'))
_LIGHT=re.compile(r'电弧|电流|雷光|闪电|电光|火花|能量[波束场]|冲击波|光束|光柱|光芒|发光|[红橙黄绿青蓝紫金银白]光')
_GROW=re.compile(r'增强|变强|变亮|爆发|骤亮|升起|迸发|扩散|涌出|爆闪|迸射|亮起|激活')
_FADE=re.compile(r'变弱|减弱|稍减|消散|消退|渐弱|收束|暗下|熄灭|消失|变暗')
_SURFACE_LIGHT=re.compile(r'灯光|路灯|阳光|日光|反光|反射|倒影|玻璃|镜头光晕|屏幕|投影|广告|焊接|电焊|打磨|'
                          r'烟花|闪光灯|天空|天气|背景闪|舞台|车灯|故障|字幕|似乎|可能|仿佛|看不清|不确定')


def activation_evidence(before,now,after='',proof=''):
    """Two views identify the same emitter. A nominated effect or a third view must agree."""
    if (not before or not now or not _LIGHT.search(now) or _FADE.search(now)
            or _STAGED.search(now+proof) or _SURFACE_LIGHT.search(before+now+proof)):
        return False
    if proof and not _LIGHT.search(proof):
        return False
    if not any(t.search(before) and t.search(now) and (not proof or t.search(proof)) for t in _EMITTERS):
        return False
    if not _LIGHT.search(before) and proof:
        return True
    return bool(_GROW.search(now) and _LIGHT.search(after) and _FADE.search(after)
                and not _SURFACE_LIGHT.search(after) and any(t.search(now) and t.search(after) for t in _EMITTERS))


def _light_onset(frames,observed):
    """Find an expanding local highlight, relative to a stable same-shot baseline."""
    import numpy as np
    if len(frames)<7 or observed<2 or observed>=len(frames):
        return
    light=frames.mean(axis=-1,dtype=np.float32)
    delta=light-light[:2].mean(axis=0)
    exposure=np.median(delta,axis=(1,2))
    delta-=exposure[:,None,None]
    bright=(light>=175)&(delta>=65)
    core=(light>=195)&(delta>=95)
    area=bright.mean(axis=(1,2))
    focus=core.mean(axis=(1,2))
    if max(area[:2])>.0015 or np.abs(np.diff(light[:2],axis=0)).mean()>20:
        return
    for i in range(2,min(len(light)-4,observed+1)):
        if (not .003<=area[i]<.12 or focus[i]<.0007 or abs(exposure[i])>14
                or min(area[i:i+3])<.003 or (bright[i]&bright[i+1]).mean()<.001):
            continue
        end=min(i+13,len(light))
        # An isolated reflection or global flash cannot qualify. The local
        # light has to grow around a persistent bright region over time.
        if ((area[i:end]>=max(.018,area[i]*1.8))&(focus[i:end]>=.004)).sum()<2:
            continue
        if ((np.abs(np.diff(light[:i+3],axis=0))>50).mean(axis=(1,2))>.45).any():
            return
        return dict(offset=i,initial_area=round(float(area[i]),4),peak_area=round(float(max(area[i:end])),4),
                    measured_frames=len(light))


def activation_onset(job,previous,view):
    """A changed camera angle is never the baseline for the light measurement."""
    import numpy as np
    from fractions import Fraction
    from score_evidence import picture_time
    block=view['image']
    first,at=previous['frame'],view['frame']
    if (not job.get('ffmpeg') or previous['image'] is not block or view['cut'] or not 3<=at-first<=25
            or not block['start_frame']<=first<at<block['end_frame']
            or any(first<t<=at for t in block.get('source_shot_frames',()))):
        return
    end=min([block['end_frame'],at+9]+[t for t in block.get('source_shot_frames',()) if t>at])
    clip=block.get('clip',block)
    try:
        rate=Fraction(clip['score_picture']['source_rate'])
        stamps=[picture_time(clip,f) for f in range(first,end)]
        if (not 0<rate<=120 or stamps[0][0]!=previous['native_frame'] or stamps[at-first][0]!=view['native_frame']):
            return
        base=stamps[0][1]
        indices=[round((time-base)*rate) for _,time in stamps]
        if max(indices)>160 or min(indices)<0:
            return
        # Seek just before the first frame to avoid rounding it away.
        data=subprocess.check_output([job['ffmpeg'],'-nostdin','-v','error','-threads','1',
            '-ss',f'{max(0,float(base)-.15/float(rate)):.7f}','-i',clip['path'],'-an','-map','0:v:0',
            '-filter_threads','1','-threads','1','-vf','scale=96:144,format=rgb24','-vsync','0',
            '-frames:v',str(1+max(indices)),'-f','rawvideo','pipe:1'],stderr=subprocess.DEVNULL,timeout=8)
        images=np.frombuffer(data,np.uint8).reshape(-1,144,96,3)
        if len(images)!=1+max(indices):
            return
        signal=_light_onset(images[indices],at-first)
        if signal:
            n=signal['offset']
            return dict(signal,frame=first+n,native_frame=stamps[n][0],source_seconds=float(stamps[n][1]))
    except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError,subprocess.SubprocessError):
        return


def _movement(frames):
    """Veto a static reverse angle. Do not infer a person or a prop from pixels."""
    import numpy as np
    if len(frames)<4:
        return None
    gray=frames.astype('int16')
    delta=gray[1:]-gray[0]
    # Remove global luminance changes. Demand a visible moving region on
    # successive frames, not a cut-sized jump or a few lip movements.
    delta=np.abs(delta-np.median(delta,axis=(1,2),keepdims=True))
    areas=(delta>=40).mean(axis=(1,2))
    jumps=(np.abs(np.diff(gray,axis=0))>=40).mean(axis=(1,2))
    sustained=(areas>=.02)&(areas<.55)
    motion=bool((sustained[:-1]&sustained[1:]).any() and (jumps>=.005).sum()>=2
                and not (jumps>=.45).any())
    return dict(frames=len(gray),area=round(float(areas.max()),4),motion=motion)


def incoming_motion(job,mark):
    """Read a short prefix only for an already proposed movement across a cut."""
    shot=mark.get('image') or {}
    if not job.get('ffmpeg') or 'end_frame' not in shot:
        return None
    at=mark['frame']
    end=min([shot['end_frame'],at+6]+[t for t in shot.get('source_shot_frames',()) if t>at])
    if end-at<4:
        return None
    clip=shot.get('clip',shot)
    try:
        if clip.get('score_picture'):
            from score_evidence import picture_time
            native,when=picture_time(clip,at)
            if native!=mark.get('native_frame'):
                return None
            offset=float(when)
        else:
            offset=clip['source_in_s']+(at-shot['start_frame'])/25
        return _movement(_frames(job,clip,offset,end-at))
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
        return None


def _frames(job,clip,offset,count):
    import numpy as np
    data=subprocess.check_output([job['ffmpeg'],'-v','error','-nostdin','-threads','1','-ss',f'{offset:.6f}',
        '-i',clip['path'],'-map','0:v:0','-an','-filter_threads','1','-threads','1',
        '-vf','fps=25,scale=96:144,format=gray','-frames:v',str(count),'-f','rawvideo','pipe:1'],
        timeout=15,stderr=subprocess.DEVNULL)
    return np.frombuffer(data,np.uint8).reshape(-1,144,96)


def _switch(frames):
    """Require a compact patch that changes quickly and stays in the new state."""
    if len(frames)<9:
        return None
    import numpy as np
    from scipy.ndimage import find_objects, label, uniform_filter
    frames=uniform_filter(frames.astype('float32'),(1,3,3))
    diff=np.median(frames[-3:],axis=0)-np.median(frames[:3],axis=0)
    if np.median(np.abs(diff))>35:
        return None
    confirmed=[]
    for polarity in (1,-1):
        components,_=label(polarity*diff>48)
        for index,(y,x) in enumerate(find_objects(components),1):
            if (x.stop-x.start)*(y.stop-y.start)<.01*diff.size:
                continue
            mask=components[y,x]==index
            area=mask.sum()/diff.size
            if not .01<=area<=.18:
                continue
            values=polarity*np.median(frames[:,y,x][:,mask],axis=1)
            a,b=np.median(values[:3]),np.median(values[-3:])
            if b-a<55:
                continue
            fraction=(values-a)/(b-a)
            changed=np.flatnonzero(fraction>=.5)
            if not len(changed):
                continue
            i=int(changed[0])
            if (i<4 or i+4>=len(frames) or abs(fraction[:i-2]).max()>.2
                    or abs(1-fraction[i+2:]).max()>.2):
                continue
            confirmed.append((float(area),i))
    return max(confirmed)[1] if confirmed else None


def display_change(job,mark,pause):
    if not job.get('ffmpeg') or not pause or not pause.get('comparison'):
        return None
    shot=mark['image']
    clip=shot.get('clip',shot)
    first,stop=pause['earlier'],pause['frame']+1
    if (pause['image'] is not shot or clip.get('score_picture') or not 9<=stop-first<=32
            or not shot['start_frame']<=first<stop<=mark['frame']<shot['end_frame']
            or mark['frame']-first>4*25 or any(first<t<=mark['frame'] for t in shot.get('source_shot_frames',()))):
        return None
    offset=clip['source_in_s']+(first-shot['start_frame'])/25
    try:
        frames=_frames(job,clip,offset,stop-first)
        motion=_switch(frames)
    except (ValueError,OSError,subprocess.SubprocessError):
        return None
    return first+motion if motion is not None else None
