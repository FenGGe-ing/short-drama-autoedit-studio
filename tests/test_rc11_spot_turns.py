"""Offline reviews of merged replies, emergency dispatches and visible changes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss
import sfx_visual as visual
from sfx_story import reaffirmed_action,emergency_report
from tests.test_score_evidence_spots import cue,hit,native


def spoken(text,start,line,actor=''):
    point=cue(text,start,line)
    return dict(kind='speech',line=line,words=text,heard=text,speaker=actor,actions='',scene='',
                frame=start,end=point['speech_end_frame'],source=point['source'],source_seconds=point['source_seconds'],
                char_frames=[(c,t) for c,t,n in point['timed_characters']],timed_characters=point['timed_characters'])


def merged(*,actor='',another='',cut=None,answer='扯淡',reason='决定硬拼到底',pair=True,
           view='答话人近景',first='咱们撑得住吗',later='硬拼也要拼到底',pause=8):
    left=spoken(first+answer,12,1,actor)
    timed=left['timed_characters']
    timed[len(first):]=[(c,at+pause,native(at+pause)) for c,at,n in timed[len(first):]]
    left.update(char_frames=[(c,t)for c,t,_ in timed],end=left['end']+pause)
    at=timed[len(first)][1]
    middle=spoken('背后还有孩子',at+45,2,another)
    right=spoken(later,at+110,3,'乙')
    early=dict(hit('L1S',answer,left['words'],'key_line/hit'),r=reason)
    final=hit('L3S','硬拼',later,'shock_line/hit')
    chosen=ss._accept_score(dict(L1S=left,L3S=right),[early,final] if pair else [early],[])
    picture=[dict(start_frame=at-1,end_frame=right['end'],source_shot_frames=[cut+at] if cut else [])]
    speech=[left,middle,right]
    views=[dict(frame=at-1,seen=view),dict(frame=right['frame']-3,seen='同一人皱眉')]
    ss._bind_resolves(chosen,speech,picture,{},views)
    rejected=[]
    return ss._distinct_events(chosen,rejected,speech=speech),rejected


class ResolveTests(unittest.TestCase):
    def test_later_action_was_mistakenly_attributed_to_merged_short_answer(self):
        events,rejected=merged()
        item,=events
        self.assertEqual((item['quote'],item['effect'],item['model_effect']),('硬拼','key_line','shock_line'))
        self.assertEqual(item['native_frame'],native(item['frame']))
        self.assertEqual(rejected[0]['kept_id'],item['id'])
        self.assertEqual(item['corroboration'],'measured_resolve')

    def test_preserve_independent_speakers_responses_and_different_shots(self):
        for kw in [dict(actor='甲'),dict(another='甲'),dict(cut=60),dict(reason='当场反驳'),dict(answer='成交'),
                   dict(view='两人相互对视'),dict(pause=0),dict(first='你之前是不是说要走')]:
            with self.subTest(**kw):
                events,_=merged(**kw)
                self.assertEqual([e['id'] for e in events],['L1S','L3S'])

    def test_require_an_actual_later_choice_not_an_anticipated_or_unrelated_word(self):
        events,_=merged(pair=False)
        self.assertEqual([e['id'] for e in events],['L1S'])
        for text in ('如果硬拼也要拼到底','听说硬拼也要拼到底','硬拼也会有风险','硬拼也要想清楚'):
            self.assertFalse(reaffirmed_action(text,'硬拼'),text)
        self.assertTrue(reaffirmed_action('硬撑也得撑下去','硬撑'))


def dispatch(text,*,paired=True,blocked=False,view='接线员持电话紧急通报'):
    mark=spoken(text,18,1)
    image=dict(start_frame=10,end_frame=110)
    views=[]
    for i,at in enumerate([34,45]):
        views.append(dict(frame=at,native_frame=native(at),image=image if paired else dict(image),
                          seen=view,cut=False,changed=True,previous_frame=34 if i else None,id='F'+str(at)))
    receipt=dict(events=[],rejected=[dict(id='L1S',stage='grounding')] if blocked else [])
    ss._supplement_score(receipt,views,{},[mark],[],[],[],{})
    return receipt['events']


class DispatchTests(unittest.TestCase):
    def test_measured_alert_level_is_earlier_than_the_dispatch_order(self):
        text='北站发生重大火灾请立即增援'
        event,=dispatch(text)
        self.assertEqual((event['quote'],event['effect'],event['strength']),('重大火灾','key_line',1))
        self.assertEqual(event['frame'],18+3*text.index('重大'))
        self.assertEqual(event['native_frame'],native(event['frame']))
        self.assertEqual(event['corroboration'],'emergency_dispatch')
        for kw in (dict(paired=False),dict(blocked=True),dict(view='女子在窗前说话'),
                   dict(view='接线员手持电话没有说话'),dict(view='接线员拿起电话准备呼叫')):
            self.assertFalse(dispatch(text,**kw))

    def test_negating_the_event_or_cancelling_the_order_vetoes_dispatch(self):
        for text in ('现场未发生火灾请立即撤离','现场没检测到异常能量马上过去','前方发生爆炸不要立刻过去',
                     '监测到一级险情请先别马上出发','这段录像显示发生了爆炸请立刻过去'):
            self.assertFalse(emergency_report(text),text)
            self.assertFalse(dispatch(text),text)

    def test_no_sound_for_routine_instruction_rehearsal_or_false_alarm(self):
        for text in ('前方出现临时停车位请立刻过去','水库发生洪水已解除警报马上过去','演练中发生爆炸立即增援',
                     '如果发生地震要马上撤离','这里出现怪物是误报请立刻撤离','厂区发生火灾还没有人来',
                     '就在刚才发现一级险情','未发现重大险情请马上返回','有火灾的录像请你立刻过去'):
            self.assertFalse(emergency_report(text),text)


def pulse():
    images=np.full((21,144,96,3),55,np.uint8)
    for i in range(3,len(images)):
        radius=min(15,i+1)
        images[i,65-radius:65+radius,48-radius:48+radius]=245
    return images


def assess(images,*,previous='卫士把手掌伸向前方',now='掌心迸发强烈电弧',proof='掌心处亮起电弧',
           after='',cut=False,occupied=False,valid=True,existing=False):
    clip=dict(path='mock',record_start_s=0.,score_picture=dict(first=6000,end=6040,clock_first=6000,
               fps='30',source_offset='0',source_first='0',source_rate='25',source_end='4/3'))
    block=dict(clip=clip,start_frame=0,end_frame=33)
    def view(at,text,before):
        return dict(id=f'F{at:05d}V',kind='picture',frame=at,native_frame=6000+round(at*30/25),line=0,
                    comparison=True,seen=text,image=block,changed=True,previous_frame=before,
                    previous_view='',visual_change=dict(area=.1,mean=20),cut=not at)
    first=view(0,previous,None)
    confirmation=view(12,now,0)
    confirmation['cut']=cut
    if not valid:
        confirmation['native_frame']+=2
    marks=[first,confirmation]
    if after:
        marks.append(view(24,after,12))
    old=dict(id=confirmation['id'],stage='grounding',fx='reaction_turn',family='hit',q='',
             basis='impact',proof=proof,frame=confirmation['frame'])
    receipt=dict(events=[],rejected=[old] if proof else [])
    if existing:
        receipt['events'].append(dict(id='earlier',effect='key_line',kind='speech',frame=5,family='hit'))
    captions=[dict(start_s=0.,end_s=.24,evidence='caption_only')] if occupied else []
    with patch.object(visual.subprocess,'check_output',return_value=images.tobytes()) as decode:
        ss._supplement_score(receipt,marks,{},[],[],[],captions,{},job=dict(ffmpeg='offline'))
    return receipt,decode.call_count


class ActivationTests(unittest.TestCase):
    def test_native_frame_at_first_sustained_local_change_instead_of_sampled_frame(self):
        result,reads=assess(pulse())
        event,=result['events']
        self.assertEqual((event['frame'],event['native_frame'],event['model_anchor_frame']),(3,6004,12))
        self.assertEqual(event['corroboration'],'visible_activation')
        self.assertEqual(reads,1)
        self.assertEqual(result['recovered_proposals'][0]['resolved_frame'],3)
        self.assertFalse(result['rejected'])

    def test_a_visible_rise_and_fall_can_corroborate_an_unclaimed_change(self):
        result,_=assess(pulse(),previous='近景护盾有光芒',now='护盾光芒增强',after='护盾光芒消退',proof='')
        item,=result['events']
        self.assertEqual(item['strength'],1)
        self.assertNotIn('recovered_proposals',result)

    def test_ordinary_motion_lamps_existing_glow_and_inconsistent_proof_do_not_decode(self):
        for kw in [dict(previous='山顶有人'),dict(now='手掌转向前方'),dict(now='手掌反射灯光出现火花'),
                   dict(now='天空中出现闪电'),dict(now='掌心似乎出现电光'),dict(proof='有人拾起物品'),
                   dict(previous='手掌流动电光'),dict(cut=True),dict(proof='')]:
            with self.subTest(**kw):
                record,count=assess(pulse(),**kw)
                self.assertFalse(record['events'])
                self.assertEqual(count,0)

    def test_measurement_gaps_incorrect_clock_dialogue_and_other_beats_veto(self):
        for kw in [dict(occupied=True),dict(valid=False)]:
            record,_=assess(pulse(),**kw)
            self.assertFalse(record['events'])
            self.assertTrue(record['rejected'])
        record,_=assess(pulse()[:6])
        self.assertFalse(record['events'])
        self.assertEqual([e['id'] for e in assess(pulse(),existing=True)[0]['events']],['earlier'])

    def test_flash_global_exposure_still_glow_and_camera_cut_are_not_activation(self):
        static=pulse()
        static[:]=static[4]
        flash=static.copy()
        flash[5]=pulse()[20]
        exposure=static.copy()
        exposure[6:]=255
        small=static.copy()
        small[4:,15:19,12:16]=255
        large=pulse()
        large[3:,:80]=255
        for images in (static,flash,exposure,small,large):
            self.assertIsNone(visual._light_onset(images,12))


if __name__=='__main__':
    unittest.main()
