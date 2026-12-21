"""Direct exclusions, attendance questions and the right edge of retained speech."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss
from tests.test_rc11_spot_design import edit
from tests.test_rc11_spot_identity import review
from tests import test_score_evidence_spots as score
from tests.test_score_evidence_spots import cue,hit,native
from tests.test_sound_events import clip


def spoken(parts,quote,*,speaker='店主（愤怒）',invite=(),first='店主（微笑）',scene='大厅',prior_scene='大厅',
           transition=False,gap=4,kind='pressure_hit',proof=None,scoring=False,missing='',note='现场判断',
           basis='spoken',silent=False):
    if scoring:
        assert len(parts)==1
    speech=[]
    points={}
    clock=30
    for line,units,actor,place in ((1,invite,first,prior_scene),(2,parts,speaker,scene)):
        for idx,text in enumerate(units,1):
            key=f'L{line}S{idx}'
            c=cue(text,clock,line)
            chars=[(v,t,n)for v,t,n in c['timed_characters'] if v!=missing]
            m=dict(frame=clock,end=c['speech_end_frame'],line=line,words=text,heard=''.join(units),kind='speech',
                   scene=place,speaker=actor,actions='',source='take',source_seconds=c['source_seconds'],
                   char_frames=[(v,t)for v,t,n in chars])
            if scoring:
                m.update(timed_characters=chars)
            if transition and idx==1 and line==2:
                m['transition_before']=True
            speech.append(m)
            points[key]=m
            clock=m['end']+gap
    target=next(k for k,m in points.items() if m['line']==2 and quote in m['words'])
    proposal=dict(hit(target,quote,proof if proof is not None else ''.join(parts),kind+'/hit',basis),
                  fx=kind,family='hit',strength=3,r=note)
    rows=[] if silent else [proposal]
    rejected=[]
    events=(ss._accept_score(points,rows,rejected) if scoring else ss._accept(points,rows,{},[],rejected))
    events.extend(ss._check_alternate_role({},points,rows,rejected,[],speech,scoring=scoring))
    return ss._distinct_events(events,rejected,speech=speech),rejected


class DirectExclusion(unittest.TestCase):
    def test_rebuff_at_quoted_word_across_subtitle_boundary(self):
        parts=['这场宴会','不是任何无名小卒','都可以入席的']
        events,refused=spoken(parts,'无名小卒',proof='不是任何无名小卒都可以入席的')
        self.assertEqual(len(events),1,refused)
        item,=events
        self.assertFalse(refused)
        self.assertEqual((item['frame'],item['model_effect']),(30+3*len('这场宴会不是任何')+4,'pressure_hit'))
        self.assertEqual((item['effect'],item['strength'],item['corroboration']),('key_line',1,'spoken_exclusion'))
        self.assertFalse(spoken(parts,'无名小卒',silent=True)[0])
        for kw in (dict(proof='其他人禁止入内'),dict(missing='席'),dict(missing='名'),dict(gap=22),dict(gap=80),
                   dict(note=None),dict(note=''),dict(note='两人打趣')):
            self.assertFalse(spoken(parts,'无名小卒',**kw)[0],kw)

    def test_both_paths_keep_a_real_insult_and_native_frame(self):
        text='你这种小角色也想参加'
        for scoring in (False,True):
            events,refused=spoken([text],'小角色',scoring=scoring,speaker='角色甲')
            self.assertEqual(len(events),1,refused)
            event,=events
            self.assertEqual(event['frame'],30+3*text.index('小角色'))
            if scoring:
                self.assertEqual(event['native_frame'],native(event['frame']))
        self.assertFalse(spoken([text],'小角色',basis='control',scoring=True)[0])

    def test_real_planners_preserve_only_the_hostile_admission_challenge(self):
        for source,q,role,want in [('你这种小角色还想参加','小角色','pressure_hit',1),
                                   ('你这种小角色也可以参加','小角色','pressure_hit',0),
                                   ('你们副院长丁舒雅呢','丁舒雅','shock_line',0)]:
            with self.subTest(source=source):
                created=edit([source],[hit('L1S1',q,source,role+'/hit')])
                for api in (False,True):
                    scored=score.EvidenceSpots().review({},[cue(source)],[hit('L1S',q,source,role+'/hit')],api=api)
                    for result,start in ((created,15),(scored,31)):
                        self.assertEqual(len(result['events']),want,result)
                        self.assertEqual(len(result['rejected']),1-want,result)
                        if want:
                            event,=result['events']
                            at=start+3*source.index(q)
                            self.assertEqual((event['frame'],event['effect'],event['strength']),(at,'key_line',1))
                            if result is scored:
                                self.assertEqual(event['native_frame'],native(at))

    def test_a_degrading_reduplicated_label_needs_hostility_and_status_exclusion(self):
        text='这个会场不是随便小鱼小虾都能进的'
        self.assertEqual(len(spoken([text],'小鱼小虾')[0]),1)
        for phrase,q,actor in [(text,'小鱼小虾','老板（嬉笑）'),
                              ('听说这个会场不是随便小鱼小虾都能进的','小鱼小虾','甲（强硬）'),
                              ('这个会场不是随便小张小李都能进的','小张小李','甲（强硬）'),
                              ('水族馆不是随便小鱼小虾都能进的','小鱼小虾','甲（愤怒）'),
                              ('会场规定不是任何小角色都可以参加','小角色','甲（愤怒）'),
                              ('你是说这会场不是随便小角色都能进吗','小角色','甲（质问）'),
                              ('这里的宠物不是任何小角色都能接触的','小角色','甲（愤怒）')]:
            with self.subTest(phrase=phrase):
                self.assertFalse(spoken([phrase],q,speaker=actor)[0])

    def test_degrading_assignment_requires_actual_favorable_treatment_of_others(self):
        parts=['唯独你这土包子','到墙角','给我站着等']
        invite=['几位老板','请先入席']
        events,refused=spoken(parts,'墙角',proof='到墙角',invite=invite)
        self.assertEqual(len(events),1,refused)
        item,=events
        self.assertEqual((item['quote'],item['strength']),('墙角',1))
        for kwargs in (dict(invite=()),dict(invite=['我不请你入席']),dict(first='别人'),
                       dict(invite=['请问谁要入席']),dict(first='店主（打趣）'),
                       dict(transition=True),dict(prior_scene='客房'),dict(gap=75),
                       dict(speaker='店主（开玩笑）'),dict(missing='席'),dict(missing='站')):
            kw=dict(invite=invite)
            kw.update(kwargs)
            self.assertFalse(spoken(parts,'墙角',proof='到墙角',**kw)[0],kwargs)

    def test_waiting_for_service_or_an_ordinary_direction_does_not_qualify(self):
        for words in ('唯独你到大厅给我站着等','你这小子去大厅等行李','至于这个小子去大厅慢慢吃',
                      '听说唯独你这小子到大厅给我站着等','别让这个小子去大厅罚站','至于你这小子去大厅乖乖坐着等妈妈',
                      '那个土包子先来了至于你到大厅给我站着等'):
            self.assertFalse(spoken([words],'大厅',invite=['请先进屋'])[0],words)

    def test_ranked_status_taunt_is_distinct_from_a_factual_question(self):
        events,refused=spoken(['你算哪根葱啊'],'哪根葱')
        self.assertEqual(len(events),1,refused)
        event,=events
        self.assertEqual(event['strength'],1)
        for phrase,q in [('你家排行第几','第几'),('你算几笔账','几笔账'),('你是个什么专业的','什么专业')]:
            self.assertFalse(spoken([phrase],q)[0])
        self.assertFalse(spoken(['你算哪根葱啊'],'哪根葱',speaker='甲（调侃）')[0])


class Inquiry(unittest.TestCase):
    def test_name_inside_a_role_question_does_not_reveal_authority(self):
        for text,q in [('你们院长丁舒雅呢','丁舒雅'),('请问贵公司总经理季南在哪里','季南'),
                       ('他家老板罗森人呢','罗森'),('校长韩明到了吗','韩明'),
                       ('你们主任康清呢','主任康清')]:
            for scoring in (True,False):
                for kind in ('shock_line','key_line'):
                    with self.subTest(text=text,kind=kind,scoring=scoring):
                        self.assertFalse(spoken([text],q,kind=kind,scoring=scoring,note='当面点名揭穿无权决定')[0])

    def test_revelation_appointment_and_confirmed_recognition_stay(self):
        for text,q in [('没想到你们院长丁舒雅就是凶手','凶手'),('她被任命为新校长','校长'),
                       ('你们经理失踪了呢','失踪')]:
            with self.subTest(text=text):
                self.assertTrue(spoken([text],q,kind='shock_line')[0])
        event,=review(name='魏妍',address='魏妍魏律')['events']
        self.assertEqual(event['quote'],'魏律')

    def test_eviction_and_later_admission_need_the_same_target_and_a_real_welcome(self):
        for scoring in (False,True):
            def result(**changes):
                data=dict(name='季婷',address='季婷季总',denial='来人把你赶出去',
                          welcome='请您上座',scoring=scoring)
                return review(**{**data,**changes})['events']
            events=result()
            self.assertEqual(len(events),1,events)
            self.assertEqual((events[0]['quote'],events[0]['strength']),('季总',1))
            for changes in (dict(name='高晴'),dict(denial='走吧你先回去'),dict(welcome='请回'),
                            dict(welcome='赵总请您上座'),dict(transition=True)):
                self.assertFalse(result(**changes),changes)
            if not scoring:
                self.assertFalse(result(protected=True))


class Interval(unittest.TestCase):
    def test_excluded_end_does_not_supply_a_syllable_on_the_last_frame(self):
        m=dict(source_seconds=[.28,.63],frame=7,end=16,source='take',words='远航')
        for tail in (.63,.64):
            raw=[('远',.28,.43),('航',.43,.63),('哦',.63,tail)]
            # .43 * 25 = 10.75, so a transient is closest to frame 11.
            self.assertEqual(ss._char_frames(m,{'take':dict(units=raw)},[clip('take')]),[('远',7),('航',11)])
        inner=[('远',.28,.43),('航',.43,.60),('不',.60,.63)]
        self.assertEqual(ss._char_frames(m,{'take':dict(units=inner)},[clip('take')])[-1],('不',15))

    def test_nearest_word_frame_cannot_cross_the_selected_clip(self):
        m=dict(source_seconds=[.28,.64],frame=7,end=16,source='take',words='远航')
        raw=[('远',.31999,.5),('航',.628,.639),('啊',.64,.64)]
        actual=ss._char_frames(m,{'take':dict(units=raw)},[clip('take')])
        self.assertEqual(actual,[('远',8),('航',15)])

    def test_only_a_spurious_right_edge_can_be_discarded_in_recognition(self):
        original=ss._char_frames
        def check(*,inside=False,**kw):
            def measured(mark,rows,dialogue):
                if '您就是' not in mark['words']:
                    return original(mark,rows,dialogue)
                lo,hi=mark['source_seconds']
                edge=hi-.01
                data=[*rows['take']['units'],('哦',edge-.01 if inside else edge,edge)]
                data.sort(key=lambda u:u[1])
                return original(dict(mark,source_seconds=[lo,edge]),{'take':dict(units=data)},dialogue)
            with patch.object(ss,'_char_frames',measured):
                return review(name='程蕾',address='程蕾程导',**kw)['events']
        events=check()
        self.assertEqual(len(events),1,events)
        event,=events
        self.assertEqual((event['quote'],event['strength']),('程导',1))
        self.assertFalse(check(inside=True))
        self.assertFalse(check(denial='请先登记'))
        self.assertFalse(check(welcome='欢迎光临'))
        self.assertFalse(check(missing=True))


if __name__=='__main__':
    unittest.main()
