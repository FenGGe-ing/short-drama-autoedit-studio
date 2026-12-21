"""Regression tests for selection after grounding, using new dialogue and no model."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sound_spotting as ss


def speech(*rows):
    marks=[]
    at=10
    for line,(speaker,words) in enumerate(rows,1):
        frames=[(c,at+3*i) for i,c in enumerate(words)]
        end=frames[-1][1]+3
        marks.append(dict(line=line,speaker=speaker,words=words,kind='speech',source='audio',
                          frame=at,end=end,char_frames=frames,scene='room'))
        at=end+6
    return marks


def hit(m,quote,fx='pressure_hit',**kwargs):
    return dict(id=f"L{m['line']}S",line=m['line'],kind='speech',effect=fx,family='hit',
                priority=2,strength=2,frame=m['char_frames'][m['words'].index(quote)][1],
                proof=m['words'],quote=quote,**kwargs)


def pressure(first='甲',last='甲'):
    marks=speech((first,'你就是个废物'),('甲','说得再好有啥用'),('甲','你个草包'),(last,'哪有资格你根本不配'))
    return marks,dict(events=[hit(marks[0],'废物'),hit(marks[-1],'不配')])


def forecast(lead='如果我能通过初选',benefit='就能去参加大赛',reply='你想去南岛'):
    marks=speech(('小刘','我报了南岛赛区'),('小刘',lead),('小刘',benefit),('姐姐',reply))
    later=hit(marks[-1],reply[-2:],'shock_line')
    alt=hit(marks[2],benefit[-2:],'key_line',blocked_by=dict(id=later['id'],frame=later['frame']))
    return marks,dict(events=[hit(marks[1],lead[-2:],'key_line'),later],standby=[alt])


class DensityTests(unittest.TestCase):
    def unchanged(self,marks,result,views=(),cuts=None):
        before=copy.deepcopy(result)
        ss._thin_dialogue(result,marks,views,cuts or {})
        self.assertEqual(result,before)

    def test_continuing_insult_keeps_the_later_accent_and_frame(self):
        marks,result=pressure()
        final=copy.deepcopy(result['events'][1])
        ss._thin_dialogue(result,marks,[],{})
        self.assertEqual(result['events'],[final])
        self.assertEqual(result['rejected'][0]['kept_frame'],final['frame'])
        self.unchanged(marks,result)

    def test_missing_label_needs_two_speaking_observations(self):
        marks,result=pressure(first='')
        views=[dict(frame=m['frame'],changed=True,seen='蓝衣女子正在讲话') for m in marks[::2]]
        self.unchanged(marks,result,views[:1])
        self.unchanged(marks,result,[views[0],dict(views[1],seen='蓝衣女子面无表情')])
        self.unchanged(marks,result,[views[0],dict(views[1],seen='蓝衣女子没有说话')])
        self.unchanged(marks,result,[views[0],dict(views[1],seen='白衣女子讲话')])
        self.unchanged(marks,result,[dict(v,seen='女子说话') for v in views])
        ss._thin_dialogue(result,marks,views,{})
        self.assertEqual([s['id'] for s in result['events']],['L4S'])

    def test_distinct_people_even_if_camera_stays_on_one(self):
        marks,result=pressure('主管','保安')
        views=[dict(frame=m['frame'],changed=True,seen='蓝衣女子正在讲话') for m in marks]
        self.unchanged(marks,result,views)
        marks,result=pressure()
        marks[2]['speaker']='乙'
        self.unchanged(marks,result)

    def test_new_target_order_or_answer_is_a_new_beat(self):
        for text in ('你个草包给我滚','你才是草包','至于那个草包','你这草包被开除了','他是草包','草包已经被抓'):
            with self.subTest(text=text):
                marks=speech(('甲','你是个废物'),('甲',text),('甲','你不配进来'))
                self.unchanged(marks,dict(events=[hit(marks[0],'废物'),hit(marks[-1],'不配')]))

    def test_long_pause_leaves_separate_delivery_intact(self):
        marks,result=pressure()
        for m in marks[1:]:
            m['frame']+=200
            m['end']+=200
            m['char_frames']=[(c,t+200) for c,t in m['char_frames']]
        result['events'][-1]['frame']+=200
        self.unchanged(marks,result)

    def test_paid_off_or_more_important_first_beat_is_not_touched(self):
        for extra in (dict(script_link={'relation':'payoff'}),dict(strength=3),dict(priority=3),
                      dict(corroboration='measured_resolve'),dict(direct_response=True)):
            marks,result=pressure()
            result['events'][0].update(extra)
            self.unchanged(marks,result)

    def test_source_cut_and_unmeasured_text_fail_closed(self):
        for make in (pressure,forecast):
            for edit in (dict(scene='street'),dict(source='elsewhere'),dict(transition_before=True),
                         dict(char_frames=[]),dict(words='错误字幕')):
                marks,result=make()
                marks[2].update(edit)
                self.unchanged(marks,result)
            marks,result=make()
            self.unchanged(marks,result,cuts={marks[2]['frame']:True})

    def test_unfulfilled_plan_leaves_actual_echo_and_unrelated_reserve(self):
        marks,result=forecast()
        later=copy.deepcopy(result['events'][1])
        alt=hit(marks[0],'赛区','key_line',blocked_by=dict(id=later['id']))
        result['standby'].append(alt)
        ss._thin_dialogue(result,marks,[],{})
        self.assertEqual(result['events'],[later])
        self.assertEqual(result['standby'],[alt])
        self.assertEqual([v['id'] for v in result['rejected']],['L2S','L3S'])
        self.assertEqual({v['kept_id'] for v in result['rejected']},{later['id']})

    def test_plan_and_echo_can_be_one_sentence_each(self):
        marks=speech(('学生','假如通过复赛就有机会去东港'),('老师','你要去东港'))
        result=dict(events=[hit(marks[0],'通过','key_line'),hit(marks[-1],'东港','shock_line')])
        ss._thin_dialogue(result,marks,[],{})
        self.assertEqual([s['id'] for s in result['events']],['L2S'])

    def test_no_real_echo_no_veto(self):
        self.unchanged(*forecast(reply='你想去西城'))
        self.unchanged(*forecast(reply='你不许去南岛'))
        self.unchanged(*forecast(benefit='已经顺利入围'))
        marks,result=forecast()
        marks[-1]['speaker']='小刘'
        self.unchanged(marks,result)
        marks,result=forecast()
        result['events'].pop()
        self.unchanged(marks,result)
        marks,result=forecast()
        result['events'][1]['kind']='picture'
        self.unchanged(marks,result)

    def test_decisions_threats_and_reveals_keep_their_own_beat(self):
        for lead in ('如果你敢逃走','假如你反悔','如果他是亲生儿子','只要你答应我',
                     '如果我通过就辞职','要是他能作证','我决定通过初选','如果失败我们就分手'):
            with self.subTest(lead=lead):
                self.unchanged(*forecast(lead=lead))


if __name__=='__main__':
    unittest.main()
