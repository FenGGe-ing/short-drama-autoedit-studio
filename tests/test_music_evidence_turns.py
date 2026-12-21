"""Evidence-based music turns. Synthetic offline inputs, no credentials or source files."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import api_episode as ae
import model_transport
import music_arrangement as ma
import music_sections as ms
import music_turn as mt


def choice(at, kind, treatment='enter', power='steady', key='D'):
    return dict(e=f'F{at:05d}/{key}', k=kind, i=power, b=treatment, r='处境发生改变')


def part(a,b,kind,words,*,how='enter',view=None,intensity=1,source='api_model'):
    timing = dict(basis='speech')
    if view:
        timing = dict(basis='edited_picture',picture_record_frames=list(view))
    return dict(start_frame=a,end_frame=b,kind=kind,score_kind=kind,scene='',phase='',
                intensity=intensity,score=True,carry=how=='carry',reason='已定位的戏点',trigger_line=1,
                evidence=words,decision_source=source,music_treatment=how,timing=timing,
                evidence_type='V' if view else 'D')


class EvidenceTurns(unittest.TestCase):
    def replay(self, lines, points, answers, *, pictures=(), captions=(), end=1500):
        job = ae.begin(dict(_score_workspace=True,model_profile=dict(provider='model_api',model='test')),'.',{})
        cues = [dict(line=i+1,text=line['text'],start_s=a/25,end_s=(a+40)/25,
                     speech_start_frame=a,speech_end_frame=a+40,evidence='caption_only' if i in captions else 'asr')
                for i,(line,a) in enumerate(zip(lines,points))]
        reply = dict(first=answers[0],turns=answers[1:])
        with patch.object(ae,'ask',return_value=reply) as request:
            sections,receipt = ms.plan_sections(job,'.',lines,cues,[],end,picture=pictures)
        request.assert_called_once()
        self.assertTrue(model_transport._matches(reply,request.call_args.args[-1]))
        ma.bridge_reactions(sections)
        ma.mark_conflict_escalation(sections)
        held = []
        windows = ma.continuous_windows(sections,cues,0,lines=lines,picture=pictures,decisions=held)
        self.assertEqual([w['start_frame'] for w in windows]+[end],[0]+[w['end_frame'] for w in windows])
        return sections,receipt,windows,cues,held

    def test_quiet_scoring_preserves_a_disclosure_and_a_confirmed_pause(self):
        lines = [dict(text=t) for t in ('先聊点开心的事','检查结果都是伪造的','怎么可能','大家都没有拿到赔偿')]
        answers = [choice(0,'light','room'),choice(450,'reveal','room','firm'),choice(950,'melancholy','room')]
        sections,_,windows,cues,_ = self.replay(lines,[0,450,505,950],answers)
        self.assertEqual([w['kind'] for w in windows],['light','reveal','melancholy'])
        self.assertTrue(all(w['intensity']==1 and w['decision_source']=='api_model' for w in windows))
        self.assertEqual({s['intensity'] for w in windows for s in w['section_shape']},{1})
        self.assertEqual(windows[1]['dramatic_intensity'],3)
        self.assertTrue(mt.separate_reason(windows[0],windows[1]))
        [pause] = mt.reveal_pauses(sections,lines,cues,1500,[])
        self.assertEqual((pause['start_frame'],pause['end_frame']),(490,505))
        lines[1]['action_after']='配乐停止两秒'
        self.assertFalse(mt.reveal_pauses(sections,lines,cues,1500,[]))
        [pause]=ma.script_music_pauses(lines,cues,1500)
        self.assertEqual((pause['start_frame'],pause['end_frame']),(490,540))

    def test_exchange_without_cast_and_with_interleaved_shots(self):
        lines = [dict(text=t) for t in ('今天的蛋糕好吃吗','你背着我签了合同，必须解释清楚','这本来就归我管',
                                       '你再敢阻挠我就开除你','我不怕你的威胁')]
        answers = [choice(0,'light'),choice(400,'argument'),choice(920,'menace')]
        shot = dict(start_frame=0,record_start_frame=0,record_length_frames=1500,
                    score_observations={300:'拿起笔',350:'手部特写',450:'看着桌面',477:'反向视角'})
        for cast in (False, True):
            for i,line in enumerate(lines):
                line.update(speaker=('甲' if i%2 else '乙') if cast else '')
            for reply in (answers,answers[:1]):
                _,receipt,windows,_,_ = self.replay(lines,[0,400,575,920,1070],reply,pictures=[shot])
                [window] = receipt['windows']
                self.assertFalse(window['rejected'])
                self.assertEqual(len(window['accepted']),len(reply))
                self.assertEqual([w['kind'] for w in windows],['light','argument','menace'])
                if len(reply)==1:
                    self.assertEqual([n['frame'] for n in receipt['section_notes']],[400,920])

    def test_solo_report_caption_and_setting_cannot_supply_a_counterparty(self):
        lines = [dict(text=t) for t in ('快来吃饭','你私自拿走了钥匙','我没有拿钥匙')]
        for first,reply,captions,cut in [
                (dict(speaker='甲'),dict(speaker='甲'),(),False),
                (dict(speaker='甲（OS）'),{},(),False),
                (dict(action_before='他独自对着镜子排练'),{},(),False),
                (dict(text='他说你私自拿走了钥匙'),{},(),False),
                ({},dict(text='我先去吃点东西'),(),False),
                ({},dict(transition_before='闪回'),(),False),
                ({},{},(2,),False), ({},{},(),True)]:
            spoken = [lines[0],dict(lines[1],**first),dict(lines[2],**reply)]
            pictures = [dict(start_frame=0,record_start_frame=0,record_length_frames=1500,scene_cut_frames=[445])] if cut else []
            _,receipt,windows,_,_ = self.replay(spoken,[0,400,500],[choice(0,'light'),choice(400,'argument')],
                                               captions=captions,pictures=pictures)
            self.assertEqual(receipt['windows'][0]['rejected'],['F00400/D'])
            self.assertNotIn('argument',[w['kind'] for w in windows])

    def test_first_only_requires_confirmation_of_new_information(self):
        for action,count in (('',1),('她听到真相突然愣住',2)):
            lines=[dict(text='一会儿见'),dict(text='原来他才是我的父亲',action_before=action)]
            _,_,windows,_,_=self.replay(lines,[0,500],[choice(0,'warmth')])
            self.assertEqual(len(windows),count)
        lines=[dict(text='今天一切都好'),dict(text='还是同样的日子',transition_before='回到现实')]
        _,_,windows,_,_=self.replay(lines,[0,500],[choice(0,'warmth'),choice(500,'warmth')])
        self.assertEqual(windows[1]['narrative_boundary'],'time')
        shot=dict(start_frame=400,record_start_frame=400,record_length_frames=1100,
                  score_observations={400:'窗外积雪'})
        _,_,windows,_,_=self.replay(lines,[0,500],[choice(0,'warmth'),choice(500,'warmth')],pictures=[shot])
        self.assertEqual([(w['start_frame'],w['narrative_boundary']) for w in windows],[(0,'opening'),(400,'time')])

    def test_two_related_short_enters_make_one_opportunity_only(self):
        kinds=['light','suspense','melancholy']*4
        words={'light':'这也太有趣了','suspense':'事情没有那么简单','melancholy':'看来是真的回不来了'}
        points=[i*200 for i in range(len(kinds))]
        for repeated in (False,True):
            lines=[dict(text=words['light' if repeated else kind]) for kind in kinds]
            _,_,win,_,held=self.replay(lines,points,[choice(a,k) for a,k in zip(points,kinds)],end=2400)
            self.assertEqual([w['start_frame'] for w in win],[0] if repeated else [0,200])
            self.assertFalse(any(w['hard_boundary'] for w in win))
            self.assertTrue(all(row['reason'] for row in held))

    def test_corroborated_return_uses_the_whole_contiguous_span(self):
        rows=[part(0,580,'warmth','请放心养好身体'),
              part(580,735,'melancholy','望着窗外的雨',view=(580,1000)),
              part(735,910,'melancholy','我还是很想念她',how='carry',intensity=2),
              part(910,970,'warmth','我们都陪着你')]
        windows = ma.continuous_windows(rows,[],0)
        self.assertEqual([w['start_frame'] for w in windows],[0,580])
        self.assertIn('13.2秒',windows[1]['change_reason'])
        self.assertFalse(windows[1]['hard_boundary'])
        for change in (dict(evidence='嗯'),dict(evidence_type='C'),dict(timing=dict(basis='caption_context'))):
            self.assertEqual(len(ma.continuous_windows([*rows[:2],dict(rows[2],**change),rows[3]],[],0)),1)
        pause=dict(part(735,800,'silence','背景音乐停止'),score=False)
        separated=[*rows[:2],pause,dict(rows[2],start_frame=800),rows[3]]
        self.assertEqual(len(ma.continuous_windows(separated,[],0)),1)

    def test_matching_intensity_does_not_hide_independent_evidence(self):
        lines=[dict(text=t) for t in ('大家一起吃饺子吧','我以后再也见不到他了','还有我们在呢')]
        shots=[dict(start_frame=600,record_start_frame=600,record_length_frames=400,
                    score_observations={600:'窗外空荡的长椅'})]
        answers=[choice(0,'warmth'),choice(600,'melancholy',key='V'),
                 choice(765,'melancholy','carry'),choice(935,'warmth')]
        sections,_,windows,_,_=self.replay(lines,[0,765,935],answers,pictures=shots,end=1000)
        self.assertEqual([s['evidence_type'] for s in sections[1:3]],['V','D'])
        self.assertEqual([w['start_frame'] for w in windows],[0,600])

    def test_related_suspense_and_threat_are_auditioned_only_when_sustained(self):
        first=part(0,490,'suspense','这件事一直瞒着我们')
        second=part(490,1200,'menace','你再敢说话我就开除你',how='carry',intensity=2)
        for end,count in ((1200,2),(660,1)):
            windows=ma.continuous_windows([first,dict(second,end_frame=end)],[],0)
            self.assertEqual(len(windows),count)
            self.assertFalse(windows[-1]['hard_boundary'])

    def test_long_carry_reaches_the_recording_fit_check_and_can_still_continue(self):
        from music_score import _continue_at_turn
        rows=[part(0,475,'light','这个笑话真好玩',how='carry'),
              part(475,1600,'warmth','孩子累了我来照看',how='carry')]
        wins=ma.continuous_windows(rows,[],0)
        self.assertEqual([w['kind'] for w in wins],['light','warmth'])
        self.assertFalse(wins[1]['hard_boundary'])
        first=dict(window=wins[0],start=0,end=475,render_start=0,level=dict(source_passage_frames=490),
                   match=dict(start_s=0.),identity={},row=dict(path=Path('offline.wav'),description=''))
        for fits in (False,True):
            notes=[]
            match=dict(appropriate=fits,reason='与新段不符',same_recording=dict(method='continuous_source'))
            with patch('music_match.match_continuation',return_value=match) as listen, \
                    patch('music_score._try_stem',return_value=dict(render_start=460,render_end=1600)) as verify:
                result=_continue_at_turn({},Path('.'),wins,[first,None],1,ms.LABELS,[],[],notes)
            listen.assert_called_once()
            self.assertEqual(listen.call_args.args[3]['kind'],'warmth')
            self.assertEqual((bool(result),notes[0]['same_recording'],verify.call_count),(fits,fits,int(fits)))
        for change in (dict(end_frame=590),dict(evidence='好呀'),dict(evidence_type='C'),dict(evidence=rows[0]['evidence'])):
            self.assertEqual(len(ma.continuous_windows([rows[0],dict(rows[1],**change)],[],0)),1)

    def test_local_closing_needs_an_actual_build_across_distinct_views(self):
        rows=[part(0,720,'light','哈哈太有意思了'),part(720,770,'melancholy','走进空荡的房间',view=(700,770)),
              part(770,860,'melancholy','发现桌上旧照片',view=(770,900),how='carry',intensity=2),
              part(860,900,'melancholy','低头默默落泪',view=(770,900),how='carry',intensity=3)]
        rows=[dict(s,decision_source='local_model') for s in rows]
        self.assertEqual([w['start_frame'] for w in ma.continuous_windows(rows,[],0)],[0,720])
        for changes in (dict(intensity=2),dict(evidence=rows[2]['evidence'])):
            self.assertEqual(len(ma.continuous_windows(rows[:3]+[dict(rows[3],**changes)],[],0)),1)
        self.assertEqual(len(ma.continuous_windows([dict(x,timing=dict(basis='edited_picture',picture_record_frames=[0,900]))
                                                   for x in rows],[],0)),1)


if __name__=='__main__':
    unittest.main()
