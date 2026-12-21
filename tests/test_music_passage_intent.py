"""Offline coverage of score entry intent, visible progression and protected intervals."""
from pathlib import Path
import sys
from unittest import TestCase,main
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_arrangement as ma
import music_sections as ms
import music_turn as mt
from tests.test_music_evidence_turns import part


def cue(a,b,kind,words,**kwargs):
    return part(a,b,kind,words,source='local_model',**kwargs)


def edges(parts,**kwargs):
    return [w['start_frame'] for w in ma.continuous_windows(parts,[],0,**kwargs)]


class PassageIntentTests(TestCase):
    def test_first_entry_owns_anchor_and_reason_even_when_later_speech_is_longer(self):
        first=cue(0,58,'melancholy','少年垂头神情黯然',view=(0,230))
        second=cue(58,230,'melancholy','我决定退出这次比赛',how='carry')
        first.update(reason='情绪突然转低',trigger_line=4)
        second.update(reason='对白印证',trigger_line=5)
        [window]=ma.cue_windows([first,second],[])
        for k in ('start_frame','music_treatment','evidence','evidence_type','timing','reason','trigger_line'):
            self.assertEqual(window[k],first[k])
        self.assertEqual(window['end_frame'],230)
        self.assertEqual(window['section_indexes'],[0,1])

    def test_short_choice_and_sustained_answer_each_keep_their_own_entrance(self):
        items=[cue(0,615,'warmth','大家等你顺利回来'),
               cue(615,670,'melancholy','运动员坐下后神情失望',view=(615,755)),
               cue(670,755,'melancholy','我决定退出这次比赛',how='carry'),
               cue(755,900,'warmth','教练扶起受伤的队员',how='carry',view=(755,912)),
               cue(900,1150,'warmth','我陪你从头训练',how='carry')]
        windows=ma.continuous_windows(items,[],0)
        self.assertEqual([w['start_frame'] for w in windows],[0,615,755])
        self.assertTrue(all(not w['hard_boundary'] for w in windows))
        self.assertTrue(windows[1]['turn_support']['spoken_choice'])
        for altered in (dict(evidence='今天星期几'),dict(evidence_type='C'),dict(evidence='你决定退出吗？'),
                        dict(evidence='我没有决定退出比赛'),dict(evidence='假如我决定退出比赛'),
                        dict(timing={'basis':'caption_context'}),dict(evidence='嗯')):
            self.assertEqual(edges(items[:2]+[dict(items[2],**altered)]+items[3:]),[0])
        self.assertEqual(edges([items[0],dict(items[1],evidence='摄像机切到看台'),*items[2:]]),[0])
        self.assertEqual(edges(items,protected=[(640,742)]),[0])
        self.assertEqual(edges(items,protected=[(755,1100)]),[0])
        self.assertEqual(edges(items[:3]+[dict(items[3],end_frame=924)]),[0])
        self.assertEqual(edges([dict(items[0],kind='light',score_kind='light'),*items[1:]]),[0,615,755])
        pause=cue(755,820,'silence','此处停乐',how='room')
        self.assertEqual(edges([*items[:3],dict(pause,score=False),dict(items[3],start_frame=820),items[4]]),[0])

    def test_one_shot_can_develop_without_changing_camera(self):
        opening=cue(0,720,'light','明天开庆祝会')
        a=cue(720,825,'melancholy','老人打开抽屉拿出一封信',view=(700,1000),how='carry')
        b=cue(825,955,'melancholy','老人捧信失声痛哭',view=(700,1000),how='carry',intensity=2)
        end=cue(955,1000,'light','门口的孩子笑着招手',view=(700,1000))
        self.assertEqual(edges([opening,a,b,end]),[0,720])
        for txt in ('镜头推近到信封','老人假装哭泣','脸上并没有泪水','他开心得流泪','老人手中信封与上图相同'):
            self.assertEqual(edges([opening,a,dict(b,evidence=txt),end]),[0])
        self.assertEqual(edges([opening,a,b,end],protected=[(803,926)]),[0])
        self.assertEqual(edges([opening,dict(a,end_frame=952),dict(b,start_frame=952),end]),[0])

    def test_terminal_shot_requires_real_outcome_and_a_playable_phrase(self):
        before=cue(0,465,'neutral','大家照常出门')
        ending=cue(465,590,'melancholy','车站近景，送行人掩面哭泣',view=(465,590))
        windows=ma.continuous_windows([before,ending],[],25)
        self.assertEqual([(w['start_frame'],w['end_frame']) for w in windows],[(0,465),(465,615)])
        self.assertTrue(mt.separate_reason(*windows))
        self.assertFalse(windows[-1]['hard_boundary'])
        for change in (dict(evidence='远处车站站台'),dict(evidence='他含泪笑着挥手'),dict(music_treatment='carry'),
                       dict(evidence_type='C'),dict(timing=dict(basis='edited_picture',picture_record_frames=[410,590])),
                       dict(timing=dict(basis='edited_picture',picture_record_frames=[465,507]))):
            self.assertEqual(edges([before,dict(ending,**change)]),[0])
        self.assertEqual(edges([before,ending],protected=[(566,590)]),[0])
        self.assertEqual(len(ma.continuous_windows([before,dict(ending,end_frame=520)],[],70)),1)

    def test_different_story_roles_and_same_mood(self):
        ending=cue(780,902,'reveal','他看到鉴定报告后恍然大悟',view=(780,902))
        self.assertEqual(edges([cue(0,780,'suspense','一直在查证'),ending]),[0,780])
        self.assertEqual(edges([cue(0,780,'reveal','此前已经认出他'),ending]),[0])
        self.assertEqual(edges([cue(0,780,'suspense','一直在查证'),
                                dict(ending,evidence='报告封面切到报告末页')]),[0])

    def test_equal_strength_can_keep_the_first_intent_and_new_performance(self):
        anchors=[ms.Anchor(a,b,observation=text,basis='edited_picture',picture={'start_frame':0,'end_frame':710})
                 for a,b,text in [(0,455,'孩子在沙滩玩耍'),(455,555,'他捡起一只旧贝壳'),
                                  (555,660,'男孩坐下来默默落泪'),(660,710,'镜头推向男孩')]]
        answers={i:ms.Verdict('light' if i==0 else 'melancholy',1,'情境核对',a.observation,
                              music=2 if i==3 else 1,evidence_key=f'F{a.at:05d}/V')
                 for i,a in enumerate(anchors)}
        with patch.object(ms,'_anchors',return_value=anchors),patch.object(ms,'_semantic',
                return_value=(answers,set(answers),dict(mode='local_context',windows=[]))):
            sections,_=ms.plan_sections({},'.',[],[],[],710)
        self.assertEqual([s['start_frame'] for s in sections],[0,455,555,660])
        self.assertEqual(sections[-1]['music_treatment'],'enter')
        self.assertEqual(edges(sections),[0,455])


if __name__=='__main__':
    main()
