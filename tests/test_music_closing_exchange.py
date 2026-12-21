"""Final passage evidence after the cached music analysis. No model or media required."""
from pathlib import Path
import sys
from unittest import TestCase, main

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_arrangement as ma
from music_turn import separate_reason
from tests.test_music_evidence_turns import part


def closing():
    return [part(0,648,'suspense','到底谁拿走了那份材料'),
            part(648,762,'warmth','队员冲进雨中，扶起倒地的老人',view=(480,880)),
            part(762,880,'warmth','我们送您安全回去',how='carry')]


class ClosingExchangeTests(TestCase):
    def test_reaction_followed_by_another_shot_requires_real_speech_and_no_protected_gap(self):
        rows=[part(0,550,'warmth','这真是一个好日子'),
              part(550,590,'reveal','男孩震惊地收起手里的信',view=(535,590)),
              part(590,735,'neutral','经理继续发言',how='carry'),
              part(735,800,'suspense','老人神情紧张地盯着门口',view=(735,800)),
              part(800,970,'neutral','台上继续发言',how='carry')]
        rows[3]['timing']['basis']='edited_picture_cut'
        def starts(**kw):
            return [w['start_frame'] for w in ma.continuous_windows(rows,[],0,**kw)]
        self.assertIn(550,starts(spoken_turns={556}))
        self.assertNotIn(550,starts(spoken_turns={600}))
        self.assertNotIn(550,starts(spoken_turns={556},protected=[(650,675)]))
        rows[3]['timing']['basis']='edited_picture'
        self.assertNotIn(550,starts(spoken_turns={556}))

    def test_recent_change_of_location_still_leaves_two_phrases(self):
        start,view,voice=closing()
        rows=[dict(start,end_frame=235),dict(view,start_frame=235,end_frame=349,
              timing=dict(basis='edited_picture',picture_record_frames=[220,490])),
              dict(voice,start_frame=349,end_frame=467)]
        self.assertEqual([w['start_frame'] for w in ma.continuous_windows(rows,[],0)],[0,235])

    def test_distinct_action_and_recorded_speech_change_direction_at_equal_strength(self):
        for provider in ('local_model','api_model'):
            rows=[dict(s,decision_source=provider) for s in closing()]
            left,right=ma.continuous_windows(rows,[],0)
            self.assertEqual((left['intensity'],right['intensity']),(1,1))
            self.assertEqual((left['end_frame'],right['start_frame'],right['end_frame']),(648,648,880))
            self.assertEqual(right['turn_support']['closing_action_speech_frames'],232)
            self.assertTrue(separate_reason(left,right))
            self.assertFalse(right['hard_boundary'])

    def test_located_action_after_dialogue_can_also_confirm_a_darker_ending(self):
        rows=[part(0,410,'light','一切照常就好'),
              part(410,505,'suspense','原件究竟去了哪里'),
              dict(part(505,630,'suspense','他找到封条下的另一封信',how='carry'),evidence_type='A1',
                   timing=dict(basis='located_action',picture_record_frames=[431,630]))]
        self.assertEqual([w['start_frame'] for w in ma.continuous_windows(rows,[],0)],[0,410])
        rows[2]['timing']['basis']='source_cut_estimate'
        self.assertEqual(len(ma.continuous_windows(rows,[],0)),1)

    def test_unconfirmed_action_and_caption_cannot_supply_the_other_half(self):
        start,view,voice=closing()
        for change in (dict(evidence='女子微笑，镜头缓慢拉近'),dict(evidence='她没找到原件'),
                       dict(evidence='他准备扶起朋友'),dict(evidence='他假装拥抱对方'),
                       dict(timing=dict(basis='edited_picture',picture_record_frames=[488,665])),
                       dict(music_treatment='carry')):
            self.assertEqual(len(ma.continuous_windows([start,dict(view,**change),voice],[],0)),1)
        for change in (dict(evidence='嗯'),dict(evidence_type='C'),dict(timing=dict(basis='caption_context')),
                       dict(evidence=view['evidence'])):
            self.assertEqual(len(ma.continuous_windows([start,view,dict(voice,**change)],[],0)),1)

    def test_no_short_return_freeze_or_original_audio_promotion(self):
        start,view,voice=closing()
        self.assertEqual(len(ma.continuous_windows([start,view,dict(voice,end_frame=792)],[],130)),1)
        self.assertEqual(len(ma.continuous_windows([start,view,voice],[],0,protected=[(700,744)])),1)
        self.assertEqual(len(ma.continuous_windows([start,view,voice,dict(start,start_frame=880,end_frame=1000)],[],0)),1)
        self.assertEqual(len(ma.continuous_windows([dict(start,kind='light',score_kind='light'),view,voice],[],0)),1)


if __name__=='__main__':
    main()
