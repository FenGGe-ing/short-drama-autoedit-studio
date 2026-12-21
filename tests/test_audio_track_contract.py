from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from audio_track_contract import FIXED_NAMES,expected_names,new_plan,role_tracks


def clip(start,length=1,**fields):
    return dict(record_start_s=start,source_in_s=0,source_out_s=length,**fields)


def transition(first,last,kind='crossfade',identifier='t1'):
    return dict(id=identifier,kind=kind,start_frame=first,end_frame=last,anchor_frame=(first+last)//2)


class AudioTrackContractTests(unittest.TestCase):
    def test_declares_six_tracks_even_when_there_is_no_audio(self):
        plan=new_plan(dict(segments=[clip(0,has_audio=False)]),False)
        self.assertEqual(list(plan['track_names']['audio'].values()),
                         ['同期原声 1','同期原声 2','配乐 1','配乐 2','音效 1','音效 2'])

    def test_adjacent_dialogue_stays_on_a1_and_tail_stays_on_a6(self):
        plan=new_plan(dict(timeline_frames=150,dialogue_segments=[clip(0),clip(1),clip(2)],
                           audio=[clip(0,2,role='music'),clip(2,2,role='music'),clip(4,2,role='music'),
                                  clip(5.5,.4,role='sfx')]),True)
        self.assertEqual(plan['audio_track_contract']['version'],3)
        self.assertEqual([row['track'] for row in plan['dialogue_segments']],[1,1,1])
        self.assertEqual([row['track'] for row in plan['audio']],[3,4,3,5])
        self.assertEqual(role_tracks(plan,True)['片尾原声'],6)
        plan['audio'][0]['track']=2
        with self.assertRaisesRegex(ValueError,'片段用途不符'):
            expected_names(plan,True)

    def test_verified_source_overlap_uses_a2_and_derives_native_fades(self):
        first,second=transition(20,25),transition(40,45,identifier='t2')
        plan=new_plan(dict(dialogue_segments=[clip(0,transition_out=first),
                      clip(.8,1,transition_in=first,transition_out=second),
                      clip(1.6,1,transition_in=second), clip(2.6)]),False)
        sound=plan['dialogue_segments']
        self.assertEqual([row['track'] for row in sound],[1,2,1,1])
        self.assertEqual([row.get('native_fades') for row in sound],[
            {'fade_in':0,'fade_out':5},{'fade_in':5,'fade_out':5},{'fade_in':5,'fade_out':0},None])
        self.assertEqual(new_plan(plan,False),plan)
        sound[-1]['track']=2
        with self.assertRaisesRegex(ValueError,'无交叠的同期声须在 A1'):
            expected_names(plan,False)

    def test_source_overlaps_need_matching_boundaries_and_two_sides(self):
        complete=transition(20,25)
        for sound,message in [
            ([clip(0),clip(.8)],'未标注的交叠'),
            ([clip(0,transition_out=complete),clip(.8)],'一致的进出标注'),
            ([clip(0,transition_out=complete),clip(.8,transition_in=dict(complete,anchor_frame=24))],'一致的进出标注'),
            ([clip(0,transition_out=complete),clip(1,transition_in=complete)],'真实交叠'),
            ([clip(0,transition_out=complete),clip(.8,transition_in=complete,has_audio=False)],'无声素材'),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError,message):
                new_plan(dict(dialogue_segments=sound),False)

    def test_a_third_simultaneous_source_is_rejected(self):
        first,second=transition(20,35),transition(30,45,identifier='t2')
        sound=[clip(0,1.4,transition_out=first),clip(.8,1,transition_in=first,transition_out=second),
               clip(1.2,1,transition_in=second)]
        with self.assertRaisesRegex(ValueError,'最多允许两段'):
            new_plan(dict(dialogue_segments=sound),False)

    def test_music_transition_lengths_must_agree_with_native_fades(self):
        crossfade=transition(20,25)
        beat_cut=transition(45,45,'beat_cut','t2')
        tracks=[clip(0,role='music',transition_out=crossfade,native_fades=dict(fade_in=1,fade_out=5)),
                clip(.8,role='music',transition_in=crossfade,transition_out=beat_cut,
                     native_fades=dict(fade_in=5,fade_out=0)),
                clip(1.8,role='music',transition_in=beat_cut,native_fades=dict(fade_in=0,fade_out=3))]
        plan=new_plan(dict(audio=tracks),False)
        self.assertEqual([row['track'] for row in plan['audio']],[3,4,3])
        plan['audio'][2]['native_fades']['fade_in']=1
        with self.assertRaisesRegex(ValueError,'原生淡化帧数与转场范围不符'):
            expected_names(plan,False)

    def test_second_effect_lane_does_not_overwrite_the_tail(self):
        draft=dict(timeline_frames=250,audio=[clip(1,2,role='环境声'),clip(2,2,role='sfx'),
                                                clip(9,.8,role='sfx'),clip(9.4,.4,role='sfx')])
        self.assertEqual([r['track'] for r in new_plan(draft,False)['audio']],[5,6,5,6])
        with self.assertRaisesRegex(ValueError,'无法在指定音轨内放置'):
            new_plan(draft,True)

    def test_overlapping_effects_can_exchange_lanes_before_the_tail(self):
        # A6 carries the ending from frame 227. The previous chain can finish on A6.
        draft=dict(timeline_frames=250,audio=[clip(1,role='sfx'),clip(6,1.2,role='sfx'),
                     clip(7,1.2,role='环境声'),clip(8,1.08,role='sfx'),clip(9,.8,role='sfx')])
        plan=new_plan(draft,True)
        self.assertEqual([row['track'] for row in plan['audio']],[5,6,5,6,5])
        self.assertEqual([row['track'] for row in new_plan(draft,False)['audio']],[5,5,6,5,6])
        self.assertTrue(all('track' not in row for row in draft['audio']))

    def test_accepted_legacy_layout_is_preserved_when_retried(self):
        plan=dict(segments=[clip(0)],audio=[clip(0,role='music',track=2)],
                  track_names={'audio':{'1':'同期原声 1','2':'配乐 1','3':'片尾原声 1'}},
                  audio_track_contract={'version':1,'tail_has_audio':True})
        self.assertEqual(new_plan(plan,True),plan)

    def test_accepted_fixed_version_2_retains_its_explicit_tracks(self):
        plan=dict(dialogue_segments=[clip(0,track=1),clip(1,track=2),clip(2,track=1)],
                  track_names={'audio':FIXED_NAMES.copy()},
                  audio_track_contract={'version':2,'tail_has_audio':False})
        self.assertEqual(new_plan(plan,False),plan)


if __name__=='__main__':
    unittest.main()
