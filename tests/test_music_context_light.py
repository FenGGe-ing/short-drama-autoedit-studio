"""Low-intensity banter, martial metadata and continuous cue handoffs."""
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
from local_evidence import cache_path, save
from music_arrangement import continuous_windows, scout_pool
from music_features import analysis_identity
from music_match import match_excerpt, metadata_fit


def recording(**labels):
    # A steady, playable instrumental with a stronger accent every two seconds.
    rows = [dict(at=i*.5, duration=.5, rms_db=-16., activity=.65, brightness=.16, bass=.4,
                 bass_floor=.32, speech_band=.12, entropy=.5, flux=1.1, attack_rate=2.,
                 attack_strength=1.2, layered_rate=2.5 if i%4==0 else 0., low_motion=.05)
            for i in range(16)]
    return dict(windows=rows, analyzed_seconds=8., truncated=False, embedded_labels=labels)


class LightMusicTests(unittest.TestCase):
    def test_martial_entrances_do_not_inherit_a_secondary_cheerful_tag(self):
        with patch('music_match.analyze') as decode:
            for description in ('战神登场 欢快', '轻松 战鼓', '喜剧 军乐', 'cheerful war drums'):
                with self.subTest(description=description):
                    self.assertLess(metadata_fit(description,'light'),0)
                    match = match_excerpt({},'take.wav',8,dict(kind='轻松喜悦',intensity=1),'.',
                                          description=description)
                    self.assertFalse(match['appropriate'])
                    self.assertIn('登场',match['reason'])
            named = match_excerpt({},'英雄出场.wav',8,dict(kind='light'),'.',description='欢快')
            self.assertFalse(named['appropriate'])
            decode.assert_not_called()
        with patch('music_match.analyze',return_value=recording(title='Military March')):
            hidden = match_excerpt({},'take.wav',8,dict(kind='light'),'.',description='欢快')
            self.assertFalse(hidden['appropriate'])

    def test_broad_catalog_style_alone_is_not_a_veto(self):
        self.assertGreater(metadata_fit('热血·大场面 温情','warmth'),0)
        self.assertGreater(metadata_fit('男频战神 欢快','light',intensity=1),0)
        self.assertEqual(metadata_fit('未分类','light',intensity=1),0)
        self.assertEqual(metadata_fit('《日常》影视原声 欢快','light',intensity=1),
                         metadata_fit('影视原声 欢快','light',intensity=1))

    def test_gentle_dual_tags_reach_shortlist_but_broad_comedy_is_still_playable(self):
        gentle = partial(metadata_fit,intensity=1)
        self.assertGreater(gentle('日常 轻松','light'),gentle('轻松 搞笑','light'))
        self.assertGreater(gentle('温暖 欢快','light'),gentle('欢快 战歌','light'))
        self.assertGreater(metadata_fit('搞笑 轻松','light',intensity=4),0)
        candidates = [dict(path=Path(folder)/'sample.wav',description=label,explicit=False,previous=False)
                      for folder,label in [('a','战歌 欢快'),('b','轻松 搞笑'),('c','日常 轻松')]]
        chosen = scout_pool(candidates,dict(kind='light'),1,gentle,limit=1)
        self.assertEqual(chosen,[candidates[-1]])

    def test_accent_preference_scales_with_intensity_and_never_weakens_a_real_fight(self):
        with patch('music_match.analyze',return_value=recording()):
            def pick(kind,power,label):
                return match_excerpt({},'take.wav',8,dict(kind=kind,intensity=power),'.',description=label)
            soft = pick('light',1,'欢快')
            self.assertTrue(soft['appropriate'])
            self.assertGreater(soft['score_components']['forceful_hits'],0)
            self.assertNotIn('forceful_hits',pick('light',3,'搞笑')['score_components'])
            for kind,label in [('action','战斗 战鼓'),('danger','追击'),('conflict','对峙 弦乐')]:
                with self.subTest(kind=kind):
                    active = pick(kind,3,label)
                    self.assertTrue(active['appropriate'],active['reason'])
                    self.assertGreater(active['metadata_fit'],0)
                    if kind!='danger':
                        self.assertNotIn('forceful_hits',active['score_components'])

    def test_legacy_light_cache_cannot_reintroduce_the_rejected_choice(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            track=root/'sample.wav'
            ffmpeg=root/'ffmpeg'
            track.touch()
            ffmpeg.touch()
            job=dict(evidence_cache=str(root/'source-v1'),ffmpeg=str(ffmpeg))
            section=dict(kind='light',intensity=1)
            description='欢快 战鼓'
            key=[analysis_identity(job,track),8.,description,['light',1,None,None,None]]
            old=cache_path(job,'music-match-v2',key)
            save(old,dict(mode='measured_excerpt',appropriate=True,score=0.,features={},reason='old',
                          start_s=0.,duration_s=8.))
            args=(job,track,8,section,root)
            result=match_excerpt(*args,description=description)
            self.assertFalse(result['appropriate'])
            with patch('music_match._match_excerpt',side_effect=AssertionError):
                self.assertEqual(match_excerpt(*args,description=description),result)

    def test_matching_secondary_tone_in_a_gentle_bed_is_not_a_penalty(self):
        def label(other, intensity=1):
            shape=[dict(start_offset_frame=0,end_offset_frame=100,kind='neutral',intensity=1),
                   dict(start_offset_frame=100,end_offset_frame=200,kind=other,intensity=intensity)]
            section=dict(kind='neutral',intensity=intensity,section_shape=shape)
            return match_excerpt({},'take.wav',8,section,'.',description='日常 欢快')['metadata_fit']
        with patch('music_match.analyze',return_value=recording()):
            plain=metadata_fit('日常 欢快','neutral')
            self.assertGreater(label('light'),plain)
            self.assertEqual(label('argument'),plain)
            self.assertEqual(label('light',3),plain)


def section(a,b,kind,intensity=1):
    return dict(start_frame=a,end_frame=b,kind=kind,score_kind=kind,intensity=intensity,scene='厅内',
                score=True,carry=False,trigger_line=1,reason='场景变化')


def beat(at,speaker,line):
    return dict(record_start_s=at/25,speaker=speaker,line=line,scene='厅内')


class GentleHandoffTests(unittest.TestCase):
    def setUp(self):
        self.sections=[section(0,500,'argument',3),section(500,760,'neutral'),
                       section(760,1250,'light'),section(1250,1800,'neutral')]
        self.beats=[beat(500,'甲（工作汇报）',1),beat(560,'乙（温和亲切）',2),
                    beat(665,'丙（轻松自然）',3),beat(760,'乙（含笑）',4)]

    def test_a_settled_conversation_moves_one_existing_handoff_and_keeps_the_budget(self):
        original=continuous_windows(self.sections,[],32)
        moved=continuous_windows(self.sections,[],32,story_beats=self.beats)
        self.assertEqual([x['start_frame'] for x in original],[0,760,1250])
        self.assertEqual([x['start_frame'] for x in moved],[0,560,1250])
        self.assertEqual([x['end_frame'] for x in moved],[560,1250,1832])
        self.assertEqual(moved[1]['trigger_line'],2)
        self.assertEqual(moved[0]['render_end']-moved[1]['render_start'],30)
        self.assertEqual(moved[1]['section_shape'][0]['kind'],'neutral')
        self.assertEqual(self.sections[2]['start_frame'],760)

    def test_no_change_for_one_speaker_an_interruption_or_a_different_scene(self):
        for last in ('乙（含笑）','丙（怒气冲冲）','轻松','丙'):
            with self.subTest(last=last):
                beats=[*self.beats]
                beats[2]=dict(beats[2],speaker=last)
                self.assertEqual(continuous_windows(self.sections,[],32,story_beats=beats)[1]['start_frame'],760)
        for overrides in (dict(carry=True),dict(score=False),dict(scene='室外'),dict(intensity=3)):
            with self.subTest(overrides=overrides):
                rows=[*self.sections]
                rows[1]=dict(rows[1],**overrides)
                self.assertEqual(continuous_windows(rows,[],32,story_beats=self.beats),
                                 continuous_windows(rows,[],32))

    def test_action_or_marked_entrances_stay_locked(self):
        for kind in ('action','danger'):
            rows=[section(0,500,kind,4),*self.sections[1:]]
            self.assertEqual(continuous_windows(rows,[],32,story_beats=self.beats),
                             continuous_windows(rows,[],32))
        markers=[dict(frame=760)]
        self.assertEqual(continuous_windows(self.sections,[],32,markers,story_beats=self.beats),
                         continuous_windows(self.sections,[],32,markers))


if __name__=='__main__':
    unittest.main()
