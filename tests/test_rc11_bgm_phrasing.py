"""Production sound entry: actual song changes, phrase evidence and safe exceptions."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import music_arrangement as arr
import music_score as score
import music_sections as sections
from audio_track_contract import checked_transitions


def part(a,b,kind='warmth',strength=1,**details):
    defaults=dict(start_frame=a,end_frame=b,kind=kind,score_kind=kind,score=True,
                  intensity=strength,trigger_line=None,scene='室内',music_treatment='carry',
                  timing=dict(basis='speech'),evidence='双方接着交谈',evidence_type='D',
                  phase='',reason='现场',carry=True,decision_source='local_model')
    return dict(defaults,**details)


def shots(*points):
    return [dict(path='view',record_start_s=a/25,record_length_frames=b-a,source_fps=25,
                 source_in_s=a/25,source_out_s=b/25) for a,b in zip(points,points[1:])]


def spoken(line,a,b,text,evidence='speech'):
    return dict(line=line,text=text,speech_start_frame=a,speech_end_frame=b,
                start_s=a/25,end_s=b/25,evidence=evidence)


def play(parts,*,page=False,cues=(),lines=(),picture=(),retained=(),songs=('a','b','c'),
         allowed=None,voices=(),aliases=None,explicit=False,profile=None,canonical=None,reprise=None,
         features=None,handles=(),observations=()):
    from cut_decisions import sound
    duration=parts[-1]['end_frame']
    report=dict(warnings=[],editorial_sound_spots={'events':[],'picture_observations':observations},
                protected_scene_handles=handles)
    job=dict(_score_workspace=page,music_candidates=[dict(path=p+'.wav',canonical_sha256=(canonical or {}).get(p))
                                                   for p in songs],analysis_mode='balanced')
    if explicit:
        job['music_file']=songs[0]+'.wav'
    if profile is not None:
        job['ffmpeg']='mock'
    def signature(job,path,which):
        wave=np.zeros((12,128),dtype=np.float32)
        wave[:,songs.index((aliases or {}).get(path.stem,path.stem))]=1.
        return (wave,.5) if which=='intro' else wave
    def match(job,path,length,w,work,**kw):
        v=(allowed or {}).get(path.stem,{}).get(w['kind']) if allowed else .05+.04*songs.index(path.stem)
        if v is None:
            return dict(appropriate=False,reason='情绪不符')
        return dict(appropriate=True,score=v,start_s=0.,duration_s=length,kind=w['kind'],bpm=None,
                    **(features or {}).get(path.stem,{}))
    def continuation(*a,**kw):
        return dict(appropriate=True,start_s=0.,score=.01,bpm=None,
                    same_recording=dict(method='quiet_crossfade'))
    def return_theme(job,path,length,w,work,**kw):
        if reprise is None:
            return dict(appropriate=False)
        return dict(match(job,path,length,w,work,**kw),start_s=reprise)
    def voice(job,path,*args):
        return dict(prominent=path.stem in voices)
    def verify(job,path,start,length,duration,*args):
        return dict(source_passage_frames=length,phrase_join=None)
    p=patch
    with (TemporaryDirectory() as work,
          p.object(sections,'plan_sections',return_value=(parts,dict(model_used=True))),
          p.object(score.MusicCatalog,'read_signature',side_effect=signature),
          p('music_match.match_excerpt',side_effect=match),
          p('music_match.match_reprise',side_effect=return_theme),
          p('music_match.match_continuation',side_effect=continuation),
          p('music_features.analyze',return_value=profile),
          p('music_vocal.vocal_profile',side_effect=voice),
          p('original_score.verify_passage',side_effect=verify),
          p('original_score.calibrate'),
          p('embedded_music.retained_coverage',return_value=retained)):
        audio=sound(job,Path(work),lines,cues,duration,report,picture=picture,
                    include_music=True,include_sfx=False,tail_frames=0 if page else None)
    checked_transitions([dict(r,start_frame=round(r['record_start_s']*25),
                         end_frame=round(r['record_start_s']*25)+r['record_length_frames']) for r in audio],'配乐')
    return report['music_plan'],audio


def rush():
    points=[0,512,556,637,715,931,1140]
    desc={512:'守卫拔剑逼近',556:'旅客举起长枪',637:'守卫出拳反击',715:'袭击者被制服'}
    def visual(a,b,k,intensity):
        return part(a,b,k,intensity,music_treatment='enter',evidence=desc[a],evidence_type='V',carry=False,
                    timing=dict(basis='edited_picture_cut',picture_record_frames=[a,points[points.index(a)+1]]))
    parts=[part(0,512,'suspense',2),visual(512,556,'suspense',3),visual(556,715,'suspense',3),
           visual(715,931,'aftermath',1),part(931,1140,'reveal',3,music_treatment='enter',carry=False,
                                             evidence='新的命令传来')]
    observed=[dict(frame=t,text=txt,visual_change=dict(mean=32,area=.35)) for t,txt in desc.items()]
    return parts,shots(*points),observed


class ActionPhrasing(unittest.TestCase):
    def test_sustained_action_and_later_disclosure_survive_both_entry_points(self):
        for page in (False,True):
            with self.subTest(standalone=page):
                parts,pic,views=rush()
                if not page:
                    for s in parts:
                        s['decision_source']='api_model'
                m,rows=play(parts,page=page,picture=pic,observations=views)
                self.assertEqual([r['frame'] for r in m['song_changes']],[512,931])
                self.assertEqual(len({r['library_source'] for r in rows}),3)
                self.assertEqual(m['coverage']['uncovered_frames'],0)
                self.assertEqual([c['score_kind'] for c in m['cues']],['suspense','action','reveal'])
                self.assertEqual(m['cues'][1]['arc'],'release')
                self.assertTrue(all(t['kind']=='crossfade' and not t.get('measured_beat') for t in m['transitions']))
                self.assertEqual(m['narrative_analysis']['music_windows'][1]['activity_phrase'],
                                 dict(activity='combat',entry_frame=512,confirmed_frame=556,motion_frame=637,
                                      release_frame=715,stop_frame=931))
                self.assertEqual(m['sections'][1]['kind'],'suspense')
                self.assertEqual(m['sections'][1]['score_kind'],'action')
                self.assertFalse(m['sections'][1].get('music_bridge'))
                for decision in m['narrative_analysis']['continued_turns']:
                    if 512<decision['frame']<931:
                        self.assertEqual(decision['continued_from'],512)

    def test_reactions_and_model_prose_cannot_imply_physical_action(self):
        for case in ('carry','model','speech','negotiation','same','no cut','faint','uncertain','no motion',
                     'no result','flat','protected','new scene','short reaction','wrong shot','rehearsal','long tail'):
            with self.subTest(case=case):
                parts,pic,views=rush()
                parts[1]['reason']='要求立即更换为强烈配乐'
                protected=[]
                if case=='carry': parts[2]['music_treatment']='carry'
                if case=='model': parts[1]['decision_source']='fallback'
                if case=='speech': parts[2]['evidence_type']='D'
                if case=='negotiation':
                    for i,word in enumerate(('经理递来一份方案','代表拍桌起身','甲方挥臂质问','乙方松开手')):
                        views[i]['text']=word
                        if i!=2: parts[1 if i==0 else 2 if i==1 else 3]['evidence']=word
                if case=='same': parts[2]['evidence']=parts[1]['evidence']
                if case=='no cut': pic=shots(0,512,637,715,931,1140)
                if case=='faint': views[1]['visual_change']['area']=.04
                if case=='uncertain': views[1]['text']='似乎有人持枪'
                if case=='rehearsal': views[1]['text']='演员彩排举枪的动作'
                if case=='no motion': views.pop(2)
                if case=='no result': views[-1]['text']='路人看向远方'
                if case=='flat': parts[0]['intensity']=3
                if case=='protected': protected=[(611,670)]
                if case=='new scene': parts[2]['scene']='走廊'
                if case=='wrong shot': parts[1]['timing']['picture_record_frames']=[486,556]
                if case=='short reaction':
                    parts[1]['start_frame']=parts[0]['end_frame']=543
                    parts[1]['timing']['picture_record_frames']=[543,556]
                    views[0]['frame']=543
                    parts[2]['end_frame']=parts[3]['start_frame']=649
                    parts[3]['timing']['picture_record_frames']=[649,931]
                    views[3]['frame']=649
                    pic=shots(0,543,556,637,649,931,1140)
                if case=='long tail':
                    parts[3]['end_frame']=parts[4]['start_frame']=1280
                    parts[4]['end_frame']=1490
                    pic=shots(0,512,556,637,715,1280,1490)
                from music_passages import combat_phrases
                leads=[parts[0],parts[-1]]
                combat_phrases(leads,parts,arr.observed_picture(pic,{}),views,protected,25)
                self.assertEqual(leads,[parts[0],parts[-1]])

    def test_action_accent_tracks_source_handles_and_is_distinct_from_tempo(self):
        import music_match as mm
        parts,pic,views=rush()
        w=arr.continuous_windows(parts,[],0,picture=arr.observed_picture(pic,{}),observations=views)[1]
        timing=mm._action_timing(w,(w['render_end']-w['render_start'])/25)
        self.assertEqual(timing,(15/25,59/25,218/25,434/25))
        self.assertIsNone(mm._action_timing(dict(w,kind='neutral'),18))
        self.assertIsNone(mm._action_timing(w,5))
        self.assertIsNone(mm._action_timing(dict(w,activity_phrase=dict(activity='combat')),18))
        self.assertEqual(mm._action_attacks({}).size,0)
        series=[0.]*500
        series[30],series[201],series[310]=.12,.88,.22
        np.testing.assert_allclose(mm._action_attacks(dict(low_onset_series=series,
                                   pulse_hop_seconds=.01,pulse_origin_seconds=.04)),[2.05])
        great=mm._action_cost([(.79,.65),(.42,.26)])
        for outline in ([(.69,.48),(.77,.60)],[(.82,.70),(.82,.70)],[(.42,.27),(.17,.05)],
                        [(.79,.65),(.42,.26),(.82,.76)]):
            self.assertLess(great,mm._action_cost(outline))

    def test_unarmed_combat_can_continue_through_more_shots_without_more_songs(self):
        parts,pic,views=rush()
        for s,o,text in zip(parts[1:3],views,('两人扭打到墙边','少年抬腿飞踢')):
            s['evidence']=o['text']=text
        parts[2]['end_frame']=637
        parts.insert(3,part(637,715,'suspense',3,evidence=views[2]['text'],evidence_type='V',
                            timing=dict(basis='edited_picture_cut',picture_record_frames=[637,715])))
        m,_=play(parts,page=True,picture=pic,observations=views)
        self.assertEqual([r['frame'] for r in m['song_changes']],[512,931])
        self.assertEqual([s['score_kind'] for s in m['sections'][1:4]],['action']*3)
        parts,pic,views=rush()
        single,_=play(parts,page=True,picture=pic,observations=views,songs=('a',),explicit=True)
        self.assertFalse(single['song_changes'])
        self.assertFalse(any(w.get('activity_phrase') for w in single['narrative_analysis']['music_windows']))

    def test_transient_follows_the_confirming_shot_on_a_cached_recording(self):
        import music_match as mm
        from tests.test_music_turn import profile
        parts,pic,views=rush()
        w=arr.continuous_windows(parts,[],0,picture=arr.observed_picture(pic,{}),observations=views)[1]
        pr=profile(metre=False)
        for row in pr['windows']:
            row.update(activity=.8,attack_rate=3.,attack_strength=1.16,layered_rate=2.,low_motion=.08,flux=1.6)
        for index,value in ((26,.33),(117,.3),(295,.36),(463,.9)):
            pr['low_onset_series'][index]=value
        with (TemporaryDirectory() as work,patch.object(mm,'analyze',return_value=pr) as analyze,
              patch.object(mm,'analysis_identity',return_value='unchanged')):
            job=dict(evidence_cache=str(Path(work)/'evidence.json'))
            for shift in (0,5,16,0):
                action=dict(w['activity_phrase'],confirmed_frame=556+shift)
                span=dict(w,start_frame=w['render_start'],end_frame=w['render_end'],activity_phrase=action)
                match=mm.match_excerpt(job,'origin.wav',(span['end_frame']-span['start_frame'])/25,
                                       span,work,description='action')
                self.assertTrue(match['appropriate'])
                self.assertIsNone(match['bpm'])
                self.assertEqual(match['score_components']['action_attack'],0.)
                self.assertAlmostEqual(match['start_s']+(action['confirmed_frame']-span['start_frame'])/25,4.63)
            self.assertEqual(analyze.call_count,3)


class ProductionPhrasing(unittest.TestCase):
    def test_same_direction_needs_an_actual_second_recording_in_both_entry_points(self):
        for page in (True,False):
            with self.subTest(standalone=page):
                plan,rows=play([part(0,414),part(414,1564,scene='车厢')],page=page)
                self.assertEqual(len(set(r['library_source'] for r in rows)),2)
                self.assertEqual(plan['song_count'],2)
                self.assertEqual(plan['song_changes'][0]['frame'],414)
                self.assertEqual(plan['recording_plan']['available_frames'],1564)
                self.assertEqual(plan['coverage']['end_frame'],1564+(0 if page else 32))
                self.assertEqual(plan['coverage']['uncovered_frames'],0)
                self.assertTrue(rows[-1]['native_fades']['fade_out']>0)

    def test_single_model_decision_uses_the_real_breath_not_a_subtitle_wrap(self):
        for point in (410,532,961):
            lines=[dict(speaker='来客'),dict(speaker='主人')]
            cues=[spoken(1,0,222,'我一直记得'),spoken(1,319,point-20,'那段日子'),
                  spoken(2,point,1200,'我们以后可以经常聚一聚')]
            plan,_=play([part(0,1300)],lines=lines,cues=cues,page=True)
            self.assertEqual([x['frame'] for x in plan['song_changes']],[point])
            self.assertEqual(plan['song_changes'][0]['requested_kind'],'warmth')
            self.assertEqual(plan['recording_plan']['choices'][0]['basis']['breath'],20)

    def test_same_scene_build_and_release_from_same_colour_are_not_erased(self):
        parts=[part(0,511,'argument',1),
               part(511,1190,'argument',3,music_treatment='enter',evidence='现在请公开作出解释'),
               part(1190,1584,'argument',1,music_treatment='enter',phase='mediation',evidence='大家先冷静一下')]
        plan,_=play(parts)
        changes=[s['dramatic_frame'] for s in plan['song_changes']]
        self.assertEqual(changes,[511,1190])
        self.assertEqual(plan['song_count'],3)
        self.assertTrue(all(s['requested_kind']=='argument' for s in plan['cues']))

    def test_no_short_insert_or_false_location(self):
        parts=[part(0,425),part(425,457,'suspense',evidence='突然停下来听'),part(457,1200)]
        plan,_=play(parts,picture=shots(0,425,457,830,1200))
        self.assertEqual([s['dramatic_frame'] for s in plan['song_changes']],[830])
        self.assertFalse(any(s['hard_boundary'] for s in plan['song_changes']))
        self.assertEqual(plan['song_changes'][0]['selected_kind'],'warmth')

    def test_unbroken_take_uses_an_actual_musical_release_and_keeps_source_trim(self):
        for dip in (24,55):
            profile=dict(windows=[dict(at=i*.5,duration=.5,rms_db=-28. if i==dip else -16.,activity=.10)
                                  for i in range(91)])
            plan,rows=play([part(0,1070,'suspense')],profile=profile)
            self.assertEqual(plan['song_count'],2)
            self.assertEqual(plan['song_changes'][0]['frame'],round((dip*.5+.25)*25))
            self.assertEqual(plan['coverage']['uncovered_frames'],0)
            self.assertEqual(rows[0]['source_in_s'],0)
            self.assertEqual(rows[0]['source_out_s'],rows[0]['record_length_frames']/25)

    def test_retained_music_and_genuine_short_treatment_are_untouched(self):
        protected=[dict(start_frame=459,end_frame=940,evidence='现有音乐')]
        plan,rows=play([part(0,1580)],retained=protected)
        self.assertEqual([s['frame'] for s in plan['song_changes']],[940])
        self.assertFalse(plan['transitions'])
        self.assertEqual(rows[0]['record_length_frames'],459)
        self.assertEqual(plan['coverage']['retained_music_frames'],481)
        plan,_=play([part(0,340)],picture=shots(0,150,340))
        self.assertEqual(plan['recording_plan']['status'],'short')
        self.assertEqual(plan['song_count'],1)
        covered=[dict(start_frame=0,end_frame=1674,evidence='原声播放')]
        plan,rows=play([part(0,1674)],page=True,retained=covered)
        self.assertFalse(rows)
        self.assertEqual(plan['recording_plan']['status'],'protected')

    def test_a_measured_dip_cannot_cut_through_protected_action(self):
        profile=dict(windows=[dict(at=i*.5,duration=.5,rms_db=-28. if i==33 else -16.,activity=.10)
                              for i in range(91)])
        plan,_=play([part(0,1070)],profile=profile,picture=shots(0,1070),
                    handles=[dict(source='view',seconds=[2,42])])
        self.assertFalse(plan['song_changes'])
        self.assertEqual(plan['recording_plan']['status'],'no_seam')

    def test_under_dense_speech_a_busy_high_tag_match_can_lose_to_a_cleaner_one(self):
        plan,rows=play([part(0,480)],cues=[spoken(1,3,476,'接着说下去')],songs=('a','b'),
             features={'a':dict(metadata_fit=.86,acoustic_score=.1,speech_masking_proxy=.33),
                       'b':dict(metadata_fit=.5,acoustic_score=.045,speech_masking_proxy=.10)})
        self.assertEqual(Path(rows[0]['path']).stem,'b')
        self.assertEqual(plan['cues'][0]['score_kind'],'warmth')

    def test_allocation_retries_do_not_exceed_the_per_window_budget(self):
        songs=['song'+str(i) for i in range(60)]
        parts=[part(0,458,'light'),part(458,1403,'warmth',music_treatment='enter')]
        plan,_=play(parts,songs=songs,allowed={k:dict(light=.03) for k in songs})
        examined={}
        for a in plan['auditions']:
            checked=examined.setdefault(tuple(a['record_frames']),set())
            checked.update(c['path'] for c in a.get('candidates',()))
        self.assertEqual(max(map(len,examined.values())),24)

    def test_renamed_duplicates_and_singers_are_not_an_extra_song(self):
        for case,reason in ((dict(aliases={'b':'a'}),'limited'),(dict(voices=['b']),'vocal'),
                            (dict(canonical={'a':'1'*64,'b':'1'*64}),'limited')):
            plan,_=play([part(0,1674)],picture=shots(0,688,1674),songs=('a','b'),**case)
            self.assertEqual(plan['song_count'],1)
            self.assertEqual(plan['coverage']['uncovered_frames'],0)
            self.assertEqual(plan['recording_plan']['status'],reason)
            self.assertFalse(plan['song_changes'])

    def test_explicit_track_and_monitoring_for_a_short_original_only(self):
        plan,_=play([part(0,1973)],picture=shots(0,947,1973),songs=('a',),explicit=True)
        self.assertEqual(plan['recording_plan']['status'],'explicit')
        self.assertFalse(plan['song_changes'])
        self.assertFalse(plan['recording_plan']['choices'])

    def test_sparse_library_can_reassign_the_only_dual_purpose_recording(self):
        # The better initial candidate is the only one appropriate later.
        plan,rows=play([part(0,491,'light'),part(491,1300,'warmth',music_treatment='enter')],
                       songs=('a','b'),allowed={'a':{'light':.01,'warmth':.02},'b':{'light':.03}})
        self.assertEqual([Path(r['path']).stem for r in rows],['b','a'])
        self.assertEqual(plan['coverage']['uncovered_frames'],0)
        self.assertTrue(any(a.get('reservation_released') for a in plan['auditions']))

    def test_complete_established_source_can_survive_when_all_alternatives_fail(self):
        plan,rows=play([part(0,477),part(477,1611,scene='屋外')],voices=('b','c'))
        self.assertEqual(len(rows),2)
        self.assertEqual(plan['recording_plan']['status'],'vocal')
        self.assertFalse(plan['song_changes'])
        self.assertEqual(plan['coverage']['uncovered_frames'],0)

    def test_brief_new_scene_after_a_full_phrase_is_also_a_valid_handoff(self):
        plan,_=play([part(0,1403),part(1403,1555,scene='车内')])
        self.assertEqual([s['frame'] for s in plan['song_changes']],[1403])
        self.assertEqual(plan['song_count'],2)

    def test_two_safe_recordings_cover_three_scenes_without_replaying_or_miscounting(self):
        for at,expected in ((35.,0),(2.,608)):
            parts=[part(0,510,'warmth',scene='家'),
                   part(510,1000,'suspense',scene='车站'),part(1000,1576,'warmth',scene='会堂')]
            plan,rows=play(parts,songs=('a','b'),allowed={'a':{'warmth':.02},'b':{'suspense':.04}},reprise=at)
            self.assertEqual(plan['coverage']['uncovered_frames'],expected)
            self.assertEqual(plan['song_count'],2)
            if not expected:
                self.assertEqual([Path(r['path']).stem for r in rows],['a','b','a'])
                self.assertLessEqual(rows[0]['source_out_s'],rows[-1]['source_in_s'])
                self.assertEqual(plan['song_changes'][-1]['frame'],1000)

    def test_returned_source_and_all_vocal_retries_exclude_previous_ranges(self):
        from music_match import match_reprise
        from tests.test_music_context_light import recording
        used=[(0.,2.35),(6.5,8.)]
        with patch('music_match.analyze',return_value=recording()):
            result=match_reprise({},'music.wav',4.,dict(kind='light'),'.',description='light',used=used)
            self.assertTrue(result['appropriate'])
            self.assertTrue(all(2.35<=r['start_s']<=2.5 for r in [result,*result['alternatives']]))
            no=match_reprise({},'music.wav',4.5,dict(kind='light'),'.',description='light',used=used)
            self.assertFalse(no['appropriate'])

    def test_catalogue_reserves_distinct_recordings_before_spending_the_quota(self):
        pool=score.candidate_paths(dict(music_candidates=[
            dict(path=f'song{i}.wav',canonical_sha256=letter*64)
            for i,letter in enumerate(('1','1','1','2','3'))]))
        order=arr.AuditionOrder(pool,'neutral',None,lambda *args:1)
        self.assertEqual(len({r['recording_id'] for r in order.shortlist(3)}),3)


if __name__=='__main__':
    unittest.main()
