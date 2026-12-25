"""A hand-edited source must be protected even on a standard audio lane."""
import io
import sys
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

ENGINE=Path(__file__).resolve().parents[1]/'engine'
sys.path[:0]=[str(ENGINE),str(ENGINE/'resolve_components'/'scripts')]

from native_media_preflight import _source_facts
from native import markers
from native.state import CancelledError, read, write
from score_timeline import UnsafeScoreEdit, classify, native_rows, verify_preserved


def item(uid,path,kind,track,*,media='audio',links=(),start=0,end=100):
    return dict(uid=uid,kind=kind,track=track,text=Path(path).name,path=path,enabled=True,
                start=start,end=end,source=dict(media_kind=media),links=list(links))


def track(kind,index,name,*items):
    return dict(kind=kind,index=index,name=name,enabled=True,locked=False,items=list(items))


def timeline(*tracks):
    return dict(settings={},markers={},start_frame=0,end_frame=100,fps='30000/1001',tracks=list(tracks))


class NativeCrossfadeTests(unittest.TestCase):
    def setUp(self):
        picture=track('video',1,'V1',item('pic','x.mov','video',1,media='video'))
        self.fade=dict(item('fade','','audio',2,start=40,end=60),path=None,text='交叉淡变 0dB',source=None)
        self.audio=track('audio',2,'A2',item('l','x.mov','audio',2,media='video',end=50),self.fade,
                         item('r','x.mov','audio',2,media='video',start=50))
        self.state=timeline(picture,self.audio)

    def test_keep_transition_between_verified_sources_in_native_mix(self):
        for name in ('交叉淡变 0dB','Cross Fade +3 dB','Crossfade -3dB'):
            self.fade['text']=name
            selection=classify(self.state,[],[])
            self.assertEqual(selection['remove'],[])
            self.assertEqual({x['uid'] for x in selection['source']},{'l','r','fade'})
            self.assertTrue(next(x for x in selection['source'] if x['uid']=='fade')['ambient_only'])

    def test_unrelated_unknowns_and_ambiguous_edges_still_block(self):
        for change in [dict(text='未知'),dict(start=51),dict(end=47),dict(media_uid='offline'),dict(path='file.wav')]:
            state=deepcopy(self.state)
            state['tracks'][1]['items'][1].update(change)
            with self.assertRaises(ValueError):
                classify(state,[],[])


class AudioReviewMarkerTests(unittest.TestCase):
    def setUp(self):
        self.timeline=mock.Mock()
        self.timeline.GetUniqueId.return_value='review'
        self.timeline.GetStartFrame.return_value=1000
        self.timeline.GetEndFrame.return_value=1001
        self.timeline.GetMarkers.return_value={}
        self.issue=dict(frame=0,title='音效峰值',note='检查这处音效')

    def test_full_timeline_reports_missing_review_marker_and_keeps_original(self):
        original={0.0:dict(name='剪辑师标记',note='已有内容')}
        self.timeline.GetMarkers.return_value=deepcopy(original)
        result=markers.apply_audio_review(self.timeline,[self.issue],mock.Mock())
        self.assertEqual((result['issue_count'],result['marker_count'],result['added_count']),(1,0,0))
        self.assertEqual(result['warnings'],[markers.NO_MARKER_SPACE])
        self.assertEqual(self.timeline.GetMarkers(),original)
        self.timeline.AddMarker.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,'没有空余位置'):
            markers.apply(self.timeline,[self.issue])

    def test_declared_marker_success_with_unchanged_inventory_warns(self):
        self.timeline.AddMarker.return_value=True
        result=markers.apply_audio_review(self.timeline,[self.issue],mock.Mock())
        self.assertEqual(result['added_count'],0)
        self.assertIn('未能写入音频复核标记',result['warnings'][0])

    def test_exact_readback_records_addition_even_with_false_return(self):
        added=mock.Mock()

        def add(frame,color,name,note,duration,token):
            self.timeline.GetMarkers.return_value[float(frame)]=dict(color=color,name=name,note=note,
                                                                  duration=duration,customData=token,extra='raw')
            return False

        self.timeline.AddMarker.side_effect=add
        result=markers.apply_audio_review(self.timeline,[self.issue],mock.Mock(),on_added=added)
        self.assertEqual((result['added_count'],result['warnings']),(1,[]))
        added.assert_called_once_with(0,self.timeline.GetMarkers()[0])

    def test_refusal_cannot_hide_timeline_switch_or_unreadable_inventory(self):
        for unreadable in (False,True):
            with self.subTest(unreadable=unreadable):
                self.timeline.GetMarkers.return_value={}
                self.timeline.GetUniqueId.return_value='review'

                def refuse(*_):
                    if unreadable:
                        self.timeline.GetMarkers.return_value=None
                    else:
                        self.timeline.GetUniqueId.return_value='different'
                    return False

                self.timeline.AddMarker.side_effect=refuse
                with self.assertRaisesRegex(RuntimeError,'无法核实时间线现有标记|时间线身份'):
                    markers.apply_audio_review(self.timeline,[self.issue],mock.Mock())


class ScoreTimelineTests(unittest.TestCase):
    def setUp(self):
        self.picture=track('video',1,'正片',item('v','camera.mp4','video',1,media='video'))

    def test_unlabelled_recording_can_supply_dialogue_but_cannot_be_isolated(self):
        from score_evidence import _clock, _embed
        recording=dict(item('take','recorder_017.wav','audio',2),isolation=dict(enabled=False))
        state=timeline(self.picture,track('audio',2,'Audio 2',recording))
        before=deepcopy(state)
        selection=classify(state,[],[])
        self.assertEqual(selection['remove'],[])
        [heard]=selection['source']
        self.assertTrue(heard['preserve_only'])
        self.assertFalse(heard['ambient_only'])
        receipt={}
        with mock.patch('score_evidence._inspect',side_effect=AssertionError('不能对未分类录音启动分离')):
            changed=_embed(_clock(state,selection),[heard],[heard],{'take':None},{},{},
                           dict(wav='ref.wav'),receipt,set())
        self.assertEqual(changed,{})
        self.assertEqual(receipt['embedded_music'][0]['status'],'unchanged')
        self.assertEqual(state,before)

    def test_indeterminate_library_match_is_not_removed_or_counted_as_a_confirmed_effect(self):
        row=item('alias','both.wav','audio',3)
        state=timeline(self.picture,track('audio',3,'A3',row))
        for roles in ({},{'include_sfx':False},{'include_music':False}):
            selection=classify(state,['both.wav'],['both.wav'],**roles)
            self.assertEqual(selection['remove'],[])
            self.assertEqual(selection['retained_mix'],[row])
            self.assertEqual(selection['retained_effects'],[])
        state['tracks'][1]['name']='配乐 1'
        self.assertEqual(classify(state,['both.wav'],['both.wav'])['remove'][0]['score_role'],'music')

    def test_unknown_occupied_or_muted_lane_is_kept_and_no_free_lane_still_blocks(self):
        from native import clips
        path='turn.wav'
        first=item('old','rec_37.wav','audio',5,start=0,end=20)
        state=dict(timeline(self.picture,track('audio',5,'A5',first),track('audio',6,'A6')),fps='25')
        effect=dict(path=path,role='sfx',record_start_s=0.,source_in_s=0.,source_out_s=.4)
        facts={clips.file_key(path):dict(media_kind='audio',fps=25,start=0,out=50)}
        for enabled in (True,False):
            state['tracks'][1]['enabled']=enabled
            selection=classify(state,[],[])
            self.assertEqual(selection['remove'],[])
            self.assertEqual(len(selection['source']),int(enabled))
            [row]=native_rows([effect],facts,state,selection)
            self.assertEqual(row['track'],6)
            [later]=native_rows([dict(effect,record_start_s=1.)],facts,state,selection)
            self.assertEqual(later['track'],5 if enabled else 6)
        state['tracks'][2]['locked']=True
        with self.assertRaisesRegex(RuntimeError,'没有可用'):
            native_rows([effect],facts,state,selection)
        broken=deepcopy(state)
        broken['tracks'][1]['items'][0]['enabled']=False
        with self.assertRaisesRegex(RuntimeError,'受保护的片段'):
            verify_preserved(state,broken,set(),set(),{},set())

    def test_unknown_music_lane_reserves_actual_time_when_replacing_a_known_song(self):
        from native import clips
        older=item('locked','chosen.wav','audio',3)
        path='replacement.mp3'
        state=dict(timeline(self.picture,track('audio',3,'A3',older),
                            track('audio',4,'配乐 2',item('replace','previous.mp3','audio',4))),fps='25')
        selection=classify(state,['previous.mp3'],[])
        self.assertEqual([row['uid'] for row in selection['remove']],['replace'])
        song=dict(path=path,music_reference='original',library_source=path,role='music',
                  record_start_s=0.,source_in_s=0.,source_out_s=4.,library_source_in_s=0.,
                  library_source_out_s=4.,record_length_frames=100,native_fades=dict(fade_in=0,fade_out=10))
        [row]=native_rows([song],{clips.file_key(path):dict(media_kind='audio',fps=25,start=0,out=150)},
                          state,selection)
        self.assertEqual(row['track'],4)

    def test_original_effect_uses_the_planned_trim_and_both_local_fades_on_other_clocks(self):
        from native import clips
        path=str(Path('effect.wav').resolve())
        effect=dict(path=path,library_source=path,role='sfx',sfx_reference='original',
                    source_in_s=1.,source_out_s=2.12,library_source_in_s=1.,library_source_out_s=2.12,
                    record_start_s=.12,record_length_frames=28,attack_frame=5,gain_db=-9.2,
                    native_fades=dict(fade_in=2,fade_out=12),sfx_peak_profile='perceptual_sfx_v2')
        facts={clips.file_key(path):dict(media_kind='audio',fps=25,start=0,out=53)}
        selection=dict(first=1200,end=1600,tail=[])
        for fps,attack,fades in [('25',5,(2,12)),('23.976',5,(2,12)),('29.97 DF',6,(2,14)),('50',10,(4,24))]:
            state=dict(timeline(self.picture),fps=fps,start_frame=1000,end_frame=1600)
            for delta in (-1,0,1):
                with self.subTest(fps=fps,delta=delta):
                    [row]=native_rows([effect],facts,state,selection,attacks={5:1200+attack+delta})
                    self.assertEqual((row['role'],row['track'],row['in'],row['out']),('音效',5,25,53))
                    self.assertEqual(row['native_fades'],dict(zip(('fade_in','fade_out'),fades)))
                    self.assertLess(sum(fades),row['duration'])
                    self.assertEqual(row['gain_db'],-9.2)
        # A selection of 42 native ticks rounds to 18 planning frames. The
        # last effect must end exactly there, not two ticks past the cut.
        ending=dict(effect,source_out_s=1.56,library_source_out_s=1.56,record_start_s=.16,
                    record_length_frames=14,native_fades=dict(fade_in=1,fade_out=6))
        for fps in ('59.94','60'):
            state=dict(timeline(self.picture),fps=fps,start_frame=1000,end_frame=1242)
            [row]=native_rows([ending],facts,state,dict(first=1200,end=1242,tail=[]))
            self.assertEqual((row['at'],row['duration'],row['in'],row['out']),(210,32,25,39))
            self.assertEqual(row['native_fades'],dict(fade_in=2,fade_out=14))
        # A zero-origin original WAV is still an explicit cut. In 29.97
        # the old whole-file adjustment would add a frame to this edit.
        full=dict(effect,source_in_s=0.,source_out_s=1.12,library_source_in_s=0.,library_source_out_s=1.12)
        facts[clips.file_key(path)]['out']=28
        with mock.patch.object(clips,'full_pcm_window',side_effect=AssertionError('unexpected WAV shortcut')):
            [row]=native_rows([full],facts,dict(timeline(self.picture),start_frame=1000),selection)
        self.assertEqual((row['at'],row['duration'],row['in'],row['out']),(204,33,0,28))

    def test_saturated_saved_music_tail_maps_without_rewriting_either_crossfade(self):
        from native import clips
        from score_timeline import rate
        join=dict(id='test',kind='crossfade',start_frame=40,end_frame=69,anchor_frame=55)
        def song(name,at,length,left,right,**kw):
            return dict(role='music',path=name,library_source=name,music_reference='original',
                        record_start_s=at/25,record_length_frames=length,source_in_s=0,source_out_s=length/25,
                        library_source_in_s=0,library_source_out_s=length/25,
                        native_fades=dict(fade_in=left,fade_out=right),**kw)
        specs=[song('a.mp3',0,69,0,29,transition_out=join),
               song('b.mp3',40,47,29,18,transition_in=join,closing_fade=dict(start_frame=69,end_frame=87))]
        saved=deepcopy(specs)
        facts={clips.file_key(row['path']):dict(media_kind='audio',fps=25,start=0,out=500) for row in specs}
        for fps in ('25','23.976','29.97','50'):
            with self.subTest(fps=fps):
                end=1000+round(87*rate(fps)/25)
                state=dict(start_frame=900,fps=fps,tracks=[])
                a,b=native_rows(specs,facts,state,dict(first=1000,end=end,tail=[]))
                overlap=a['at']+a['duration']-b['at']
                self.assertEqual(a['transition_out'],b['transition_in'])
                self.assertEqual((a['native_fades']['fade_out'],b['native_fades']['fade_in']),(overlap,overlap))
                self.assertEqual(b['duration']-sum(b['native_fades'].values()),1)
                self.assertEqual(b['at']+b['duration'],end-900)
                if fps=='25':
                    self.assertEqual(b['native_fades'],dict(fade_in=29,fade_out=17))
                self.assertEqual(specs,saved)

    def test_known_prior_song_is_replaced_while_reference_tail_is_kept(self):
        current=timeline(self.picture,track('audio',3,'配乐 1',item('m','Outro.mp3','audio',3)),
                         track('audio',6,'音效 2',item('t','tail_template.mov','audio',6,media='video',start=55)))
        selection=classify(current,['Outro.mp3'],[])
        self.assertEqual([r['uid'] for r in selection['remove']],['m'])
        self.assertEqual([r['uid'] for r in selection['tail']],['t'])

    def test_effect_protection_is_relative_to_visible_picture_and_excludes_muted_tracks(self):
        from score_evidence import protected_effect_context
        picture=track('video',1,'正片',item('v','film.mp4','video',1,media='video',start=1200,end=1300))
        song=item('m','bgm.mp3','audio',3,start=1000,end=1400)
        old=item('old','hit.wav','audio',5,start=1225,end=1230)
        tail=item('t','tail_template.mov','audio',6,media='video',start=1261,end=1303)
        disabled=dict(tail,uid='disabled',start=1240,enabled=False)
        muted=dict(tail,uid='muted',start=1220,gain=-100)
        off=dict(track('audio',7,'片尾',dict(tail,uid='off',start=1205,track=7)),enabled=False)
        state=timeline(picture,track('audio',3,'音乐',song),track('audio',5,'音效',old),
                       track('audio',6,'音效2',tail,disabled,muted),off)
        state.update(start_frame=1000,end_frame=1400,fps='29.97 DF')
        effects_only=classify(state,[],[],include_music=False)
        self.assertEqual(effects_only['retained_mix'],[song])
        self.assertEqual(protected_effect_context(state,effects_only),dict(
            _sfx_protected_ranges=[[50,83]],_sfx_existing_effects=[]))
        music_only=classify(state,[],[],include_sfx=False)
        self.assertEqual(protected_effect_context(state,music_only),dict(
            _sfx_protected_ranges=[[20,26],[50,83]],_sfx_existing_effects=[
                dict(path='hit.wav',display_name='hit.wav',record_start_s=.8,record_length_frames=6)]))
        # A following batch member has no reserved intervals.
        self.assertEqual(protected_effect_context(timeline(self.picture),classify(timeline(self.picture),[],[])),
                         dict(_sfx_protected_ranges=[],_sfx_existing_effects=[]))

    def test_effect_fade_duration_is_local_to_the_shifted_clip(self):
        from native import clips
        path='long_hit.wav'
        spec=dict(path=path,role='sfx',source_in_s=0.,source_out_s=72/25,record_start_s=3/25,
                  record_length_frames=72,attack_frame=5,native_fades=dict(fade_in=0,fade_out=35))
        facts={clips.file_key(path):dict(media_kind='audio',fps=25,start=0,out=72)}
        selection=dict(first=1200,end=1600,tail=[])
        for fps,start,attack,fade in [('25',3,5,35),('23.976',3,5,34),('29.97 DF',4,6,42),('50',6,10,70)]:
            state=dict(timeline(self.picture),fps=fps,start_frame=1000,end_frame=1600)
            for delta in (-1,0,1):
                with self.subTest(fps=fps,delta=delta):
                    [row]=native_rows([spec],facts,state,selection,attacks={5:1200+attack+delta})
                    self.assertEqual(row['at'],200+start+delta)
                    self.assertEqual(row['native_fades'],dict(fade_in=0,fade_out=fade))
                    self.assertLess(fade,row['duration'])
        self.assertEqual(spec['native_fades'],dict(fade_in=0,fade_out=35))
        for variant in (dict(transition_out={}),dict(native_fades=dict(fade_in=0,fade_out=72))):
            with self.assertRaises(RuntimeError):
                native_rows([dict(spec,**variant)],facts,state,selection)

    def test_non_25fps_effect_uses_full_wav_without_shifting_attack_or_overrunning_tail(self):
        import wave
        from native import clips
        with TemporaryDirectory() as directory:
            path=str(Path(directory,'effect.wav').resolve())
            with wave.open(path,'wb') as pcm:
                pcm.setparams((2,2,48000,0,'NONE',''))
                pcm.writeframes(bytes(4*28*1920))
            facts={clips.file_key(path):dict(media_kind='audio',fps=25,start=0,out=28)}
            spec=dict(path=path,role='sfx',source_in_s=0.,source_out_s=1.12,record_start_s=.12,
                      attack_frame=5,sfx_peak_profile='solo_sample_peak_v1',native_fades=dict(fade_in=0,fade_out=12))
            state=dict(timeline(self.picture),start_frame=1000)
            selection=dict(first=1200,end=1300,tail=[])
            [row]=native_rows([spec],facts,state,selection,attacks={5:1206})
            self.assertEqual((row['at'],row['duration']),(204,34))
            self.assertTrue(clips.full_pcm_window(row,facts[clips.file_key(path)]))
            # A protected tail starts exactly where the nominal effect ends. Neither
            # the per-event correction nor duration rounding may cross that boundary.
            selection['tail']=[dict(track=6,start=1237,end=1300)]
            [short]=native_rows([spec],facts,state,selection,attacks={5:1207})
            self.assertEqual((short['at'],short['duration']),(204,33))
            [trimmed]=native_rows([dict(spec,sfx_peak_profile=None)],facts,state,dict(selection,tail=[]))
            self.assertEqual((trimmed['at'],trimmed['duration']),(204,33))
            # The extra frame is optional even if both lanes have a protected
            # (e.g. muted) item which is absent from audible reference windows.
            state['tracks'].extend(track('audio',i,'FX',dict(
                item('z'+str(i),'old.wav','audio',i,start=1237,end=1240),enabled=False))
                for i in (5,6))
            [fallback]=native_rows([spec],facts,state,dict(selection,tail=[]),attacks={5:1207})
            self.assertEqual((fallback['at'],fallback['duration']),(204,33))
            for effect in (row,short,trimmed,fallback):
                self.assertEqual(effect['native_fades'],dict(fade_in=0,fade_out=14))
            for lane in state['tracks'][-2:]:
                lane['items'][0]['start']=1236
            with self.assertRaisesRegex(RuntimeError,'没有可用'):
                native_rows([spec],facts,state,dict(selection,tail=[]))

    def test_rounding_never_steals_next_foley_frame_on_single_available_lane(self):
        import wave
        from native import clips
        with TemporaryDirectory() as directory:
            specs,facts=[],{}
            for at,kind in ((3,'door_slam'),(16,'ceramic_break')):
                path=str(Path(directory,kind+'.wav').resolve())
                with wave.open(path,'wb') as pcm:
                    pcm.setparams((2,2,48000,0,'NONE',''))
                    pcm.writeframes(bytes(4*13*1920))
                facts[clips.file_key(path)]=dict(media_kind='audio',fps=25,start=0,out=13)
                specs.append(dict(path=path,role='sfx',source_in_s=0.,source_out_s=.52,record_start_s=at/25,
                                  attack_frame=at,event_type=kind,sfx_editorial=False,
                                  sfx_peak_profile='solo_sample_peak_v1'))
            state=dict(timeline(self.picture,dict(track('audio',6,'FX'),locked=True)),start_frame=1000)
            selection=dict(first=1200,end=1300,tail=[])
            for corrections in (None,{3:1205}):
                rows=native_rows(reversed(specs),facts,state,selection,attacks=corrections)
                self.assertEqual([(x['track'],x['at'],x['duration']) for x in rows],[(5,204,15),(5,219,16)])

    def test_mixed_role_audio_is_located_without_deleting_it(self):
        current=timeline(self.picture,track('audio',5,'音效 1',item('a','roomtone.wav','audio',5)))
        with self.assertRaisesRegex(RuntimeError,'A5.*roomtone'):
            classify(current,[],['roomtone.wav'])
        self.assertEqual(len(current['tracks'][1]['items']),1)

    def test_readback_rejects_lost_insert_and_undeclared_track(self):
        original=timeline(self.picture)
        with self.assertRaisesRegex(RuntimeError,'身份'):
            verify_preserved(original,original,set(),{'missing'}, {},set())
        with self.assertRaisesRegex(RuntimeError,'新增轨道'):
            verify_preserved(original,timeline(self.picture,track('audio',3,'配乐 1')),set(),set(),{},set())

    def test_drop_frame_audio_bounds_and_picture_end_are_native(self):
        path=str(Path('song.mp3').resolve())
        fps=_source_facts({'FPS':'29.97','Type':'Audio','Duration':'00:01:00;02'})
        self.assertEqual((fps['start'],fps['out']),(0,1800))
        source=timeline(self.picture)
        score=dict(path=path,music_reference='original',library_source=path,role='music',source_in_s=2.,source_out_s=5.32,
                   library_source_in_s=2.,library_source_out_s=5.32,record_start_s=0.,record_length_frames=83,
                   native_fades={'fade_in':0,'fade_out':18},gain_db=-5.)
        [result]=native_rows([score],{str(Path(path).resolve()).lower():fps},source,{'first':0,'end':100,'tail':[]})
        self.assertEqual((result['track'],result['at'],result['duration']),(3,0,100))
        self.assertEqual(result['native_fades']['fade_out'],22)

    def test_single_role_selects_only_its_editable_audio(self):
        score=item('music','legacy.mp3','audio',3,links=[['audio',4,0,100,'Stem','stem.wav']])
        effect=item('effect','foley.wav','audio',5,start=30,end=40)
        current=timeline(self.picture,track('audio',3,'配乐 1',score),track('audio',5,'音效 1',effect))
        sfx_only=classify(current,[],[],include_music=False)
        self.assertEqual([row['uid'] for row in sfx_only['remove']],['effect'])
        self.assertEqual(sfx_only['retained_mix'],[score])
        self.assertEqual(sfx_only['source'],[])
        music_only=classify(timeline(self.picture,track('audio',3,'配乐 1',dict(score,links=[])),
                                     track('audio',5,'音效 1',effect)),[],[],include_sfx=False)
        self.assertEqual([row['uid'] for row in music_only['remove']],['music'])
        self.assertEqual(music_only['retained_mix'],[effect])

    def test_retained_audio_reserves_its_lane_and_mute(self):
        path=Path('hit.wav').resolve()
        facts=_source_facts({'FPS':'25','Type':'Audio','Duration':'00:00:02:00'})
        score=item('music','legacy.mp3','audio',5,start=70)
        muted=dict(track('audio',5,'音效 1',score),enabled=False)
        current=timeline(self.picture,muted,track('audio',6,'音效 2'))
        selection=classify(current,[score['path']],[path],include_music=False)
        spec=dict(path=str(path),role='sfx',source_in_s=0.,source_out_s=.2,
                  record_start_s=.4,record_length_frames=5,gain_db=0.)
        [result]=native_rows([spec],{str(path).lower():facts},current,selection)
        self.assertEqual(result['track'],6)
        self.assertEqual(selection['remove'],[])
        self.assertEqual(selection['retained_mix'],[])


class ManualTimelineSelectionTests(unittest.TestCase):
    def setUp(self):
        from score_workspace_worker import EditCopy

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.project = mock.Mock()
        self.manager = mock.Mock()
        self.manager.GetCurrentProject.return_value = self.project
        self.manager.SaveProject.return_value = True
        self.project.GetUniqueId.return_value = 'project'
        self.project.IsRenderingInProgress.return_value = False
        self.opened = self.timeline('opened', '第 1 集')
        self.source = self.timeline('chosen', '第 2 集')
        self.other = self.timeline('other', '第 3 集')
        self.draft = self.timeline('draft', '')
        self.timelines = [self.opened, self.source, self.other]
        self.current = self.opened
        self.project.GetCurrentTimeline.side_effect = lambda: self.current
        self.project.GetTimelineCount.side_effect = lambda: len(self.timelines)
        self.project.GetTimelineByIndex.side_effect = lambda index: self.timelines[index - 1]
        self.project.SetCurrentTimeline.side_effect = self.choose
        self.source.DuplicateTimeline.side_effect = self.duplicate
        self.project.GetMediaPool.return_value.DeleteTimelines.side_effect = self.delete
        self.pool = self.project.GetMediaPool()
        self.folder = self.pool.GetRootFolder()
        self.folder.GetUniqueId.return_value = 'root'
        self.pool.GetCurrentFolder.return_value = self.folder
        self.pool.SetCurrentFolder.side_effect = self.select_folder
        self.audio = mock.Mock()
        self.audio.GetName.return_value = '2'
        self.audio.GetUniqueId.return_value = 'episode-2'
        self.audio.GetClipList.return_value = []
        self.output = mock.Mock()
        self.output.GetName.return_value = '配乐音效'
        self.output.GetUniqueId.return_value = 'output'
        self.output.GetClipList.return_value = []
        self.folder.GetSubFolderList.return_value = [self.output, self.audio]
        self.pool.MoveClips.side_effect = self.move_copy
        self.editor = EditCopy({'timeline_id': 'chosen', 'project_id': 'project'},
                               SimpleNamespace(work=self.work, publish=mock.Mock()), {'ffprobe': 'fixture'})
        self.state = timeline(track('video', 1, '正片', item('v', 'camera.mp4', 'video', 1, media='video')),
                              *(track('audio', n, f'A{n}') for n in range(1, 7)))
        self.inserted = []
        self.patch('score_workspace_worker.resolve_session', side_effect=lambda *a, **kw: nullcontext(
            SimpleNamespace(GetProjectManager=lambda: self.manager)))
        self.patch('score_timeline.inspect', side_effect=self.inspect)
        self.patch('score_evidence.reference_needs', return_value={})
        self.patch('score_reference.capture', side_effect=self.capture)
        self.patch('native.timeline.import_sources', return_value=({}, {}))

    def patch(self, target, **kwargs):
        patcher = mock.patch(target, **kwargs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def timeline(self, uid, name):
        row = mock.Mock()
        row.GetUniqueId.return_value = uid
        row.GetMediaPoolItem.return_value.GetUniqueId.return_value = 'pool-' + uid
        row.GetName.return_value = name
        row.GetTrackCount.return_value = 6
        row.GetIsTrackEnabled.return_value = True
        row.GetStartFrame.return_value = 1000
        row.GetEndFrame.return_value = 1100
        row.GetMarkers.return_value = {}

        def rename(value):
            row.GetName.return_value = value
            return True

        row.SetName.side_effect = rename

        def add_marker(frame,color,title,note,duration,token):
            row.GetMarkers.return_value[float(frame)]=dict(color=color,name=title,note=note,duration=duration,
                                                          customData=token,native_field={'preserved':True})
            return True

        row.AddMarker.side_effect = add_marker
        return row

    def choose(self, timeline):
        self.assertIn(timeline, self.timelines)
        self.current = timeline
        return True

    def select_folder(self, folder):
        self.pool.GetCurrentFolder.return_value = folder
        return True

    def move_copy(self, items, folder):
        self.assertIs(folder, self.output)
        self.assertEqual(items, [self.draft.GetMediaPoolItem()])
        folder.GetClipList.return_value.extend(items)
        return True

    def duplicate(self, name):
        self.assertIs(self.current, self.source)
        self.draft.SetName(name)
        self.draft.GetMarkers.return_value=deepcopy(self.source.GetMarkers())
        self.timelines.append(self.draft)
        return self.draft

    def delete(self, selection):
        self.assertEqual(selection, [self.draft])
        self.timelines.remove(self.draft)
        return True

    def capture(self, app, project, draft, work, baseline, selection, needs, guard, cancel, **kwargs):
        guard()
        self.assertIs(self.current, draft)
        if work.name=='保留混音':
            self.assertEqual([row['uid'] for row in selection['source']],['music'])
            return {'audio':work/'mix.wav'}
        return {}

    def inspect(self, project, chosen):
        self.assertIs(project, self.project)
        self.assertIs(self.current, chosen)
        state=deepcopy(self.state)
        state['markers']=deepcopy(chosen.GetMarkers())
        if chosen is self.draft:
            for row in self.inserted:
                state['tracks'][row['track']]['items'].append(deepcopy(row))
        return state, {}

    def music_copy(self, *, unreadable=False):
        """Drive the real append, gain, fade, preservation and save paths with a fake SDK."""
        from native import clips
        path=self.work/'score.mp3'
        path.touch()
        key=clips.file_key(path)
        spec=dict(role='music',music_reference='original',path=str(path),library_source=str(path),
                  record_start_s=0,source_in_s=0,source_out_s=47/25,
                  library_source_in_s=0,library_source_out_s=47/25,record_length_frames=47,
                  native_fades=dict(fade_in=28,fade_out=18))
        self.state.update(fps='25',start_frame=1000,end_frame=1100)
        self.state['tracks'][0]['items'][0].update(start=1000,end=1100)
        media=mock.Mock()
        media.GetUniqueId.return_value='song'
        self.audio.GetClipList().append(media)
        media.GetClipProperty.return_value=str(path)
        new=mock.Mock()
        new.GetUniqueId.return_value='new'
        new.GetMediaPoolItem.return_value=media
        new.GetStart.return_value=1000
        new.GetEnd.return_value=1047
        new.GetTrackTypeAndIndex.return_value=['audio',3]
        new.GetSpeed.return_value={'Percentage':100}
        new.GetClipEnabled.return_value=True
        new.GetProperty.return_value=0
        new.SetProperties.return_value=True
        new.GetFades.return_value=None if unreadable else dict(FadeIn=0,FadeOut=0)
        observed=item('new',str(path),'audio',3,start=1000,end=1047)
        def insert(_):
            self.inserted.append(observed)
            return [new]
        def fade(values):
            self.assertIn('new',self.editor.added)
            if not unreadable:
                new.GetFades.return_value=dict(values,FadeOut=16.999999999999886)
            return True
        new.SetFades.side_effect=fade
        self.draft.GetItemListInTrack.side_effect=lambda kind,index:[new] if index==3 and self.inserted else []
        self.project.GetMediaPool.return_value.AppendToTimeline.side_effect=insert
        self.patch('native.timeline.import_sources',return_value=(
            {key:media},{key:dict(media_kind='audio',fps=25,start=0,out=500)}))
        self.patch('score_timeline.written_audio',side_effect=lambda *_:deepcopy(observed))
        self.patch('native.clips.redit.checked_physical_source_bounds',return_value=dict(start=0,end_inclusive=46))
        self.editor.prepare(([str(path)],[]))
        return new,(dict(isolation={},frames=100),[spec])

    def test_no_readable_new_effect_keeps_old_clip_and_saves_the_score_copy(self):
        from native import clips
        path=self.work/'whoosh.aac'
        path.touch()
        key=clips.file_key(path)
        spec=dict(role='sfx',sfx_reference='original',path=str(path),library_source=str(path),
                  source_in_s=0,source_out_s=.4,library_source_in_s=0,library_source_out_s=.4,
                  record_start_s=.8,record_length_frames=10,gain_db=-8.)
        def partial(*args,optional,**kwargs):
            self.assertEqual(optional,{key:None})
            optional[key]='媒体池返回截短音效'
            return {},{}
        self.patch('native.timeline.import_sources',side_effect=partial)
        self.state['tracks'][5]=track('audio',5,'音效 1',item('old-effect','previous.wav','audio',5,start=10,end=25))
        self.editor.prepare(([],['previous.wav']))
        self.assertEqual([row['uid'] for row in self.editor.selection['remove']],['old-effect'])
        result,kept=self.editor.apply(dict(isolation={},frames=100),[spec])
        self.assertEqual(kept,[])
        self.assertEqual(result['sound_effects'],0)
        self.assertIn('跳过 1 处',result['sfx_note'])
        self.assertEqual(self.editor.import_events[0]['action'],'skip')
        self.draft.DeleteClips.assert_not_called()
        self.pool.AppendToTimeline.assert_not_called()
        self.manager.SaveProject.assert_called_once()

    def test_changed_original_sfx_is_stopped_before_copy_edits(self):
        import hashlib
        path=self.work/'replace.wav'
        path.write_bytes(b'first')
        stat=path.stat()
        version=dict(path=str(path),state=[stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns],
                     sha256=hashlib.sha256(b'first').hexdigest())
        spec=dict(role='sfx',sfx_reference='original',path=str(path),library_source=str(path),
                  source_in_s=.4,source_out_s=1.,library_source_in_s=.4,library_source_out_s=1.,
                  record_start_s=0.,record_length_frames=15,gain_db=-8.,sfx_source_version=version)
        path.write_bytes(b'replacement')
        with self.assertRaisesRegex(ValueError,'音效原文件已被替换'):
            self.editor.apply(dict(isolation={},frames=100),[spec])
        self.manager.GetCurrentProject.assert_not_called()
        self.manager.SaveProject.assert_not_called()

    def test_original_sfx_copy_reuses_media_and_keeps_each_trim_after_save(self):
        from native import clips
        path=self.work/'complete.wav'
        path.touch()
        key=clips.file_key(path)
        self.state.update(fps='25',start_frame=1000,end_frame=1100)
        self.state['tracks'][0]['items'][0].update(start=1000,end=1100)
        media=mock.Mock()
        props={'File Path':str(path),'Type':'Audio','FPS':'25','Start':'0','Frames':'150'}
        media.GetUniqueId.return_value='shared-effect'
        self.audio.GetClipList().append(media)
        media.GetClipProperty.side_effect=lambda field=None:props if field is None else props[field]
        instances=[]
        specs=[dict(role='sfx',sfx_reference='original',path=str(path),library_source=str(path),
                    source_in_s=start/25,source_out_s=(start+18)/25,
                    library_source_in_s=start/25,library_source_out_s=(start+18)/25,
                    record_start_s=at/25,record_length_frames=18,gain_db=gain,
                    native_fades=dict(fade_in=1,fade_out=7),sfx_peak_profile='perceptual_sfx_v2',
                    sfx_target_dbfs=-11.) for at,start,gain in ((5,23,-8.),(48,75,-4.))]
        def insert(entries):
            [info]=entries
            self.assertIs(info['mediaPoolItem'],media)
            self.assertEqual(info['trackIndex'],5)
            clip=mock.Mock()
            uid=f'copy-{len(instances)}'
            clip.GetUniqueId.return_value=uid
            clip.GetStart.return_value=info['recordFrame']
            clip.GetEnd.return_value=info['recordFrame']+18
            clip.GetTrackTypeAndIndex.return_value=['audio',5]
            clip.GetClipEnabled.return_value=True
            clip.GetSpeed.return_value={'Percentage':100}
            clip.GetMediaPoolItem.return_value=media
            clip.GetSourceStartFrame.return_value=info['startFrame']
            clip.GetSourceEndFrame.return_value=info['endFrame']+1
            clip.GetProperty.return_value=0.
            clip.GetFades.return_value=dict(FadeIn=0,FadeOut=0)
            def gain(_,value):
                clip.GetProperty.return_value=value
                return True
            def fade(values):
                clip.GetFades.return_value=values
                return True
            clip.SetProperty.side_effect=gain
            clip.SetFades.side_effect=fade
            clip.SetProperties.return_value=True
            instances.append(clip)
            self.inserted.append(item(uid,str(path),'audio',5,start=clip.GetStart(),end=clip.GetEnd()))
            return [clip]
        self.project.GetMediaPool.return_value.AppendToTimeline.side_effect=insert
        self.draft.GetItemListInTrack.side_effect=lambda kind,index:instances if index==5 else []
        self.patch('native.timeline.import_sources',return_value=({key:media},{key:_source_facts(props)}))
        self.patch('score_timeline.written_audio',side_effect=lambda clip,_:deepcopy(
            next(entry for entry in self.inserted if entry['uid']==clip.GetUniqueId())))
        self.patch('sfx_native_meter.calibrate',side_effect=AssertionError('unexpected mix render'))
        self.patch('score_reference.isolated_audio',side_effect=AssertionError('unexpected dialogue render'))
        self.editor.prepare(([],[str(path)]))
        result,_=self.editor.apply(dict(isolation={},frames=100),specs)
        self.assertEqual((result['sound_effects'],result['music_clips']),(2,0))
        self.project.AddRenderJob.assert_not_called()
        self.project.StartRendering.assert_not_called()
        self.assertNotIn('audio_review_required',result)
        receipt=read(self.work/'音效落点核对.json')
        self.assertEqual(receipt['status'],'timeline_only')
        self.assertFalse(receipt['rendered'])
        self.assertEqual([row['clip_gain_db'] for row in receipt['events']],[-8.,-4.])
        self.assertFalse((self.work/'音效原生峰值核对.json').exists())
        self.assertEqual([(c.GetSourceStartFrame(),c.GetSourceEndFrame(),clips.audio_gain(c))
                          for c in instances],[(23,41,-8.),(75,93,-4.)])
        self.assertTrue(all(c.GetFades()==dict(FadeIn=1,FadeOut=7) for c in instances))
        self.manager.SaveProject.assert_called_once()
        self.source.DeleteClips.assert_not_called()
        media.SetClipProperty.assert_not_called()

    def test_shorter_confirmed_fade_saves_an_editable_copy_with_review_marker(self):
        new,args=self.music_copy()
        result,specs=self.editor.apply(*args)
        self.assertEqual(result['music_clips'],1)
        self.assertTrue(result['audio_review_required'])
        self.assertEqual(result['audio_review_marker_count'],1)
        self.assertIn(29,self.draft.GetMarkers())
        self.assertEqual(specs[0]['native_fade_review']['observed'],dict(fade_in=28,fade_out=17))
        self.assertEqual(new.SetFades.call_count,1)
        self.manager.SaveProject.assert_called_once()
        self.assertEqual(self.source.GetMarkers(),{})

    def test_fade_read_failure_does_not_lose_ownership_of_just_inserted_clip(self):
        _,args=self.music_copy(unreadable=True)
        with self.assertRaisesRegex(RuntimeError,'未返回可核对'):
            self.editor.apply(*args)
        self.assertEqual(self.editor.added,{'new'})
        self.editor.rollback()
        self.assertNotIn(self.draft,self.timelines)
        self.assertIn(self.source,self.timelines)
        self.manager.SaveProject.assert_not_called()

    def test_recovery_does_not_reclaim_an_insert_modified_after_failure(self):
        _,args=self.music_copy(unreadable=True)
        with self.assertRaisesRegex(RuntimeError,'未返回可核对'):
            self.editor.apply(*args)
        self.inserted[0]['text']='手工修改'
        with self.assertRaisesRegex(RuntimeError,'手修改'):
            self.editor.rollback()
        self.assertIn(self.draft,self.timelines)
        self.project.GetMediaPool.return_value.DeleteTimelines.assert_not_called()

    def effect_copy(self, *, issues=()):
        path=self.work/'hit.wav'
        path.touch()
        spec=dict(path=str(path),role='sfx',sfx_peak_profile='fixture')
        media=mock.Mock()
        media.GetUniqueId.return_value='source media'
        self.audio.GetClipList().append(media)
        clip=mock.Mock()
        clip.GetUniqueId.return_value='generated effect'
        clip.GetMediaPoolItem.return_value=media
        observed=item('generated effect',str(path),'audio',5,start=35,end=45)
        row=dict(path=str(path),track=5,role='音效',spec=spec,at=35,duration=10,gain_db=-6.)

        def append(*_args,**_kwargs):
            self.inserted.append(observed)
            _kwargs['on_insert'](clip)
            return clip

        self.patch('native.timeline.import_sources',return_value=({str(path).lower():media},{str(path).lower():{}}))
        self.patch('score_timeline.native_rows',return_value=[row])
        self.patch('native.clips.append',side_effect=append)
        self.patch('native.clips.addressed_item',return_value=clip)
        self.patch('native.clips.validate')
        self.patch('score_timeline.written_audio',return_value=observed)
        self.patch('sfx_native_meter.calibrate',side_effect=AssertionError('unexpected mix render'))
        if issues:
            self.patch('score_workspace_worker._fade_review',return_value=dict(reason='淡化短于计划',review_issues=issues))
        self.editor.prepare(([], []))
        return dict(isolation={},frames=100),[spec]

    def test_selection_waits_for_consistent_reads_without_reselecting(self):
        from score_workspace_worker import _select_timeline
        self.project.GetCurrentTimeline.side_effect = [
            self.opened, self.opened, None, self.source, self.opened, self.source, self.source]
        _select_timeline(self.project, self.source, 'opened', '选择失败', manager=self.manager)
        self.project.SetCurrentTimeline.assert_called_once_with(self.source)
        self.assertEqual(self.project.GetCurrentTimeline.call_count, 7)

    def test_foreign_timeline_during_selection_stops_at_first_positive_conflict(self):
        from score_workspace_worker import _select_timeline
        self.project.GetCurrentTimeline.side_effect = [self.opened, None, self.other]
        with self.assertRaises(UnsafeScoreEdit):
            _select_timeline(self.project, self.source, 'opened', '选择失败', manager=self.manager)
        self.project.SetCurrentTimeline.assert_called_once_with(self.source)

    def test_capture_ownership_loss_does_not_restore_selection_or_delete_copy(self):
        from native.isolated_audio import IsolatedAudioRecoveryError
        with mock.patch('score_reference.capture', side_effect=IsolatedAudioRecoveryError('现场需复核')):
            with self.assertRaises(IsolatedAudioRecoveryError):
                self.editor.prepare(([], []))
        self.assertIs(self.current, self.draft)
        self.pool.DeleteTimelines.assert_not_called()
        self.manager.SaveProject.assert_not_called()

    def test_manual_source_is_duplicated_and_saved_with_original_selection_restored_during_analysis(self):
        self.editor.prepare(([], []))
        self.assertIs(self.current, self.opened)
        result, _ = self.editor.apply({'isolation': {}}, [])
        self.assertEqual((result['source_timeline_id'], result['timeline_id'], result['timeline_name']),
                         ('chosen', 'draft', '配乐_第 2 集'))
        self.assertIs(self.current, self.draft)
        self.assertEqual(result['bin_name'], '配乐音效')
        self.pool.MoveClips.assert_called_once_with([self.draft.GetMediaPoolItem()], self.output)
        self.manager.SaveProject.assert_called_once()
        self.opened.DuplicateTimeline.assert_not_called()
        self.source.SetName.assert_not_called()

    def test_copy_keeps_external_audio_and_still_writes_new_music(self):
        self.state['tracks'][2]['items']=[item('manual','standalone.wav','audio',2,start=1000,end=1047)]
        _,args=self.music_copy()
        self.editor.apply(*args)
        self.assertFalse(self.editor.removed)
        self.assertEqual(self.editor.added,{'new'})
        self.draft.DeleteClips.assert_not_called()
        self.manager.SaveProject.assert_called_once()

    def test_bad_isolation_plan_cannot_target_a_protected_recording(self):
        self.state['tracks'][2]['items']=[item('manual','standalone.wav','audio',2)]
        self.editor.prepare(([],[]))
        with self.assertRaisesRegex(RuntimeError,'分离计划误指向'):
            self.editor.apply({'isolation':{'manual':dict(enabled=True,amount=100)}},[])
        self.draft.DeleteClips.assert_not_called()
        self.manager.SaveProject.assert_not_called()

    def test_prefixed_copy_keeps_history_and_avoids_finished_and_inflight_collisions(self):
        self.source.GetName.return_value='尾帧_字幕_2'
        self.opened.GetName.return_value='配乐_尾帧_字幕_2'
        self.other.GetName.return_value='配乐_尾帧_字幕_2_02_处理中'
        args=self.effect_copy()
        self.assertEqual(self.draft.GetName(),'配乐_尾帧_字幕_2_03_处理中')
        result,_=self.editor.apply(*args)
        self.assertEqual(result['timeline_name'],'配乐_尾帧_字幕_2_03')
        self.assertEqual(result['audio_bin_name'],'2')
        self.assertIs(self.pool.GetCurrentFolder(),self.folder)
        self.pool.AddSubFolder.assert_not_called()
        self.assertEqual(self.output.GetClipList(), [self.draft.GetMediaPoolItem()])

    def test_source_renamed_to_another_episode_during_planning_stops_before_import(self):
        args=self.effect_copy()
        self.source.GetName.return_value='字幕_5'
        with self.assertRaisesRegex(RuntimeError, '已改名'):
            self.editor.apply(*args)
        self.pool.SetCurrentFolder.assert_not_called()
        self.pool.MoveClips.assert_not_called()
        self.manager.SaveProject.assert_not_called()

    def test_unrelated_existing_timeline_is_never_treated_as_a_new_draft(self):
        self.source.DuplicateTimeline.side_effect = lambda *_: self.other
        with self.assertRaisesRegex(UnsafeScoreEdit, '新的工作副本身份'):
            self.editor.prepare(([], []))
        self.editor.rollback()
        self.pool.MoveClips.assert_not_called()
        self.pool.DeleteTimelines.assert_not_called()
        self.assertIs(self.current, self.opened)

    def test_output_move_must_be_read_back_before_saving(self):
        self.editor.prepare(([], []))
        self.pool.MoveClips.side_effect = lambda *_: True
        with self.assertRaisesRegex(RuntimeError, '媒体夹内确认本次副本'):
            self.editor.apply({'isolation': {}}, [])
        self.editor.rollback()
        self.assertNotIn(self.draft, self.timelines)
        self.assertIs(self.current, self.opened)
        self.manager.SaveProject.assert_not_called()

    def test_lost_output_after_save_is_retained_for_review(self):
        self.editor.prepare(([], []))
        self.manager.SaveProject.side_effect = lambda: self.output.GetClipList.return_value.clear() or True
        with self.assertRaisesRegex(RuntimeError, '媒体夹内确认本次副本'):
            self.editor.apply({'isolation': {}}, [])
        self.editor.rollback()
        self.pool.DeleteTimelines.assert_not_called()
        self.assertIn(self.draft, self.timelines)

    def test_project_switch_after_move_stops_save(self):
        self.editor.prepare(([], []))
        def switched(items, folder):
            self.move_copy(items, folder)
            self.manager.GetCurrentProject.return_value = None
            return True
        self.pool.MoveClips.side_effect = switched
        with self.assertRaisesRegex(UnsafeScoreEdit, '切换'):
            self.editor.apply({'isolation': {}}, [])
        self.manager.SaveProject.assert_not_called()
        self.pool.DeleteTimelines.assert_not_called()

    def test_cancel_reclaims_unchanged_duplicate_while_the_original_selection_is_open(self):
        self.editor.prepare(([], []))
        (self.work / 'cancel.requested').touch()
        self.editor.rollback()
        self.assertIs(self.current, self.opened)
        self.assertEqual(self.timelines, [self.opened, self.source, self.other])
        self.manager.SaveProject.assert_not_called()

    def test_timeline_change_pauses_writes_and_preserves_the_users_current_selection(self):
        self.editor.prepare(([], []))
        self.choose(self.other)
        with self.assertRaisesRegex(RuntimeError, '已切换时间线'):
            self.editor.apply({'isolation': {}}, [])
        self.editor.rollback()
        self.assertIs(self.current, self.other)
        self.assertNotIn(self.draft, self.timelines)
        self.manager.SaveProject.assert_not_called()

    def test_music_only_captures_retained_effects_separately_from_dialogue(self):
        from score_workspace_worker import EditCopy

        self.editor = EditCopy({'timeline_id': 'chosen', 'project_id': 'project', 'include_sfx': False},
                               self.editor.progress, self.editor.job)
        self.state['tracks'][1] = track('audio', 1, '原声', item('voice', 'voice.wav', 'audio', 1))
        self.state['tracks'][3] = track('audio', 3, '配乐 1', item('music', 'old.mp3', 'audio', 3))
        self.state['tracks'][5] = track('audio', 5, '音效 1', item('effect', 'old.wav', 'audio', 5))
        calls = []

        def capture(app, project, draft, work, baseline, selection, needs, guard, cancel, **kwargs):
            guard()
            calls.append([item['uid'] for item in selection['source']])
            return {'audio': work / 'mix.wav'}

        with mock.patch('score_reference.capture', side_effect=capture):
            references = self.editor.prepare(([], []))
        self.assertEqual(calls, [['voice'], ['effect']])
        self.assertEqual(references['retained_mix'], self.work / '保留混音' / 'mix.wav')
        self.assertNotEqual(references['audio'], references['retained_mix'])
        self.draft.DeleteClips.assert_not_called()

    def test_sfx_only_retains_old_effects_when_no_new_effects_pass_verification(self):
        from score_workspace_worker import EditCopy

        self.editor=EditCopy({'timeline_id':'chosen','project_id':'project','include_music':False},
                             self.editor.progress,self.editor.job)
        self.state['tracks'][3]=track('audio',3,'配乐 1',item('music','old.mp3','audio',3))
        self.state['tracks'][5]=track('audio',5,'音效 1',item('effect','old.wav','audio',5))
        references=self.editor.prepare(([], []))
        self.assertEqual(references['retained_mix'],self.work/'保留混音'/'mix.wav')
        candidate=self.work/'candidate.wav'
        candidate.touch()
        self.patch('score_reference.isolated_audio',side_effect=AssertionError('unexpected dialogue render'))
        self.patch('isolation_sound.resolve_isolated_effects',return_value=set())
        result,_=self.editor.apply({'isolation':{'voice':{'enabled':True,'amount':100}},'dialogue':[],'frames':83},
                                   [dict(role='sfx',path=str(candidate),requires_isolated_a1_check=True)])
        self.assertEqual((result['timeline_name'],result['sound_effects']),('音效_第 2 集',0))
        self.assertIsNone(result['audio_bin_name'])
        self.draft.DeleteClips.assert_not_called()
        self.assertEqual(self.editor.isolation,{})

    def test_partial_marker_refusal_keeps_edit_and_existing_markers(self):
        existing={35.0:dict(name='已有标记',note='剪辑师备注')}
        self.source.GetMarkers.return_value=deepcopy(existing)
        args=self.effect_copy(issues=[dict(frame=35,title='音效',note='检查淡入'),
                                      dict(frame=60,title='音效',note='检查淡出')])
        add=self.draft.AddMarker.side_effect

        def refuse_second(frame,*payload):
            if frame==60:
                raise RuntimeError('标记接口暂不可用')
            return add(frame,*payload)

        self.draft.AddMarker.side_effect=refuse_second
        result,_=self.editor.apply(*args)
        self.manager.SaveProject.assert_called_once()
        self.assertTrue(result['audio_review_required'])
        self.assertEqual((result['sound_effects'],result['audio_review_marker_count']),(1,1))
        self.assertIn('标记接口暂不可用',result['audio_review_marker_warnings'][0])
        self.assertEqual(self.source.GetMarkers(),existing)
        added=self.draft.GetMarkers()[36.0]
        self.assertEqual(self.draft.GetMarkers(),{**existing,36.0:added})
        self.assertEqual(self.editor.review_markers,{36:added})
        self.assertEqual(added['native_field'],{'preserved':True})

    def test_skipping_final_mix_render_is_not_a_measurement_failure(self):
        result,_=self.editor.apply(*self.effect_copy())
        self.manager.SaveProject.assert_called_once()
        self.draft.AddMarker.assert_not_called()
        self.assertNotIn('audio_review_required',result)
        self.assertEqual(result['sound_effects'],1)

    def test_cancel_after_owned_marker_is_written_reclaims_exact_copy(self):
        args=self.effect_copy(issues=[dict(frame=35,title='音效',note='检查淡化')])
        add=self.draft.AddMarker.side_effect

        def add_then_cancel(*payload):
            accepted=add(*payload)
            (self.work/'cancel.requested').touch()
            return accepted

        self.draft.AddMarker.side_effect=add_then_cancel
        with self.assertRaises(CancelledError):
            self.editor.apply(*args)
        self.editor.rollback()
        self.assertNotIn(self.draft,self.timelines)
        self.manager.SaveProject.assert_not_called()

    def test_refusal_with_foreign_marker_change_blocks_save_and_rollback(self):
        self.source.GetMarkers.return_value={10.0:dict(name='已有标记',note='原始备注')}
        args=self.effect_copy(issues=[dict(frame=35,title='音效',note='检查淡化')])

        def refuse_after_change(*_):
            self.draft.GetMarkers.return_value[10.0]['note']='新的人工备注'
            return False

        self.draft.AddMarker.side_effect=refuse_after_change
        with self.assertRaisesRegex(RuntimeError,'标记出现未预期的变化'):
            self.editor.apply(*args)
        with self.assertRaisesRegex(RuntimeError,'标记发生变化'):
            self.editor.rollback()
        self.assertIn(self.draft,self.timelines)
        self.manager.SaveProject.assert_not_called()

    def test_native_save_failure_remains_hard_when_audio_needs_review(self):
        args=self.effect_copy(issues=[dict(frame=35,title='音效',note='检查淡化')])
        self.manager.SaveProject.return_value=False
        with self.assertRaisesRegex(UnsafeScoreEdit,'保存结果待核对'):
            self.editor.apply(*args)
        self.editor.rollback()
        self.assertIn(self.draft,self.timelines)
        self.manager.SaveProject.assert_called_once()

    def test_saved_marker_readback_checks_raw_payload(self):
        args=self.effect_copy(issues=[dict(frame=35,title='音效',note='检查淡化')])

        def save():
            self.draft.GetMarkers.return_value[35.0]['native_field']['preserved']=False
            return True

        self.manager.SaveProject.side_effect=save
        with self.assertRaisesRegex(RuntimeError,'标记发生变化'):
            self.editor.apply(*args)
        self.manager.SaveProject.assert_called_once()


class BatchWorkerTests(unittest.TestCase):
    def run_batch(self, action, **request_fields):
        from score_workspace_worker import EditCopy, run_task

        with TemporaryDirectory() as directory:
            work=Path(directory)
            request=dict(job_id='job',project_id='project',timeline_ids=['third','first','second'],
                         include_music=False,include_sfx=True,timeline_names={'first':'第 1 集'})
            request.update(request_fields)
            if 'timeline_id' in request:
                for field in ('timeline_ids','include_music','include_sfx'):
                    request.pop(field,None)
            write(work/'request.json',request)
            visits=[]

            def item_result(editor,library):
                visits.append((editor.source_id,editor.work.name,editor.include_music,editor.include_sfx))
                editor.source_name=editor.source_id+' verified'
                fields=action(editor,work) or {}
                return dict(source_timeline_id=editor.source_id,timeline_id=editor.source_id+'-copy',**fields),[]

            with mock.patch('score_workspace_worker.build_job',return_value={
                    'music_file':'music.wav','sfx_file':'effect.wav'}),mock.patch(
                    'score_workspace_worker.run_item',side_effect=item_result),mock.patch.object(
                    EditCopy,'rollback'),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                code=run_task(work)
                self.rollback_calls=EditCopy.rollback.call_count
            return code,visits,read(work/'status.json')

    def test_lost_ownership_stops_batch_without_rollback_of_unverified_copy(self):
        from native.isolated_audio import IsolatedAudioRecoveryError
        def interrupted(editor,work):
            raise IsolatedAudioRecoveryError('现场需复核')
        code,visits,status=self.run_batch(interrupted)
        self.assertEqual((code,len(visits),self.rollback_calls),(1,1,0))
        self.assertEqual([item['state'] for item in status['items']],['failed','skipped','skipped'])

    def test_failed_item_leaves_other_results_in_selection_order(self):
        def fail_middle(editor,work):
            if editor.source_id=='first':
                raise RuntimeError('所选达芬奇时间线不存在')

        code,visits,status=self.run_batch(fail_middle)
        self.assertEqual(self.rollback_calls,1)
        self.assertEqual(code,1)
        self.assertEqual(visits,[('third','时间线_001',False,True),('first','时间线_002',False,True),
                                 ('second','时间线_003',False,True)])
        self.assertEqual([item['state'] for item in status['items']],['completed','failed','completed'])
        self.assertEqual(status['items'][0]['result']['timeline_id'],'third-copy')
        self.assertEqual(status['items'][1]['source_timeline_name'],'first verified')
        self.assertEqual(status['items'][2]['result']['timeline_id'],'second-copy')
        self.assertNotIn('result',status)

    def test_cancel_sentinel_in_batch_root_stops_current_and_queued_items(self):
        def cancel_middle(editor,work):
            if editor.source_id=='first':
                (work/'cancel.requested').touch()
                editor.cancel()

        code,visits,status=self.run_batch(cancel_middle)
        self.assertEqual((code,status['state']),(2,'cancelled'))
        self.assertEqual([uid for uid,*_ in visits],['third','first'])
        self.assertEqual([item['state'] for item in status['items']],['completed','cancelled','skipped'])
        self.assertEqual(status['items'][0]['result']['timeline_id'],'third-copy')

    def test_project_switch_stops_later_items(self):
        def switch_during_edit(editor,work):
            if editor.source_id=='first':
                raise UnsafeScoreEdit('当前达芬奇工程已切换，请重新选择时间线')

        code,visits,status=self.run_batch(switch_during_edit)
        self.assertEqual((code,status['state']),(1,'failed'))
        self.assertEqual([uid for uid,*_ in visits],['third','first'])
        self.assertIn('工程已切换',status['error'])
        self.assertEqual([item['state'] for item in status['items']],['completed','failed','skipped'])
        self.assertIsNone(status['items'][2]['error'])

    def test_first_unsafe_failure_does_not_label_the_whole_batch_as_attempted(self):
        def unsafe(editor,work):
            raise UnsafeScoreEdit('未完成副本需要核对')
        code,visits,status=self.run_batch(unsafe,timeline_ids=[str(i) for i in range(7)])
        self.assertEqual((code,len(visits)),(1,1))
        self.assertEqual([row['state'] for row in status['items']],['failed']+['skipped']*6)
        self.assertIn('6 条未执行',status['message'])
        self.assertTrue(all(row['error'] is None for row in status['items'][1:]))

    def test_legacy_single_timeline_uses_both_roles_and_top_level_result(self):
        code,visits,status=self.run_batch(lambda editor,work:None,timeline_id='single')
        self.assertEqual((code,status['state']),(0,'completed'))
        self.assertEqual(visits,[('single','时间线_001',True,True)])
        self.assertEqual(status['source_timeline_id'],'single')
        self.assertEqual(status['result'],status['items'][0]['result'])

    def test_review_result_stays_completed_and_publishes_review_message(self):
        review=dict(audio_review_required=True,audio_review_reason='全混音需复核',audio_review_marker_count=1)
        code,_,status=self.run_batch(lambda editor,work:review,timeline_id='single')
        self.assertEqual((code,status['state'],status['message']),(0,'completed','已保存，音频需复核'))
        self.assertTrue(status['result']['audio_review_required'])

        code,_,status=self.run_batch(lambda editor,work:review if editor.source_id=='first' else {})
        self.assertEqual((code,status['state']),(0,'completed'))
        self.assertIn('1 条音频需复核',status['message'])
        self.assertEqual([item['state'] for item in status['items']],['completed']*3)

    def test_single_modes_skip_unselected_inputs_and_candidate_lookup(self):
        from score_workspace_worker import run_task

        for include_music in (True, False):
            with self.subTest(include_music=include_music), TemporaryDirectory() as folder:
                root = Path(folder)
                runtime = root/'runtime'
                runtime.mkdir()
                for executable in ('ffmpeg.exe', 'ffprobe.exe'):
                    (runtime/executable).touch()
                song = root/'sounds/音乐/配乐.wav'
                effect = root/'sounds/音效/悬疑/低频鼓.mp3'
                wanted = song if include_music else effect
                wanted.parent.mkdir(parents=True)
                wanted.touch()
                request = dict(job_id='job', project_id='project', timeline_ids=['timeline'],
                               installation=str(root), resolve_home=str(root), cache_root=str(root/'cache'),
                               include_music=include_music, include_sfx=not include_music)
                unselected = 'sfx_file' if include_music else 'music_file'
                request[unselected] = str(root/'无法访问的素材')
                write(root/'request.json', request)
                default = 'sound_library.default_sfx_candidates' if include_music else 'sound_library.library'
                music_lookup = nullcontext() if include_music else mock.patch(
                    'music_score.candidate_paths', side_effect=PermissionError('音乐候选不可访问'))
                # This fixture models a workbench with no bundled favorites.
                # Its library belongs to the temporary app, not the test runner.
                with mock.patch(default, side_effect=PermissionError('未选素材库不可访问')) as unused, \
                        mock.patch('score_workspace_worker.APP', root), \
                        music_lookup, mock.patch.dict('os.environ', {}), \
                        mock.patch('sound_library.DEFAULT_SFX_CATALOG', root/'不存在.sqlite'), \
                        mock.patch('edit_job.bundled_model_profile', return_value={'model':'Qwen4.gguf'}), \
                        mock.patch('score_workspace_worker.run_item', return_value=({'timeline_id':'copy'}, [])) as item, \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = run_task(root)
                self.assertEqual((code, read(root/'status.json')['state']), (0, 'completed'))
                unused.assert_not_called()
                editor, libraries = item.call_args.args
                self.assertNotIn(unselected, editor.job)
                self.assertEqual(libraries, ([song], []) if include_music else ([], [str(effect)]))


if __name__=='__main__':
    unittest.main()
