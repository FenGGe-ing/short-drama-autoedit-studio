from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from audio_track_contract import FIXED_NAMES, new_plan
from native import clips
from native.state import native_audio_plan, snapshot, verify_native_audio


ORIGIN = 90000


def row(path, role, track, at, duration, **fields):
    return dict(kind='audio', path=str(Path(path).resolve()), role=role, track=track, at=at,
                duration=duration, source_fps=25, gain_db=None, **{'in': 0, 'out': duration}, **fields)


def item_for(row):
    item = Mock()
    item.GetStart.return_value = ORIGIN + row['at']
    item.GetEnd.return_value = ORIGIN + row['at'] + row['duration']
    item.GetSpeed.return_value = {'Percentage': 100}
    item.GetClipEnabled.return_value = True
    item.GetProperties.return_value = {}
    item.GetMediaPoolItem.return_value.GetClipProperty.return_value = row['path']
    item.GetName.return_value = Path(row['path']).name
    item.GetFades.return_value = {'FadeIn': 0, 'FadeOut': 0}
    return item


def timeline_with(items):
    timeline = Mock()
    timeline.GetStartFrame.return_value = ORIGIN
    timeline.GetEndFrame.return_value = ORIGIN + 100
    timeline.GetSetting.return_value = {}
    timeline.GetTrackCount.side_effect = lambda kind: 6 if kind == 'audio' else 0
    timeline.GetTrackName.side_effect = lambda kind, track: FIXED_NAMES[str(track)]
    timeline.GetIsTrackEnabled.return_value = True
    timeline.GetItemListInTrack.side_effect = lambda kind, track: list(items.get(track, []))
    return timeline


class NativeAudioMetadataTests(unittest.TestCase):
    def original_effect(self, start=25, at=5, length=23, **changes):
        path=str(Path('complete-impact.wav').resolve())
        spec=dict(role='sfx',sfx_reference='original',path=path,library_source=path,
                  source_in_s=start/25,source_out_s=(start+length)/25,
                  library_source_in_s=start/25,library_source_out_s=(start+length)/25,
                  record_start_s=at/25,record_length_frames=length,gain_db=-6.4,
                  sfx_peak_profile='perceptual_sfx_v2',sfx_target_dbfs=-10.,
                  native_fades=dict(fade_in=2,fade_out=9))
        return dict(spec,**changes)

    def test_one_original_reused_for_two_independent_edits_and_read_back_after_import(self):
        from native import timeline as builder
        first=self.original_effect()
        second=self.original_effect(68,at=18,gain_db=-8.1)
        picture=dict(path='picture.mov',source_in_s=0,source_out_s=4,has_audio=False)
        plan=new_plan(dict(segments=[picture],audio=[first,second]),False)
        path=first['path']
        def media(uid,frames):
            result=Mock()
            props={'File Path':path,'FPS':'24','Start':'0','Frames':str(frames),'Type':'Audio'}
            result.GetClipProperty.side_effect=lambda key=None:props if key is None else props[key]
            result.GetUniqueId.return_value=uid
            return result
        pool=Mock()
        root=pool.GetRootFolder.return_value
        folder=Mock()
        complete=media('full',240)
        root.GetClipList.return_value=[media('short',130)]
        root.GetSubFolderList.return_value=[folder]
        folder.GetClipList.return_value=[complete]
        folder.GetSubFolderList.return_value=[]
        with patch('music_score.source_duration',return_value=10.) as probe:
            reused=builder._original_audio_paths(plan['audio'])
            sources,facts=builder.import_sources(pool,[path,path],{'ffprobe':'test'},reuse=reused)
        key=clips.file_key(path)
        self.assertEqual(sources,{key:complete})
        pool.ImportMedia.assert_not_called()
        probe.assert_called_once()
        facts[clips.file_key('picture.mov')]=dict(start=0,out=100,fps=25,media_kind='video')
        rows=clips.add_rows(plan,facts)[0][1:]
        self.assertEqual([(r['track'],r['in'],r['out'],r['duration']) for r in rows],[(5,24,46,23),(6,65,87,23)])
        self.assertEqual([r['sfx_peak_index'] for r in rows],[0,1])
        self.assertFalse(any('score' in r for r in rows))
        tracks={}
        draft=timeline_with(tracks)
        def insert(entries):
            [entry]=entries
            track=entry['trackIndex']
            row=rows[track-5]
            self.assertIs(entry['mediaPoolItem'],complete)
            self.assertEqual((entry['startFrame'],entry['endFrame']),(row['in'],row['out']-1))
            item=item_for(row)
            item.GetTrackTypeAndIndex.return_value=['audio',track]
            item.GetMediaPoolItem.return_value=complete
            item.GetSourceStartFrame.return_value=entry['startFrame']
            item.GetSourceEndFrame.return_value=entry['endFrame']+1
            item.GetProperty.return_value=0.
            def volume(key,value):
                item.GetProperty.return_value=value
                return True
            def fades(value):
                item.GetFades.return_value=value
                return True
            item.SetProperty.side_effect=volume
            item.SetFades.side_effect=fades
            item.SetProperties.return_value=True
            tracks[track]=[item]
            return [item]
        pool.AppendToTimeline.side_effect=insert
        for row in rows:
            placed=clips.append(draft,pool,complete,row,facts[key])
            placed.SetFades.assert_called_once_with(dict(FadeIn=2,FadeOut=9))
            self.assertEqual(placed.GetProperty('AudioVolume'),row['gain_db'])
            self.assertIs(clips.append(draft,pool,complete,row,facts[key]),placed)
        self.assertEqual(pool.AppendToTimeline.call_count,2)
        proof=native_audio_plan(rows)
        self.assertEqual(proof['transitions'],[])
        self.assertEqual([r['source_frames'] for r in proof['items']],[[24,46],[65,87]])
        self.assertEqual(verify_native_audio(draft,proof),proof)
        second_item=tracks[6][0]
        second_item.GetSourceStartFrame.return_value=64
        with self.assertRaisesRegex(RuntimeError,'首次写入'):
            verify_native_audio(draft,proof)
        second_item.GetSourceStartFrame.return_value=65
        second_item.GetSourceEndFrame.return_value=241
        with self.assertRaisesRegex(RuntimeError,'physical source bounds'):
            verify_native_audio(draft,proof)
        second_item.GetSourceEndFrame.return_value=87
        second_item.GetProperty.return_value=-3.
        with self.assertRaisesRegex(RuntimeError,'增益'):
            verify_native_audio(draft,proof)
        second_item.GetProperty.return_value=-8.1
        second_item.GetMediaPoolItem.return_value=media('reimport',240)
        self.assertEqual(verify_native_audio(draft,proof),proof)
        second_item.GetMediaPoolItem.return_value.GetClipProperty()['FPS']='25'
        with self.assertRaisesRegex(RuntimeError,'帧率'):
            verify_native_audio(draft,proof)

    def test_original_source_validation_and_explicit_whole_file_trim(self):
        source=dict(media_kind='audio',start=0,out=48,fps=25)
        spec=self.original_effect(0,length=48)
        target=clips.library_row(spec,source,5,5,48)
        with patch('wave.open',side_effect=AssertionError('must keep explicit endpoints')):
            self.assertFalse(clips.full_pcm_window(target,source))
        for changes in (dict(library_source=str(Path('other.wav').resolve())),dict(path='relative.wav'),
                        dict(role='music'),dict(music_reference='original'),dict(transition_out={}),
                        dict(library_source_in_s=.04),dict(source_in_s=.01,library_source_in_s=.01),
                        dict(gain_db=float('nan')),dict(gain_db=True),dict(record_length_frames=47)):
            with self.subTest(changes=changes),self.assertRaises(RuntimeError):
                clips.library_row(dict(spec,**changes),source,5,5,48)
        for changes in (dict(media_kind='video'),dict(out=47),dict(file_duration_s=1.91),
                        dict(fps=None),dict(conflicting_bounds=True)):
            with self.subTest(changes=changes),self.assertRaises(RuntimeError):
                clips.library_row(spec,dict(source,**changes),5,5,48)
        for fades in ((-1,1),(True,1),(1.5,2),(1,0),(2,46),(2,47)):
            with self.subTest(fades=fades),self.assertRaises(RuntimeError):
                clips.add_effect_fades(target,dict(spec,native_fades=dict(fade_in=fades[0],fade_out=fades[1])),48)

    def effect_rows(self, **changes):
        picture=dict(path='picture.mov',record_start_s=0,source_in_s=0,source_out_s=4,has_audio=False)
        spec=dict(path='impact.wav',role='sfx',source_in_s=0,source_out_s=72/25,
                  record_start_s=.4,record_length_frames=72,native_fades=dict(fade_in=0,fade_out=35))
        spec.update(changes)
        plan=new_plan(dict(segments=[picture],audio=[spec]),False)
        facts={clips.file_key(picture['path']):dict(start=0,out=100,fps=25,media_kind='video'),
               clips.file_key(spec['path']):dict(start=0,out=72,fps=25,media_kind='audio')}
        return clips.add_rows(plan,facts)[0]

    def test_effect_native_fade_out_preserves_gain_and_is_verified_again(self):
        rows=self.effect_rows()
        target=rows[-1]
        self.assertEqual((target['role'],target['track'],target['at'],target['duration']),('音效',5,10,72))
        item=item_for(target)
        item.GetProperties.return_value={'AudioVolume':-3.25}
        def set_fades(values):
            item.GetFades.return_value=dict(values)
            return True
        item.SetFades.side_effect=set_fades
        item.SetProperties.return_value=True
        clips.apply_audio_fields(item,target)
        clips.apply_audio_fields(item,target)
        item.SetFades.assert_called_once_with({'FadeIn':0,'FadeOut':35})
        item.SetProperties.assert_called_once_with({'AudioVolume':-3.25})
        evidence=native_audio_plan(rows)
        self.assertEqual(evidence['transitions'],[])
        reopened=timeline_with({5:[item]})
        self.assertEqual(verify_native_audio(reopened,evidence),evidence)
        item.GetFades.return_value['FadeOut']=34
        with self.assertRaisesRegex(RuntimeError,'原生淡化读回与计划不同'):
            verify_native_audio(reopened,evidence)

    def test_effect_only_accepts_standalone_positive_partial_fade_out(self):
        invalid=[None,{},dict(fade_out=35),dict(fade_in=1,fade_out=35),
                 dict(fade_in=False,fade_out=35),dict(fade_in=0,fade_out=35,extra=1)]
        invalid.extend(dict(fade_in=0,fade_out=n) for n in (True,0,-1,35.5,72,73))
        for fades in invalid:
            with self.subTest(fades=fades),self.assertRaisesRegex(RuntimeError,'独立音效'):
                self.effect_rows(native_fades=fades)
        with self.assertRaisesRegex(RuntimeError,'独立音效'):
            self.effect_rows(role='环境声')
        for edge in ('transition_in','transition_out'):
            with self.subTest(edge=edge),self.assertRaisesRegex(RuntimeError,'仅用于配乐'):
                self.effect_rows(**{edge:dict(kind='crossfade')})

    def test_native_fades_written_and_verified_without_duplicate_insert(self):
        target = row('score.wav', '配乐', 3, 0, 25, native_fades=dict(fade_in=3, fade_out=5))
        item = item_for(target)
        item.GetProperties.return_value = {'AudioVolume': 0.0}
        tracks = {}
        timeline = timeline_with(tracks)

        def insert(_):
            tracks[3] = [item]
            return [item]

        def set_fades(actual):
            item.GetFades.return_value = dict(actual)
            return True

        def commit_gain(_):
            self.assertEqual(item.GetFades(), {'FadeIn': 3, 'FadeOut': 5})
            return True

        item.SetFades.side_effect = set_fades
        item.SetProperties.side_effect = commit_gain
        pool = Mock()
        pool.AppendToTimeline.side_effect = insert
        source = dict(start=0, out=50, fps=25)
        with patch.object(clips.redit, 'checked_physical_source_bounds',
                          return_value=dict(start=0, end_inclusive=24)):
            self.assertIs(clips.append(timeline, pool, Mock(), target, source), item)
            self.assertIs(clips.append(timeline, pool, Mock(), target, source), item)
        item.SetFades.assert_called_once_with({'FadeIn': 3, 'FadeOut': 5})
        item.SetProperties.assert_called_once_with({'AudioVolume': 0.0})
        pool.AppendToTimeline.assert_called_once()

    def test_failed_fade_commit_is_not_accepted_even_when_get_fades_matches(self):
        target = row('score.wav', '配乐', 3, 0, 25, native_fades=dict(fade_in=0, fade_out=5))
        for writes_gain in (False, True):
            with self.subTest(writes_gain=writes_gain):
                item = item_for(target)
                item.GetProperties.return_value = {'AudioVolume': -1.2}
                item.GetFades.side_effect = [{'FadeIn': 0, 'FadeOut': 0}, {'FadeIn': 0, 'FadeOut': 5}]
                item.SetFades.return_value = True

                def commit_gain(_):
                    if writes_gain:
                        item.GetProperties.return_value = {'AudioVolume': -2.2}
                    return writes_gain

                item.SetProperties.side_effect = commit_gain
                with self.assertRaisesRegex(RuntimeError, '未能在保持片段音量的情况下提交原生淡化'):
                    clips.apply_audio_fields(item, target)
                item.SetProperties.assert_called_once_with({'AudioVolume': -1.2})

    def test_failed_fade_readback_and_noop_label_write_raise(self):
        target = row('score.wav', '配乐', 3, 0, 25, native_fades=dict(fade_in=0, fade_out=5))
        item = item_for(target)
        item.GetFades.return_value = None
        item.SetFades.return_value = True
        with self.assertRaisesRegex(RuntimeError, '无法写入并核对片段原生淡化'):
            clips.apply_audio_fields(item, target)

        target = row('impact.wav', '音效', 5, 0, 25, display_name='重击 · impact')
        item = item_for(target)
        clips.apply_audio_fields(item, target)
        item.SetName.assert_called_once_with(target['display_name'])
        with self.assertRaisesRegex(RuntimeError, '音效标签读回与计划不同'):
            clips.observed_audio_fields(item, target)

    def test_import_uses_actual_fade_label_and_overlap_windows(self):
        crossfade = dict(id='m1', kind='crossfade', start_frame=20, end_frame=25, anchor_frame=22)
        planned = [
            row('out.wav', '配乐', 3, 0, 25, native_fades=dict(fade_in=0, fade_out=5), transition_out=crossfade),
            row('in.wav', '配乐', 4, 20, 25, native_fades=dict(fade_in=5, fade_out=0), transition_in=crossfade),
            row('impact.wav', '音效', 5, 22, 4, display_name='重击 · impact'),
            row('ending.mov', '片尾原声', 6, 50, 50),
        ]
        evidence = native_audio_plan(planned)
        tracks = {}
        for target in planned:
            item = item_for(target)
            if 'native_fades' in target:
                item.GetFades.return_value = {'FadeIn': float(target['native_fades']['fade_in']),
                                              'FadeOut': float(target['native_fades']['fade_out'])}
            if 'display_name' in target:
                item.GetName.return_value = target['display_name']
            tracks[target['track']] = [item]
        project = Mock()
        reopened = timeline_with(tracks)
        reopened_state = snapshot(project, reopened, audio_evidence=evidence)
        self.assertEqual(reopened_state['native_audio'], evidence)

        imported = timeline_with(tracks)
        self.assertEqual(verify_native_audio(imported, reopened_state['native_audio']), evidence)
        tracks[4][0].GetEnd.return_value += 1
        with self.assertRaisesRegex(RuntimeError, '起止帧与计划不符'):
            verify_native_audio(imported, evidence)
        tracks[4][0].GetEnd.return_value -= 1
        tracks[4][0].GetFades.return_value['FadeIn'] = 4
        with self.assertRaisesRegex(RuntimeError, '原生淡化读回与计划不同'):
            verify_native_audio(imported, evidence)
        tracks[4][0].GetFades.return_value['FadeIn'] = 5
        tracks[5][0].GetName.return_value = 'impact.wav'
        with self.assertRaisesRegex(RuntimeError, '音效标签读回与计划不同'):
            verify_native_audio(imported, evidence)

    def test_legacy_snapshot_does_not_require_native_fades(self):
        item = item_for(row('old.wav', '配乐', 3, 0, 25))
        item.GetFades.side_effect = AttributeError
        before = snapshot(Mock(), timeline_with({3: [item]}))
        self.assertNotIn('native_audio', before)
        item.GetFades.assert_not_called()

    def test_tail_sound_cannot_share_frames_with_an_effect_on_a6(self):
        tracks = [row('impact.wav', '音效', 6, 40, 10),
                  row('ending.mov', '片尾原声', 6, 45, 55)]
        with self.assertRaisesRegex(RuntimeError, '同一音轨的音频片段发生交叠'):
            native_audio_plan(tracks)
        self.assertEqual(len(native_audio_plan([dict(tracks[0], duration=5), tracks[1]])['items']), 2)

    def test_the_source_crossfade_is_addressed_on_actual_tracks(self):
        path = str(Path('picture.mov').resolve())
        edge = dict(id='d1', kind='crossfade', start_frame=20, end_frame=25, anchor_frame=22)
        picture = dict(path=path, record_start_s=0, source_in_s=0, source_out_s=3)
        earlier = dict(picture, source_out_s=1, transition_out=edge)
        later = dict(picture, record_start_s=.8, source_in_s=1, source_out_s=2, transition_in=edge)
        plan = new_plan(dict(segments=[picture], dialogue_segments=[earlier, later]), False)
        metadata = {clips.file_key(path): dict(start=0, out=100, fps=25)}

        rows, _, _, _ = clips.add_rows(plan, metadata)
        audio = [target for target in rows if target['kind'] == 'audio']
        self.assertEqual([(target['track'],target['at'],target['duration']) for target in audio],
                         [(1,0,25),(2,20,25)])
        self.assertEqual(native_audio_plan(rows)['transitions'],
                         [dict(edge, role='同期原声', outgoing_track_index=1, incoming_track_index=2)])
        plan['dialogue_segments'][0]['source_out_s']=.96
        with self.assertRaisesRegex(ValueError, '真实交叠'):
            clips.add_rows(plan, metadata)


if __name__ == '__main__':
    unittest.main()
