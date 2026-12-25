"""Native AAC clocks and the pre-append boundary for optional effect recovery."""
import copy
import json
from pathlib import Path
from subprocess import TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1]/'engine'
sys.path[:0] = [str(ENGINE),str(ENGINE/'resolve_components/scripts')]
from native import clips, effect_import, timeline
from native.state import CancelledError
from audio_track_contract import new_plan
from test_score_bins import Pool, media


def sample(path, at=25, first=0, length=10):
    return dict(role='sfx',sfx_reference='original',path=str(path),library_source=str(path),
                source_in_s=first/25,source_out_s=(first+length)/25,record_start_s=at/25,
                library_source_in_s=first/25,library_source_out_s=(first+length)/25,
                record_length_frames=length,gain_db=-11.0,attack_frame=at+3)


def source(uid,path,count=34,**changes):
    clip=media(uid,str(path))
    props={'File Path':str(path),'FPS':'25','Type':'Audio','Start':'0','Frames':str(count),**changes}
    clip.GetClipProperty.side_effect=lambda name=None: props if name is None else props[name]
    return clip


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path=self.root/'空气whoosh 快速4.AAC'
        self.path.write_bytes(b'fixture')
        self.pool=Pool()
        self.job={'ffprobe':'probe'}
        self.enterContext(patch.object(effect_import,'APP_DIR',self.root))

    def test_aac_counts_samples_not_bitrate_and_never_loosens_two_frame_limit(self):
        duration=60*1024/44100
        payload=json.dumps({'streams':[{'sample_rate':'44100'}],'frames':[{'nb_samples':1024}]*60}).encode()
        result=SimpleNamespace(returncode=0,stderr=b'',stdout=payload)
        cache={}
        key=clips.file_key(self.path)
        with patch('native.timeline.subprocess.run',return_value=result) as read, \
             patch('music_score.source_duration',side_effect=AssertionError('rate estimate used')):
            for count,expected in [(34,True),(35,True),(30,False),(32,False),(38,False)]:
                self.assertEqual(bool(timeline._complete_audio(source('x',self.path,count),key,self.job,cache)),expected)
            for fields in [{'Start':'2'},{'Duration':'00:00:00:10'},{'Type':'Video'}]:
                self.assertFalse(timeline._complete_audio(source('x',self.path,**fields),key,self.job,cache))
            self.assertAlmostEqual(cache[key],duration)
            read.assert_called_once()
            self.assertIn('-show_frames',read.call_args.args[0])

    def test_decoder_errors_do_not_fall_back_to_estimate(self):
        for data,stderr in [(b'{}',b''),(b'bad',b''),(b'{"frames":[]}',b''),(
                b'{"streams":[{"sample_rate":"44100"}],"frames":[{"nb_samples":1024}]}',b'decode error')]:
            proc=SimpleNamespace(returncode=0,stderr=stderr,stdout=data)
            with patch('native.timeline.subprocess.run',return_value=proc):
                self.assertIsNone(timeline._aac_seconds(self.job,self.path))
        with patch('native.timeline.subprocess.run',side_effect=TimeoutExpired('probe',20)):
            self.assertIsNone(timeline._aac_seconds(self.job,self.path))

    def test_incomplete_reused_asset_is_ignored_and_transient_import_is_read_again(self):
        key=clips.file_key(self.path)
        folder=self.pool.current
        folder.GetClipList().append(source('partial',self.path,8))
        def load(paths):
            item=source('fresh',self.path)
            original=item.GetClipProperty.side_effect
            def read(field=None):
                item.GetClipProperty.side_effect=original
                return {} if field is None else original(field)
            item.GetClipProperty.side_effect=read
            folder.GetClipList().append(item)
            return [item]
        self.pool.ImportMedia=Mock(side_effect=load)
        optional={key:None}
        with patch.object(timeline,'_aac_seconds',return_value=1.393) as probe:
            sources,_=timeline.import_sources(self.pool,[self.path],self.job,reuse=[self.path],
                                              folder=folder,optional=optional)
        self.assertEqual(sources[key].GetUniqueId(),'fresh')
        self.assertIsNone(optional[key])
        probe.assert_called_once()
        self.pool.ImportMedia.assert_called_once()

    def test_same_asset_short_tail_keeps_the_earlier_valid_trim_and_plan_indices(self):
        picture=dict(path=str(self.root/'video.mov'),source_in_s=0,source_out_s=4,has_audio=False)
        audio=[sample(self.path,at=5,first=23,length=12),sample(self.path,at=50)]
        for row in audio:
            row['sfx_peak_profile']='perceptual_sfx_v2'
        plan=new_plan(dict(segments=[picture],audio=audio,timeline_frames=100),False)
        original=copy.deepcopy(plan)
        self.pool.current.GetClipList().append(source('one',self.path,34))
        with patch.object(timeline,'_aac_seconds',return_value=1.393):
            sources,facts,actual,skipped=timeline._import_audio(self.pool,self.pool.current,self.job,
                                                              self.root,plan,None,'p','t')
        self.assertEqual(skipped,{0})
        self.assertEqual(plan,original)
        facts[clips.file_key(picture['path'])]=dict(media_kind='video',start=0,out=100,fps=25)
        rows=clips.add_rows(actual,facts,skipped_effects=skipped)[0]
        self.assertEqual([r['sfx_peak_index'] for r in rows if 'sfx_peak_index' in r],[1])
        self.assertEqual(json.loads((self.root/effect_import.RECEIPT).read_bytes())['events'][0]['action'],'skip')

    def test_required_music_and_shared_source_stay_strict(self):
        effect=sample(self.path)
        music=dict(effect,role='music',music_reference='original')
        music.pop('sfx_reference')
        with patch.object(timeline,'_aac_seconds',return_value=1.39):
            for specs in ([music],[music,effect]):
                with self.assertRaisesRegex(RuntimeError,'未读回完整'):
                    timeline._import_audio(self.pool,self.pool.current,self.job,self.root,
                                           dict(audio=specs),None,'p','t')
        self.assertFalse((self.root/effect_import.RECEIPT).exists())

    def test_wrong_path_duplicate_and_folder_switch_are_not_skips(self):
        wrong=source('different',self.root/'other.aac',3)
        for response in ([wrong],[wrong,wrong]):
            self.pool.current.GetClipList().extend(response)
            with patch.object(self.pool,'ImportMedia',return_value=response), \
                 patch.object(timeline,'_aac_seconds',return_value=1.39), self.assertRaises(RuntimeError):
                timeline._import_audio(self.pool,self.pool.current,self.job,self.root,
                                       dict(audio=[sample(self.path)]),None,'p','t')
        previous=self.pool.current
        def switch(_):
            self.pool.current=self.pool.root
            return []
        with patch.object(self.pool,'ImportMedia',side_effect=switch),self.assertRaisesRegex(RuntimeError,'已切换'):
            timeline._import_audio(self.pool,previous,self.job,self.root,dict(audio=[sample(self.path)]),None,'p','t')
        self.assertFalse((self.root/effect_import.RECEIPT).exists())

    def test_cancel_and_unexpected_sdk_errors_propagate(self):
        plan=dict(audio=[sample(self.path)])
        with patch.object(self.pool,'ImportMedia',side_effect=RuntimeError('sdk disconnected')), \
             self.assertRaisesRegex(RuntimeError,'sdk disconnected'):
            timeline._import_audio(self.pool,self.pool.current,self.job,self.root,plan,None,'p','t')
        (self.root/'cancel.requested').touch()
        with patch.object(self.pool,'ImportMedia',return_value=[]),self.assertRaises(CancelledError):
            timeline._import_audio(self.pool,self.pool.current,self.job,self.root,plan,None,'p','t')

    def test_manual_selection_never_switches_to_a_different_recording(self):
        import sfx_favorites
        row=sample(self.path)
        approved=sfx_favorites.collection()['favorites']
        a=next(r for r in approved if r['number']==3)
        other=next(r for r in approved if r['number']==11)
        row.update(library_sha256=a['sha256'],sfx_source_version=dict(sha256=a['sha256']),
                   sfx_editorial=True,effect_family='whoosh',strength=1,event_type='reaction_turn')
        assets=[dict(r,path=self.root/(r['id']+ '.aac'),uses=['reaction_turn']) for r in (a,other)]
        for job in [dict(sfx_file=str(self.path)),dict(_library_sources=dict(sfx='manual'))]:
            self.assertEqual([mode for mode,_ in effect_import._alternatives(job,row,assets)],['bundled'])
        self.assertEqual([mode for mode,_ in effect_import._alternatives({},row,assets)],['bundled','similar'])
