"""No Resolve session. Exercise both placement paths against local, isolated files."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ENGINE=Path(__file__).resolve().parents[1]/'engine'
sys.path[:0]=[str(ENGINE),str(ENGINE/'resolve_components'/'scripts')]

from audio_track_contract import FIXED_NAMES, new_plan
from native import clips, timeline
from native.state import native_audio_plan, verify_native_audio
from score_timeline import native_rows
from score_workspace_worker import EditCopy


def media(path,uid,frames=100):
    item=Mock()
    props={'File Path':str(path),'Type':'Audio','FPS':'25','Start':'0','Frames':str(frames)}
    item.GetUniqueId.return_value=uid
    item.GetClipProperty.side_effect=lambda key=None:props if key is None else props[key]
    return item


def placed(row,source):
    item=Mock()
    item.GetStart.return_value=row['at']
    item.GetEnd.return_value=row['at']+row['duration']
    item.GetSourceStartFrame.return_value=row['in']
    item.GetSourceEndFrame.return_value=row['out']
    item.GetMediaPoolItem.return_value=source
    item.GetTrackTypeAndIndex.return_value=['audio',row['track']]
    item.GetClipEnabled.return_value=True
    item.GetSpeed.return_value={'Percentage':100}
    item.GetProperty.return_value=row['gain_db']
    item.GetFades.return_value={'FadeIn':0,'FadeOut':0}
    return item


class NativeLibraryIdentityTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home=Path(temp.name)
        self.paths=[]
        for folder in ('原曲','音效'):
            path=self.home/folder/'同名.wav'
            path.parent.mkdir()
            path.write_bytes(folder.encode())
            self.paths.append(path)
        self.music,self.effect=self.paths
        self.pool=Mock()
        self.root=self.pool.GetRootFolder.return_value
        self.root.GetClipList.return_value=[]
        self.root.GetSubFolderList.return_value=[]
        self.tracks={}
        self.tl=Mock()
        self.tl.GetStartFrame.return_value=0
        self.tl.GetTrackCount.return_value=6
        self.tl.GetTrackName.side_effect=lambda _,tr:FIXED_NAMES[str(tr)]
        self.tl.GetIsTrackEnabled.return_value=True
        self.tl.GetItemListInTrack.side_effect=lambda _,tr:self.tracks.get(tr,[])
        patcher=patch('music_score.source_duration',return_value=4.)
        self.probe=patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(clips._library_checks.cache_clear)

    def spec(self,role='music',at=0):
        path=self.music if role=='music' else self.effect
        return dict(role=role,**{role+'_reference':'original'},path=str(path),library_source=str(path),
                    library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    source_in_s=.4,source_out_s=1.2,library_source_in_s=.4,library_source_out_s=1.2,
                    record_start_s=at/25,record_length_frames=20,gain_db=-8.)

    def load(self,specs):
        expected=clips.library_identities(specs,'source-project','owned-timeline')
        paths=timeline._original_audio_paths(specs)
        return timeline.import_sources(self.pool,paths,{'ffprobe':'stub'},reuse=paths,library=expected)

    def test_same_basename_short_subclip_and_repeated_trims(self):
        specs=[self.spec(),self.spec(at=40),self.spec('sfx')]
        hashing=patch('library_selection.hashlib.file_digest',wraps=hashlib.file_digest)
        digest=hashing.start()
        self.addCleanup(hashing.stop)
        song=media(self.music,'song')
        self.root.GetClipList.return_value=[media(self.effect,'impact'),media(self.music,'partial',30)]
        child=Mock()
        child.GetClipList.return_value=[song]
        child.GetSubFolderList.return_value=[]
        self.root.GetSubFolderList.return_value=[child]
        sources,facts=self.load(specs)
        self.assertEqual(self.probe.call_count,2)
        self.pool.ImportMedia.assert_not_called()
        self.assertIs(sources[clips.file_key(self.music)],song)
        picture=dict(path=str(self.home/'camera.mov'),source_in_s=0,source_out_s=4,has_audio=False)
        facts[clips.file_key(picture['path'])]=dict(media_kind='video',fps=25,start=0,out=100)
        plan=new_plan(dict(segments=[picture],audio=specs),False)
        auto=clips.add_rows(plan,facts)[0][1:]
        copy=native_rows(specs,facts,dict(fps='25',start_frame=0,tracks=[]),dict(first=0,end=100,tail=[]))
        def identity(rows):
            return sorted((r['at'],r['role'],r['library_identity']['media_uid']) for r in rows)
        # Automatic edits alternate music tracks, standalone edits use a free lane.
        self.assertEqual(identity(auto),[(0,'配乐','song'),(0,'音效','impact'),(40,'配乐','song')])
        self.assertEqual(identity(auto),identity(copy))
        songs=[]
        for row in auto:
            key=clips.file_key(row['path'])
            clip=placed(row,sources[key])
            self.tracks.setdefault(row['track'],[]).append(clip)
            if row['role']=='配乐':
                songs.append(clip)
            self.assertIs(clips.append(self.tl,self.pool,sources[key],row,facts[key]),clip)
        proof=native_audio_plan(auto)
        self.assertEqual(verify_native_audio(self.tl,proof),proof)
        # A verified DRP may assign different IDs in the other project only.
        for clip in songs:
            clip.GetMediaPoolItem.return_value=media(self.music,'import-song')
        with self.assertRaisesRegex(RuntimeError,'身份已变化'):
            verify_native_audio(self.tl,proof,project_uid='source-project')
        self.assertEqual(verify_native_audio(self.tl,proof,project_uid='import-project'),proof)
        self.assertEqual(digest.call_count,2)
        songs[1].GetMediaPoolItem.return_value=media(self.music,'import-song',30)
        with self.assertRaisesRegex(RuntimeError,'完整时长'):
            verify_native_audio(self.tl,proof,project_uid='import-project')
        songs[1].GetMediaPoolItem.return_value=media(self.music,'split')
        with self.assertRaisesRegex(RuntimeError,'一一对应'):
            verify_native_audio(self.tl,proof,project_uid='import-project')
        songs[1].GetMediaPoolItem.return_value=media(self.music,'import-song')
        self.tracks[5][0].GetMediaPoolItem.return_value=media(self.effect,'import-song')
        with self.assertRaisesRegex(RuntimeError,'一一对应'):
            verify_native_audio(self.tl,proof,project_uid='import-project')

    def test_wrong_path_and_inconsistent_pool_id_rejected(self):
        song=self.spec()
        for result in ([media(self.effect,'wrong')],[media(self.music,'')],
                       [media(self.music,'a'),media(self.music,'b')]):
            with self.subTest(result=result),self.assertRaises(RuntimeError):
                self.pool.ImportMedia.return_value=result
                self.load([song])
        self.root.GetClipList.return_value=[media(path,'collision') for path in self.paths]
        with self.assertRaisesRegex(RuntimeError,'同一个媒体池身份'):
            self.load([song,self.spec('sfx')])
        self.pool.AppendToTimeline.assert_not_called()

    def test_moved_mismatched_digest_or_unbound_original_never_imported(self):
        song,impact=self.spec(),self.spec('sfx')
        for specs in ([dict(song,library_source=str(self.effect))],[dict(song,library_sha256='x')],
                      [dict(song,library_sha256=impact['library_sha256'])],
                      [dict(impact,sfx_source_version={'sha256':song['library_sha256']})],
                      [song,dict(song,library_sha256=impact['library_sha256'])]):
            with self.subTest(specs=specs),self.assertRaises(RuntimeError):
                self.load(specs)
        self.music.rename(self.music.with_name('moved.wav'))
        with self.assertRaises(RuntimeError):
            self.load([song])
        self.pool.GetRootFolder.assert_not_called()
        self.pool.ImportMedia.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,'缺少已核实'):
            clips.library_row(impact,dict(media_kind='audio',fps=25,start=0,out=100),5,0,20)

    def test_rendered_legacy_wave_does_not_inherit_the_recording_hash(self):
        old=self.spec('sfx')
        old.pop('sfx_reference')
        old['path']=str(self.music)
        self.assertEqual(clips.library_identities([old],'project','timeline'),{})
        row=clips.library_row(old,dict(media_kind='audio',fps=25,start=0,out=100),5,0,20)
        self.assertNotIn('library_identity',row)

    def test_media_swap_before_gain_or_rounding_cleanup_is_blocked(self):
        song=self.spec()
        selected=media(self.music,'song')
        self.pool.ImportMedia.return_value=[selected]
        _,facts=self.load([song])
        source=facts[clips.file_key(self.music)]
        row=clips.library_row(song,source,3,0,20)
        for duration in (19,20):
            wrong=placed(row,media(self.music,'other-id'))
            wrong.GetEnd.return_value=duration
            self.pool.AppendToTimeline.return_value=[wrong]
            with self.subTest(duration=duration),self.assertRaisesRegex(RuntimeError,'身份已变化'):
                clips.append(self.tl,self.pool,selected,row,source)
            wrong.SetProperty.assert_not_called()
            self.tl.DeleteClips.assert_not_called()

    def test_replacement_with_identical_size_and_mtime_after_import(self):
        song=self.spec()
        selected=media(self.music,'song')
        self.pool.ImportMedia.return_value=[selected]
        _,facts=self.load([song])
        source=facts[clips.file_key(self.music)]
        row=clips.library_row(song,source,3,0,20)
        clip=placed(row,selected)
        self.tracks[3]=[clip]
        proof=native_audio_plan([dict(row,role='配乐')])
        before=self.music.stat()
        replacement=self.music.with_name('replacement.wav')
        replacement.write_bytes(self.effect.read_bytes())
        os.utime(replacement,ns=(before.st_atime_ns,before.st_mtime_ns))
        replacement.replace(self.music)
        self.assertEqual(self.music.stat().st_size,before.st_size)
        with self.assertRaises(RuntimeError):
            clips.validate(clip,self.tl,row,source)
        with self.assertRaises(RuntimeError):
            verify_native_audio(self.tl,proof,project_uid='import-project')
        # Standalone preflight happens before opening an SDK session.
        editor=EditCopy(dict(timeline_id='original',project_id='project'),Mock(),{},work=self.home)
        editor.draft_id='copy'
        with patch('score_workspace_worker.resolve_session') as sdk,self.assertRaises(RuntimeError):
            editor.apply(dict(frames=100),[song])
        sdk.assert_not_called()
