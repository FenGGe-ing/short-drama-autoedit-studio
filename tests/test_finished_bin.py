"""Offline checks for the single shared output bin. No Resolve connection."""
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import test_append_source_edges as fixture
else:
    import test_append_source_edges as fixture

from native import finished_bin, source_bins, timeline


class Entry:
    def __init__(self, uid, name):
        self.uid, self.name = uid, name
        self.files, self.children = [], []

    def GetUniqueId(self): return self.uid
    def GetName(self): return self.name
    def GetClipList(self): return list(self.files)
    def GetSubFolderList(self): return list(self.children)
    def GetClipProperty(self, key=None):
        properties=getattr(self,'properties',{})
        return properties if key is None else properties.get(key)


class Edit(fixture.Edit):
    def __init__(self, uid, name):
        super().__init__(name)
        self.uid = uid
        self.media = Entry("media-" + uid, name)

    def GetUniqueId(self): return self.uid
    def GetMediaPoolItem(self): return self.media
    def SetSetting(self, key, value): return True
    def SetStartTimecode(self, value): return True

    def SetName(self, name):
        self.name = self.media.name = name
        return True


class Pool:
    def __init__(self, project):
        self.root = self.current = Entry("root", "Master")
        self.project = project
        self.next_uid = 1
        self.removed = []
        self.moves = []

    def GetRootFolder(self): return self.root
    def GetCurrentFolder(self): return self.current

    def SetCurrentFolder(self, folder):
        self.current = folder
        return True

    def AddSubFolder(self, root, name):
        folder = Entry("bin-" + str(self.next_uid), name)
        self.next_uid += 1
        root.children.append(folder)
        return folder

    def ImportTimelineFromFile(self, path):
        item = Edit(str(self.next_uid), "template")
        self.next_uid += 1
        self.current.files.append(item.media)
        self.project.timelines.append(item)
        return item

    def ImportMedia(self, paths):
        result=[]
        for path in paths:
            clip=Entry("asset-"+str(self.next_uid), Path(path).name)
            self.next_uid+=1
            clip.properties={'File Path':path, 'Type':'Audio' if path.endswith('.wav') else 'Video',
                             'Start':'0','End':'54','Frames':'55','FPS':'25'}
            self.current.files.append(clip)
            result.append(clip)
        return result

    def DeleteClips(self, items):
        for item in items:
            for folder in [self.root,*self.root.children]:
                if item in folder.files:
                    folder.files.remove(item)
        return True

    def MoveClips(self, items, folder):
        self.moves.append((items, folder))
        for item in items:
            self.current.files.remove(item)
            folder.files.append(item)
        self.current = folder  # A side effect that must not redirect subsequent imports.
        return True

    def DeleteTimelines(self, items):
        for item in items:
            self.project.timelines.remove(item)
            for folder in self.root.children:
                if item.media in folder.files:
                    folder.files.remove(item.media)
        self.removed.extend(items)
        return True

    def DeleteFolders(self, folders):
        for folder in folders:
            if folder.name == "成片":
                raise AssertionError("the shared bin is never owned by the episode")
            self.root.children.remove(folder)
        return True


class OutputBins(unittest.TestCase):
    def setUp(self):
        self.project = fixture.Project()
        self.project.SetSetting = lambda *args: True
        self.project.GetSetting = lambda key: None
        self.pool = Pool(self.project)
        self.project.GetMediaPool = lambda: self.pool

    def create(self, episode, job):
        snapshot = dict(fps=25, width=1080, height=1920, tracks=[])
        with patch.object(timeline, "snapshot", return_value=snapshot):
            return timeline.new_timeline(self.project, episode, "template.drt", job)

    def test_one_root_bin_for_multiple_episodes_only_timelines_move(self):
        nested = self.pool.AddSubFolder(self.pool.root, "旧素材")
        self.pool.AddSubFolder(nested, "成片")
        first = self.create("12", {})
        folder1 = self.pool.current
        source1 = Entry("clip-12", "12")
        folder1.files.append(source1)
        second = self.create("13", {"project_mode": "current"})
        folder2 = self.pool.current
        self.assertEqual([folder1.name, folder2.name], ["12", "13"])
        self.assertEqual(folder1.files, [source1])
        self.assertEqual(folder2.files, [])
        output = finished_bin.find(self.pool.root)
        self.assertEqual(output.files, [first.media, second.media])
        self.assertEqual(self.pool.moves, [([first.media], output), ([second.media], output)])

    def test_same_name_same_bin_different_ids_and_reimported_ids(self):
        output = self.pool.AddSubFolder(self.pool.root, "成片")
        other = Entry("other", "12")
        output.files.append(other)
        job = {}
        first = self.create("12", job)
        self.assertEqual(output.files, [other, first.media])
        self.assertNotEqual(first.GetUniqueId(), job["_finished_bin"]["media_uid"])
        finished_bin.verify(self.pool, first, job["_finished_bin"])
        reimported = Edit("new", "12")
        output.files[1] = reimported.media
        finished_bin.verify(self.pool, reimported)
        with self.assertRaises(RuntimeError):
            finished_bin.verify(self.pool, reimported, job["_finished_bin"])
        with self.assertRaises(RuntimeError):
            finished_bin.verify(self.pool, first)

    def test_ambiguous_target_stops_before_import(self):
        for _ in range(2):
            self.pool.AddSubFolder(self.pool.root, "成片")
        with self.assertRaisesRegex(RuntimeError, "多个"):
            self.create("12", {})
        self.assertEqual(self.pool.moves, [])
        self.assertEqual(self.project.timelines, [self.project.original])

    def test_reuse_only_canonical_numeric_root_and_never_register_it_for_cleanup(self):
        parent=self.pool.AddSubFolder(self.pool.root,'其他')
        self.pool.AddSubFolder(parent,'12')
        self.pool.AddSubFolder(self.pool.root,'012')
        existing=self.pool.AddSubFolder(self.pool.root,'12')
        original=Entry('manual','手动素材')
        existing.files.append(original)
        registered=[]
        self.create('12',{'project_mode':'current','_native_register':lambda kind,item: registered.append(kind)})
        self.assertIs(self.pool.current,existing)
        self.assertNotIn('folder',registered)
        self.assertEqual(existing.files,[original])
        self.pool.AddSubFolder(self.pool.root,'12')
        with self.assertRaisesRegex(RuntimeError,'多个'):
            self.create('12',{})
        self.assertEqual(len(self.pool.moves),1)

    def test_shared_tail_and_per_episode_audio_and_video(self):
        job={'ffprobe':'fake'}
        tail=Path('模板/尾帧.mov').resolve()
        sound=Path('音乐/共用.wav').resolve()
        film=Path('素材/共用.mp4').resolve()
        first_tail=None
        with patch('music_score.source_duration',return_value=2.2):
            for episode in ('1','2'):
                self.create(episode,job)
                local=self.pool.current
                for _ in range(2):
                    assets,_=timeline.import_sources(self.pool,[sound,film],job,reuse=[sound],
                                                      folder=local,reuse_video=[film])
                    sources,_=timeline.import_tail(self.pool,tail,job,local)
                    entry=next(iter(sources.values()))
                    first_tail=first_tail or entry
                    self.assertIs(entry,first_tail)
                    self.assertIs(self.pool.current,local)
                    self.assertEqual(len(local.files),2)
                    self.assertCountEqual(local.files,assets.values())
                    receipt=dict(episode=episode,folder_uid=local.uid,
                                 media_uids=[a.uid for a in local.files],tail_uid=first_tail.uid)
                    source_bins.verify(self.pool,receipt)
        self.assertEqual(self.pool.root.files,[first_tail])
        self.assertFalse(set(source_bins.find(self.pool.root,'1').files)&set(local.files))
        state=dict(timeline='2',tracks=[
            dict(kind='video',items=[dict(path=str(tail),clip_uid=first_tail.uid)]),
            dict(kind='audio',items=[dict(path=str(sound),clip_uid=assets[timeline.clips.file_key(sound)].uid)]),
            dict(kind='subtitle',items=[{'name':'对白'}])])
        source_bins.verify_reimport(self.pool,state,tail)
        state['tracks'][1]['items'][0]['clip_uid']=source_bins.find(self.pool.root,'1').files[0].uid
        with self.assertRaisesRegex(RuntimeError,'指定媒体夹'):
            source_bins.verify_reimport(self.pool,state,tail)
        self.pool.root.files.remove(first_tail)
        local.files.append(first_tail)
        with self.assertRaisesRegex(RuntimeError,'主媒体夹'):
            source_bins.verify(self.pool,receipt)

    def test_shared_tail_with_new_drt_id_still_requires_matching_frames(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            tail = Path(temp).resolve() / '尾帧.mov'
            tail.write_bytes(b'fixture')
            a,b = self.pool.ImportMedia([str(tail),str(tail)])
            self.create('1',{})
            local = self.pool.current
            assets,_ = timeline.import_tail(self.pool,tail,{},local)
            self.assertIs(next(iter(assets.values())),min((a,b),key=lambda item:item.uid))
            self.assertEqual(self.pool.root.files,[a,b])
            b.properties['Start']='10'
            with self.assertRaisesRegex(RuntimeError,'帧属性'):
                timeline.import_tail(self.pool,tail,{},local)
            self.assertIs(self.pool.current,local)

    def test_nonlocal_item_must_not_be_used_even_if_import_reports_success(self):
        self.create('1',{})
        path=Path('模板/尾帧.mov').resolve()
        misplaced=self.pool.ImportMedia([str(path)])
        previous=self.pool.current
        with patch.object(self.pool,'ImportMedia',return_value=misplaced), self.assertRaisesRegex(RuntimeError,'指定媒体夹'):
            timeline.import_tail(self.pool,path,{},previous)
        self.assertIs(self.pool.current,previous)
        self.assertEqual(previous.files,misplaced)

    def test_suppressed_effect_never_enters_the_import_list(self):
        audio=[{'path':'main.wav'},{'path':'rejected.wav','requires_isolated_a1_check':True},
               {'path':'accepted.wav','requires_isolated_a1_check':True}]
        plan=dict(audio=audio,timeline_frames=75)
        with patch('isolation_sound.source_effects',return_value={2:{'gain_db':-9}}):
            selected,checks=timeline._selected_audio({},Path('.'),plan,{})
        self.assertEqual(selected,[audio[0],audio[2]])
        self.assertEqual(len(plan['audio']),3)
        self.assertEqual(checks,{2:{'gain_db':-9}})

    def test_move_acknowledgement_alone_is_insufficient(self):
        self.pool.MoveClips = lambda *_: True
        with self.assertRaisesRegex(RuntimeError, "无法确认"):
            self.create("12", {})

    def test_wrong_or_protected_media_entry_is_never_moved(self):
        edit = Edit("old", "12")
        source = self.pool.AddSubFolder(self.pool.root, "12")
        source.files.append(Entry("same-name", "12"))
        with self.assertRaises(RuntimeError):
            finished_bin.place(self.pool, edit, source, lambda: None)
        source.files.append(edit.media)
        with self.assertRaises(RuntimeError):
            finished_bin.place(self.pool, edit, source, lambda: None, {edit.media.uid})
        self.assertEqual(self.pool.moves, [])


class AppendRecovery(unittest.TestCase):
    def setUp(self):
        offline = self.offline = fixture.AppendSourceEdges()
        self.addCleanup(offline.doCleanups)
        offline.setUp()
        pool = self.pool = Pool(offline.project)
        offline.project.GetMediaPool = lambda: pool
        self.output = pool.AddSubFolder(pool.root, "成片")
        self.previous = Entry("unchanged", "已有时间线")
        self.output.files.append(self.previous)

        def build(app, manager, project, job, attempt, *args):
            source = source_bins.prepare(pool,job["episode"],job["_native_register"],job["_native_guard"])
            edit = pool.ImportTimelineFromFile("template.drt")
            edit.SetName(job["episode"])
            job["_native_register"]("timeline", edit)
            project.SetCurrentTimeline(edit)
            job["_finished_bin"] = finished_bin.place(pool, edit, source, job["_native_guard"])
            if self.add_assets:
                path=Path('分集视频.mp4').resolve()
                timeline.import_sources(pool,[path],job,folder=source,reuse_video=[path])
                timeline.import_tail(pool,Path('尾帧.mov').resolve(),job,source)
            if self.fail:
                raise RuntimeError("测试中断")
            return project, edit, {"duration": 600}

        self.fail = False
        self.add_assets = False
        self.enterContext(patch.object(timeline, "build", build))

    def test_completed_resume_verifies_location_without_reordering(self):
        self.offline.run_append()
        self.assertTrue(self.offline.run_append()["episodes"][0]["resumed"])
        self.assertEqual(len(self.pool.moves), 1)
        self.pool.root.files.append(self.output.files.pop())
        with self.assertRaisesRegex(RuntimeError, "成片"):
            self.offline.run_append()
        self.assertEqual(self.pool.removed, [])
        self.assertEqual(self.output.files, [self.previous])

    def test_cleanup_retry_excludes_only_failed_media_id_not_shared_bin(self):
        self.fail = True
        with patch.object(self.pool, "DeleteTimelines", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "撤回"):
                self.offline.run_append()
        failed = self.offline.project.timelines[-1]
        self.fail = False
        result = self.offline.run_append()
        self.assertIn("binding", result["episodes"][0])
        self.assertEqual(self.pool.removed, [failed])
        self.assertEqual(self.output.files, [self.previous, self.offline.project.timelines[-1].media])
        self.assertIs(self.pool.GetCurrentFolder(), self.pool.root)

    def test_manual_move_of_failed_edit_blocks_removal(self):
        self.fail = True
        with patch.object(self.pool, "DeleteTimelines", return_value=False):
            with self.assertRaises(RuntimeError):
                self.offline.run_append()
        failed = self.output.files.pop()
        self.pool.root.files.append(failed)
        with self.assertRaisesRegex(RuntimeError, "成片"):
            self.offline.run_append()
        self.assertEqual(self.pool.removed, [])
        self.assertIn(failed, self.pool.root.files)

    def test_current_project_failure_withdraws_only_new_clips_in_existing_bins(self):
        self.fail=self.add_assets=True
        first=self.pool.AddSubFolder(self.pool.root,'15')
        self.pool.SetCurrentFolder(first)
        original=self.pool.ImportMedia([str(Path('用户视频.mp4').resolve())])
        self.pool.SetCurrentFolder(self.pool.root)
        root_original=self.pool.ImportMedia([str(Path('用户片尾.mov').resolve())])
        self.assertIn('测试中断',self.offline.run_append()['episodes'][0]['error'])
        self.assertEqual(first.files,original)
        self.assertEqual(self.pool.root.files,root_original)
        self.assertIs(source_bins.find(self.pool.root,'15'),first)
        self.assertEqual(self.output.files,[self.previous])

    def test_recovery_after_interrupted_cleanup_preserves_existing_numeric_folder(self):
        self.fail=self.add_assets=True
        first=self.pool.AddSubFolder(self.pool.root,'15')
        self.pool.SetCurrentFolder(first)
        original=self.pool.ImportMedia([str(Path('分集视频.mp4').resolve())])
        self.pool.SetCurrentFolder(self.pool.root)
        with patch.object(self.pool,'DeleteTimelines',return_value=False), self.assertRaisesRegex(RuntimeError,'撤回'):
            self.offline.run_append()
        self.fail=False
        self.offline.run_append()
        self.assertIs(source_bins.find(self.pool.root,'15'),first)
        self.assertEqual(first.files,original)
        self.assertEqual(len(self.pool.root.files),1)

    def test_prefixed_result_prevents_accidental_duplicate_append(self):
        self.offline.project.original.name='配乐_尾帧_字幕_15'
        self.assertTrue(self.offline.run_append()['episodes'][0]['skipped'])
        self.assertEqual(len(self.pool.moves),0)
        self.assertEqual(self.pool.root.children,[self.output])
