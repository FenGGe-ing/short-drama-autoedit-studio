"""Exercise the entire episode draft hand-off without a running SDK or media."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from test_volume_keys_rc18 import APP, CLOCK, Timeline, Project, drt, row, clips, volume_draft, keys
from test_virtual_library_native_identity import media, placed
from audio_track_contract import FIXED_NAMES
from native.state import native_audio_plan, verify_native_audio


class Bin:
    def __init__(self, name, items):
        self.name, self.items = name, items

    def GetClipList(self): return list(self.items)
    def GetName(self): return self.name
    def GetUniqueId(self): return 'folder-' + self.name


class EpisodeTransfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        stub = self.work / 'asset & timing.txt'
        stub.write_text('identity', encoding='ascii')
        self.music = media(stub, 'asset', 1500)
        self.record = row()
        self.record.update(path=str(stub), timeline_fps=25, library_identity=dict(
            sha256=hashlib.sha256(b'identity').hexdigest(), project_uid='project',
            timeline_uid='draft', media_uid='asset', fps=25, out=1500))
        self.labels = []
        self.removed = []
        self.usage = '0'
        self.fail = None
        self.output = Bin('成片', [NS(GetUniqueId=lambda:'external')])
        self.folder = Bin('53', [self.music])
        self.draft = Timeline('draft', '53', self.work/'draft.drt')
        drt(self.draft.path, self.record)
        self.bind(self.draft, self.output, [])
        self.pool = p = Project(self.draft)
        p.GetRootFolder = lambda:NS(GetSubFolderList=lambda:[self.folder, self.output])
        p.GetCurrentFolder = lambda:self.folder
        p.SetCurrentFolder = lambda f:f is self.folder
        p.MoveClips = self.move
        p.DeleteTimelines = self.retire
        p.AppendToTimeline = self.append
        p.ImportTimelineFromFile = self.transfer
        self.job = dict(_native_register=lambda label,item:self.labels.append((label,item.GetUniqueId())),
                        _finished_bin=dict(folder_uid=self.output.GetUniqueId(), media_uid='timeline-draft'),
                        _protected_media_uids={'external'})

    def bind(self, timeline, folder, items):
        asset = NS(GetUniqueId=lambda:'timeline-'+timeline.ident, GetClipProperty=lambda k:self.usage)
        folder.items.append(asset)
        timeline.GetMediaPoolItem = lambda:asset
        timeline.items = items
        timeline.GetSetting = lambda field=None:timeline.custom if field else dict(useCustomSettings=timeline.custom)
        timeline.GetTrackCount = lambda k:len(FIXED_NAMES) if k=='audio' else 1
        timeline.GetTrackName = lambda k,i:FIXED_NAMES[str(i)] if k=='audio' else k
        timeline.GetIsTrackEnabled = lambda k,i:True
        timeline.GetIsTrackLocked = lambda k,i:False
        timeline.GetItemListInTrack = lambda k,i:items if (k,i)==('audio',3) else []
        timeline.GetEndFrame = lambda:CLOCK+self.record['at']+self.record['duration']

    def item(self, asset):
        clip = placed(self.record, asset)
        clip.GetStart.return_value += CLOCK
        clip.GetEnd.return_value += CLOCK
        clip.GetProperties.return_value = {'AudioVolume':self.record['gain_db'], 'AudioVolumeEnabled':True}
        clip.GetName.return_value = 'song'
        clip.GetFades.return_value = {'FadeIn':8,'FadeOut':19}
        for key,val in dict(GetFusionCompCount=0, GetFusionCompNameList=[], GetFlagList=[],
                            GetMarkers={}, GetClipColor='').items():
            getattr(clip, key).return_value = val
        return clip

    def append(self, infos):
        self.assertIs(self.pool.current, self.draft)
        info, = infos
        self.assertEqual((info['startFrame'], info['endFrame'], info['recordFrame']), (150, 954, CLOCK+176))
        self.draft.items.append(self.item(info['mediaPoolItem']))
        return self.draft.items

    def transfer(self, path):
        p = self.pool
        new = Project.ImportTimelineFromFile(p, path)
        asset = self.music if self.fail != 'source' else media(self.record['path'], 'wrong', 1500)
        self.bind(new, self.folder, [self.item(asset)])
        if self.fail == 'folder':
            self.folder.items.append(NS(GetUniqueId=lambda:'unexpected'))
        if self.fail == 'changed':
            self.draft.items[0].GetMarkers.return_value = {22:'review'}
        return new

    def move(self, items, dest):
        self.assertIs(dest, self.output)
        item, = items
        self.assertEqual(item.GetUniqueId(), 'timeline-candidate')
        self.folder.items.remove(item)
        dest.items.append(item)
        return True

    def retire(self, items):
        self.assertEqual(items, [self.draft])
        self.assertEqual(self.pool.current.GetUniqueId(), 'candidate')
        self.assertEqual(self.labels, [('music_candidate','candidate')])
        self.removed.append(self.draft.ident)
        self.pool.timelines.remove(self.draft)
        self.output.items.remove(self.draft.GetMediaPoolItem())
        return True

    def install(self):
        key = clips.file_key(self.record['path'])
        return volume_draft.install_episode(
            APP, self.pool, self.draft, [self.record], self.work, self.job, self.folder,
            {key:self.music}, {key:dict(fps=25, start=0, out=1500, media_kind='audio')})

    def test_transfer_and_reopen_full_evidence(self):
        result, receipt = self.install()
        self.assertEqual(receipt, dict(clips=1, keyframes=len(keys.key_points(self.record))))
        self.assertEqual(result.GetName(), '53')
        self.assertEqual(self.removed, ['draft'])
        self.assertEqual(self.labels, [('music_candidate','candidate'),('music_commit','candidate')])
        self.assertEqual([x.GetUniqueId() for x in self.output.items], ['external','timeline-candidate'])
        self.assertEqual(self.folder.items, [self.music])
        self.assertEqual(self.record['library_identity']['timeline_uid'], 'candidate')
        self.assertEqual(self.job['_finished_bin']['media_uid'], 'timeline-candidate')
        evidence = native_audio_plan([self.record])
        with keys.export_session(APP):
            self.assertEqual(verify_native_audio(result, evidence, project_uid='project'), evidence)

    def assert_blocked(self, pattern):
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.install()
        self.assertFalse(self.removed)
        self.assertIn(self.draft, self.pool.timelines)
        self.assertEqual(self.record['library_identity']['timeline_uid'], 'draft')
        self.assertEqual(self.job['_finished_bin']['media_uid'], 'timeline-draft')
        self.assertEqual(self.output.items[0].GetUniqueId(), 'external')

    def test_duplicate_source_with_same_path(self):
        self.fail = 'source'
        self.assert_blocked('原件')

    def test_new_pool_item_stops_handoff(self):
        self.fail = 'folder'
        self.assert_blocked('额外素材')

    def test_external_reference_preserves_draft(self):
        self.usage = '1'
        self.assert_blocked('引用')

    def test_edit_to_scratch_preserves_both(self):
        self.fail = 'changed'
        self.assert_blocked('草稿已改变')
