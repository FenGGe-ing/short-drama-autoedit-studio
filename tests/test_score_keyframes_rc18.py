"""Offline score-copy checks. No Resolve connection, media, inference or render."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1]/'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components'/'scripts')]

import score_workspace_worker as worker
import score_keyframes as keys
from native import clips, volume_keys
from native.state import read
from score_timeline import UnsafeScoreEdit, fingerprint


# Only the is_file guard needs an existing path. No file is opened as media.
PATH = str(Path(__file__).resolve())
KEY = clips.file_key(PATH)


def ramp():
    edge = dict(id='body-0-50', kind='crossfade', start_frame=50, end_frame=60, anchor_frame=60)
    base = dict(role='music', music_reference='original', path=PATH, library_source=PATH, score_cue=0)
    return [
        dict(base, source_in_s=0, source_out_s=2.4, library_source_in_s=0, library_source_out_s=2.4,
             record_start_s=0, record_length_frames=60, gain_db=-8, transition_out=edge,
             native_fades=dict(fade_in=4, fade_out=10)),
        dict(base, source_in_s=2, source_out_s=4, library_source_in_s=2, library_source_out_s=4,
             record_start_s=2, record_length_frames=50, gain_db=-10, transition_in=edge,
             native_fades=dict(fade_in=10, fade_out=4)),
    ]


def timeline(uid):
    media = SimpleNamespace(GetUniqueId=lambda: 'media-'+uid, GetClipProperty=Mock(return_value='0'))
    result = SimpleNamespace(uid=uid, name='name-'+uid, GetUniqueId=lambda: uid,
                             GetMediaPoolItem=lambda: media, GetStartFrame=lambda: 1000,
                             GetTrackCount=lambda kind: 6 if kind == 'audio' else 1,
                             GetIsTrackEnabled=lambda *args: True, GetItemListInTrack=lambda *args: [])
    result.GetName = lambda: result.name
    result.SetName = lambda name: setattr(result, 'name', name) or True
    return result


def initial(uid):
    tracks = [dict(kind='audio', index=n, name='A'+str(n), enabled=True, locked=False, items=[])
              for n in range(1, 7)]
    tracks[0]['items'].append(dict(kind='audio', track=1, uid=uid+'-voice', text='dialogue',
                                  media_uid='original', start=1000, end=1100, path='source',
                                  color='Red', gain=-2, properties={'AudioVolume': -2}, isolation={}))
    return dict(settings={}, markers={9: {'name': 'keep'}}, start_frame=1000, end_frame=1100,
                fps='25', tracks=tracks)


class ScoreKeyframes(unittest.TestCase):
    def stub(self, target, *args, **kwargs):
        patcher = patch(target, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source, self.a, self.b = map(timeline, ('source', 'A', 'B'))
        self.current = self.source
        self.timelines = [self.source, self.a]
        self.states = {obj.uid: initial(obj.uid) for obj in self.timelines}
        self.facts = {KEY: dict(fps=25, media_kind='audio', start=0, out=250)}
        self.pool = SimpleNamespace(ImportTimelineFromFile=Mock(), DeleteTimelines=Mock(side_effect=self.delete))
        self.project = SimpleNamespace(GetUniqueId=lambda: 'project', GetMediaPool=lambda: self.pool,
                                       GetTimelineCount=lambda: len(self.timelines),
                                       GetTimelineByIndex=lambda i: self.timelines[i-1],
                                       GetCurrentTimeline=lambda: self.current,
                                       SetCurrentTimeline=lambda t: setattr(self, 'current', t) or True,
                                       IsRenderingInProgress=lambda: False)
        self.manager = SimpleNamespace(GetCurrentProject=lambda: self.project, SaveProject=Mock(return_value=True))
        self.app = SimpleNamespace(GetProjectManager=lambda: self.manager, EXPORT_DRT=7, GetVersion=lambda: [21, 1])
        self.bins = SimpleNamespace(draft_item_id='media-A', audio=None, archive=Mock(), verify=Mock())
        progress = SimpleNamespace(work=Path(temp.name), publish=Mock())
        editor = self.editor = worker.EditCopy(dict(project_id='project', timeline_id='source'), progress, {})
        editor.source_name = self.source.name
        editor.draft_id, editor.draft_name, editor.final_name = 'A', self.a.name, 'scored'
        editor.entry_timeline_id = 'source'
        editor.original_fingerprint = fingerprint(self.states['source'])
        editor.baseline = deepcopy(self.states['A'])
        editor.draft_fingerprint = fingerprint(editor.baseline)
        editor.selection = dict(first=1000, end=1100, source=[], remove=[], tail=[])
        self.stub('score_workspace_worker.resolve_session', side_effect=lambda *a, **kw: nullcontext(self.app))
        self.stub('score_workspace_worker.time.sleep')
        self.stub('score_timeline.inspect', side_effect=self.inspect)
        self.stub('score_keyframes.inspect', side_effect=self.inspect)
        self.stub('score_bins.ScoreBins', return_value=self.bins)
        self.stub('native.effect_import.prepare', side_effect=self.prepare)
        self.stub('native.clips.append', side_effect=self.append)
        self.stub('score_timeline.written_audio', side_effect=lambda item, track: deepcopy(item.state))
        self.stub('native.clips.addressed_item', side_effect=self.addressed)
        self.validate = self.stub('native.clips.validate')
        self.replace = self.stub('native.volume_keys.replace_draft', side_effect=self.replace_draft)
        self.verify = self.stub('native.volume_keys.verify_timeline')
        self.change = lambda: None
        self.after = lambda: None
        self.evidence = dict(verified_score_clock=True, isolation={}, frames=100)

    def delete(self, targets):
        self.assertEqual(len(targets), 1)
        self.assertIsNot(targets[0], self.source)
        self.assertIsNot(targets[0], self.current)
        self.timelines.remove(targets[0])
        return True

    def prepare(self, job, work, specs, library, load, context):
        self.assertFalse(any('gain_envelope' in spec for spec in specs))
        return {KEY: self.media()}, self.facts, specs, []

    @staticmethod
    def media():
        return SimpleNamespace(GetUniqueId=lambda: 'library')

    @staticmethod
    def handle(row):
        return SimpleNamespace(state=row, GetUniqueId=lambda: row['uid'], GetMediaPoolItem=ScoreKeyframes.media)

    def inspect(self, project, tl):
        self.assertIs(self.current, tl)
        state = deepcopy(self.states[tl.uid])
        return state, {row['uid']: self.handle(row) for row in keys._items(state)}

    def addressed(self, tl, row):
        match = next(r for r in keys._items(self.states[tl.uid])
                     if (r['kind'], r['track'], r['start']-1000) == clips.row_address(row))
        return self.handle(match)

    def append(self, draft, pool, source, row, facts, *, guard, on_insert, allow_fade_review):
        self.assertIs(draft, self.a)
        self.assertEqual(allow_fade_review, 'gain_envelope' not in row)
        guard()
        at, lane = row['at'] + 1000, row['track']
        state = dict(kind='audio', track=lane, start=at, end=at+row['duration'], text=row['role'],
                     uid=f'A-{lane}-{at}', media_uid='library', path=row['path'], gain=row['gain_db'],
                     properties={'AudioVolume': row['gain_db']}, fades=row.get('native_fades'))
        self.states['A']['tracks'][lane-1]['items'].append(state)
        target = self.handle(state)
        on_insert(target)
        return target

    def replace_draft(self, app, project, draft, rows, work, guard, validate, *, prepared):
        guard()
        self.assertIs(self.current, self.a)
        self.timelines.append(self.b)
        self.states['B'] = deepcopy(self.states['A'])
        for row in keys._items(self.states['B']):
            row['uid'] = row['uid'].replace('A-', 'B-')
            if row['track'] == 3:
                row['properties']['AudioVolumeEnabled'] = True
                row['gain'] += .001
        prepared(self.b)
        self.current = self.b
        guard()
        self.change()
        validate(self.b)
        self.after()
        return self.b, dict(clips=1, keyframes=len(volume_keys.key_points(rows[0])))

    def test_copy_keeps_source_and_rebinds_draft_and_effect_ids(self):
        specs = ramp() + [dict(role='sfx', sfx_reference='original', path=PATH, library_source=PATH,
                               source_in_s=0, source_out_s=.4, library_source_in_s=0, library_source_out_s=.4,
                               record_start_s=1, record_length_frames=10, gain_db=-4)]
        result, final = self.editor.apply(self.evidence, specs)
        self.assertEqual((result['timeline_id'], result['music_clips'], result['sound_effects']), ('B', 1, 1))
        self.assertEqual(result['music_keyframed_clips'], 1)
        self.assertEqual(final[0]['native_fades'], {'fade_in': 4, 'fade_out': 4})
        self.assertEqual(final[0]['gain_db'], -8)
        self.assertEqual(final[0]['record_length_frames'], 100)
        self.assertEqual(self.timelines, [self.source, self.b])
        self.assertIs(self.current, self.b)
        self.assertEqual(self.states['source'], initial('source'))
        self.assertEqual(self.bins.draft_item_id, 'media-B')
        self.bins.archive.assert_called_once_with(self.b)
        self.bins.verify.assert_called_once_with(self.b)
        self.assertEqual(self.editor.added, {'B-3-1000', 'B-5-1025'})
        self.assertEqual(self.editor._baseline_ids, {'B-voice'})
        self.manager.SaveProject.assert_called_once()
        self.verify.assert_called_once_with(self.b, self.editor.curve_rows, 7)
        self.assertEqual(self.editor.curve_rows[1]['sfx_item_uid'], 'B-5-1025')
        self.assertEqual(self.validate.call_count, 4)
        entry = read(self.editor.work/'副本记录.json')
        self.assertEqual((entry['state'], entry['timeline_id']), ('completed', 'B'))
        self.assertTrue(entry['music_curve_transfer']['scratch_retired'])
        self.assertEqual(entry['music_curve_transfer']['keyframes'], result['music_keyframes'])

    def test_unsupported_uses_original_two_clips(self):
        self.app.GetVersion = lambda: [21, 0]
        result, specs = self.editor.apply(self.evidence, ramp())
        self.assertEqual((result['timeline_id'], result['music_clips']), ('A', 2))
        self.assertIn('保留配乐分段', result['music_note'])
        self.assertEqual(specs, ramp())
        self.replace.assert_not_called()
        self.verify.assert_not_called()

    def test_unknown_clock_or_source_rate_retains_ducking(self):
        for fps, rate, verified in [('30', 25, True), ('25', 24, True), ('25', 25, False)]:
            self.facts[KEY]['fps'] = rate
            result, note = keys.compact_for_copy(self.app, self.pool, ramp(), self.facts, {'fps': fps},
                                                 verified_clock=verified)
            self.assertEqual(result, ramp())
            self.assertIn('对白避让', note)
        unchanged = [dict(ramp()[0], transition_out=None)]
        self.assertEqual(keys.compact_for_copy(self.app, self.pool, unchanged, {}, {}, verified_clock=False),
                         (unchanged, ''))

    def preserved_on_failure(self):
        with self.assertRaises(UnsafeScoreEdit):
            self.editor.apply(self.evidence, ramp())
        self.editor.rollback()
        self.pool.DeleteTimelines.assert_not_called()
        self.manager.SaveProject.assert_not_called()
        self.bins.archive.assert_not_called()
        self.assertTrue(self.editor.curve_pending)

    def test_user_volume_flag_is_not_a_target(self):
        self.change = lambda: self.states['B']['tracks'][0]['items'][0]['properties'].update(AudioVolumeEnabled=True)
        self.preserved_on_failure()

    def test_target_color_must_survive(self):
        self.change = lambda: self.states['B']['tracks'][2]['items'][0].update(color='Green')
        self.preserved_on_failure()

    def test_duplicate_media_pool_uid(self):
        self.b.GetMediaPoolItem = self.source.GetMediaPoolItem
        self.preserved_on_failure()

    def test_changed_candidate_after_readback(self):
        self.after = lambda: self.states['B']['markers'].clear()
        self.preserved_on_failure()

    def test_changed_source_during_import(self):
        self.after = lambda: self.states['source']['markers'].clear()
        self.preserved_on_failure()

    def test_changed_draft_during_import(self):
        self.after = lambda: self.states['A']['markers'].clear()
        self.preserved_on_failure()

    def test_draft_became_nested(self):
        self.a.GetMediaPoolItem().GetClipProperty.return_value = '1'
        self.preserved_on_failure()

    def test_blank_usage_with_nested_media_uid_stops_retirement(self):
        self.a.GetMediaPoolItem().GetClipProperty.return_value = ''
        self.source.GetItemListInTrack = lambda *a: [self.a]
        self.preserved_on_failure()

    def test_blank_usage_without_references_allows_retirement(self):
        self.a.GetMediaPoolItem().GetClipProperty.return_value = ''
        result, _ = self.editor.apply(self.evidence, ramp())
        self.assertEqual(result['timeline_id'], 'B')

    def test_project_switch_while_reading_candidate(self):
        self.change = lambda: setattr(self.manager, 'GetCurrentProject', lambda: None)
        self.preserved_on_failure()

    def test_isolation_and_removed_baseline_are_rebound_without_new_permissions(self):
        self.editor.removed = {'A-old'}
        self.editor.baseline['tracks'][2]['items'].append({'uid': 'A-old'})
        self.editor.isolation['A-voice'] = dict(enabled=True, amount=70)
        b = initial('B')
        b['tracks'][0]['items'][0].update(isolation=self.editor.isolation['A-voice'])
        changes = keys._rebind(self.editor, {'A-voice': 'B-voice'}, b)
        self.assertEqual(changes['_baseline_ids'], {'B-voice', 'A-old'})
        self.assertEqual(changes['isolation'], {'B-voice': self.editor.isolation['A-voice']})
        self.assertEqual(changes['baseline']['tracks'][0]['items'][0]['isolation'], {})
        with self.assertRaises(RuntimeError):
            keys._rebind(self.editor, {'A-voice': 'A-old'}, b)

    def test_switched_to_third_timeline(self):
        self.after = lambda: setattr(self, 'current', timeline('other'))
        self.preserved_on_failure()
        self.assertEqual(self.current.uid, 'other')

    def test_archive_failure_rolls_back_verified_b_only(self):
        self.bins.archive.side_effect = RuntimeError('archive')
        with self.assertRaisesRegex(RuntimeError, 'archive'):
            self.editor.apply(self.evidence, ramp())
        self.editor.rollback()
        self.assertEqual(self.timelines, [self.source])
        self.verify.assert_called_once_with(self.b, self.editor.curve_rows, 7)
        self.assertEqual(self.pool.DeleteTimelines.call_count, 2)

    def test_archive_failure_keeps_b_if_it_has_been_nested(self):
        self.bins.archive.side_effect = RuntimeError('archive')
        self.b.GetMediaPoolItem().GetClipProperty.return_value = '2'
        with self.assertRaisesRegex(RuntimeError, 'archive'):
            self.editor.apply(self.evidence, ramp())
        with self.assertRaises(RuntimeError):
            self.editor.rollback()
        self.assertEqual(self.timelines, [self.source, self.b])

    def test_post_save_unexpected_new_clip_property_must_stop(self):
        def save():
            self.states['B']['tracks'][2]['items'][0]['properties']['AudioVolumeEnabled'] = False
            return True
        self.manager.SaveProject.side_effect = save
        with self.assertRaisesRegex(RuntimeError, '新增音频'):
            self.editor.apply(self.evidence, ramp())
        self.editor.rollback()
        self.assertEqual(self.timelines, [self.source, self.b])

    def test_post_save_curve_failure_never_reports_completion_or_rolls_back_b(self):
        self.verify.side_effect = RuntimeError('curve')
        with self.assertRaisesRegex(RuntimeError, 'curve'):
            self.editor.apply(self.evidence, ramp())
        self.editor.rollback()
        self.manager.SaveProject.assert_called_once()
        self.assertEqual(self.timelines, [self.source, self.b])
        self.assertEqual(read(self.editor.work/'副本记录.json')['state'], 'saving')


if __name__ == '__main__':
    unittest.main()
