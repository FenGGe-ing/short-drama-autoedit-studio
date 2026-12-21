"""Only synthetic manifests and JSON in temporary directories. No model or Resolve."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from native import state
from plan_receipt import load_accepted, save_accepted


def clip(path, start=0, at=0, frames=75):
    return dict(path=str(path), source_in_s=start / 25, source_out_s=(start + frames) / 25,
                record_start_s=at / 25, record_length_frames=frames, source_fps=25, has_audio=True)


class TestEpisodePlanReceipt(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.work = self.root / '分集/2'
        self.work.mkdir(parents=True)
        self.plan = self.work / '剪辑决定.json'
        self.receipt = self.work / '剪辑决定凭据.json'
        self.report = self.work / 'planner_report.json'
        self.source = self.root / '原片/第2集/2-1-1.mp4'
        self.other = self.root / '原片/第1集/1-1-1.mp4'
        self.job = dict(id='task-A', episode='2', media=str(self.root / '原片'),
                        media_files=[str(self.source)], plan_only=True, script='script.docx')
        self.edit = dict(fps=25, timeline_frames=75, segments=[clip(self.source)],
                         dialogue_segments=[clip(self.source)], audio=[],
                         subtitles=[dict(start_s=0, end_s=1, source=str(self.source), text='好')])
        self.evidence = dict(episode='2', status='ready', used_segments=1, picture_frames=75,
                             sources=[dict(path=str(self.source))], subtitle_count=1, fps=25)
        state.write(self.report, self.evidence)

    def test_round_trip_and_mode_change_do_not_rewrite_the_plan(self):
        with patch.object(state, 'write', wraps=state.write) as write:
            save_accepted(self.job, self.work, self.edit)
            self.assertEqual([c.args[0] for c in write.call_args_list], [self.receipt, self.plan])
            self.assertEqual(state.read(self.plan), self.edit)
            self.assertEqual(state.read(self.receipt)['plan_sha256'],
                             hashlib.sha256(json.dumps(self.edit, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
            native = dict(self.job, episode=2, plan_only=False, resolve_home='other')
            self.assertEqual(load_accepted(native, self.work), self.edit)
            save_accepted(native, self.work, self.edit)
            with self.assertRaises(ValueError):
                save_accepted(native, self.work, dict(self.edit, original_gain_db=5))
            self.assertEqual(write.call_count, 2)

    def test_interrupted_publish_never_exposes_a_half_accepted_plan(self):
        write = state.write

        def interrupt(path, payload):
            if path == self.plan:
                raise OSError('disk full')
            write(path, payload)

        with patch.object(state, 'write', side_effect=interrupt), self.assertRaises(OSError):
            save_accepted(self.job, self.work, self.edit)
        self.assertFalse(self.plan.exists())
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)
        save_accepted(self.job, self.work, self.edit)
        self.assertEqual(load_accepted(self.job, self.work), self.edit)

    def test_interrupted_after_atomic_replace_can_still_resume(self):
        write = state.write

        def after_replace(path, payload):
            write(path, payload)
            if path == self.plan:
                raise OSError('worker stopped')

        with patch.object(state, 'write', side_effect=after_replace), self.assertRaises(OSError):
            save_accepted(self.job, self.work, self.edit)
        self.assertEqual(load_accepted(self.job, self.work), self.edit)
        with patch.object(state, 'write') as writes:
            with self.assertRaises(ValueError):
                save_accepted(self.job, self.work, dict(self.edit, original_gain_db=-2))
            writes.assert_not_called()

    def test_wrong_job_episode_or_moved_receipt(self):
        save_accepted(self.job, self.work, self.edit)
        for changes in (dict(id='task-B'), dict(episode='3'), dict(media_files=[str(self.other)])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_accepted(dict(self.job, **changes), self.work)
        state.write(self.receipt, dict(state.read(self.receipt), episode='1'))
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)

    def test_padded_episode_uses_native_journal_identity_and_rejects_duplicate_keys(self):
        from plan_receipt import _journal_index
        self.edit['music_plan'] = {'sections': []}
        self.edit['subtitles'][0]['end_s'] = 3.0000000000000004
        padded = dict(self.job, episode='02')
        save_accepted(padded, self.work, self.edit)
        digest = state.read(self.receipt)['plan_sha256']
        resolve = self.root / 'resolve'
        resolve.mkdir()
        journal = resolve / '新工程制作记录.json'
        record = dict(plan_sha256=digest)
        state.write(journal, dict(task_id=self.job['id'], episodes={'2':record}))
        self.assertEqual(load_accepted(self.job, self.work), self.edit)
        count = _journal_index.cache_info().hits
        self.assertEqual(load_accepted(padded, self.work), self.edit)
        self.assertEqual(_journal_index.cache_info().hits, count + 1)
        for episodes in ({'2':{'plan_sha256':'wrong'}}, {'2':record,'02':record}):
            state.write(journal, dict(task_id=self.job['id'], episodes=episodes))
            with self.assertRaises(ValueError):
                load_accepted(padded, self.work)

    def test_audio_cues_and_subtitle_bounds_still_enforced(self):
        self.edit['subtitles'][0]['end_s'] = 3.04
        with self.assertRaises(ValueError):
            save_accepted(self.job, self.work, self.edit)
        self.edit['subtitles'][0]['end_s'] = 3.0
        self.edit.update(audio=[dict(clip(self.source),role='music',library_source=str(self.source))],
                         music_plan={'sections': []})
        with self.assertRaises(ValueError):
            save_accepted(self.job, self.work, self.edit)

    def test_same_path_replacement_rejected_without_hashing_unchanged_video(self):
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b'first')
        meta = self.source.stat()
        version = dict(path=str(self.source), state=[meta.st_size,meta.st_mtime_ns,meta.st_ctime_ns],
                       sha256=hashlib.sha256(b'first').hexdigest())
        state.write(self.report, dict(self.evidence, selected_source_versions=[version]))
        save_accepted(self.job, self.work, self.edit)
        with patch('hashlib.file_digest',side_effect=AssertionError('unexpected media scan')):
            self.assertEqual(load_accepted(self.job, self.work),self.edit)
        changed = meta.st_mtime_ns + 2_000_000_000
        os.utime(self.source, ns=(changed, changed))
        self.assertEqual(load_accepted(self.job,self.work),self.edit)
        self.source.write_bytes(b'other')
        os.utime(self.source, ns=(changed, changed))
        with self.assertRaisesRegex(ValueError,'已被替换'):
            load_accepted(self.job,self.work)

    def original_effect(self):
        original = self.root / '音效库/扫风.aac'
        original.parent.mkdir()
        data = b'first'
        original.write_bytes(data)
        meta = original.stat()
        version = dict(path=str(original), state=[meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns],
                       sha256=hashlib.sha256(data).hexdigest())
        return dict(clip(original, start=17, at=5, frames=14), role='sfx', sfx_reference='original',
                    library_source=str(original), library_source_in_s=17/25, library_source_out_s=31/25,
                    gain_db=-4, native_fades=dict(fade_in=1, fade_out=3), sfx_source_version=version)

    def test_reused_original_effect_checks_one_version_for_multiple_trims(self):
        row = self.original_effect()
        last = dict(row, source_in_s=0, library_source_in_s=0, source_out_s=14/25,
                    library_source_out_s=14/25, record_start_s=61/25)
        self.edit['audio'] = [row, last]
        with patch('hashlib.file_digest', side_effect=AssertionError('不应重复读取原音效')):
            save_accepted(self.job, self.work, self.edit)
            self.assertEqual(load_accepted(dict(self.job, plan_only=False), self.work), self.edit)
        original = Path(row['path'])
        changed = original.stat().st_mtime_ns + 2_000_000_000
        os.utime(original, ns=(changed, changed))
        with patch('hashlib.file_digest', wraps=hashlib.file_digest) as digest:
            self.assertEqual(load_accepted(self.job, self.work), self.edit)
            digest.assert_called_once()
        original.write_bytes(b'other')
        os.utime(original, ns=(changed, changed))
        with self.assertRaisesRegex(ValueError, '音效原文件已被替换'):
            load_accepted(self.job, self.work)
        original.write_bytes(b'longer')
        with patch('hashlib.file_digest', side_effect=AssertionError('大小变化时无需读取正文')):
            with self.assertRaisesRegex(ValueError, '音效原文件已被替换'):
                load_accepted(self.job, self.work)
        original.unlink()
        with self.assertRaisesRegex(ValueError, '音效原文件'):
            load_accepted(self.job, self.work)
        self.assertEqual(state.read(self.plan), self.edit)

    def test_invalid_original_effect_cannot_be_accepted_or_resumed_without_receipt(self):
        row = self.original_effect()
        version = row['sfx_source_version']
        invalid = [dict(row, **change) for change in (
            dict(role='music'), dict(sfx_reference='wrong'), dict(music_reference='original'),
            dict(library_source=str(self.other)), dict(sfx_source_version=dict(version, path=str(self.other))),
            dict(path='a.wav', library_source='a.wav', sfx_source_version=dict(version, path='a.wav')),
            dict(sfx_source_version=dict(version, state=[5, 0])),
            dict(sfx_source_version=dict(version, sha256='0'*63)),
            dict(sfx_source_version=dict(version, sha256='g'*64)),
            dict(library_source_in_s=16/25), dict(library_source_out_s=32/25),
            dict(source_in_s=-1/25, library_source_in_s=-1/25),
            dict(source_in_s=.69, library_source_in_s=.69, source_out_s=1.25, library_source_out_s=1.25),
            dict(record_length_frames=13), dict(record_length_frames=True),
            dict(record_start_s=.21), dict(record_start_s=62/25))]
        for key in ('sfx_reference', 'sfx_source_version', 'record_length_frames', 'library_source',
                    'library_source_in_s', 'library_source_out_s'):
            invalid.append({k:v for k,v in row.items() if k != key})
        cases = [[item] for item in invalid]
        cases.append([row, dict(row, record_start_s=1, sfx_source_version=dict(version, sha256='0'*64))])
        for i, audio in enumerate(cases):
            with self.subTest(i=i):
                edit = dict(self.edit, audio=audio)
                with self.assertRaises(ValueError):
                    save_accepted(self.job, self.work, edit)
                self.assertFalse(self.receipt.exists())
                state.write(self.plan, edit)
                with self.assertRaises(ValueError):
                    load_accepted(self.job, self.work)
                self.plan.unlink()

    def test_legacy_rendered_effect_does_not_require_library_source_version(self):
        rendered = dict(clip(self.work/'事件音效.wav', frames=12), role='sfx',
                        library_source='旧库/原文件.mp3', library_source_in_s=.135, library_source_out_s=.615)
        self.edit['audio'] = [rendered]
        state.write(self.plan, self.edit)
        self.assertEqual(load_accepted(self.job, self.work), self.edit)
        self.assertFalse(self.receipt.exists())

    def test_damaged_files_do_not_downgrade_to_unbound_or_overwrite(self):
        save_accepted(self.job, self.work, self.edit)
        for path in (self.plan, self.receipt, self.report):
            raw = path.read_bytes()
            for bad in (b'{', b'null', b'[]', b'{"episode": 1, "episode": 2}'):
                with self.subTest(name=path.name, bad=bad):
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        load_accepted(self.job, self.work)
                    with self.assertRaises(ValueError):
                        save_accepted(self.job, self.work, self.edit)
                    self.assertEqual(path.read_bytes(), bad)
            path.write_bytes(raw)

    def test_edited_text_and_edited_report_fail_independently(self):
        save_accepted(self.job, self.work, self.edit)
        copy = deepcopy(self.edit)
        copy['subtitles'][0]['text'] = '坏'
        state.write(self.plan, copy)
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)
        state.write(self.plan, self.edit)
        state.write(self.report, dict(self.evidence, warnings=['changed']))
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)
        self.report.unlink()
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)

    def test_reject_partial_structures_before_first_write(self):
        no_audio = dict(self.edit)
        del no_audio['audio']
        wrong = [no_audio, dict(segments=[{}], audio=[]), dict(self.edit, segments=[{}]),
                 dict(self.edit, segments=[clip(self.source, at=1)]),
                 dict(self.edit, segments=[clip(self.source, frames=74)]),
                 dict(self.edit, timeline_frames=True), dict(self.edit, audio=[{}]),
                 dict(self.edit, music_plan=dict(cues=['invalid'])),
                 dict(self.edit, segments=[dict(clip(self.source), source_in_s=float('nan'))])]
        for field in ('audio', 'segments', 'subtitles', 'dialogue_segments'):
            wrong.extend(dict(self.edit, **{field:val}) for val in ({}, None, 'wrong', [0]))
        for i, edit in enumerate(wrong):
            with self.subTest(i=i), self.assertRaises(ValueError):
                save_accepted(self.job, self.work, edit)
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.plan.exists())

    def test_unbound_placeholders_never_bypass_validation(self):
        state.write(self.report, dict(script_characters=0))
        for job, edit in ((dict(episode='2', media='m'), dict(segments=[{}], audio=[])),
                          (dict(id='task-A', episode='2', media='m'), dict(segments=[{}], audio=[], subtitles=[]))):
            with self.subTest(job=job):
                with self.assertRaises(ValueError):
                    save_accepted(job, self.work, edit)
                state.write(self.plan, edit)
                with self.assertRaises(ValueError):
                    load_accepted(job, self.work)
                self.plan.unlink()
        self.assertFalse(self.receipt.exists())

    def test_legacy_plan_is_read_only_and_bound_by_report_and_original_file_list(self):
        state.write(self.plan, self.edit)
        with patch.object(state, 'write') as writes:
            self.assertEqual(load_accepted(self.job, self.work), self.edit)
            writes.assert_not_called()
        self.assertFalse(self.receipt.exists())
        for changes in (dict(episode='3'), dict(status='failed'), dict(used_segments=2),
                        dict(picture_frames=50), dict(subtitle_count=0),
                        dict(sources=[dict(path=str(self.other))])):
            state.write(self.report, dict(self.evidence, **changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_accepted(self.job, self.work)
        state.write(self.report, self.evidence)
        for changes in (dict(segments=[clip(self.other)]), dict(dialogue_segments=[clip(self.other)]),
                        dict(subtitles=[dict(self.edit['subtitles'][0], source=str(self.other))])):
            state.write(self.plan, dict(self.edit, **changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_accepted(self.job, self.work)

    def test_legacy_flat_folder_and_audio_track_layout(self):
        job = dict(self.job, media=str(self.source.parent))
        del job['media_files']
        edit = dict(self.edit, audio_track_contract=dict(version=1, tail_has_audio=False),
                    track_names=dict(audio={'1':'同期原声 1'}))
        state.write(self.plan, edit)
        self.assertEqual(load_accepted(job, self.work), edit)
        with self.assertRaises(ValueError):
            load_accepted(dict(job, media=str(self.other.parent)), self.work)

    def test_native_journal_digest_protects_unreceipted_plan(self):
        state.write(self.plan, self.edit)
        (self.root/'resolve').mkdir()
        journal = self.root/'resolve/新工程制作记录.json'
        digest = hashlib.sha256(json.dumps(self.edit, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        state.write(journal, dict(task_id=self.job['id'], episodes={'2':dict(plan_sha256=digest)}))
        self.assertEqual(load_accepted(self.job, self.work), self.edit)
        state.write(self.plan, dict(self.edit, original_gain_db=3))
        with self.assertRaises(ValueError):
            load_accepted(self.job, self.work)

    def test_legacy_picture_revision_has_no_authority_over_sound_or_other_episodes(self):
        fix = {'episode':2, 'from':dict(path='第2集/2-1-1.mp4', in_frame=25, out_frame=50),
               'source':dict(path='第1集/1-1-1.mp4', in_frame=0)}
        proof = dict(previous_source=str(self.source), previous_frames=[25,50], replacement_source=str(self.other),
                     replacement_frames=[0,25], timeline_frames=[25,50])
        job = dict(self.job, _picture_fixes=[fix])
        state.write(self.report, dict(self.evidence, picture_fixes=[proof]))
        revision = dict(clip(self.other, at=25, frames=25), has_audio=False)
        edit = dict(self.edit, segments=[clip(self.source, frames=25), revision,
                                         clip(self.source, start=50, at=50, frames=25)])
        state.write(self.plan, edit)
        self.assertEqual(load_accepted(job, self.work), edit)
        for changes in (dict(_picture_fixes=[]), dict(_picture_fixes=[dict(fix, episode=1)])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_accepted(dict(job, **changes), self.work)
        state.write(self.plan, dict(edit, dialogue_segments=[clip(self.other)]))
        with self.assertRaises(ValueError):
            load_accepted(job, self.work)
        state.write(self.plan, edit)
        state.write(self.report, dict(self.evidence, picture_fixes=[dict(proof, timeline_frames=[0,25])]))
        with self.assertRaises(ValueError):
            load_accepted(job, self.work)


if __name__ == '__main__':
    unittest.main()
