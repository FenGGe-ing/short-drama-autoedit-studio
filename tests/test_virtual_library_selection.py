"""Exercise both audio entrances without real projects, Resolve, or a user library."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP/'engine'), str(APP)]

import cut_decisions
import library_selection
import music_score
import run_job
import score_workspace_worker as workspace
import sound_library
import virtual_library


class LocalSelection(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.app = self.root/'工作台'
        self.install = self.root/'独立运行环境'
        self.app.mkdir()
        self.file('独立运行环境/runtime/ffmpeg.exe', b'fake')
        self.file('独立运行环境/runtime/ffprobe.exe', b'fake')
        self.job = dict(sound_root=str(self.install/'sounds'))
        self.song = self.file('原曲/主题.wav', b'abc123')
        self.fx = self.file('效果/敲门.wav', b'abc456')
        self.by_role = dict(music=[self.entry(self.song, '悬疑')], sfx=[self.entry(self.fx, '敲门')])
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(run_job, 'APP_DIR', self.app))
        self.enterContext(patch.object(workspace, 'APP', self.app))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch('edit_job.bundled_model_profile', return_value={'model':'Qwen4.gguf'}))
        self.get = self.enterContext(patch.object(virtual_library, 'get_candidates',
                                                  side_effect=lambda home,role:self.by_role[role]))
        self.defaults = [self.enterContext(patch.object(sound_library, 'default_'+role+'_candidates',
                                                       side_effect=AssertionError('用户已选素材库')))
                         for role in ('music','sfx')]

    def file(self, name, data):
        path = self.root/name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        return path

    def entry(self,path,category='',canonical=None):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(path=str(path),category=category,sha256=sha,canonical_sha256=canonical or sha)

    def standalone(self,**settings):
        return workspace.build_job(dict(job_id='isolated',installation=str(self.install),
            resolve_home=str(self.root),cache_root=str(self.root/'隔离证据'),**settings))

    def spec(self,path,role='music'):
        return dict(path=str(path),library_source=str(path),role=role,**{role+'_reference':'original'})

    def test_both_workers_consume_same_registered_files_not_installation(self):
        from sound_events import _matching_assets
        run_job.configure_libraries(self.job)
        for job in (self.job,self.standalone()):
            self.assertEqual([row['path'] for row in music_score.candidate_paths(job)],[self.song])
            self.assertIn('悬疑',music_score.candidate_paths(job)[0]['description'])
            # The local file must still be registered, but automatic
            # narrative scoring cannot use a door knock as an accent.
            self.assertEqual([Path(r['path']) for r in job['sfx_candidates']],[self.fx])
            self.assertEqual(_matching_assets(job,'door_knock'),[])
            self.assertNotIn('_sfx_index',job)
        self.assertEqual([c.args for c in self.get.call_args_list],
                         [(self.app,'music'),(self.app,'sfx')]*2)

    def test_virtual_wins_without_probing_or_expanding_any_manual_override(self):
        override=self.file('自选/单曲.wav',b'user music')
        index=self.file('音效.md','[门声](效果/敲门.wav)'.encode())
        with patch.object(sound_library, 'apply_libraries', side_effect=AssertionError('读取了备用路径')):
            for path,effect in ((override,index),(override.parent,self.fx),(self.root/'失联',self.root/'不存在.md')):
                values=dict(music_file=str(path),sfx_file=str(effect))
                planned=dict(self.job,**values)
                run_job.configure_libraries(planned)
                for job in (planned,self.standalone(**values)):
                    self.assertEqual(job['_library_sources'],dict(music='virtual',sfx='virtual'))
                    self.assertNotIn('music_file',job)
                    self.assertNotIn('sfx_file',job)
                    self.assertEqual(job['music_candidates'],self.by_role['music'])
                    self.assertEqual(job['sfx_candidates'],self.by_role['sfx'])
                    self.assertFalse(music_score.candidate_paths(job)[0]['explicit'])
                    self.assertEqual(set(job['_virtual_audio']),{'music','sfx'})

    def test_empty_role_falls_back_independently_after_local_validation(self):
        alternate=self.file('备用/备用音乐.wav',b'fallback music')
        other=self.file('备用音效.wav',b'fallback fx')
        index=self.file('备用音效.md','[门声](备用音效.wav)'.encode())
        self.by_role['music']=[dict(self.entry(self.song), path=str(self.root/'失联.wav'))]
        self.job.update(music_file=str(alternate.parent),sfx_file=str(index))
        run_job.configure_libraries(self.job)
        self.assertEqual([r['path'] for r in self.job['music_candidates']],[str(alternate)])
        self.assertEqual(self.job['_library_sources'],dict(music='manual',sfx='virtual'))
        self.assertEqual(list(self.job['_virtual_audio']),['sfx'])
        self.assertNotIn('_library_warnings',self.job)
        row=self.spec(alternate)
        library_selection.bind_originals(self.job,[row])
        self.assertNotIn('library_sha256',row)
        self.by_role=dict(music=[self.entry(self.song)],sfx=[])
        job=self.standalone(music_file=str(alternate),sfx_file=str(index))
        self.assertEqual(job['_library_sources'],dict(music='virtual',sfx='manual'))
        self.assertEqual(list(job['_virtual_audio']),['music'])
        self.assertEqual([r['path'] for r in job['sfx_candidates']],[str(other)])
        self.assertNotIn('sfx_file',job)
        self.assertIn('改用手动指定',self.log.getvalue())

    def test_disabled_or_empty_uses_single_file_and_validates_only_active_overrides(self):
        for value in (None,[]):
            self.by_role=dict(music=value,sfx=value)
            job=self.standalone(music_file=str(self.song),sfx_file=str(self.fx))
            self.assertNotIn('_virtual_audio',job)
            self.assertTrue(music_score.candidate_paths(job)[0]['explicit'])
            self.assertEqual(job['sfx_file'],str(self.fx))
            with self.assertRaisesRegex(ValueError,'手动指定的音乐'):
                self.standalone(music_file=str(self.root/'缺失.wav'),include_sfx=False)
            with self.assertRaisesRegex(ValueError,'手动指定的音效'):
                run_job.configure_libraries(dict(self.job,sfx_file=str(self.root/'缺失.wav')),include_music=False)

    def test_role_flags_do_not_touch_disabled_library(self):
        job=self.standalone(include_music=False,music_file='无效路径')
        self.assertFalse(job['music_candidates'])
        self.assertEqual(job['sfx_candidates'],self.by_role['sfx'])
        run_job.configure_libraries(self.job,include_sfx=False)
        self.assertFalse(self.job['sfx_candidates'])
        self.assertEqual([c.args[1] for c in self.get.call_args_list],['sfx','music'])

    def test_enabled_empty_uses_defaults_and_access_error_is_not_an_empty_library(self):
        self.by_role={'music':[],'sfx':[]}
        self.job['_sfx_index']='stale.sqlite'
        for mocked,path in zip(self.defaults,(self.song,self.fx)):
            mocked.side_effect=None
            mocked.return_value=[dict(path=str(path))]
        run_job.configure_libraries(self.job)
        self.assertNotIn('_sfx_index', self.job)
        self.assertIn('改用默认素材库',self.log.getvalue())
        for job in (self.job,self.standalone()):
            self.assertEqual(job['_library_sources'],dict(music='automatic',sfx='automatic'))
            self.assertNotIn('_library_warnings',job)
            self.assertNotIn('_virtual_audio',job)
            self.assertEqual(job['music_candidates'],[dict(path=str(self.song))])
            self.assertEqual(job['sfx_candidates'],[dict(path=str(self.fx))])
        self.get.side_effect=ValueError('索引读取失败')
        with self.assertRaisesRegex(ValueError,'索引读取失败'):
            run_job.configure_libraries(dict(self.job,music_file=str(self.song)))
        self.assertEqual([m.call_count for m in self.defaults],[2,2])

    def test_disabled_keeps_legacy_discovery_for_unclaimed_role(self):
        self.by_role={'music':None,'sfx':None}
        for mocked,role in zip(self.defaults,('music','sfx')):
            mocked.side_effect=None
            mocked.return_value=[{'path':str(self.song if role=='music' else self.fx)}]
        run_job.configure_libraries(self.job)
        self.assertNotIn('_virtual_audio',self.job)
        self.assertNotIn('_library_warnings',self.job)
        self.assertEqual([m.call_count for m in self.defaults],[1,1])

    def test_same_basename_offline_and_canonical_dedup_retain_actual_hash(self):
        second=self.file('另一首/主题.wav',b'different')
        identical=self.file('别名.wav',self.song.read_bytes())
        recoded=self.file('重封装.wav',b'other container')
        missing=self.file('移动前.wav',b'different')
        lost=self.entry(missing)
        missing.unlink()
        canonical=hashlib.sha256(b'canonical recording').hexdigest()
        self.by_role['music']=[lost,dict(lost,path='relative.wav'),self.entry(self.song),
             self.entry(identical),self.entry(second,canonical=canonical),self.entry(recoded,canonical=canonical)]
        run_job.configure_libraries(self.job)
        self.assertEqual([p['path'] for p in music_score.candidate_paths(self.job)],[self.song,second])
        row=self.spec(second)
        library_selection.bind_originals(self.job,[row])
        self.assertEqual(row['library_sha256'],self.entry(second)['sha256'])
        self.assertEqual(row['library_canonical_sha256'],canonical)
        self.assertNotEqual(row['library_sha256'],canonical)
        with self.assertRaisesRegex(ValueError,'登记路径'):
            library_selection.bind_originals(self.job,[self.spec(identical)])
        with self.assertRaisesRegex(ValueError,'登记路径'):
            library_selection.bind_originals(self.job,[self.spec(self.song,'sfx')])

    def test_same_path_changes_or_disappears_and_conflicting_source(self):
        run_job.configure_libraries(self.job)
        row=self.spec(self.song)
        with self.assertRaisesRegex(ValueError,'原文件'):
            library_selection.bind_originals(self.job,[dict(row,library_source=str(self.fx))])
        with self.assertRaisesRegex(ValueError,'录音'):
            library_selection.bind_originals(self.job,[dict(row,library_sha256='a'*64)])
        stamp=self.song.stat()
        self.song.write_bytes(b'xyz789')
        os.utime(self.song,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'变化'):
            library_selection.bind_originals(self.job,[row])
        self.song.unlink()
        with self.assertRaisesRegex(ValueError,'无法读取'):
            library_selection.bind_originals(self.job,[row])

    def test_duplicate_specs_hash_once_and_conflicting_version_is_blocked(self):
        run_job.configure_libraries(self.job)
        specs=[self.spec(self.fx,'sfx') for _ in range(3)]
        with patch('library_selection.hashlib.file_digest',wraps=hashlib.file_digest) as digest:
            library_selection.bind_originals(self.job,specs)
            self.assertEqual(digest.call_count,1)
        self.assertEqual({r['library_sha256'] for r in specs},{self.entry(self.fx)['sha256']})
        with self.assertRaisesRegex(ValueError,'录音'):
            library_selection.bind_originals(self.job,[dict(specs[0],sfx_source_version={'sha256':'1'*64})])

    def test_sound_routes_attach_identity_before_either_worker_saves(self):
        # Exercise the same virtual identity checks with a deliberately
        # approved fixture. An arbitrary virtual row is no longer eligible.
        digest=self.entry(self.fx)['sha256']
        self.enterContext(patch('sfx_favorites.collection',return_value=dict(collection='fixture',
            favorites=[dict(sha256=digest,number=1,group='测试',label=self.fx.name,family='hit',
                            intent='short',in_ms=0,out_ms=800,kind='sfx')])))
        def render_fx(job,work,lines,cues,beats,clock,report,**kwargs):
            report['sound_events']={'events':[]}
            return [dict(self.spec(self.fx,'sfx'),source_in_s=0.,source_out_s=.8,
                         record_length_frames=20,sfx_source_version={'sha256':digest})]
        with patch('sound_spotting.plan_editorial',return_value=[]), \
             patch('sound_events.render_events',side_effect=render_fx), \
             patch('editorial_audio.render_editorial',return_value=([],[])), \
             patch('music_score.render_music',side_effect=lambda *args,**kw:[self.spec(self.song)]):
            for music,sfx in ((True,True),(True,False),(False,True)):
                job=self.standalone(include_music=music,include_sfx=sfx)
                result=cut_decisions.sound(job,self.root,[],[],100,{},include_music=music,include_sfx=sfx)
                self.assertEqual(len(result),int(music)+int(sfx))
                for row in result:
                    self.assertEqual(row['library_sha256'],self.entry(Path(row['path']))['sha256'])

    def test_empty_role_warning_survives_the_planner(self):
        self.by_role['music']=[]
        self.defaults[0].side_effect=None
        self.defaults[0].return_value=[]
        run_job.configure_libraries(self.job,include_sfx=False)
        report={}
        with patch('music_score.render_music',return_value=[]):
            self.assertEqual(cut_decisions.sound(self.job,self.root,[],[],40,report,include_sfx=False),[])
        self.assertEqual(report['warnings'],[self.job['_library_warnings']['music']])

    def test_saved_plan_requires_same_content_even_if_catalog_changes(self):
        import plan_receipt
        run_job.configure_libraries(self.job)
        row=self.spec(self.song)
        library_selection.bind_originals(self.job,[row])
        edit={'audio':[row]}
        with patch.object(plan_receipt,'_read',side_effect=lambda p,**kw:None if kw else edit), \
             patch.object(plan_receipt,'_receipt',return_value={}):
            self.assertEqual(plan_receipt.load_accepted({},self.root),edit)
            self.song.write_bytes(b'swapped')
            with self.assertRaisesRegex(ValueError,'变化'):
                plan_receipt.load_accepted({},self.root)
            del row['library_canonical_sha256']
            del row['library_sha256']
            self.assertEqual(plan_receipt.load_accepted({},self.root),edit)
