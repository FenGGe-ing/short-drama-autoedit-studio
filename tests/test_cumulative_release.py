"""Exercise the offline release chain without a full portable installation."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks'))
import build_ui_update as builder


class CumulativeReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.prev = self.root/'prior'
        self.workspace = self.root/'source'
        self.staging = self.root/'new'
        self.enterContext(patch.object(builder, 'SOURCE', self.workspace))
        base = json.loads(Path(builder.__file__).with_name('portable_v022_unchanged.json').read_bytes())
        self.data = {key:base[key] for key in base if key != 'files'}
        self.data.update(version='v0.2.10-rc.5', subtitle_kit_version='0.1.13',
                         delta_packages=['pywebview-6.2.1.dist-info','webview'], files={})
        self.manifest = self.prev/'v0.2.10-rc.5_更新校验.json'
        for name in ('edit_job.py','edit_ui.py','ui_dist/index.html',builder.LAUNCHER_NAME,
                     'engine/run_job.py','engine/score_workspace_worker.py',
                     'engine/subtitle_workspace.py','engine/subtitle_workspace_worker.py',
                     'subtitle_kit/app/resolve_kit/service.py','subtitle_kit/app/presets/a.txt',
                     'subtitle_kit/app/resolve_kit/__init__.py',
                     'runtime/python/Lib/site-packages/pywebview-6.2.1.dist-info/METADATA',
                     'runtime/python/Lib/site-packages/webview/__init__.py'):
            file = self.prev / name
            file.parent.mkdir(exist_ok=True,parents=True)
            file.write_text('__version__ = "0.1.13"' if name.endswith('__init__.py') else 'prior', 'utf-8')
            self.data['files'][name] = builder.file_info(file)
            if name.startswith('engine/') or name=='edit_job.py':
                dest=self.workspace/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text('updated','utf-8')
        self.data.update(file_count=len(self.data['files']),
                         total_bytes=sum(v['bytes'] for v in self.data['files'].values()))
        self.digest=self.publish()

    def publish(self):
        self.manifest.write_text(json.dumps(self.data), 'utf-8')
        return hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def test_carries_dependencies_refreshes_worker_adds_new_modules_and_rejects_test_files(self):
        prior, base = builder.checked_predecessor(self.prev, self.digest)
        untouched=self.workspace/'engine/unchanged.py'
        untouched.write_text('unchanged','utf-8')
        base['files']={'engine/unchanged.py':builder.file_info(untouched)}
        (self.workspace/'engine/task_recovery.py').write_text('new','utf-8')
        (self.workspace/'engine/music_narrative.py').write_text('retired','utf-8')
        (self.workspace/'engine/tests').mkdir()
        (self.workspace/'engine/tests/junk.py').write_text('ignore', 'utf-8')
        receipt, packages=builder.copy_cumulative(self.prev,prior,base,self.staging,self.digest)
        self.assertEqual(set(packages),set(prior['delta_packages']))
        self.assertTrue((self.staging/'subtitle_kit/app/resolve_kit/service.py').is_file())
        self.assertEqual((self.staging/'engine/subtitle_workspace.py').read_text('utf-8'),'updated')
        self.assertTrue((self.staging/'engine/task_recovery.py').is_file())
        self.assertFalse((self.staging/'engine/tests').exists())
        self.assertFalse((self.staging/'engine/music_narrative.py').exists())
        self.assertFalse((self.staging/'engine/unchanged.py').exists())
        self.assertEqual(receipt['base_overlay_manifest_sha256'],self.digest)

    def test_manifest_mismatch_or_mutated_previous_file_prevents_build(self):
        with self.assertRaises(ValueError):
            builder.checked_predecessor(self.prev,'0'*64)
        (self.prev/'edit_job.py').write_text('wrong','utf-8')
        with self.assertRaises(ValueError):
            builder.checked_predecessor(self.prev,self.digest)

    def test_different_baseline_is_not_assumed_compatible(self):
        self.data['comparison_base']='another'
        with self.assertRaises(ValueError):
            builder.checked_predecessor(self.prev,self.publish())
