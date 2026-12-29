"""Portable file-plan checks using tiny offline fixtures, without running a build."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock


builder = Path(__file__).resolve().parents[1] / 'benchmarks/build_portable.py'
spec = importlib.util.spec_from_file_location('autoedit_build_portable', builder)
portable = importlib.util.module_from_spec(spec)
with mock.patch.object(sys, 'path', sys.path.copy()):
    spec.loader.exec_module(portable)


def put(path, data=b'fixture'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class PortableComponentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.releases = self.root / 'releases'
        self.overlay = self.releases / 'local-update'
        self.donor = self.root / 'runtime-source'
        self.kit = self.overlay / 'subtitle_kit'
        self.service = put(self.kit / 'app/resolve_kit/service.py')
        self.version = put(self.kit / 'app/resolve_kit/__init__.py', b'__version__ = "0.1.13"\n')
        self.preset = put(self.kit / 'app/presets/default_subtitle_preset.json', b'{}')
        self.template = put(self.kit / 'app/presets/subtitle_draft_template.drt')
        web = self.overlay / portable.GUI_PACKAGES / 'webview'
        self.web_init = put(web / '__init__.py')
        self.loader = put(web / 'lib/WebView2Loader.dll')

        def records(*paths):
            return {p.relative_to(self.overlay).as_posix(): portable.info(p) for p in paths}

        kit = records(self.version, self.service, self.preset, self.template)
        gui = records(self.web_init, self.loader)
        self.expected = {**kit, **gui}
        put(self.overlay / 'v1_更新校验.json', json.dumps({'files': self.expected}).encode())
        self.enterContext(mock.patch.multiple(
            portable, RELEASES=self.releases, SOURCE=self.root / 'workspace/tool/app',
            WEBVIEW_PACKAGES=('webview',), WEBVIEW_SHA256=portable.component_digest(gui),
            SUBTITLE_SHA256=portable.component_digest(kit),
        ))

    def test_reuses_only_checked_offline_components_and_keeps_current_worker(self):
        put(self.kit / 'app/resolve_kit/__pycache__/service.pyc')
        put(self.kit / 'app/web/unrelated.js')
        put(self.overlay / portable.GUI_PACKAGES / 'unlisted.py')
        worker = Path('engine/subtitle_workspace_worker.py')
        put(self.overlay / worker, b'old')
        current = put(self.root / worker, b'current')
        files = {worker: current}
        with mock.patch.object(portable.subprocess, 'run', side_effect=AssertionError('offline only')):
            checks = portable.add_offline_components(files, self.donor)
        self.assertEqual(checks, self.expected)
        self.assertEqual(set(files), {Path(name) for name in checks} | {worker})
        self.assertEqual(files[worker], current)

    def test_explicit_source_needs_both_correct_version_and_verified_bytes(self):
        self.version.write_bytes(b'__version__ = "0.1.12"\n')
        with self.assertRaisesRegex(ValueError, '0.1.13'):
            portable.add_offline_components({}, self.donor, subtitle_kit=self.kit)
        self.version.write_bytes(b'__version__ = "0.1.13"\n')
        self.service.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '来源'):
            portable.add_offline_components({}, self.donor, subtitle_kit=self.kit)

    def test_missing_template_is_named_before_staging(self):
        self.template.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'subtitle_draft_template.drt'):
            portable.add_offline_components({}, self.donor)

    def test_incomplete_webview_is_not_accepted_based_on_init_or_receipt(self):
        self.loader.unlink()
        with self.assertRaisesRegex(ValueError, 'pywebview'):
            portable.add_offline_components({}, self.donor)

    def test_missing_offline_source_does_not_start_pip(self):
        with mock.patch.object(portable, 'RELEASES', self.root / 'empty'), \
             mock.patch.object(portable.subprocess, 'run', side_effect=AssertionError('offline only')):
            with self.assertRaisesRegex(FileNotFoundError, 'dependency-overlay'):
                portable.add_offline_components({}, self.donor, subtitle_kit=self.kit)

    def prepare_plan(self):
        app = portable.SOURCE
        donor = self.releases / 'local_免安装'
        self.enterContext(mock.patch.object(sys.modules['build_release'], 'SOURCE', app))
        self.enterContext(mock.patch.object(portable, 'verify_source_hygiene'))
        self.enterContext(mock.patch.object(portable, 'verify_glass_source'))
        for name in portable.APPLICATION_ESSENTIAL + portable.VOICE_ESSENTIAL + portable.PORTABLE_ESSENTIAL:
            root = donor if name.startswith(('runtime/', 'autoedit/')) else app
            put(root / ('界面.py' if name == 'edit_ui.py' else name))
        put(app / 'ui_dist/index.html', b'<script src="./assets/index-app.js"></script>')
        put(app / 'ui_dist/assets/index-app.js', json.dumps(portable.VERSION.removeprefix('v')).encode())
        put(donor / 'engine/obsolete.py')
        put(donor / 'autoedit/models/obsolete.gguf')
        put(donor / 'autoedit/licenses/notice')
        put(donor / 'LICENSES/notice')
        self.installer = Path('runtime/webview2/offline.exe')
        installer = put(donor / self.installer)
        self.provenance = Path('LICENSES/WebView2-provenance.json')
        record = dict(package=self.installer.as_posix(), **portable.info(installer))
        put(donor / self.provenance, json.dumps(record).encode())
        put(app / 'engine/webview2_runtime.py',
            f"INSTALLER_PATH = Path('runtime/webview2/offline.exe')\nINSTALLER_SHA256 = '{record['sha256']}'\n".encode())
        provenance = []
        for model in ('Qwen3-ASR-0.6B', 'Qwen3-ForcedAligner-0.6B'):
            rows = []
            for name in ('model.safetensors', 'config.json'):
                path = put(donor / 'autoedit/asr/models' / model / name)
                rows.append({'file': name, 'bytes': path.stat().st_size})
            provenance.append({'repo': 'Qwen/' + model, 'files': rows})
        put(donor / 'autoedit/model-sources.json', json.dumps(provenance).encode())
        lab = app / '模型实验'
        for filename in ('runtime/llama-server.exe', 'runtime/llama-server-impl.dll',
                         'models/main.gguf', 'models/projection.gguf', 'models/shard.gguf',
                         'downloads/Unsloth-Qwen4-LICENSE.txt', 'downloads/llama.cpp-LICENSE.txt'):
            put(lab / filename)
        profile = dict(model='models/main.gguf', projection='models/projection.gguf',
                       arguments=['--ple', 'models/shard.gguf'], server='runtime/llama-server.exe',
                       verification={'runtime': 'offline', 'sha256': dict(model='a', projection='b', engram='c')})
        put(lab / 'qwen4-profile.json', json.dumps(profile).encode())
        return donor

    def test_plan_uses_donor_runtime_only_and_verifies_both_workers(self):
        self.prepare_plan()
        files, checks, models = portable.portable_files()
        self.assertEqual(checks[self.installer.as_posix()], portable.info(files[self.installer]))
        self.assertTrue(self.expected.items() <= checks.items())
        self.assertIn('engine/score_workspace_worker.py', checks)
        self.assertIn('engine/subtitle_workspace_worker.py', checks)
        self.assertNotIn(Path('engine/obsolete.py'), files)
        self.assertEqual({p.name for p in models}, {'main.gguf', 'projection.gguf', 'shard.gguf'})
        self.assertTrue(all(isinstance(v, bytes) or v.is_file() for v in files.values()))

    def test_prefers_verified_current_base_when_previous_full_releases_remain(self):
        donor = self.prepare_plan()
        base = self.releases / portable.BASELINE.name
        for name in ('autoedit/model-sources.json', *portable.PORTABLE_RUNTIME):
            put(base / name)
        put(base / portable.FULL_MANIFEST, b'{}')
        with self.assertRaisesRegex(ValueError, '历史免安装'):
            portable.runtime_source(None)
        with mock.patch.object(portable, 'info', return_value={
                'sha256': '6ef0ea4c4ae9db729097819bd34d8b84a5a8ca3a0ef85401e9b56c493451f1ca'}) as verify:
            self.assertEqual(portable.runtime_source(None), base)
            verify.assert_called_once_with(base/portable.FULL_MANIFEST)
            self.assertEqual(portable.runtime_source(donor), donor)

    def test_full_build_checks_installer_against_provenance_and_startup_module(self):
        self.prepare_plan()
        overlay = portable.SOURCE / '便携组件更新'
        installer = put(overlay / self.installer, b'changed')
        record = dict(package=self.installer.as_posix(), **portable.info(installer))
        put(overlay / self.provenance, json.dumps(record).encode())
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            portable.portable_files()
        installer.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, '来源记录'):
            portable.portable_files()

    def test_portable_plan_rejects_missing_application_worker(self):
        self.prepare_plan()
        (portable.SOURCE / 'engine/score_workspace_worker.py').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'engine/score_workspace_worker.py'):
            portable.portable_files()

    def test_partial_local_models_fail_before_copying(self):
        donor = self.prepare_plan()
        model = donor / 'autoedit/asr/models/Qwen3-ForcedAligner-0.6B/model.safetensors'
        model.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'Qwen3-ForcedAligner'):
            portable.portable_files()
        put(model)
        (portable.SOURCE / '模型实验/runtime/llama-server-impl.dll').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'llama-server-impl.dll'):
            portable.portable_files()
