"""Offline inventory fixtures: no actual package, GUI, project or binary dependencies."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks'))
import build_release as release
import delta_update as updater
import portable_delta as delta


class CumulativeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.original = {name: release.info(b'old') for name in (
            updater.LEGACY, release.MANIFEST.name, 'edit_ui.py', 'ui_dist/index.html',
            'ui_dist/assets/retired.js', 'engine/a.py', 'engine/b.py', 'runtime/unchanged.dll')}
        self.archive = self.put('archive.json', release.json_bytes(
            delta._inventory('自动剪辑工作台', 'v0.4.0', updater.LEGACY, self.original)))
        self.enterContext(patch.object(delta, 'INDEX', self.archive))
        self.enterContext(patch.object(delta, 'INDEX_SHA256', release.sha256(self.archive)))
        self.changes = {'engine/a.py': release.info(b'new'), 'engine/c.py': release.info(b'add')}
        self.removed = {'ui_dist/assets/retired.js': release.info(b'old')}
        self.record = dict(delta._inventory('自动剪辑工作台', delta.BASE_TAG, updater.LEGACY, self.changes),
                           base_version='v0.4.0', base_manifest_sha256=delta.INDEX_SHA256, retired_files=self.removed)
        self.overlay = self.put('patch/'+release.DELTA_MANIFEST, release.json_bytes(self.record))
        self.enterContext(patch.object(delta, 'PATCH_SHA256', release.sha256(self.overlay)))
        self.reference = delta.baseline(self.overlay.parent)

    def put(self, name, data):
        path = self.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_exact_overlay_and_retirement_without_mutating_source(self):
        self.assertTrue(release.BASELINE.name.endswith('_累计增量包'))
        self.assertEqual(self.reference['launcher'], updater.LEGACY)
        expected = {**self.original, **self.changes}
        del expected['ui_dist/assets/retired.js']
        self.assertEqual(self.reference['files'], expected)
        self.assertEqual(self.reference['retired_files'], self.removed)
        self.assertEqual(self.reference['file_count'], len(expected))
        self.assertEqual(json.loads(self.archive.read_bytes())['files'], self.original)
        self.assertEqual(delta.baseline(self.overlay.parent), self.reference)

    def test_archive_and_patch_are_both_required_and_pinned(self):
        self.put('wrong/完整文件校验.json', self.archive.read_bytes())
        with self.assertRaises(ValueError):
            delta.baseline(self.root/'wrong')
        for path in (self.overlay, self.archive):
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.assertRaises(ValueError):
                delta.baseline(self.overlay.parent)
            path.write_bytes(original)
        for change in ({'base_version': delta.BASE_TAG}, {'base_manifest_sha256': 'other'},
                       {'version': 'v0.4.1-rc.20'}, {'file_count': 0}, {'launcher': updater.ENTRY},
                       {'retired_files': self.changes}, {'retired_files': {'unknown': release.info(b'x')}}):
            self.overlay.write_bytes(release.json_bytes({**self.record, **change}))
            with (patch.object(delta, 'PATCH_SHA256', release.sha256(self.overlay)), self.assertRaises(ValueError)):
                delta.baseline(self.overlay.parent)
        with self.assertRaises(ValueError):
            delta.plan('0.4.1-rc.21', dict(self.reference, launcher=updater.ENTRY), {})

    def test_version_guards(self):
        for version in ('0.3.0', '0.4.0-rc.99', '0.4.1', '0.4.1/path', '0.4.1-rc.015',
                        '0.4.1-rc.15.x', *(f'0.4.1-rc.{n}' for n in range(15))):
            with self.subTest(version=version), self.assertRaises(ValueError):
                delta.validate_target(version)
        for version in ('0.4.1-rc.21', '0.4.2', '0.4.2-rc.1', '1.0.0'):
            delta.validate_target(version)

    def test_recompute_same_size_changes_and_refresh_both_indexes(self):
        files = {Path(name): data for name, data in {
            updater.ENTRY: b'new', 'edit_ui.py': b'new', 'ui_dist/index.html': b'new',
            'engine/a.py': b'fix', 'engine/b.py': b'old', 'ui_dist/assets/preview.js': b'preview',
            'subtitle_kit/app/resolve_kit/service.py': b'new'}.items()}
        # Isolate the inventory calculation; resource and UI gates have their own fixtures.
        for name in ('engine/sfx_favorites.py', 'engine/sfx_favorites_v1.json',
                     'subtitle_kit/app/presets/subtitle_draft_template.drt'):
            files[Path(name)] = b'fixture'
        with (patch.object(delta, '_check_target'),
              patch.object(delta.resource_groups, 'prepare_resources', side_effect=lambda base, rows, **kw: (rows, {'engine/c.py'})),
              patch.object(delta, '_installer_pins', return_value={}),
              patch.object(delta.resource_groups, 'verify_delta_resources') as check,
              patch.object(delta, 'verify_ui_assets', return_value={'files': {
                  'ui_dist/index.html': {}, 'ui_dist/assets/preview.js': {}}}) as ui):
            first, _, _ = delta.plan('0.4.1-rc.21', self.reference, files)
            files[Path('engine/b.py')] = b'fix'
            second, target, _ = delta.plan('0.4.1-rc.22', self.reference, files)
        self.assertEqual(set(second['files']), set(first['files']) | {'engine/b.py'})
        self.assertEqual(second['base_archive_sha256'], delta.INDEX_SHA256)
        self.assertEqual(second['base_manifest_sha256'], delta.PATCH_SHA256)
        self.assertEqual(second['previous_files']['engine/a.py'], release.info(b'new'))
        self.assertEqual(second['previous_files'][delta.FULL_MANIFEST.name], release.info(self.archive))
        self.assertEqual(second['base_retired_files'], self.removed)
        self.assertEqual(set(second['retired_files']), {updater.LEGACY})
        installed = json.loads(target[delta.FULL_MANIFEST])
        primary = json.loads(target[release.MANIFEST])
        self.assertEqual(check.call_args.kwargs['installed'], installed['files'])
        self.assertEqual(ui.call_args.kwargs['inventory'], installed['files'])
        self.assertTrue(primary.items() <= installed['files'].items())
        self.assertEqual(installed['launcher'], updater.ENTRY)
        self.assertNotIn(updater.LEGACY, installed['files'])
        self.assertIn('engine/c.py', installed['files'])
        self.assertNotIn('runtime/unchanged.dll', second['files'])
        self.assertEqual(installed['files'][release.MANIFEST.name], release.info(target[release.MANIFEST]))
        for name in ('engine/a.py', 'engine/b.py', 'ui_dist/assets/preview.js',
                     'subtitle_kit/app/resolve_kit/service.py', updater.ENTRY):
            self.assertEqual(primary[name], second['files'][name])

    def test_component_overlay_cannot_replace_or_add_subtitle_source(self):
        source = self.root/'source'
        name = 'subtitle_kit/app/resolve_kit/service.py'
        launcher = self.put('source/'+updater.ENTRY, b'launch')
        self.put('source/'+name, b'original')
        with (patch.object(release, 'SOURCE', source), patch.object(release, 'application_files', return_value={})):
            self.assertEqual(delta.inputs(launcher)[Path(name)].read_bytes(), b'original')
            self.put('overlay/'+name, b'corrupt')
            with self.assertRaisesRegex(ValueError, '同名'):
                delta.inputs(launcher, self.root/'overlay')
            self.put('extra/subtitle_kit/app/local.json', b'{}')
            with self.assertRaises(ValueError):
                delta.inputs(launcher, self.root/'extra')

    def test_windows_aliases_protected_paths_and_legacy_entry(self):
        for name in ('数据/虚拟素材库/library.sqlite', 'engine/../outside', 'engine/.env', 'engine/CON.txt',
                     'engine/A.py', 'engine/settings.json', 'runtime/name:stream', '界面设置.json',
                     'sounds/music.mp3', 'engine/library_reference_v1.json.gz', '完整文件校验.json',
                     '主要文件校验.json', updater.LEGACY):
            with self.subTest(name=name), self.assertRaises(ValueError):
                delta.compare(self.original, {Path(name): b'unexpected'})
        with self.assertRaises(ValueError):
            delta.compare({'sounds/精选音效/a.mp3': release.info(b'old')}, {Path('sounds/精选音效/a.mp3'): b'new'})

    def test_webview2_unchanged_inherited_or_paired_update_only(self):
        installer = 'runtime/webview2/setup.exe'
        digest = release.info(b'installer')
        module = self.put('startup.py', (f"INSTALLER_PATH = Path('{installer}')\n"
                                        f"INSTALLER_SHA256 = '{digest['sha256']}'\n"
                                        "raise AssertionError('do not execute')\n").encode())
        files = {delta.WEBVIEW2_MODULE: module}
        self.assertEqual(delta.webview2_note(files, {}, {installer: digest}), '')
        for changed in ({}, {installer: digest}, {installer: release.info(b'bad')},
                        {'runtime/webview2/other.exe': digest}):
            with self.assertRaises(ValueError):
                delta.webview2_note(files, changed, {})
        note = delta.webview2_note(files, {installer: digest, delta.WEBVIEW2_MODULE.as_posix(): release.info(module)}, {})
        self.assertIn('自动离线安装', note)
        with self.assertRaises(ValueError):
            delta.webview2_note({}, {}, {delta.WEBVIEW2_MODULE.as_posix(): release.info(module)})

    def test_vc_pins_cover_three_locations_and_only_missing_bytes_travel(self):
        dll = self.put('components/runtime/python/sample.dll', b'mock')
        name = Path('runtime/python/sample.dll')
        row = release.info(dll)
        receipt = self.put('src/docs/components/'+delta.VC_RECEIPT.as_posix(),
                           release.json_bytes({dll.name: row['sha256']}))
        policy = SimpleNamespace(VCPIN=release.sha256(receipt))
        original = {name.as_posix(): row}
        with patch.object(release, 'SOURCE', self.root/'src'):
            with self.assertRaisesRegex(ValueError, '缺少 VC'):
                delta._dependencies({}, original, policy)
            files = {name: dll}
            delta._dependencies(files, original, policy)
            changed, _ = delta.compare(original, files)
            self.assertEqual(set(changed), {'autoedit/asr/python/sample.dll', 'autoedit/qwen4/runtime/sample.dll',
                                            delta.VC_RECEIPT.as_posix()})
            files[Path('autoedit/asr/python/sample.dll')] = self.put('bad.dll', b'evil')
            with self.assertRaisesRegex(ValueError, '指纹'):
                delta._dependencies(files, original, policy)

    def test_standalone_installer_rejects_changed_inherited_template_and_tampered_receipt(self):
        home, package = self.root/'work', self.root/'delta'
        self.put('work/'+updater.LEGACY, b'old')
        self.put('delta/更新文件/'+updater.ENTRY, b'new')
        template = 'engine/resolve_components/assets/bundled/tail_template.mov'
        blob = self.put('work/'+template, b'bad')
        receipt = dict(files={updater.ENTRY: release.info(b'new')}, previous_files={},
                       legacy_launcher=release.info(b'old'), resource_pins=dict(
                           templates={template: release.info(b'old')}, policy={}, effects={}, upgrade_from={}, retire_only={}))
        record = self.put('delta/增量清单.json', release.json_bytes(receipt))
        standalone = self.put('delta/应用更新.py', Path(updater.__file__).read_bytes().replace(
            b'__RECEIPT_SHA256__', release.sha256(record).encode()))

        def run(*args):
            return subprocess.run([sys.executable, '-I', '-B', '-S', '-X', 'utf8', standalone, *args],
                                  cwd=home, capture_output=True, encoding='utf-8', timeout=10)

        self.assertIn('tail_template.mov', run('--apply').stderr)
        self.assertFalse((home/updater.ENTRY).exists())
        blob.write_bytes(b'old')
        self.assertEqual(run().returncode, 0)
        self.assertFalse((home/updater.ENTRY).exists())
        self.assertEqual(run('--apply').returncode, 0)
        self.assertEqual((home/updater.ENTRY).read_bytes(), b'new')
        record.write_bytes(b'{}')
        self.assertIn('增量清单', run('--apply').stderr)

    def test_measured_cache_only_gets_logical_retirement_and_modified_bytes_survive(self):
        cache = 'engine/library_reference_v1.json.gz'
        path = self.put('work/'+cache, b'old')
        row = release.info(b'old')
        receipt = dict(resource_pins={'retire_only': {cache: row}}, retired_files={cache: row})
        with patch('builtins.print') as log:
            updater.check_retirements(self.root/'work', receipt)
            self.assertIn('逻辑停用', log.call_args.args[0])
            self.assertEqual(path.read_bytes(), b'old')
            path.write_bytes(b'mod')
            updater.check_retirements(self.root/'work', receipt)
            self.assertIn('本地改动', log.call_args.args[0])
            self.assertEqual(path.read_bytes(), b'mod')
            self.assertFalse(delta.resource_groups.can_retire_cache(cache, row, updater.fingerprint(path)))

    def test_loader_upgrade_needs_old_loader_and_unchanged_policy(self):
        root = self.root/'work'
        loader, policy = 'engine/sfx_favorites.py', 'engine/sfx_favorites_v1.json'
        old, new, fixed = map(release.info, (b'old', b'new', b'fixed'))
        pins = dict(templates={}, effects={}, policy={loader: new, policy: fixed},
                    upgrade_from={loader: old}, inherited={'ui_dist/chunk.js': fixed})
        self.put('work/'+loader, b'old')
        rule = self.put('work/'+policy, b'fixed')
        chunk = self.put('work/ui_dist/chunk.js', b'fixed')
        updater.verify_installation(root, pins, pending={loader: new}, previous={loader: old})
        with self.assertRaisesRegex(ValueError, 'sfx_favorites.py'):
            updater.verify_installation(root, pins)
        self.put('work/'+loader, b'new')
        updater.verify_installation(root, pins)
        for file in (rule, chunk):
            file.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, file.name):
                updater.verify_installation(root, pins, pending={loader: new}, previous={loader: old})
            file.write_bytes(b'fixed')

    def test_preflight_never_overwrites_custom_files_or_deletes_retired_items(self):
        home, package = self.root/'work', self.root/'delta'
        self.put('work/'+updater.LEGACY, b'old')
        self.put('work/engine/a.py', b'old')
        self.put('work/数据/用户.json', b'personal')
        self.put('work/sounds/精选音效/f.mp3', b'user')
        names = ['engine/a.py', 'sounds/精选音效/f.mp3', updater.ENTRY]
        for name in names:
            self.put('delta/更新文件/'+name, b'new')
        receipt = dict(files={name: release.info(b'new') for name in names},
                       resource_pins=dict(templates={}, policy={}, effects={names[1]: release.info(b'new')},
                                          upgrade_from={}, retire_only={}),
                       legacy_launcher=release.info(b'old'), previous_files={'engine/a.py': release.info(b'old')})
        with self.assertRaisesRegex(ValueError, '本机文件'):
            updater.update(home, package, receipt, apply=True)
        self.assertEqual((home/'engine/a.py').read_bytes(), b'old')
        (home/names[1]).rename(home/'custom.mp3')
        self.assertEqual(len(updater.update(home, package, receipt)), 3)
        self.assertFalse((home/updater.ENTRY).exists())
        self.assertEqual(updater.update(home, package, receipt, apply=True)[-1], updater.ENTRY)
        self.assertEqual(updater.update(home, package, receipt), [])
        self.assertEqual((home/updater.LEGACY).read_bytes(), b'old')
        self.assertEqual((home/'数据/用户.json').read_bytes(), b'personal')
        self.assertEqual((home/'custom.mp3').read_bytes(), b'user')


class ArchiveTests(unittest.TestCase):
    def test_v040_pinned_history_not_public_portable(self):
        self.assertEqual(release.sha256(delta.INDEX), '0be105aac8a9bba83d69ab606e6b96a8a14c4776e5083ca5db930ab30513ff32')
        self.assertEqual(delta.PATCH_SHA256, '14785dd0f25eceb4ae8f81334dae8a07e9738103d5d73a22241bf47992810d1a')
        archive = delta.INDEX.with_name('v0.3.0.json')
        if archive.exists():
            self.assertEqual(release.sha256(archive), 'a6cfc33a71d903a6d01d58e8385d92cb84235bb3a2b7bcc6ae41c643e9743405')
        with patch.object(delta, 'INDEX', delta.INDEX.with_name('v0.4.1-rc.14.json')), self.assertRaises(ValueError):
            delta.baseline()
