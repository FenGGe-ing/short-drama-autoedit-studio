"""Optional read-only check of a real rc.14 overlay and an independently built UI.

Set AUTOEDIT_RC14_DELTA and AUTOEDIT_UI_BUILD to the external inventory folder
and the retained UI build root. No distribution, EXE or media is constructed.
"""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks'))
import build_public as public
import portable_delta as delta
import delta_update as updater
import verify_ui_assets as ui


@unittest.skipUnless(os.getenv('AUTOEDIT_RC14_DELTA'), 'Requires the approved rc.14 cumulative receipt')
class RetainedManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = delta.baseline(Path(os.environ['AUTOEDIT_RC14_DELTA']))
        cls.archive = delta.INDEX.read_bytes()
        cls.name = delta.FULL_MANIFEST.name

    def setUp(self):
        area = Path(self.enterContext(TemporaryDirectory()))
        self.home, self.package = area/'work', area/'fixture'
        self.home.mkdir()
        self.installed = self.home/self.name
        self.installed.write_bytes(self.archive)
        (self.home/updater.LEGACY).write_bytes(b'legacy fixture')
        payload = self.package/'更新文件'
        payload.mkdir(parents=True)
        self.target = b'{"version":"new"}'
        (payload/self.name).write_bytes(self.target)
        (payload/updater.ENTRY).write_bytes(b'new fixture')
        changes = {p.name: delta.release.info(p) for p in payload.iterdir()}
        self.receipt = dict(files=changes, previous_files=delta.previous_files(self.reference, changes),
                            base_archive_sha256=self.reference['archive_sha256'],
                            legacy_launcher=delta.release.info(self.home/updater.LEGACY),
                            resource_pins=dict(templates={}, policy={}, effects={}, upgrade_from={}, retire_only={}))

    def test_original_retained_outside_member_table_is_accepted_and_repeat_is_noop(self):
        self.assertNotIn(self.name, self.reference['files'])
        self.assertEqual(self.receipt['previous_files'][self.name],
                         dict(bytes=4333357, sha256=delta.INDEX_SHA256))
        self.assertEqual(updater.pending(self.home, self.package, self.receipt), [self.name, updater.ENTRY])
        self.assertEqual(self.installed.read_bytes(), self.archive)
        updater.update(self.home, self.package, self.receipt, apply=True)
        self.assertEqual(self.installed.read_bytes(), self.target)
        self.assertEqual(updater.update(self.home, self.package, self.receipt, apply=True), [])

    def test_same_size_local_edit_is_not_overwritten(self):
        modified = self.archive[:-1]+b'!'
        self.installed.write_bytes(modified)
        with self.assertRaisesRegex(ValueError, self.name):
            updater.update(self.home, self.package, self.receipt, apply=True)
        self.assertEqual(self.installed.read_bytes(), modified)
        self.assertFalse((self.home/updater.ENTRY).exists())

    def test_missing_file_or_missing_previous_pin_is_not_treated_as_an_addition(self):
        self.installed.rename(self.home/'backup')
        for previous in (self.receipt['previous_files'], {}, {self.name: delta.release.info(b'wrong')}):
            with self.subTest(previous=previous), self.assertRaisesRegex(ValueError, self.name):
                updater.update(self.home, self.package, dict(self.receipt, previous_files=previous), apply=True)
        self.assertFalse(self.installed.exists())
        self.assertFalse((self.home/updater.ENTRY).exists())

    def test_retry_after_manifest_replacement_only_writes_remaining_entry(self):
        copy = updater.shutil.copyfile

        def interrupted(source, dest):
            if source.name == updater.ENTRY:
                raise OSError('simulated interruption')
            return copy(source, dest)

        with patch.object(updater.shutil, 'copyfile', side_effect=interrupted), self.assertRaisesRegex(OSError, 'interruption'):
            updater.update(self.home, self.package, self.receipt, apply=True)
        self.assertEqual(self.installed.read_bytes(), self.target)
        self.assertFalse((self.home/updater.ENTRY).exists())
        self.assertEqual(updater.update(self.home, self.package, self.receipt, apply=True), [updater.ENTRY])
        self.assertEqual(updater.pending(self.home, self.package, self.receipt), [])


@unittest.skipUnless(os.getenv('AUTOEDIT_RC14_DELTA') and os.getenv('AUTOEDIT_UI_BUILD'),
                     'Requires approved external delta receipt and retained offline frontend build')
class InventoryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = Path(os.environ['AUTOEDIT_UI_BUILD'])
        cls.reference = delta.baseline(Path(os.environ['AUTOEDIT_RC14_DELTA']))
        cls.base = cls.reference['files']
        cls.pins = delta.resource_groups.installer_fingerprints()
        cls.ui = ui.verify_ui_assets(cls.build)
        # Bind the retained receipt to THIS checkout, not just a checkout with the same version.
        frontend = ROOT/'frontend'
        names = ['index.html', 'package.json', 'package-lock.json', 'tsconfig.json', 'src', 'public',
                 *(p.name for p in frontend.glob('vite.*.ts'))]
        record = json.loads((cls.build/'frontend/.cache/ui-build.json').read_bytes())
        ui._compare(record['inputs'], ui._scan(frontend, names), '本工作树界面源码')
        for name in ('界面.py', 'launcher/WindowsLauncher.cs'):
            if delta.release.info(ROOT/name) != delta.release.info(cls.build/name):
                raise ValueError(f'重建与当前宿主/启动器不一致：{name}')

    def test_real_overlay_blocks_missing_donor_before_staging(self):
        files = delta.inputs(Path(delta.release.LAUNCHER))
        delta._check_sources(files)
        with self.assertRaisesRegex(ValueError, '精选音效缺少'):
            delta.resource_groups.prepare_resources(self.base, files)

    @unittest.skipUnless(os.getenv('AUTOEDIT_VC_DIR'), 'Requires a verified local VC runtime directory')
    def test_in_memory_plan_with_real_inputs_and_isolated_recording_fixtures(self):
        # A separate integration test exercises the full plan with synthetic, one-byte
        # sound fixtures; the real sound policy is checked independently below.
        donor = Path(self.enterContext(TemporaryDirectory()))
        groups, policy, effects = delta.resource_groups._catalog()
        fixtures = {}
        for i, name in enumerate(effects):
            data = bytes([i])
            (donor/Path(name).name).write_bytes(data)
            fixtures[name] = delta.release.info(data)
        files = delta.inputs(Path(delta.release.LAUNCHER))
        delta._check_sources(files)
        files[Path(delta.release.LAUNCHER)] = b'launcher fixture'
        files[delta.wuc_build.OUTPUT] = b'bridge fixture'
        files.update({Path(n): self.build/n for n in self.ui['files']})
        for dll in json.loads((ROOT/'docs/components'/delta.VC_RECEIPT).read_bytes()):
            files[Path('runtime/python')/dll] = Path(os.environ['AUTOEDIT_VC_DIR'])/dll
        public.public_documents(files, self.ui['version'], len(effects))
        with (patch.object(delta.resource_groups, '_catalog', return_value=(groups, policy, fixtures)),
              patch.object(delta, 'verify_ui_assets', side_effect=lambda **kw:
                           ui.verify_ui_assets(self.build, inventory=kw.get('inventory')))):
            receipt, target, _ = delta.plan(self.ui['version'][1:], self.reference, files, effects_dir=donor)
        installed = json.loads(target[delta.FULL_MANIFEST])['files']
        self.assertEqual(receipt['previous_files'][delta.FULL_MANIFEST.name], delta.release.info(delta.INDEX))
        self.assertNotIn(delta.FULL_MANIFEST.name, installed)
        self.assertTrue(fixtures.items() <= receipt['files'].items())
        self.assertTrue(self.ui['files'].items() <= installed.items())
        self.assertEqual(receipt['resource_pins']['templates'], groups['v0.4.0'])
        self.assertEqual(receipt['resource_pins']['upgrade_from']['engine/sfx_favorites.py'],
                         receipt['previous_files']['engine/sfx_favorites.py'])
        self.assertEqual(receipt['retired_files'][delta.CACHE.as_posix()], self.base[delta.CACHE.as_posix()])
        self.assertFalse(any(n.startswith('runtime/webview2/') for n in receipt['files']))
        self.assertFalse(any(n.startswith('数据/') or '/models/' in n for n in receipt['files']))
        self.assertFalse(receipt['retired_files'].keys() & installed.keys())

    def test_inventory_only_projection_authenticates_ui_templates_and_approved_effects(self):
        # Exercise the real source/old-template split. No recordings are read or
        # fabricated. The approved recording rows enter only the simulated inventory.
        files = delta.inputs(Path(delta.release.LAUNCHER))
        files[Path(delta.release.LAUNCHER)] = b'launcher fixture (not a Windows executable)'
        files[delta.wuc_build.OUTPUT] = b'not compiled: bridge fixture'
        notes = delta.release_notes((ROOT/'使用说明.md').read_text(encoding='utf-8-sig'), self.ui['version'][1:])
        public.public_documents(files, self.ui['version'], len(self.pins['effects']), notes=notes)
        self.assertNotIn('rc.14 完整免安装包', files[Path('使用说明.md')].decode())
        self.assertIn('rc.14 累计增量', files[Path('使用说明.md')].decode())
        files.update({Path(n): self.build/n for n in self.ui['files']})
        templates = self.pins['templates']['v0.4.0']
        for name, row in templates.items():
            self.assertEqual(self.base[name], row)
            files.pop(Path(name), None)
        changed, retired = delta.compare(self.base, files, inherited=templates)
        self.assertEqual(retired[delta.ORIGINAL_LAUNCHER], self.base[delta.ORIGINAL_LAUNCHER])
        self.assertTrue(self.pins['retire_only'].items() <= retired.items())
        self.assertTrue(self.pins['upgrade_from'].items() <= self.base.items())
        self.assertEqual(changed['engine/sfx_favorites.py'], self.pins['policy']['engine/sfx_favorites.py'])
        self.assertNotIn('engine/sfx_favorites_v1.json', changed)
        self.assertTrue(any(n.startswith('subtitle_kit/app/') for n in changed))
        self.assertIn(self.ui['preview'], changed)
        self.assertTrue(self.pins['effects'].keys().isdisjoint(self.base))
        changed.update(self.pins['effects'])
        # VC rows use only the approved component allowlist for bytes and digests.
        # The public archive is NOT the base, nor a donor of application paths.
        vc_record = ROOT/'docs/components'/delta.VC_RECEIPT
        vc = json.loads(vc_record.read_bytes())
        catalog = delta.resource_groups._archive('v0.4.1-rc.14')
        changed[delta.VC_RECEIPT.as_posix()] = delta.release.info(vc_record)
        for folder in delta.VC_DIRS:
            for dll, digest in vc.items():
                name = folder+'/'+dll
                self.assertEqual(catalog[name]['sha256'], digest)
                if self.base.get(name) != catalog[name]:
                    changed[name] = catalog[name]
        inventories = delta.updated_inventories(self.reference, self.ui['version'][1:], changed, retired)
        changed.update({n.as_posix(): delta.release.info(data) for n, data in inventories.items()})
        installed = json.loads(inventories[delta.FULL_MANIFEST])['files']
        primary = json.loads(inventories[delta.release.MANIFEST])
        group = delta._verify_merged(self.base, changed, retired, installed, ui_root=self.build)
        self.assertEqual(group, 'v0.4.0')
        self.assertEqual(delta._installer_pins(self.base, installed, retired, group)['templates'], templates)
        self.assertTrue(self.ui['files'].items() <= primary.items())
        self.assertTrue(self.pins['effects'].items() <= primary.items())
        self.assertTrue(self.reference['retired_files'].keys().isdisjoint(installed))
        self.assertTrue(retired.keys().isdisjoint(installed))
        self.assertFalse(any(n.startswith('数据/') or 'ui-build.json' in n for n in changed))
        previous = delta.previous_files(self.reference, changed)
        print('UI / disk additions / replacements / retired / VC / approved effects (metadata only):',
              len(self.ui['files']), len(changed.keys()-previous.keys()), len(previous),
              len(retired), sum(n.endswith('.dll') and Path(n).name in vc for n in changed), len(self.pins['effects']))
        for name in (self.ui['preview'], next(iter(self.pins['effects']))):
            broken = changed.copy()
            del broken[name]
            partial = installed.copy()
            del partial[name]
            with self.assertRaises(ValueError):
                delta._verify_merged(self.base, broken, retired, partial, ui_root=self.build)
        wrong = dict(changed, **{'ui_dist/index.html': self.base['ui_dist/index.html']})
        with self.assertRaisesRegex(ValueError, '构建指纹'):
            delta._verify_merged(self.base, wrong, retired,
                                 installed | {'ui_dist/index.html': self.base['ui_dist/index.html']}, ui_root=self.build)
