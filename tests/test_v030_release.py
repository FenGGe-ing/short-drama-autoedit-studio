"""Keep historical archives auditable while targeting the public rc.14 package."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks'))
import build_release
import portable_delta as delta


class PublicBaselineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.reference = dict(version='v0.4.1-rc.14', launcher='自动剪辑.exe',
                              product='自动剪辑工作台', files={})

    def put(self, name, content):
        file = self.root/'target'/name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        return file

    def test_frozen_reference_is_complete_and_cannot_be_redirected(self):
        saved = delta.baseline()
        self.assertEqual(build_release.BASE_VERSION, '0.4.1-rc.14')
        self.assertEqual(build_release.BASELINE.name, '自动剪辑工作台_v0.4.1-rc.14_免安装')
        self.assertEqual(delta.INDEX.name, 'v0.4.1-rc.14.json')
        self.assertEqual(saved['version'], 'v0.4.1-rc.14')
        self.assertEqual(saved['launcher'], '自动剪辑.exe')
        archived = json.loads(delta.INDEX.read_bytes())
        self.assertEqual(saved['files'][saved['launcher']], archived['files']['自动剪辑_v0.3.0.exe'])
        self.assertNotIn('自动剪辑_v0.3.0.exe', saved['files'])
        self.assertEqual(saved['file_count'], 22949)
        self.assertEqual(sum(n.startswith('sounds/精选音效/') for n in saved['files']), 45)
        self.assertIn('数据/虚拟素材库/library.sqlite', saved['files'])
        self.assertNotIn('engine/library_reference_v1.json.gz', saved['files'])
        self.assertEqual(len(saved['files']), saved['file_count'])
        self.assertEqual(sum(v['bytes'] for v in saved['files'].values()), saved['total_bytes'])
        self.assertIn('autoedit/qwen4/profile.json', saved['files'])
        self.assertIn('engine/plan_receipt.py', saved['files'])
        self.assertIn('engine/webview2_runtime.py', saved['files'])
        self.assertIn('runtime/webview2/MicrosoftEdgeWebView2RuntimeInstallerX64.exe', saved['files'])
        wrong = self.root/'完整文件校验.json'
        wrong.write_bytes(delta.INDEX.read_bytes().replace(b'\r\n',b'\n'))
        self.assertEqual(delta.baseline(self.root)['version'],saved['version'])
        wrong.write_text('{"version":"v0.4.1-rc.14","files":{}}','utf-8')
        with self.assertRaises(ValueError):
            delta.baseline(self.root)
        with patch.object(delta,'INDEX',wrong), self.assertRaises(ValueError):
            delta.baseline()

    def test_v030_stays_auditable_but_cannot_be_selected_as_a_base(self):
        archive = delta.INDEX.with_name('v0.3.0.json')
        data = archive.read_bytes().replace(b'\r\n',b'\n')
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         'a6cfc33a71d903a6d01d58e8385d92cb84235bb3a2b7bcc6ae41c643e9743405')
        (self.root/'完整文件校验.json').write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'v0.4.1-rc.14'):
            delta.baseline(self.root)
        with patch.object(delta,'INDEX',archive), self.assertRaisesRegex(ValueError, 'v0.4.1-rc.14'):
            delta.baseline()
        with self.assertRaisesRegex(ValueError,'v0.4.1-rc.14'):
            delta.stage(self.root/'blocked','0.4.1-rc.16',json.loads(data),{})
        self.assertFalse((self.root/'blocked').exists())

    def test_previous_formal_baseline_is_archival_only(self):
        archive = delta.INDEX.with_name('v0.4.0.json')
        raw = archive.read_bytes().replace(b'\r\n', b'\n')
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         '0be105aac8a9bba83d69ab606e6b96a8a14c4776e5083ca5db930ab30513ff32')
        (self.root/'完整文件校验.json').write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'v0.4.1-rc.14'):
            delta.baseline(self.root)
        with self.assertRaises(ValueError):
            delta.stage(self.root/'blocked', '0.4.1-rc.15', json.loads(raw), {})

    def test_version_guards(self):
        for version in ('0.3.0', '0.3.99-rc.99', '0.2.11', '0.4.0', '0.4.0-rc.99', '0.4.1', '0.4.1/path',
                        '0.4.1-rc.015', '0.4.1-rc.15.x', *(f'0.4.1-rc.{n}' for n in range(15))):
            with self.subTest(version=version), self.assertRaises(ValueError):
                delta.validate_target(version)
        for version in ('0.4.1-rc.15','0.4.1-rc.16','0.4.2', '0.4.2-rc.1', '0.5.0','1.0.0'):
            delta.validate_target(version)

    def test_public_update_refreshes_both_inventories_without_seeding_data(self):
        version = '0.4.1-rc.15'
        reference = delta.baseline()
        original = reference['files']
        guide = '## v0.4.1-rc.15 更新\n测试本版\n## v0.4.1-rc.14\n旧记录'
        notes = delta.release_notes(guide, version)
        files = delta.public_inputs(self.put(reference['launcher'], b'new launcher'), reference, version, notes)
        self.assertNotIn(Path('engine/library_reference_v1.json.gz'), files)
        self.assertNotIn('旧记录', files[Path('使用说明.md')].decode())
        self.assertIn('测试本版', files[Path('使用说明.md')].decode())
        self.assertNotIn(b'{{', files[Path('使用说明.md')])
        files[Path('edit_ui.py')] = b'new desktop'
        files[Path('ui_dist/index.html')] = b'new entry'
        out = self.root/'update'
        result = delta.stage(out, version, reference, files)
        update = out/'更新文件'
        primary = json.loads((update/build_release.MANIFEST).read_bytes())
        snapshot = json.loads((update/delta.FULL_MANIFEST).read_bytes())
        self.assertEqual(result['base_manifest_sha256'], delta.INDEX_SHA256)
        self.assertEqual(snapshot['version'], 'v'+version)
        self.assertEqual(snapshot['launcher'], '自动剪辑.exe')
        self.assertEqual(snapshot['file_count'], len(snapshot['files']))
        self.assertEqual(snapshot['total_bytes'], sum(v['bytes'] for v in snapshot['files'].values()))
        self.assertEqual(snapshot['files'][build_release.MANIFEST.name], build_release.info(update/build_release.MANIFEST))
        self.assertEqual(primary['自动剪辑.exe'], build_release.info(update/'自动剪辑.exe'))
        self.assertNotIn('自动剪辑_v0.3.0.exe', primary)
        self.assertTrue(all(snapshot['files'][key] == value for key, value in primary.items()))
        self.assertFalse(set(result['retired_files']) & set(snapshot['files']))
        self.assertEqual(reference, delta.baseline())
        for name, row in original.items():
            if name.startswith(('数据/', 'sounds/精选音效/', 'autoedit/qwen4/models/')):
                self.assertNotIn(name, result['files'])
                self.assertEqual(snapshot['files'][name], row)

    def test_protected_paths_and_changed_favorites_are_rejected(self):
        for name in ('数据/虚拟素材库/library.sqlite', '数据/界面设置.json', 'engine/library_reference_v1.json.gz',
                     'sounds/精选音效/音效_01.mp3', '完整文件校验.json', '自动剪辑_v0.3.0.exe'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                delta.compare({}, {Path(name): b'unexpected'})
        bad = self.put('engine/sfx_favorites_v1.json', b'{"favorites":[]}')
        with patch.object(delta, 'inputs', return_value={Path('engine/sfx_favorites_v1.json'): bad}):
            with self.assertRaisesRegex(ValueError, '精选清单'):
                delta.public_inputs(self.root/'自动剪辑.exe', delta.baseline(), '0.4.1-rc.15', '')

    def test_second_update_contains_the_first_fix_and_all_dependency_changes(self):
        name = self.reference['launcher']
        original = {key:build_release.info(b'base') for key in
                    (name, 'edit_ui.py','ui_dist/index.html','engine/a.py','engine/b.py',
                     'engine/kept.py','ui_dist/assets/old.js','runtime/unchanged.dll','runtime/changed.dll')}
        reference = dict(self.reference, files=original)
        files = {Path(n):self.put(n,b'base') for n in original if n!='ui_dist/assets/old.js'}
        for n in (name,'edit_ui.py','ui_dist/index.html','engine/a.py','runtime/changed.dll'):
            self.put(n,b'first fix')
        first = delta.stage(self.root/'one','0.4.1-rc.15',reference,files)
        self.put('engine/b.py',b'second fix')
        files[Path('runtime/added.dll')] = self.put('runtime/added.dll',b'new library')
        second = delta.stage(self.root/'two','0.4.1-rc.16',reference,files)
        self.assertEqual(second['base_version'],'v0.4.1-rc.14')
        self.assertEqual(second['base_manifest_sha256'],delta.INDEX_SHA256)
        self.assertEqual(set(second['files']),set(first['files'])|{'engine/b.py','runtime/added.dll'})
        self.assertEqual(set(second['retired_files']),{'ui_dist/assets/old.js'})
        self.assertNotIn('engine/kept.py',second['files'])
        self.assertNotIn('runtime/unchanged.dll',second['files'])
        self.assertEqual((self.root/'two/更新文件/engine/a.py').read_bytes(),b'first fix')
        self.assertEqual((self.root/'two/更新文件/runtime/changed.dll').read_bytes(),b'first fix')
        self.assertEqual(json.loads((self.root/'two/增量清单.json').read_bytes()),second)
        self.assertEqual({**original,**second['files']}['engine/b.py'],build_release.info(b'second fix'))

    def webview2_inputs(self, *, custom=False):
        name = self.reference['launcher']
        launcher = self.put(name, b'launcher')
        files = {Path(n): self.put(n, b'current') for n in ('edit_ui.py','ui_dist/index.html')}
        installer = Path('runtime/webview2/MicrosoftEdgeWebView2RuntimeInstallerX64.exe')
        data = b'offline installer fixture'
        pin = build_release.info(data)['sha256']
        module = Path('engine/webview2_runtime.py')
        files[module] = self.put(module, (
            f"INSTALLER_PATH = Path('{installer.as_posix()}')\nINSTALLER_SHA256 = '{pin}'\n"
            "raise AssertionError('the builder must not run the startup module')\n").encode())
        components = self.root/('custom' if custom else '便携组件更新')
        path = components/installer
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        with (patch.object(build_release, 'SOURCE', self.root),
              patch.object(build_release, 'application_files', return_value=files)):
            return delta.inputs(launcher, components if custom else None), installer

    def test_unchanged_or_omitted_installer_is_inherited_without_runtime_instructions(self):
        files, installer = self.webview2_inputs()
        module = delta.WEBVIEW2_MODULE
        self.reference['files'] = {n.as_posix(): build_release.info(files[n]) for n in (installer,module)}
        for name in ('same','omitted','code_only'):
            if name == 'omitted':
                files.pop(installer)
            if name == 'code_only':
                files[module].write_bytes(files[module].read_bytes()+b'\n# updated checks\n')
            output = self.root/name
            manifest = delta.stage(output,'0.4.1-rc.15',self.reference,files)
            self.assertNotIn(installer.as_posix(),manifest['files'])
            self.assertNotIn(installer.as_posix(),manifest['retired_files'])
            self.assertEqual(module.as_posix() in manifest['files'],name=='code_only')
            self.assertFalse((output/'更新文件'/installer).exists())
            guide = (output/build_release.INSTRUCTIONS).read_text('utf-8-sig')
            self.assertIn('原始 v0.4.1-rc.14',guide)
            self.assertNotIn('runtime',guide)
            self.assertIn('自动剪辑.exe',guide)

    def test_updated_webview2_and_pin_are_included_in_every_cumulative_update(self):
        files, installer = self.webview2_inputs()
        self.reference['files'] = {installer.as_posix(): build_release.info(b'old setup'),
                                   delta.WEBVIEW2_MODULE.as_posix(): build_release.info(b'old pin')}
        for version in ('0.4.1-rc.15', '0.4.1-rc.16'):
            output = self.root/version
            manifest = delta.stage(output, version, self.reference, files)
            self.assertEqual(manifest['files'][installer.as_posix()], build_release.info(files[installer]))
            self.assertIn(delta.WEBVIEW2_MODULE.as_posix(), manifest['files'])
            self.assertEqual((output/'更新文件'/installer).read_bytes(), files[installer].read_bytes())
            guide = (output/build_release.INSTRUCTIONS).read_text('utf-8-sig')
            for word in ('runtime','跳过安装','自动离线安装','只重启工作台'):
                self.assertIn(word, guide)

    def test_missing_or_modified_webview2_payload_stops_staging_even_with_custom_components(self):
        files, installer = self.webview2_inputs(custom=True)
        self.reference['files'][installer.as_posix()] = build_release.info(b'old installer')
        output = self.root/'blocked'
        original = files.pop(installer)
        with self.assertRaisesRegex(ValueError, '缺少 WebView2'):
            delta.stage(output, '0.4.1-rc.15', self.reference, files)
        files[installer] = original
        original.write_bytes(b'old installer')
        with self.assertRaisesRegex(ValueError, '缺少 WebView2'):
            delta.stage(output, '0.4.1-rc.15', self.reference, files)
        original.write_bytes(b'changed installer fixture')
        with self.assertRaisesRegex(ValueError, 'WebView2.*SHA-256'):
            delta.stage(output, '0.4.1-rc.15', self.reference, files)
        files[Path('engine/webview2_runtime.py')].write_bytes(b'INSTALLER_SHA256 = "broken"')
        with self.assertRaisesRegex(ValueError, 'WebView2.*没有声明'):
            delta.stage(output, '0.4.1-rc.15', self.reference, files)
        self.assertFalse(output.exists())

    def test_changed_executable_without_matching_startup_module_is_rejected(self):
        files, installer = self.webview2_inputs()
        output = self.root/'blocked'
        module = delta.WEBVIEW2_MODULE
        self.reference['files'] = {n.as_posix(): build_release.info(files[n]) for n in (installer,module)}
        files[installer].write_bytes(b'different exe')
        with self.assertRaisesRegex(ValueError,'WebView2.*SHA-256'):
            delta.stage(output, '0.4.1-rc.16', self.reference, files)
        files[installer.with_name('other.exe')] = files.pop(installer)
        with self.assertRaisesRegex(ValueError,'WebView2.*未指定'):
            delta.stage(output, '0.4.1-rc.16', self.reference, files)
        files.pop(module)
        with self.assertRaisesRegex(ValueError,'缺少 WebView2 启动模块'):
            delta.stage(output, '0.4.1-rc.16', self.reference, files)
        self.assertFalse(output.exists())

    def test_component_inclusion_rejects_user_settings(self):
        launcher = self.put(self.reference['launcher'],b'launcher')
        extra = self.root/'components'
        extra.mkdir()
        (extra/'界面设置.json').write_text('{}','utf-8')
        with patch.object(build_release,'application_files',return_value={}),self.assertRaises(ValueError):
            delta.inputs(launcher,extra)
