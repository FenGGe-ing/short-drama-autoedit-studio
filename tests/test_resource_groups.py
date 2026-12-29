"""Offline release-resource contracts; only sealed metadata and synthetic bytes."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))
import resource_groups as resources


MOV = 'engine/resolve_components/assets/bundled/tail_template.mov'
MANIFEST = 'engine/resolve_components/assets/bundled/manifest.json'
PROVENANCE = 'engine/resolve_components/assets/bundled/tail-template-provenance.json'
LOADER = 'engine/resolve_components/scripts/bundled_resources.py'
SFX = 'engine/sfx_favorites.py'
INDEX = 'engine/sfx_favorites_v1.json'
DRAFT = 'subtitle_kit/app/presets/subtitle_draft_template.drt'
CACHE = 'engine/library_reference_v1.json.gz'
OLD_SFX = {'bytes': 13416, 'sha256': 'ae0fcf42bd1449169ab6ee348c9a0164c4f1984c6b550835cddbd5b1b9e15449'}
OLD_CACHE = {'bytes': 1530573, 'sha256': 'e4da39b26e9e9517e788761f3c164ad4ea7037b6d9f9046de95bbcc783df2a60'}


def metadata(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


class ArchivedResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups, cls.policy, cls.effects = resources._catalog()
        cls.original = cls.groups['v0.4.0']
        cls.public = cls.groups['v0.4.1-rc.14']

    def setUp(self):
        self.enterContext(patch.object(resources, '_catalog', return_value=(self.groups, self.policy, self.effects)))

    def test_arbitrary_archive_cannot_replace_the_allowlist(self):
        with patch.object(Path, 'read_bytes', return_value=b'{}'), self.assertRaisesRegex(ValueError, '归档'):
            resources._archive('v0.4.1-rc.14')

    def test_exported_checkout_does_not_replace_or_retire_original_group(self):
        self.assertEqual(self.original[MOV]['bytes'], self.public[MOV]['bytes'])
        self.assertNotEqual(self.original[MOV]['sha256'], self.public[MOV]['sha256'])
        self.assertEqual(len(self.public), 17)  # 16 Resolve resources + the shared draft DRT
        self.assertEqual(len(self.effects), 45)
        self.assertEqual(len({r['sha256'] for r in self.effects.values()}), 45)
        # No media, font or DRT inputs: they are not present in the source export.
        files = {Path(n): ROOT / n for n in self.public.keys() | self.policy.keys()
                 if not n.endswith(('.mov', '.drt', '.ttf', '.otf'))}
        files[Path('engine/planner.py')] = b'new'
        for version, group in self.groups.items():
            with self.subTest(version=version):
                base = group | self.policy | self.effects
                selected, inherited = resources.prepare_resources(base, files)
                self.assertEqual(selected, {Path('engine/planner.py'): b'new'})
                self.assertEqual(inherited, set(base))
                self.assertIn(Path(LOADER), files)
                self.assertEqual(resources.verify_delta_resources(base, {}, {}), version)

    def test_mixed_or_missing_group_reports_relative_path_and_fingerprint(self):
        for name in (MOV, LOADER, MANIFEST, PROVENANCE, 'engine/resolve_components/assets/defaults.json',
                     'engine/resolve_components/assets/style_profile_v1.json',
                     'engine/resolve_components/assets/subtitle_profiles/manifest.json',
                     'engine/resolve_components/assets/subtitle_profiles/font_dependencies.json'):
            with self.subTest(name=name):
                mixed = self.original | {name: self.public[name]}
                with self.assertRaises(ValueError) as error:
                    resources.prepare_resources(mixed, {})
                self.assertIn(name, str(error.exception))
                self.assertIn(self.original[name]['sha256'], str(error.exception))
                self.assertIn(self.public[name]['sha256'], str(error.exception))
                del mixed[name]
                with self.assertRaisesRegex(ValueError, '缺失'):
                    resources.prepare_resources(mixed, {})

    def test_source_damage_and_delta_replacement_are_not_silently_filtered(self):
        base = self.original | self.policy | self.effects
        with self.assertRaisesRegex(ValueError, 'bundled_resources.py'):
            resources.prepare_resources(base, {Path(MANIFEST): ROOT / MANIFEST, Path(LOADER): b'bad pin',
                                                Path(PROVENANCE): ROOT / PROVENANCE})
        for name in (MOV, MANIFEST, LOADER, *self.policy, next(iter(self.effects))):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, '覆盖'):
                    resources.verify_delta_resources(base, {name: base[name]}, {})
                with self.assertRaisesRegex(ValueError, '停用'):
                    resources.verify_delta_resources(base, {}, {name: base[name]})

    def test_count_alone_cannot_substitute_for_pinned_identities(self):
        base = self.original | self.policy
        with self.assertRaisesRegex(ValueError, '45/45'):
            resources.prepare_resources(base, {})
        first, second = list(self.effects)[:2]
        with self.assertRaisesRegex(ValueError, '1/45'):
            resources.verify_delta_resources(base, {k: v for k, v in self.effects.items() if k != first}, {})
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            resources.verify_delta_resources(base, self.effects | {first: self.effects[second]}, {})
        with self.assertRaisesRegex(ValueError, 'sfx_favorites_v1.json'):
            resources.prepare_resources(base, {Path('engine/sfx_favorites_v1.json'): b'{}'})
        self.assertEqual(resources.verify_delta_resources(base, self.effects, {}), 'v0.4.0')

    def test_generated_inventory_must_keep_the_selected_group_and_all_effects(self):
        base = self.original | self.policy
        installed = base | self.effects
        self.assertEqual(resources.verify_delta_resources(base, self.effects, {}, installed=installed), 'v0.4.0')
        missing = installed.copy()
        del missing[next(iter(self.effects))]
        extra = installed | {'sounds/精选音效/extra.wav': metadata(b'extra')}
        for wrong in (installed | self.public, missing, extra):
            with self.assertRaises(ValueError):
                resources.verify_delta_resources(base, self.effects, {}, installed=wrong)

    def test_approved_cumulative_transition_retains_draft_and_retires_only_cache(self):
        base = self.original | {SFX: OLD_SFX, INDEX: self.policy[INDEX], CACHE: OLD_CACHE}
        files = {Path(n): ROOT / n for n in (SFX, INDEX, DRAFT)}
        # Use sealed receipt rows at the compare boundary, without any media.
        selected, inherited = resources.prepare_resources(base | self.effects, files)
        self.assertEqual(selected, {Path(SFX): ROOT / SFX})
        self.assertEqual(inherited, self.original.keys() | {INDEX} | self.effects.keys())
        changed = {SFX: self.policy[SFX]} | self.effects
        installed = self.original | self.policy | self.effects
        version = resources.verify_delta_resources(base, changed, {CACHE: OLD_CACHE}, installed=installed)
        self.assertEqual(version, 'v0.4.0')
        pins = resources.installer_fingerprints()
        self.assertEqual(pins['upgrade_from'], {SFX: OLD_SFX})
        self.assertEqual(pins['retire_only'], {CACHE: OLD_CACHE})
        self.assertEqual(pins['policy'], self.policy)
        self.assertEqual(pins['templates'][version][DRAFT], self.public[DRAFT])

    def test_loader_transition_rejects_wrong_start_target_and_policy(self):
        base = self.original | self.policy | self.effects | {SFX: OLD_SFX}
        target = {SFX: self.policy[SFX]}
        for before, changed in ((base, {}), (base, {SFX: metadata(b'wrong loader')}),
                                ({n: row for n, row in base.items() if n != SFX}, target),
                                (base | {SFX: dict(OLD_SFX, bytes=13417)}, target),
                                (base | {INDEX: metadata(b'wrong policy')}, target),
                                (base, target | {INDEX: self.policy[INDEX]})):
            with self.assertRaises(ValueError):
                resources.verify_delta_resources(before, changed, {})
        with self.assertRaises(ValueError):
            resources.prepare_resources(base, {Path(SFX): b'not the approved target'})

    def test_only_canonical_checkout_draft_is_an_inheritable_input(self):
        base = self.original | self.policy | self.effects
        selected, inherited = resources.prepare_resources(base, {Path(DRAFT): ROOT / DRAFT})
        self.assertIn(DRAFT, inherited)
        self.assertFalse(selected)
        copy = Path(self.enterContext(TemporaryDirectory())) / Path(DRAFT).name
        copy.write_bytes((ROOT / DRAFT).read_bytes())
        for source in (copy, copy.read_bytes()):
            with self.assertRaisesRegex(ValueError, '仓内原路径'):
                resources.prepare_resources(base, {Path(DRAFT): source})
        for name in (DRAFT.upper(), 'subtitle_kit/app/presets/other.drt'):
            with self.assertRaises(ValueError):
                resources.prepare_resources(base, {Path(name): ROOT / DRAFT})
        with self.assertRaisesRegex(ValueError, 'subtitle_draft_template.drt'):
            resources.prepare_resources(base | {DRAFT: metadata(b'private')}, {})
        with self.assertRaises(ValueError):
            resources.verify_delta_resources(base, {DRAFT: base[DRAFT]}, {})

    def test_cache_is_retire_only_and_modified_files_are_not_eligible(self):
        base = self.original | self.policy | self.effects | {CACHE: OLD_CACHE}
        retired = {CACHE: OLD_CACHE}
        self.assertTrue(resources.can_retire_cache(CACHE, OLD_CACHE, OLD_CACHE))
        modified = dict(OLD_CACHE, sha256='a' * 64)
        self.assertFalse(resources.can_retire_cache(CACHE, OLD_CACHE, modified))
        self.assertFalse(resources.can_retire_cache(CACHE.upper(), OLD_CACHE, OLD_CACHE))
        for changed, retire in (({}, {}), (retired, retired), (retired, {}), ({}, {CACHE: modified}),
                                ({'engine/renamed.json.gz': OLD_CACHE}, retired),
                                ({'other/library_reference_v1.json.gz': modified}, retired),
                                ({}, {CACHE.upper(): OLD_CACHE})):
            with self.assertRaises(ValueError):
                resources.verify_delta_resources(base, changed, retire)
        with self.assertRaises(ValueError):
            resources.verify_delta_resources(base | {CACHE: modified}, {}, retired)
        with self.assertRaises(ValueError):
            resources.verify_delta_resources(base, {}, retired, installed=base)

    def test_extras_and_windows_aliases_are_blocked_at_both_boundaries(self):
        base = self.original | self.policy | self.effects
        for name in ('sounds/精选音效/extra.wav', 'SOUNDS/other.dat', 'engine/private.mp3',
                     'autoedit/models/model.gguf', '模型缓存/private.bin', '数据/虚拟素材库/library.sqlite',
                     'engine/library_reference_v1.json.gz', LOADER.upper(), MOV + ' ', '../junk'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    resources.prepare_resources(base, {Path(name): b'bad'})
                with self.assertRaises(ValueError):
                    resources.verify_delta_resources(base, {name: metadata(b'bad')}, {})


class LocalResourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.donor = self.root / 'donor'
        self.donor.mkdir()
        self.local = self.root / 'local'
        self.templates = {MOV: b'one', MANIFEST: b'manifest', PROVENANCE: b'origin', LOADER: b'pin'}
        self.policy = {'engine/sfx_favorites_v1.json': metadata(b'rules')}
        self.sounds = {f'sounds/精选音效/approved_{i}.wav': bytes([i]) for i in range(45)}
        self.effects = {name: metadata(data) for name, data in self.sounds.items()}
        self.group = {name: metadata(data) for name, data in self.templates.items()}
        self.base = self.group | self.policy
        self.enterContext(patch.object(resources, '_catalog', return_value=(
            {'original': self.group}, self.policy, self.effects)))

    def put(self, name, data):
        file = self.local / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(data)
        return file

    def test_only_missing_approved_recordings_are_selected_under_archived_names(self):
        for i, data in enumerate(self.sounds.values()):
            (self.donor / f'input_{i}.wav').write_bytes(data)
        first = next(iter(self.effects))
        base = self.base | {first: self.effects[first]}
        selected, inherited = resources.prepare_resources(base, {}, effects_dir=self.donor)
        self.assertIn(first, inherited)
        self.assertEqual(len(selected), 44)
        changed = {p.as_posix(): metadata(source.read_bytes()) for p, source in selected.items()}
        self.assertEqual(changed, {n: row for n, row in self.effects.items() if n != first})
        resources.verify_delta_resources(base, changed, {})
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            resources.verify_delta_resources(base, changed | {next(iter(changed)): metadata(b'!')}, {})

    def test_donor_cannot_smuggle_duplicates_unapproved_files_or_wrong_suffixes(self):
        (self.donor / 'one.wav').write_bytes(b'\x00')
        for name, data in [('dup.wav', b'\x00'), ('other.wav', b'\xff'), ('wrong.mp3', b'\x01')]:
            with self.subTest(name=name):
                extra = self.donor / name
                extra.write_bytes(data)
                with self.assertRaisesRegex(ValueError, '精选来源'):
                    resources.prepare_resources(self.base, {}, effects_dir=self.donor)
                extra.unlink()

    def test_installer_measures_old_loader_and_unchanged_policy_before_upgrade(self):
        for name, raw in self.templates.items():
            self.put(name, raw)
        self.policy[SFX] = metadata(b'new loader')
        self.put(INDEX, b'rules')
        self.put(SFX, b'old loader')
        pending = self.effects | {SFX: self.policy[SFX]}
        with patch.object(resources, '_OLD_LOADER', metadata(b'old loader')):
            self.assertEqual(resources.verify_installation(self.local, pending=pending), 'original')
            self.put(INDEX, b'other')
            with self.assertRaises(ValueError):
                resources.verify_installation(self.local, pending=pending)
            self.put(INDEX, b'rules')
            self.put(SFX, b'user edits')
            with self.assertRaises(ValueError):
                resources.verify_installation(self.local, pending=pending)
            self.put(SFX, b'new loader')
            self.assertEqual(resources.verify_installation(self.local, pending=pending), 'original')
            with self.assertRaises(ValueError):
                resources.verify_installation(self.local, pending=pending | {CACHE: OLD_CACHE})

    def test_real_bytes_win_over_pending_metadata_and_local_manifest_claims(self):
        for name, raw in self.templates.items():
            self.put(name, raw)
        self.put('engine/sfx_favorites_v1.json', b'rules')
        self.put('完整文件校验.json', b'ignored')
        self.assertEqual(resources.verify_installation(self.local, pending=self.effects), 'original')
        with self.assertRaisesRegex(ValueError, '缺失'):
            resources.verify_installation(self.local)
        for name, raw in self.sounds.items():
            self.put(name, raw)
        self.assertEqual(resources.verify_installation(self.local), 'original')
        first = next(iter(self.sounds))
        conflict = self.put(first, b'!')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            resources.verify_installation(self.local, pending=self.effects)
        self.assertEqual(conflict.read_bytes(), b'!')
        self.put(first, self.sounds[first])
        self.put(MOV, b'two')
        with self.assertRaisesRegex(ValueError, 'tail_template.mov'):
            resources.verify_installation(self.local)
        with self.assertRaisesRegex(ValueError, '不得覆盖本地模板'):
            resources.verify_installation(self.local, pending={MOV: self.group[MOV]})
