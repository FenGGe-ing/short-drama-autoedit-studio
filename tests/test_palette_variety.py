"""Batch SFX variation using anonymous meter receipts and synthetic metadata."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import editorial_audio as audio
import sound_library as library


class VarietyTests(unittest.TestCase):
    def choose(self, *candidates):
        # Audio has already been measured against the same fixed bed.
        history = {}
        results = []
        attempts = []
        batches = []
        for name, uses, peak, margin in candidates:
            path = Path(name)
            history[path] = {'count': uses}
            batches.append([(path, {})])
            results.append((path, {}, dict(sfx_mix_peak_dbtp=peak,
                                           sfx_peak_dbfs=-8. + margin, sfx_target_dbfs=-8.)))
        with patch.object(audio, '_fit_in_mix', side_effect=results):
            result = audio._fit_batches({}, [], batches, 100, diversify=True,
                                        history_by_path=history, attempts=attempts)
        return result, attempts

    def test_fractional_attenuation_does_not_force_a_repeat(self):
        result, trace = self.choose(('fresh', 0, -.45, -.68), ('repeat', 1, -1.5, -.08))
        self.assertEqual(result[0], Path('fresh'))
        self.assertAlmostEqual(result[2]['sfx_peak_dbfs'], -8.68)
        self.assertEqual(trace[-1]['previous_uses'], 1)
        self.assertGreater(trace[-1]['repeat_cost_db'], 0)

    def test_reserve_can_beat_both_primary_and_recent_repeat(self):
        result, _ = self.choose(('primary', 0, -.49, -3.), ('reserve', 0, -.56, -.7),
                                ('repeat', 1, -2., -.05))
        self.assertEqual(result[0], Path('reserve'))

    def test_protect_native_reserve_and_allow_materially_better_repeat(self):
        for dbtp, loss in ((-.38, -.08), (-.9, -5.)):
            result, _ = self.choose(('fresh', 0, dbtp, loss), ('safe', 4, -1., -.1))
            self.assertEqual(result[0], Path('safe'))
        result, _ = self.choose(('only', 12, -.8, -2.))
        self.assertEqual(result[0], Path('only'))

    def test_conservative_cost_is_capped_and_only_breaks_suitable_ties(self):
        result, _ = self.choose(('once', 1, -.65, -.72), ('frequent', 4, -2., -.05))
        self.assertEqual(result[0], Path('once'))
        result, _ = self.choose(('fresh', 0, -.4, -2.), ('repeat', 3, -.42, -.5))
        self.assertEqual(result[0], Path('repeat'))

    def test_bound_preferreds_stay_and_extras_rotate_by_local_identity(self):
        candidates = []
        registry = {}
        uses = {}
        for n in range(96):
            path = Path('audio') / f'{n:03d}.wav'
            digest = f'{n:064x}'
            canonical = f'{n // 2:064x}'
            uses[canonical] = 'hit'
            registry[os.path.normcase(str(path))] = (digest, canonical)
            candidates.append(dict(path=str(path), sha256=digest, canonical_sha256=canonical))
        curated = [dict(family='hit', path=Path(row['path'])) for row in candidates[:7]]
        probes = []
        def exists(path):
            probes.append(path)
            return True
        def bind(offset, rows):
            probes.clear()
            bank = library.bind_palette(rows, registered=registry, curated=curated,
                                        batch_offset=offset)['hit']
            self.assertLessEqual(len(probes), 16)
            return bank
        with patch.object(library, '_reference_uses', return_value=uses), patch.object(Path, 'is_file', exists):
            first = bind(None, candidates)
            second = bind(0, candidates)
            reordered = bind(0, list(reversed(candidates)))
            third = bind(1, candidates)
        self.assertEqual(len(first), 12)
        self.assertEqual(second[:12], first)
        self.assertEqual(second, reordered)
        self.assertEqual(len(third), 16)
        def identities(paths):
            return {registry[os.path.normcase(str(p))][1] for p in paths}
        extras = identities(second[12:] + third[12:])
        self.assertEqual(len(extras), 8)
        self.assertFalse(identities(first) & extras)

    def test_rotation_cannot_turn_untrusted_metadata_into_a_hit(self):
        rows = [dict(path=f'{n}.wav', category='重音') for n in range(12)]
        rows.extend([dict(path='footsteps.wav', category='重音'),
                     dict(path='voice.wav', category='对白 重音'),
                     dict(path='ambiguous.wav', category='重音 转场')])
        with patch.object(Path, 'is_file', return_value=True):
            bank = library.bind_palette(rows, batch_offset=2)['hit']
        self.assertEqual(set(bank), {Path(f'{n}.wav') for n in range(12)})


if __name__ == '__main__':
    unittest.main()
