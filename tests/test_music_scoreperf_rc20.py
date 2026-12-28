"""Offline equivalence checks for the measured-excerpt search, without decoding audio."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import music_features as features
import music_match as music


def profile(count=140):
    random = np.random.default_rng(182)
    rows = []
    for i in range(count):
        rows.append(dict(at=i*.5, duration=.5 if i+1<count else .31,
                         rms_db=float(random.uniform(-46., -12.)), activity=float(random.random()),
                         brightness=float(random.random()), bass=float(random.random()),
                         bass_floor=float(random.random()), speech_band=float(random.random()),
                         entropy=float(random.random()), flux=float(random.random()),
                         attack_rate=float(i % 3), attack_strength=float(random.random()),
                         layered_rate=float(random.random()), low_motion=float(random.random())))
    return dict(analyzed_seconds=rows[-1]['at']+.31, windows=rows, truncated=False,
                low_onset_series=[.22 if i % 33 == 0 else 0. for i in range(50*count)],
                pulse_origin_seconds=.032, pulse_hop_seconds=.01, embedded_labels={})


def reference(m, start, length):
    """Original per-offset measurements, including the unrounded selection fields."""
    first = max(0, int(np.searchsorted(m.times, start, side='right'))-1)
    last = int(np.searchsorted(m.times, start+length))
    cut = slice(first, last)
    times = m.times[cut]
    overlaps = np.maximum(0, np.minimum(times+m.durations[cut], start+length)-np.maximum(times, start))
    rms = m.columns['rms_db'][cut]
    audible = rms > m.audible_floor
    weights = overlaps*audible
    coverage = float(weights.sum()/length)
    if not len(audible) or coverage < .80 or not audible[0] or not audible[-1]:
        return None
    breaks = np.flatnonzero(np.diff(np.r_[False, ~audible, False])).reshape(-1, 2)
    if any(overlaps[a:b].sum() >= .8 for a, b in breaks):
        return None
    weights /= weights.sum()
    drive, impact = m.drive[cut], m.impact[cut]
    result = {key: float(np.dot(values[cut], weights)) for key, values in m.columns.items()}
    level = result['rms_db']
    edge = max(1, min(len(times)//2, len(times)//4+1))
    rise = .56*np.clip(float(np.mean(rms[-edge:])-np.mean(rms[:edge]))/10, -1, 1)
    rise += .44*np.clip(float(np.mean(drive[-edge:])-np.mean(drive[:edge]))/.32, -1, 1)
    force = .65*drive+.35*impact
    push = np.median(force[-edge:])-np.median(force[:max(1, len(times)*3//5)])
    result.update(drive=float(np.dot(drive, weights)), impact=float(np.dot(impact, weights)),
                  heavy_share=float(np.dot(impact > .64, weights)), coverage=coverage,
                  dynamic_std_db=float(np.sqrt(np.dot((rms-level)**2, weights))),
                  rise=float(rise), late_push=float(push), entry_peak_db=float(max(0., rms[0]-level)),
                  attack_coverage=float(np.dot(m.columns['attack_rate'][cut] > 0, weights)),
                  speech_risk=float(np.dot(m.columns['speech_band'][cut]*(.70+.30*impact), weights)))
    return result


class ExcerptBatchTests(unittest.TestCase):
    def test_rms_motion_and_bass_floor_keep_exact_short_last_window(self):
        random = np.random.default_rng(517)
        rate = features.RATE
        hop = features.PULSE_HOP / rate
        origin = features.PULSE_FRAME / (2 * rate)
        for tail in (0, rate//4-1, rate//4, rate//2-1):
            data = random.normal(0., .1, rate*64+tail).astype(np.float32)
            count = 1 + (len(data)-features.PULSE_FRAME)//features.PULSE_HOP
            frames = random.random((count, 9), dtype=np.float32)
            attacks = random.random((count, 3), dtype=np.float32)
            rows = features._window_measurements(data, frames, attacks)
            levels = list(features._window_levels(data))
            starts = range(0, len(data)-rate//4+1, rate//2)
            self.assertEqual(len(rows), len(starts))
            self.assertEqual(len(levels), len(starts))
            for first, row, level in zip(starts, rows, levels):
                samples = data[first:first+rate//2]
                start, duration = first/rate, len(samples)/rate
                self.assertEqual((row['at'], row['duration']), (start, duration))
                energy = float(np.sqrt(np.mean(samples**2)))
                env = np.sqrt(np.mean(samples[:len(samples)//160*160].reshape(-1, 160)**2, axis=1))
                motion = float(np.mean(np.abs(np.diff(env)))/(env.mean()+1e-8))
                self.assertEqual(level, (energy, motion))
                lo = max(0, int(np.ceil((start-origin)/hop)))
                hi = min(len(frames), int(np.ceil((start+duration-origin)/hop)))
                bass = frames[lo:hi, 4]/(frames[lo:hi, 5]+1e-14)
                self.assertEqual(row['bass_floor'], round(float(np.quantile(bass, .25)), 5))

    def test_unrounded_features_silence_edges_duplicate_offsets_and_remainder(self):
        data = profile()
        for i in (1, 7, 8, 28, 51, 90, 138):
            data['windows'][i]['rms_db'] = -110.
        m = music.ExcerptMeasurements(data)
        self.assertEqual(m.measure_many([], 6.), [])
        for length in (.25, .5, .97, 2.5, 5.32, 14.21, 31., 60.012):
            starts = [0., .5, 0., 4., 4.125, 2.01, data['analyzed_seconds']-length, 70.]
            starts.extend(np.arange(.47, 29., .34).tolist())
            with self.subTest(length=length):
                expected = [reference(m, start, length) for start in starts]
                self.assertEqual(m.measure_many(starts, length), expected)
                self.assertEqual(m.measure(starts[4], length), expected[4])
                with patch.object(np, 'vecdot', None, create=True):
                    self.assertEqual(m.measure_many(starts, length), expected)

    def test_long_window_batches_keep_input_order(self):
        m = music.ExcerptMeasurements(profile(1800))
        starts = np.arange(240, 0, -1).tolist()
        self.assertEqual(m.measure_many(starts, 418.3), [reference(m, t, 418.3) for t in starts])

    def test_batched_phase_costs_match_individual_interpolation(self):
        m = music.ExcerptMeasurements(profile(500))
        starts = [1.15, 0., 0., 16.002, 181.31]
        bounds = np.array([[0., 1.3], [1.3, 14.11], [14.11, 26.024]])
        changes = np.array([.11, -.043])
        actual = m.outline(starts, bounds)
        for i, start in enumerate(starts):
            edges = start+bounds.ravel()
            old = np.column_stack([
                np.diff(np.interp(edges, m.edges, area).reshape(-1, 2), axis=1).ravel()/(bounds[:, 1]-bounds[:, 0])
                for area in (m.drive_area, m.impact_area)])
            np.testing.assert_array_equal(actual[i], old)
            np.testing.assert_array_equal(m.outline(start, bounds), old)
            self.assertEqual(music._shape_cost(actual, changes)[i], music._shape_cost(old, changes))

    def test_exact_outputs_for_setup_action_and_reprise(self):
        data = profile()
        section = dict(kind='argument', intensity=3, dialogue_density=.7, render_start=10,
                       opening_pickup=dict(basis='spoken_setup', frame=90),
                       section_shape=[dict(kind='neutral', intensity=1, start_offset_frame=0, end_offset_frame=80),
                                      dict(kind='argument', intensity=3, start_offset_frame=80, end_offset_frame=272)])
        action = dict(kind='action', intensity=4, dialogue_density=.08,
                      activity_phrase=dict(activity='combat', entry_frame=18, confirmed_frame=48,
                                           release_frame=128, stop_frame=248))
        def scalar(m, starts, length):
            return [reference(m, float(start), length) for start in starts]
        with patch.object(music, 'analyze', return_value=data):
            for context, used in ((section, ()), (action, ()), (section, ((0., 1.542), (16., 65.)))):
                with self.subTest(context=context['kind'], used=used):
                    def search():
                        return music._match_excerpt({}, Path('source.wav'), 10.88, context, None, used=used)
                    with patch.object(music.ExcerptMeasurements, 'measure_many', scalar):
                        expected = search()
                    self.assertGreater(expected['candidate_windows'], 0)
                    self.assertEqual(search(), expected)

    def test_metadata_cache_separates_description_mood_and_intensity(self):
        text = '轻松 日常 温馨'
        self.assertNotEqual(music.metadata_fit(text, 'light', intensity=1),
                            music.metadata_fit(text, 'light', intensity=1.))
        history = '历史分类提示：温馨·浪漫 Untitled'
        self.assertGreater(music.metadata_fit(history, 'warmth'), music.metadata_fit('Untitled', 'warmth'))
        self.assertEqual(music.metadata_fit(history, 'warmth'),
                         music.metadata_fit(history.replace('：', ':'), 'warmth'))
        self.assertNotEqual(music.metadata_fit('行动追逐', 'action'), music.metadata_fit('行动追逐', 'warmth'))
        self.assertEqual(music.metadata_fit([], 'warmth'), music.metadata_fit('', 'warmth'))

    def test_saved_match_invalidates_on_changed_input_and_file_version(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, decoder = root / 'source.wav', root / 'decoder'
            path.write_bytes(b'first')
            decoder.write_bytes(b'decoder')
            job = dict(ffmpeg=str(decoder), evidence_cache=str(root / 'cache' / 'source-v1'))
            section = dict(kind='neutral', intensity=1, dialogue_density=.2)
            with patch.object(music, 'analyze', return_value=profile()) as analyze:
                def match(title='Untitled'):
                    return music.match_excerpt(job, path, 8.3, section, root, description=title)
                self.assertEqual(match(), match())
                self.assertEqual(analyze.call_count, 1)
                section['dialogue_density'] = .6
                match()
                match('Another')
                self.assertEqual(analyze.call_count, 3)
                path.write_bytes(b'changed input size')
                match('Another')
                decoder.write_bytes(b'changed decoder size')
                match('Another')
                self.assertEqual(analyze.call_count, 5)


if __name__ == '__main__':
    unittest.main()
