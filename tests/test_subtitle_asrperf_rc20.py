"""Offline subtitle replay and decode regressions. No Resolve connection or model loading."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("需要便携版 ASR Python 的 NumPy。")

_product = Path(__file__).resolve().parents[1]
_base = _product / "subtitle_kit/app/resolve_kit"


def _package(name, part):
    spec = importlib.util.spec_from_file_location(
        name, _base / part / "__init__.py",
        submodule_search_locations=[str(_base / part)],
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_rc20_asrperf", "")
_package("_rc20_asrperf.core", "core")
_package("_rc20_asrperf.engines", "engines")
from _rc20_asrperf.core import pipeline_subtitles as sub, recognition_cache as cache
from _rc20_asrperf.core.reference_context import ScriptLines
from _rc20_asrperf.engines import asr_verify_tool as audio


def _result(text="今天一起出门吧"):
    return dict(
        asr_text=text + "。",
        asr_tokens=[dict(text=ch, start_sec=.12*(i+1), end_sec=.12*(i+2)) for i, ch in enumerate(text)],
        language="Chinese", aligned_tokens=[],
    )


class _RecognitionFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("asr", "aligner"):
            folder = self.root / name
            folder.mkdir()
            (folder / "config.json").write_bytes(b"{}")
            (folder / "model.safetensors").write_bytes(b"offline")
        self.cfg = sub.AppConfig(qwen_asr_model=str(self.root / "asr"), qwen_aligner_model=str(self.root / "aligner"))
        self.pool = sub.ModelPool(self.cfg)
        self.pool._engine = SimpleNamespace(backend="qwen-asr", resolved_device="cuda:0", cuda_fallback_reason=None)
        self.pool.transcribe = Mock(side_effect=lambda *a, **k: _result())
        self.pool.transcribe_segments = Mock(side_effect=lambda chunks, **kw: [_result() for _ in chunks])
        self.pool.align = Mock(side_effect=lambda pcm, text, language: _result(text)["asr_tokens"])
        self.pool.separate = Mock(side_effect=lambda pcm, sr: pcm.copy())
        self.pcm = np.random.default_rng(7654).normal(0, .09, 38400).astype(np.float32)
        # Quiet margins let the real auditor estimate its noise floor.
        self.pcm[:1600] = self.pcm[16000:28000] = self.pcm[35000:] = 0
        self.cache = cache.RecognitionCache()

    def begin(self, identity="project-timeline-track-source", lines=()):
        return self.cache.begin(self.pool, self.cfg, identity, lines)


class RecognitionTests(_RecognitionFixture):
    def test_raw_only_replay_isolated_from_mutations_and_repeated_probes(self):
        cold = self.begin()
        cold.transcribe(self.pcm)["asr_tokens"].clear()
        cold.transcribe(self.pcm)
        cold.commit()
        self.assertEqual(self.pool.transcribe.call_count, 2)
        self.assertTrue(all(isinstance(v, bytes) for v in self.cache._items.values()))
        self.assertLess(self.cache._bytes, self.pcm.nbytes)
        warm = self.begin()
        self.assertEqual(warm.transcribe(self.pcm), _result())
        warm.transcribe(self.pcm)["asr_tokens"].clear()
        warm.transcribe(self.pcm)
        self.assertEqual((warm.hits, self.pool.transcribe.call_count), (2, 3))
        self.assertEqual(self.begin().transcribe(self.pcm), _result())

    def test_method_language_context_slices_and_alignment_are_distinct(self):
        a, b = np.split(self.pcm, 2)
        first = self.begin()
        first.transcribe_segments([a, b], context="地名")
        first.align(self.pcm, "走吧")
        first.commit()
        again = self.begin()
        self.assertEqual(again.transcribe_segments([a.copy(), b.copy()], context="地名"), [_result(), _result()])
        self.assertEqual(again.align(self.pcm, "走吧"), _result("走吧")["asr_tokens"])
        self.assertEqual(again.hits, 2)
        for chunks, context, lang in [
            ([b, a], "地名", "Chinese"), ([a, b], "人名", "Chinese"),
            ([a, b], "地名", "English"), (list(np.split(self.pcm, 3)), "地名", "Chinese"),
        ]:
            attempt = self.begin()
            attempt.transcribe_segments(chunks, language=lang, context=context)
            attempt.align(self.pcm, "别走")
            self.assertEqual(attempt.hits, 0)
        different = self.begin()
        different.transcribe(self.pcm, context="地名")
        self.assertEqual(different.hits, 0)

    def test_changed_speaker_neighbor_script_or_original_hotwords_invalidates(self):
        lines = ScriptLines(["走吧"], ["甲"], ["小陈"])
        lines.previous = ScriptLines(["快来"], ["乙"])
        lines.following = ScriptLines(["等一下"], ["丙"])
        cold = self.begin(lines=lines)
        cold.transcribe(self.pcm)
        cold.commit()
        for attribute, value in [("speakers", ("乙",)), ("hotwords", ["小张"]),
                                 ("previous", ScriptLines(["回来"])), ("following", ScriptLines(["走开"])),
                                 ("selection", (1, 0))]:
            changed = deepcopy(lines)
            setattr(changed, attribute, value)
            attempt = self.begin(lines=changed)
            attempt.transcribe(self.pcm)
            self.assertEqual(attempt.hits, 0)
        lines[0] = "先走吧"
        changed = self.begin(lines=lines)
        changed.transcribe(self.pcm)
        self.assertEqual(changed.hits, 0)

    def test_model_and_tokenizer_change_never_reuses_loaded_stale_engine(self):
        first = self.begin()
        first.transcribe(self.pcm)
        first.commit()
        self.cfg.asr_device = "cpu"
        self.assertIsNone(self.begin())
        self.cfg.asr_device = "auto"
        (self.pool.aligner_model / "tokenizer.json").write_bytes(b"new")
        self.assertIsNone(self.begin())
        self.pool._engine = None
        changed = self.begin()
        changed.transcribe(self.pcm)
        self.assertEqual(changed.hits, 0)
        self.assertFalse(self.cache._items)
        (self.pool.asr_model / "model.safetensors").unlink()
        self.assertIsNone(self.begin())

    def test_fallback_error_unknown_engine_or_missing_state_disable_cache(self):
        for slot, value in [
            ("_uses_gguf", True), ("_cpu_fallback", "out of memory"), ("_last_error", "failed"),
            ("_busy", "align"), ("_engine", SimpleNamespace(backend="unknown")),
        ]:
            with patch.object(self.pool, slot, value):
                self.assertIsNone(self.begin())
        with patch.object(self.pool._engine, "cuda_fallback_reason", "low VRAM"):
            self.assertIsNone(self.begin())
        self.assertIsNone(self.begin(identity=object()))

    def test_weight_change_between_recognition_and_audit_aborts_publication(self):
        active = self.begin()
        active.transcribe(self.pcm)
        (self.pool.asr_model / "config.json").write_bytes(b'{"revision":2}')
        active.commit()
        self.assertFalse(self.cache._items)

    def test_overlapping_preparations_keep_independent_results(self):
        from concurrent.futures import ThreadPoolExecutor
        barrier = threading.Barrier(2)
        def respond(pcm, language, context):
            barrier.wait(timeout=5)
            return _result(context)
        def work(identity):
            attempt = self.begin(identity)
            attempt.transcribe(self.pcm, context=identity)
            attempt.commit()
        self.pool.transcribe.side_effect = respond
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(work, ["片段甲", "片段乙"]))
        self.pool.transcribe.side_effect = AssertionError("unexpected miss")
        for label in ["片段甲", "片段乙"]:
            self.assertEqual(self.begin(label).transcribe(self.pcm, context=label), _result(label))

    def test_partial_invalid_or_failed_results_are_never_published(self):
        incomplete = [_result(), _result("坏")]
        incomplete[-1]["asr_tokens"] = []
        self.pool.transcribe_segments.side_effect = None
        self.pool.transcribe_segments.return_value = incomplete
        attempt = self.begin()
        self.assertEqual(attempt.transcribe_segments([self.pcm, self.pcm]), incomplete)
        self.pool.transcribe.side_effect = [RuntimeError("cancel"), {}, _result(""), _result("错")]
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            attempt.transcribe(self.pcm)
        attempt.transcribe(self.pcm)
        attempt.transcribe(self.pcm)
        with patch.object(self.pool, "_cpu_fallback", "fallback"):
            attempt.transcribe(self.pcm)
        attempt.commit()
        self.assertFalse(self.cache._items)

    def test_memory_and_record_bounds(self):
        with patch.object(cache, "_MAX_RECORDS", 2):
            for key in range(6):
                attempt = self.begin(identity=key)
                attempt.transcribe(self.pcm)
                attempt.commit()
            self.assertEqual(len(self.cache._items), 2)
            self.assertEqual(self.cache._bytes, sum(map(len, self.cache._items.values())))
            old = self.begin(identity=0)
            old.transcribe(self.pcm)
            self.assertFalse(old.hits)
        with patch.object(cache, "_MAX_BYTES", 20):
            old.commit()
            self.assertFalse(self.cache._items)
            self.assertEqual(self.cache._bytes, 0)
        with patch.object(cache, "_MAX_PASS_BYTES", 20):
            attempt = self.begin()
            attempt.transcribe(self.pcm)
            self.assertFalse(attempt.pending)

    def test_invalid_timestamps_nonnumeric_or_incomplete_aligned_text_do_not_replay(self):
        for update in (dict(end_sec=float("inf")), dict(end_sec=7.0), dict(start_sec=-.02),
                       dict(start_sec="bad"), dict(text="另一字")):
            result = _result()
            result["asr_tokens"][0].update(update)
            self.pool.transcribe.side_effect = [result]
            attempt = self.begin()
            self.assertEqual(attempt.transcribe(self.pcm), result)
            attempt.commit()
            self.assertFalse(self.cache._items)


class WorkspaceTests(_RecognitionFixture):
    def setUp(self):
        super().setUp()
        self.media = self.root / "source.mov"
        self.media.write_bytes(b"0000")
        self.clip = dict(name="clip", start=0, end=60, source_start_time=0, speed=100,
                         file_path=str(self.media), media_pool_id="media")
        self.track = dict(index=1, name="对白", clips=[self.clip])
        self.source = dict(id="timeline", project_id="project", name="第1集", fps=25,
                           start_frame=0, end_frame=60, audio_tracks=[self.track], subtitle_tracks=[])
        self.bridge = Mock()
        self.bridge.inspect_timeline.side_effect = lambda key: deepcopy(self.source)
        self.pipeline = sub.SubtitlePipeline(self.bridge, self.cfg, self.pool)
        self.pipeline.use_workspace_script = True
        self.decode = self.patch(sub.asr, "stitch_timeline_pcm", side_effect=self.mix)
        self.patch(sub, "_ffmpeg_path", return_value="ffmpeg")
        self.audit = self.patch(sub, "_audit", wraps=sub._audit)
        self.progress = Mock()

    def patch(self, target, name, **kwargs):
        change = patch.object(target, name, **kwargs)
        self.addCleanup(change.stop)
        return change.start()

    def mix(self, ffmpeg, packet, start, end):
        return self.pcm.copy(), [dict(track=c["track"], overlap=[start, end]) for c in packet["clips"]], {}

    def prepare(self, **kwargs):
        return self.pipeline.prepare(self.source["id"], self.root, progress=self.progress, **kwargs)

    def test_review_changes_and_idle_unload_do_not_affect_a_fresh_draft(self):
        first = self.prepare()
        values = deepcopy(first["cues"])
        first["cues"][0]["text"] = "改过的草稿"
        paths = ("cache_path", "waveform_path", "audio_path")
        raw = {key: Path(first[key]).read_bytes() for key in paths}
        for key in paths:
            Path(first[key]).write_bytes(b"tampered")
        self.pool._engine = None
        self.pool.transcribe.side_effect = AssertionError("unexpected model load")
        again = self.prepare()
        self.assertEqual(again["cues"], values)
        for key in paths:
            self.assertNotEqual(first[key], again[key])
            self.assertEqual(Path(again[key]).read_bytes(), raw[key])
        self.assertEqual(self.pool.transcribe.call_count, 1)
        self.assertEqual(self.bridge.inspect_timeline.call_count, 2)
        self.assertEqual(self.decode.call_count, 2)
        self.assertEqual(self.audit.call_count, 2)
        self.assertTrue(any("已复用" in x.args[1] for x in self.progress.call_args_list))
        self.assertIsNone(self.pool._engine)

    def test_changes_to_project_tracks_offsets_source_and_pcm_require_inference(self):
        self.prepare()
        for obj, value in [
            (self.source, dict(project_id="other")), (self.source, dict(id="other")),
            (self.track, dict(index=2)), (self.clip, dict(media_pool_id="other")),
            (self.clip, dict(speed=110)), (self.clip, dict(source_start_time=.08)),
            (self.clip, dict(start=1)), (self.clip, dict(end=59)),
        ]:
            with patch.dict(obj, value):
                calls = self.pool.transcribe.call_count
                self.prepare()
                self.assertEqual(self.pool.transcribe.call_count, calls+1, value)
        before = self.pool.transcribe.call_count
        self.pcm[300] += np.float32(.01)  # Different PCM even with unchanged file size and mtime.
        self.prepare()
        self.media.write_bytes(b"changed")
        self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, before+2)

    def test_explicit_selection_hotwords_language_and_profile_do_not_match_old_draft(self):
        self.prepare()
        profile = sub.ProfileConfig()
        profile.subtitle.max_visual_chars = 8
        for kwargs in [
            dict(options={"dialogue_tracks": [1]}), dict(options={"language": "English"}),
            dict(hotwords=["小陈"]), dict(profile=profile),
        ]:
            before = self.pool.transcribe.call_count
            self.prepare(**kwargs)
            self.assertEqual(self.pool.transcribe.call_count, before+1, kwargs)

    def test_manual_caption_changes_even_with_unchanged_time_are_not_reused(self):
        self.source["subtitle_tracks"] = [dict(index=1, clips=[dict(start=44, end=60)])]
        rows = [[44, 60, "保留原稿"]]
        self.patch(sub, "_read_drt_rows", return_value=[rows])
        self.prepare()
        self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, 1)
        rows[0][2] = "手工改稿"
        result = self.prepare()
        self.assertEqual(self.bridge.export_timeline_drt.call_count, 3)
        self.assertEqual(self.pool.transcribe.call_count, 2)
        self.assertEqual(result["cues"][-1]["text"], rows[0][2])
        self.assertEqual(result["cues"][-1]["source"], "manual")

    def test_external_correction_separation_and_missing_identity_always_recompute(self):
        self.prepare()
        self.patch(sub, "request_llm_correction", return_value=None)
        for _ in range(2):
            self.prepare(options=dict(use_llm=True))
            self.prepare(options=dict(vocal_separation=True))
            with patch.dict(self.source, project_id=None):
                self.prepare()
            with patch.dict(self.clip, media_pool_id=""):
                self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, 9)
        self.assertEqual(self.pool.separate.call_count, 2)

    def test_linked_a2_is_decoded_and_reconfirmed_even_if_primary_matches(self):
        primary = ["今天一起出门吧"]
        secondary = dict(file_path=str(self.media), media_id="second", track="A2", start=30,
                         end=60, name="A2", speed=1, src_start_sec=0)
        windows = [dict(start=30, end=60, holes=[[30, 60]], clips=[secondary])]
        self.patch(sub, "_linked_sync_windows", return_value=windows)
        changed = self.pcm[19200:].copy()
        def mix(*args):
            single, used, energy = self.mix(*args)
            return (changed.copy() if used[0]["track"] == "A2" else single), used, energy

        self.decode.side_effect = mix
        self.prepare(script_lines=primary)
        self.prepare(script_lines=primary)
        self.assertEqual(self.pool.transcribe.call_count, 1)
        self.assertEqual(self.pool.transcribe_segments.call_count, 1)
        self.assertEqual(self.decode.call_count, 4)
        changed[7] += .05
        self.prepare(script_lines=primary)
        self.assertEqual(self.pool.transcribe.call_count, 1)
        self.assertEqual(self.pool.transcribe_segments.call_count, 2)
        secondary["src_start_sec"] = .04
        self.prepare(script_lines=primary)
        self.assertEqual(self.pool.transcribe.call_count, 2)
        self.assertEqual(self.pool.transcribe_segments.call_count, 3)

    def test_cancelled_draft_does_not_populate_cache(self):
        self.audit.side_effect = RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.prepare()
        self.assertFalse(self.pipeline._recognition_cache._items)
        self.audit.side_effect = None
        self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, 2)

    def test_audit_errors_force_a_new_run(self):
        self.audit.return_value = {"error_count": 1}
        self.prepare()
        self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, 2)
        self.assertFalse(self.pipeline._recognition_cache._items)

    def test_non_workspace_callers_keep_legacy_behavior(self):
        self.pipeline.use_workspace_script = False
        self.prepare()
        self.prepare()
        self.assertEqual(self.pool.transcribe.call_count, 2)
        self.assertFalse(self.decode.call_args.args[1].get("_parallel_decode"))


class DecodeTests(unittest.TestCase):
    def test_unsupported_paths_long_clips_and_small_cpu_stay_serial(self):
        short = dict(file_path=str(Path(__file__).resolve()), start=0, end=25)
        packet = dict(fps=25, clips=[short] * 10)
        self.assertEqual(audio._decode_workers(packet), 1)
        packet["_parallel_decode"] = True
        with patch.object(audio.os, "cpu_count", return_value=2):
            self.assertEqual(audio._decode_workers(packet), 1)
        for changes in (dict(end=1140), dict(end=600, speed=3), dict(file_path=r"\\server\media\clip.mov")):
            with patch.dict(short, changes):
                self.assertEqual(audio._decode_workers(packet), 1)

    def test_prefetch_stays_bounded_and_mixes_in_original_order(self):
        submitted = []
        def clips():
            for i in range(12):
                submitted.append(i)
                yield i
        ready = threading.Event()
        def decode(i):
            if i == 0:
                self.assertTrue(ready.wait(3))
            if i == 2:
                ready.set()
            return i

        for expected, out in enumerate(audio._ordered_decodes(decode, clips(), 3)):
            self.assertEqual(out, expected)
            self.assertLessEqual(len(submitted), expected+3)

    def test_parallel_resource_failure_falls_back_to_sequential_decode(self):
        clips = [dict(file_path=str(Path(__file__).resolve()), start=0, end=25, name=str(i)) for i in range(3)]
        def decode(*a, **options):
            if options.get("single_thread"):
                raise RuntimeError("unsupported option")
            return np.full(16000, .125, np.float32)
        with patch.object(audio, "_decode_workers", return_value=3), patch.object(audio, "_decode_ffmpeg_s16le", decode):
            mixed, used, _ = audio.stitch_timeline_pcm("test", dict(clips=clips), 0, 25)
        self.assertTrue((mixed == .375).all())
        self.assertEqual([c["name"] for c in used], ["0", "1", "2"])

    def test_portable_ffmpeg_overlaps_seek_and_variable_speed_match_serial_exactly(self):
        ffmpeg = Path(os.environ.get("AUTOEDIT_TEST_RUNTIME", _product / "runtime")) / "ffmpeg.exe"
        if not ffmpeg.is_file():
            self.skipTest("需要便携版 FFmpeg。")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "离线对白样本.wav"
            pcm = np.random.default_rng(1234).uniform(-.9, .9, 16000*5).astype(np.float32)
            audio._save_pcm_wav(pcm, path)
            clips = [dict(file_path=str(path), name=str(i), track=f"A{i+1}", speed=speed,
                          src_start_sec=.08*i, start=i*4, end=36+i*4)
                     for i, speed in enumerate((.4, .75, 1.0, 1.5, 2.5))]
            packet = dict(fps=25, clips=clips)
            before = audio.stitch_timeline_pcm(str(ffmpeg), packet, 3, 50)
            packet["_parallel_decode"] = True
            with patch.object(audio, "_decode_workers", return_value=3), patch.object(
                    audio, "_decode_ffmpeg_s16le", wraps=audio._decode_ffmpeg_s16le) as decoded:
                after = audio.stitch_timeline_pcm(str(ffmpeg), packet, 3, 50)
            self.assertEqual(decoded.call_count, len(clips))
            self.assertTrue(all(call.kwargs["single_thread"] for call in decoded.call_args_list))
            self.assertEqual(before[0].tobytes(), after[0].tobytes())
            self.assertEqual(before[1:], after[1:])


if __name__ == "__main__":
    unittest.main()
