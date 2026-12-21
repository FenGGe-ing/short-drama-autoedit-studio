"""Offline tests for the host's local virtual-library exchange codec."""
from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import virtual_library_exchange as exchange


WORK = Path(__file__).resolve().parents[1] / ".validation/virtual-library/exchange"


def sample():
    return {
        "sha256": "a" * 64, "kind": "music", "source": "manual",
        "analysis": {
            "duration_s": 1.5, "sample_rate": 16000, "channels": 1, "channel_layout": "mono",
            "kind_hint": "unknown", "pcm_sha256": "b" * 64,
            "pcm_sha256_algorithm": "sha256-pcm-f64le-rate-channels-v1",
            "fingerprint": "ab" * 8, "fingerprint_algorithm": "sampled-energy-zcr-projection-64-v1",
            "features": {
                "algorithm": "sampled-pcm-level-zcr-v1", "sampled_frames": 6000, "sampled_rate_hz": 4000.0,
                "window_s": 1.0, "window_count": 2, "rms_dbfs": -18.2, "sampled_peak_dbfs": -0.5,
                "silence_ratio": 0.2, "dynamic_range_db": 3, "sampled_channel0_zero_crossing_rate": 0.1,
            },
        },
    }


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "可交换的索引.json"

    def invalid(self, records, **overrides):
        doc = {"format": exchange.FORMAT, "version": 1, "records": records, **overrides}
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(ValueError):
            exchange.import_data(self.path)

    def test_acoustic_and_reference_roundtrip_without_mutation(self):
        rows = [sample(), dict(sha256="d" * 64, source="reference", kind="sfx", analysis={})]
        original = deepcopy(rows)
        self.assertEqual(exchange.export_data(self.path, iter(rows)), 2)
        self.assertEqual(exchange.import_data(self.path), original)
        self.assertEqual(rows, original)
        self.assertEqual(exchange.export_data(self.path, rows[:1], overwrite=True), 1)
        self.assertEqual(exchange.import_data(self.path), rows[:1])

    def test_extra_fields_not_exported_and_external_aliases_not_imported(self):
        row = sample()
        private = "C:/private/user/secret.wav"
        row["analysis"].update(path=private, category=private, channel_layout=private, canonical_sha256="e"*64)
        row["analysis"]["features"]["name"] = private
        exchange.export_data(self.path, [row])
        safe = sample()
        del safe["analysis"]["channel_layout"]
        self.assertEqual(exchange.import_data(self.path), [safe])
        self.assertNotIn("private", self.path.read_text("utf-8"))
        self.invalid([row])
        for key in ("path", "filename", "canonical_sha256", "user", "category", "audio"):
            self.invalid([dict(sample(), **{key: private})])
        self.invalid([sample()], path=private)

    def test_envelope_types_duplicate_keys_and_duplicate_hashes(self):
        for version in (True, 1.0, "1", 2):
            self.invalid([sample()], version=version)
        self.invalid([sample()], format="other")
        self.invalid([])
        self.invalid([sample(), dict(sample(), kind="ignore")])
        self.invalid([{}, sample()])
        self.invalid([sample()] * 2)
        self.invalid([None])
        for raw in (b'{"format":"xiaozhi.virtual-library","version":1,"version":1,"records":[]}',
                    b"[[[[[]]]]]", b"\xff[]", b"[" + b"{" * 1100):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                exchange.import_data(self.path)
        self.path.unlink()
        exchange.export_data(self.path, [sample()])
        self.path.write_bytes(self.path.read_bytes().replace(b'"channels":1', b'"channels":2,"channels":1'))
        with self.assertRaisesRegex(ValueError, "重复"):
            exchange.import_data(self.path)

    def test_typed_bounded_analysis_and_no_text_channels(self):
        for key, value in (("kind", []), ("source", "D:/user"), ("sha256", "A"*64), ("sha256", "0"*63)):
            self.invalid([dict(sample(), **{key: value})])
        for key, value in (("channel_layout", "D:/sound"), ("sample_rate", True), ("channels", 0),
                           ("duration_s", float("inf")), ("duration_s", float("nan")), ("sample_rate", 768001),
                           ("fingerprint", "a.wav"), ("pcm_sha256", "/wrong"), ("pcm_sha256_algorithm", "legacy"),
                           ("kind_hint", "ignore"), ("fingerprint_algorithm", "unrecognised"), ("features", [])):
            row = sample()
            row["analysis"][key] = value
            self.invalid([row])
        for key, value in (("silence_ratio", 1.1), ("sampled_frames", False), ("rms_dbfs", "name"),
                           ("audio", "share"), ("algorithm", "D:/file"), ("dynamic_range_db", -3)):
            row = sample()
            row["analysis"]["features"][key] = value
            self.invalid([row])

    def test_limits_apply_on_both_sides_and_leave_no_partial_output(self):
        for setting, bound in (("MAX_RECORDS", 1), ("MAX_BYTES", 32)):
            rows = [sample(), dict(sample(), sha256="e"*64)]
            with patch.object(exchange, setting, bound):
                with self.assertRaises(ValueError):
                    exchange.export_data(self.path, rows)
                self.assertEqual(list(self.path.parent.iterdir()), [])
                self.invalid(rows)
                self.path.unlink()
        for rows in ([], [sample()] * 2):
            with self.assertRaises(ValueError):
                exchange.export_data(self.path, rows)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_unconfirmed_overwrite_and_unrelated_json_remain_intact(self):
        exchange.export_data(self.path, [sample()])
        previous = self.path.read_bytes()
        for flag in (False, 1, "true"):
            with self.assertRaises(ValueError):
                exchange.export_data(self.path, [sample()], overwrite=flag)
            self.assertEqual(self.path.read_bytes(), previous)
        self.path.write_bytes(b'{"settings":true}')
        with self.assertRaises(ValueError):
            exchange.export_data(self.path, [sample()], overwrite=True)
        self.assertEqual(self.path.read_bytes(), b'{"settings":true}')

    def test_cancel_write_failure_and_concurrent_change(self):
        def cancel():
            yield sample()
            raise InterruptedError()

        exchange.export_data(self.path, [sample()])
        previous = self.path.read_bytes()
        with self.assertRaises(InterruptedError):
            exchange.export_data(self.path, cancel(), overwrite=True)
        with patch.object(os, "replace", side_effect=PermissionError()), self.assertRaises(PermissionError):
            exchange.export_data(self.path, [sample()], overwrite=True)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

        def changed():
            self.path.write_bytes(b'{"other":1}')
            yield sample()

        for exists in (True, False):
            if not exists:
                self.path.unlink()
            with self.assertRaises(ValueError):
                exchange.export_data(self.path, changed(), overwrite=True)
            self.assertEqual(self.path.read_bytes(), b'{"other":1}')
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_only_absolute_plain_local_json(self):
        for path in (Path("relative.json"), self.path.with_suffix(".wav"), self.path.with_name("song:stream.json"),
                     self.path.parent / ".." / "elsewhere.json", Path("//server/share/remote.json")):
            with self.subTest(path=path), self.assertRaises((OSError, ValueError)):
                exchange.export_data(path, [sample()])
        exchange.export_data(self.path, [sample()])
        duplicate = self.path.with_name("duplicate.json")
        os.link(self.path, duplicate)
        with self.assertRaises(ValueError):
            exchange.import_data(duplicate)
        with self.assertRaises(ValueError):
            exchange.export_data(duplicate, [sample()], overwrite=True)
        duplicate.unlink()
        fake = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        with patch.object(Path, "lstat", return_value=fake), self.assertRaises(ValueError):
            exchange.import_data(self.path)


if __name__ == "__main__":
    unittest.main()
