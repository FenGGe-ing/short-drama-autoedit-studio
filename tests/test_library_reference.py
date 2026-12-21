"""Targeted tests for the packaged virtual-library reference contract."""
from __future__ import annotations

import gzip
from contextlib import closing
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from engine import library_reference as reference

spec = importlib.util.spec_from_file_location(
    "build_library_reference", PROJECT / "benchmarks" / "build_library_reference.py"
)
builder = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(builder)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("LIBRARY_REFERENCE_TEST_TMP"))
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / "input.sqlite"
        with closing(sqlite3.connect(self.db)) as con, con:
            con.executescript("""
                CREATE TABLE assets (sha256 TEXT, kind TEXT, category TEXT,
                    duration_sec REAL, available INTEGER, playable INTEGER,
                    filename TEXT, rel_path TEXT, moods TEXT);
                CREATE TABLE equivalent_audio (source_sha TEXT, keep_sha TEXT);
            """)
            # Same filename is deliberately attached to different audio hashes.
            con.executemany("INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?)", [
                ("a"*64, "bgm", "温情·浪漫", 12.5, 1, 1, "same.wav", "private/alice.wav", "秘密情绪"),
                ("b"*64, "sfx", "C:\\Users\\Private\\secret", None, 1, 1, "same.wav", "private/bob.wav", "秘密情绪"),
                ("d"*64, "sfx", "综合音效", 2.0, 0, 1, "offline.wav", "private/offline.wav", ""),
            ])
            con.executemany("INSERT INTO equivalent_audio VALUES (?,?)", [
                ("c"*64, "a"*64),
                ("e"*64, "d"*64),
            ])
        self.output = self.root / "reference.gz"

    def test_generation_is_deterministic_private_and_hash_based(self):
        stats = builder.build(self.db, self.output)
        first = self.output.read_bytes()
        second = self.root / "again.gz"
        stats_again = builder.build(self.db, second)
        self.assertEqual(first, second.read_bytes())
        self.assertEqual(stats, stats_again)
        self.assertEqual((stats["canonical_count"], stats["historical_aliases"],
                          stats["skipped_unavailable_aliases"], stats["total_keys"]), (2, 1, 1, 3))
        self.assertEqual(stats["fallback_categories"], 1)
        raw = gzip.decompress(first).decode("utf-8")
        for private in ("same.wav", "alice", "bob", "private", "Private", "secret", "秘密情绪"):
            self.assertNotIn(private, raw)
        payload = json.loads(raw)
        self.assertEqual(payload["records"]["c"*64]["canonical_sha256"], "a"*64)
        self.assertEqual(payload["records"]["b"*64]["category"], "历史分类提示：其他音效")
        self.assertNotEqual(payload["records"]["a"*64]["canonical_sha256"],
                            payload["records"]["b"*64]["canonical_sha256"])
        with patch.object(reference, "REFERENCE_PATH", self.output):
            data = reference.load_reference()
        self.assertEqual(data, payload["records"])
        self.assertEqual(set(data["a"*64]), {"canonical_sha256", "kind", "category", "duration_s"})

    def test_conflicting_alias_never_overwrites_existing_output(self):
        self.output.write_bytes(b"previous-good-reference")
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute("INSERT INTO equivalent_audio VALUES (?,?)", ("b"*64, "a"*64))
        with self.assertRaisesRegex(ValueError, "conflicting historical alias"):
            builder.build(self.db, self.output)
        self.assertEqual(self.output.read_bytes(), b"previous-good-reference")

    def test_missing_corrupt_and_unlinked_alias_are_safe(self):
        with patch.object(reference, "REFERENCE_PATH", self.output):
            self.assertEqual(reference.load_reference(), {})
            self.output.write_bytes(b"not-gzip")
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                self.assertEqual(reference.load_reference(), {})
                self.assertTrue(seen)
            self.output.write_bytes(gzip.compress(("[" * 2000 + "]" * 2000).encode("utf-8")))
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                self.assertEqual(reference.load_reference(), {})
                self.assertTrue(seen)
            payload = {"schema_version": 1, "records": {
                "c"*64: {"canonical_sha256": "a"*64, "kind": "music",
                          "category": "历史分类提示：综合音乐", "duration_s": 1.0}}}
            self.output.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8")))
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                self.assertEqual(reference.load_reference(), {})
                self.assertTrue(seen)

    def test_two_supported_import_paths(self):
        sys.path.insert(0, str(PROJECT / "engine"))
        self.addCleanup(sys.path.remove, str(PROJECT / "engine"))
        standalone = importlib.import_module("library_reference")
        self.assertTrue(callable(standalone.load_reference))
        self.assertTrue(callable(reference.load_reference))
        self.assertEqual(standalone.REFERENCE_PATH, reference.REFERENCE_PATH)


if __name__ == "__main__":
    unittest.main()
