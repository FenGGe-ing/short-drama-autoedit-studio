"""Isolated virtual library lifecycle, failure, provenance and desktop integration."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / "engine")]
from engine import virtual_library as lib, virtual_library_index as index, virtual_library_store as store


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decoded(path, **_):
    data = path.read_bytes()
    if data == b"corrupt":
        raise ValueError("坏音频")
    return dict(duration_s=1.5, channels=1, sample_rate=16000, channel_layout="mono",
                pcm_sha256_algorithm=index.PCM_ALGORITHM, pcm_sha256=digest(data.split(b"|")[0]),
                kind_hint="unknown", fingerprint="0" * 16)


def settled(backend):
    deadline = time.monotonic() + 8
    while (state := backend.request("status")["state"])["busy"]:
        if time.monotonic() > deadline:
            raise TimeoutError(state)
        time.sleep(.01)
    return state


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.app = self.root / "machine"
        self.app.mkdir()
        self.audio = self.root / "录音"
        self.audio.mkdir()
        self.lib = self.machine()
        self.reference = self.enterContext(patch.object(index, "_reference", return_value={}))
        self.decode = self.enterContext(patch.object(index, "analyze_audio", side_effect=decoded))

    def machine(self, name=None):
        root = self.root / name if name else self.app
        root.mkdir(exist_ok=True)
        instance = lib.VirtualLibrary(root)
        self.addCleanup(instance.close)
        return instance

    def put(self, name, data):
        path = self.audio / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def add(self, path=None, role="auto", backend=None):
        backend = backend or self.lib
        result = backend.request("add", {"role": role}, selected_path=path or self.audio)
        self.assertTrue(result["ok"] and result["state"]["busy"], result)
        state = settled(backend)
        self.assertNotEqual(state["phase"], "error", state)
        return state

    def scan(self, full=False):
        self.assertTrue(self.lib.request("scan", {"full": full})["ok"])
        return settled(self.lib)

    def test_unconfigured_idle_disabled_and_empty(self):
        self.lib.start_maintenance()
        self.assertFalse(self.lib.request("status")["state"]["enabled"])
        self.assertIsNone(lib.get_candidates(self.app, "music"))
        self.assertFalse((self.app / "数据").exists())
        self.assertEqual(self.add()["phase"], "empty")
        self.assertEqual(lib.get_candidates(self.app, "music"), [])
        self.assertTrue(self.lib.request("enable", {"enabled": False})["ok"])
        self.lib.start_maintenance()
        self.assertIsNone(lib.get_candidates(self.app, "sfx"))
        self.assertFalse(self.lib.request("scan")["ok"])
        self.assertFalse(self.lib.request("cancel")["ok"])

    def test_untrusted_payload_and_unknown_path_cannot_read_or_create_files(self):
        unknown = str(self.root / "private.json")
        for name, args in (("add", {"role":"auto", "path":unknown}), ("import", {"path":unknown}),
                           ("export", {"path":unknown}), ("scan", {"full":"false"}), ("enable", {"enabled":1}),
                           ("review", {"limit":9999}), ("remove", {"path":unknown}),
                           ("classify", {"path":unknown, "kind":"music"})):
            self.assertFalse(self.lib.request(name, args)["ok"], name)
        self.assertTrue(self.lib.request("import")["cancelled"])
        self.assertFalse((self.app/"数据").exists())
        self.put("未分类.wav", b"sample")
        self.add()
        with patch.object(lib.scan, "file_stamp", side_effect=AssertionError("untrusted path opened")):
            self.assertFalse(self.lib.request("remove", {"path":unknown})["ok"])
            self.assertFalse(self.lib.request("classify", {"path":unknown, "kind":"music"})["ok"])
        self.assertFalse(Path(unknown).exists())

    def test_nested_roots_and_manual_resolution_do_not_mutate_audio(self):
        song = self.put("音乐/clip.wav", b"abc")
        copy = self.put("音效/clip.wav", b"abc")
        other = self.put("孤独/only.wav", b"def")
        self.put("坏.wav", b"corrupt")
        state = self.add()
        self.assertEqual((state["counts"]["failed"], state["counts"]["duplicates"]), (1, 1))
        self.assertEqual(state["counts"]["pending"], 2)
        page = self.lib.request("review", {"offset": 1, "limit": 1})
        self.assertEqual((page["total"],len(page["items"])),(2,1))
        self.assertEqual(self.add(song.parent, "music")["counts"]["duplicates"], 1)
        self.assertEqual(len(lib.get_candidates(self.app, "music")), 1)
        self.lib.request("classify", {"path":str(copy),"kind":"sfx"})
        result = self.lib.request("classify", {"path":str(other),"kind":"ignore"})
        self.assertEqual(result["state"]["counts"]["total"], 1)
        self.assertEqual(self.lib.request("review")["total"], 0)
        self.assertEqual(len(lib.get_candidates(self.app, "sfx")), 1)
        self.assertTrue(self.lib.request("remove", {"path":str(song.parent)})["ok"])
        self.assertTrue(self.lib.request("remove", {"path":str(self.audio)})["ok"])
        self.assertEqual(lib.get_candidates(self.app, "sfx"), [])
        self.assertEqual([p.read_bytes() for p in (song,copy,other)], [b"abc",b"abc",b"def"])

    def test_offline_folder_and_verified_fallback_despite_restored_mtime(self):
        first = self.put("a.wav", b"clip1")
        spare = self.put("b.wav", b"clip1")
        self.add(role="sfx")
        old = first.stat()
        first.write_bytes(b"clip2")
        os.utime(first, ns=(old.st_atime_ns, old.st_mtime_ns))
        [entry] = lib.get_candidates(self.app, "sfx")
        self.assertEqual((entry["path"], entry["sha256"]), (str(spare),digest(b"clip1")))
        self.assertEqual(self.scan()["counts"]["sfx"], 2)
        offline = self.audio.rename(self.root / "offline")
        self.assertEqual(lib.get_candidates(self.app,"sfx"), [])
        state = self.scan()
        self.assertFalse(state["roots"][0]["online"])
        self.assertEqual(state["counts"]["missing"], 2)
        offline.rename(self.audio)
        self.assertEqual(self.scan()["counts"]["sfx"], 2)

    def test_warm_scan_does_not_rehash_decode_or_republish_and_full_rechecks_bytes(self):
        one = self.put("one.wav", b"music")
        self.put("two.wav", b"sfx")
        self.add(role="music")
        self.decode.reset_mock()
        with patch.object(lib.scan, "hash_file", wraps=lib.scan.hash_file) as hashing:
            with patch.object(store, "publish", side_effect=AssertionError("unchanged inventory rebuilt")):
                self.lib.start_maintenance()
                self.assertEqual(settled(self.lib)["phase"], "done")
            hashing.assert_not_called()
            self.scan(full=True)
            self.assertEqual(hashing.call_count, 2)
            self.decode.assert_not_called()
            one.rename(one.with_name("renamed.wav"))
            self.assertEqual(self.scan()["counts"]["missing"], 1)
            self.decode.assert_not_called()
            self.assertEqual(hashing.call_count, 3)

    def test_historical_aliases_use_actual_local_hash(self):
        a, b = self.put("a.wav", b"prior"), self.put("b.wav", b"present")
        sha = digest(b"present")
        self.reference.return_value = {
            digest(data):dict(canonical_sha256=sha, category="转场", kind="sfx", duration_s=1)
            for data in (b"prior", b"present")}
        state = self.add()
        self.assertEqual((state["counts"]["matched"],state["counts"]["duplicates"]), (1,1))
        self.decode.assert_not_called()
        [entry] = lib.get_candidates(self.app, "sfx")
        self.assertEqual((entry["sha256"],entry["canonical_sha256"]), (digest(a.read_bytes()),sha))
        a.unlink()
        self.assertEqual(lib.get_candidates(self.app,"sfx")[0]["path"], str(b))
        self.assertEqual(self.lib.request("classify",{"path":str(b),"kind":"ignore"})["state"]["counts"]["matched"],0)

    def test_pcm_equivalence_requires_same_format_and_does_not_use_sketch(self):
        for name in ("one","tagged","stereo","rate","layout","shorter"):
            self.put(name+".wav", (("cut" if name == "shorter" else "full")+"|"+name).encode())
        def measure(path, **kwargs):
            changes = {"stereo": {"channels":2}, "rate":{"sample_rate":48000}, "layout":{"channel_layout":"other"}}
            return decoded(path,**kwargs) | changes.get(path.stem,{})
        self.decode.side_effect = measure
        self.assertEqual(self.add(role="music")["counts"]["duplicates"],1)
        self.assertEqual(len(lib.get_candidates(self.app, "music")),5)

    def test_reference_and_new_wrapper_require_local_pcm_and_are_not_redecoded(self):
        known = self.put("known.wav", b"clip|catalogue")
        different = self.put("unrelated.wav", b"other|catalogue")
        remote = self.put("long.wav", b"long|catalogue")
        for item, duration in ((known, 1.5), (different, 1.5), (remote, 45)):
            sha = digest(item.read_bytes())
            self.reference.return_value[sha] = dict(canonical_sha256=sha, category="转场",
                                                     kind="sfx", duration_s=duration)
        self.put("new.wav", b"clip|local")
        self.put("other.wav", b"another|same-duration")
        state = self.add(role="sfx")
        self.assertEqual((state["counts"]["sfx"],state["counts"]["duplicates"]),(4,1))
        self.assertEqual({c.args[0].name for c in self.decode.call_args_list},
                         {"known.wav","unrelated.wav","new.wav","other.wav"})
        self.decode.reset_mock()
        self.assertEqual(self.scan()["counts"],state["counts"])
        self.decode.assert_not_called()

    def test_imported_pcm_cannot_merge_local_files_or_supply_a_path(self):
        a, b = self.put("a.wav", b"one"), self.put("b.wav", b"two")
        self.add(role="music")
        exchange = self.root / "hints.json"
        self.assertTrue(self.lib.request("export", selected_path=exchange)["ok"])
        doc = json.loads(exchange.read_text("utf-8"))
        for row in doc["records"]:
            row["analysis"]["pcm_sha256"] = "a"*64
        exchange.write_text(json.dumps(doc), encoding="utf-8")
        self.assertTrue(self.lib.request("import",selected_path=exchange)["ok"])
        self.assertEqual({x["path"] for x in lib.get_candidates(self.app, "music")}, {str(a),str(b)})

    def test_stop_keeps_old_candidates_and_resumes_completed_hashes(self):
        self.put("0.wav",b"old")
        self.add(role="sfx")
        self.put("1.wav",b"new")
        self.put("2.wav",b"wait")
        ready = threading.Event()
        def blocked(path, **kwargs):
            if path.stem == "2":
                ready.set()
                deadline = time.monotonic()+3
                while not kwargs["cancel"]() and time.monotonic() < deadline:
                    time.sleep(.01)
                raise InterruptedError()
            return decoded(path)
        self.decode.side_effect = blocked
        self.assertTrue(self.lib.request("scan")["ok"])
        self.assertTrue(ready.wait(3))
        self.assertFalse(self.lib.request("remove",{"path":str(self.audio)})["ok"])
        self.assertEqual(len(lib.get_candidates(self.app, "sfx")),1)
        self.assertTrue(self.lib.request("cancel")["ok"])
        self.assertEqual(settled(self.lib)["phase"],"cancelled")
        self.assertEqual(len(lib.get_candidates(self.app, "sfx")),1)
        self.lib.close()
        self.decode.side_effect = decoded
        restarted = self.machine()
        with patch.object(lib.scan,"hash_file",wraps=lib.scan.hash_file) as hashing:
            restarted.start_maintenance()
            self.assertEqual(settled(restarted)["counts"]["sfx"],3)
            self.assertEqual([item.args[0].name for item in hashing.call_args_list],["2.wav"])

    def test_failed_publish_and_write_contention_leave_original_view(self):
        self.put("one.wav",b"kept")
        self.add(role="music")
        self.put("two.wav",b"new")
        with patch.object(store,"publish",side_effect=sqlite3.OperationalError("disk full")):
            self.assertEqual(self.scan()["phase"], "error")
        with store.writer(self.app):
            self.assertEqual(len(lib.get_candidates(self.app, "music")),1)
            self.assertFalse(self.lib.request("enable",{"enabled":False})["ok"])
        self.assertEqual(self.scan()["counts"]["music"],2)

    def test_incompatible_database_is_never_replaced(self):
        self.add()
        db = sqlite3.connect(store.index_path(self.app))
        try:
            db.execute("PRAGMA user_version=99")
        finally:
            db.close()
        before = store.index_path(self.app).read_bytes()
        incompatible = self.machine()
        self.assertFalse(incompatible.request("status")["ok"])
        self.assertFalse(incompatible.request("enable",{"enabled":True})["ok"])
        self.assertEqual(store.index_path(self.app).read_bytes(),before)

    def test_export_import_is_local_only_idempotent_and_manual_wins(self):
        a = self.put("私人文件名.wav",b"same")
        self.put("不随包.wav",b"only here")
        self.add()
        self.lib.request("classify",{"path":str(a),"kind":"sfx"})
        transfer = self.root / "exchange.json"
        self.assertTrue(self.lib.request("export",selected_path=transfer)["ok"])
        payload = json.loads(transfer.read_text("utf-8"))
        self.assertNotIn("私人文件名",str(payload))
        self.assertNotIn(str(self.root),str(payload))
        second = self.machine("other")
        self.assertTrue(second.request("import",selected_path=transfer)["ok"])
        self.assertIn("新增 0",second.request("import",selected_path=transfer)["state"]["message"])
        second.request("enable", {"enabled":True})
        self.assertEqual(lib.get_candidates(second.app_dir, "sfx"),[])
        local = self.root/"new"/"renamed.wav"
        local.parent.mkdir()
        shutil.copyfile(a,local)
        self.add(local.parent,backend=second)
        self.assertEqual([x["path"] for x in lib.get_candidates(second.app_dir,"sfx")],[str(local)])
        second.request("classify",{"path":str(local),"kind":"music"})
        self.assertIn("冲突 1",second.request("import",selected_path=transfer)["state"]["message"])
        self.assertEqual(lib.get_candidates(second.app_dir, "sfx"),[])
        self.assertEqual(len(lib.get_candidates(second.app_dir,"music")),1)
        payload["records"][0]["path"] = str(self.app/"untrusted")
        transfer.write_text(json.dumps(payload),encoding="utf-8")
        self.assertFalse(second.request("import",selected_path=transfer)["ok"])
        self.assertFalse((self.app/"untrusted").exists())


class PortableIntegration(unittest.TestCase):
    def test_real_desktop_core_and_audio_with_stub_window(self):
        runtime = Path(os.environ.get("VIRTUAL_LIBRARY_TEST_RUNTIME", APP/"runtime"))
        if not all((runtime / (exe+".exe")).is_file() for exe in ("ffmpeg","ffprobe")):
            self.skipTest("Set VIRTUAL_LIBRARY_TEST_RUNTIME to the portable runtime directory.")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root/"音效"
        folder.mkdir()
        wav = folder/"one.wav"
        with wave.open(str(wav), "wb") as w:
            w.setparams((1,2,16000,0,"NONE","NONE"))
            w.writeframes(struct.pack("<hhhh",0,5000,0,-5000)*1500)
        original = wav.read_bytes()
        tagged = original + b"JUNK\x04\0\0\0abcd"
        (folder/"two.wav").write_bytes(tagged[:4]+struct.pack("<I",len(tagged)-8)+tagged[8:])
        (folder/"broken.wav").write_bytes(b"invalid")
        spec = importlib.util.spec_from_file_location("vl_integrated_host", APP/"界面.py")
        ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ui)
        self.enterContext(patch.object(ui,"APP_DIR",root))
        self.enterContext(patch.object(ui,"SETTINGS_PATH",root/"prefs.json"))
        self.enterContext(patch.object(ui,"default_installation",return_value=""))
        self.enterContext(patch.object(ui,"default_resolve_home",return_value=""))
        self.enterContext(patch.dict(sys.modules,{"webview":SimpleNamespace(FileDialog=SimpleNamespace(FOLDER=1))}))
        window = Mock(native=SimpleNamespace(InvokeRequired=False))
        window.create_file_dialog.return_value = (str(folder),)
        api = ui.DesktopApi()
        self.addCleanup(api._library_bridge.close)
        api.attach_window(window)
        self.enterContext(patch.object(api._library_bridge,"_runtime_dir",return_value=runtime))
        self.assertFalse(api.virtual_library_request("status")["state"]["enabled"])
        self.assertTrue(api.virtual_library_request("add",{"role":"auto"})["ok"])
        result = settled(api._library_bridge._backend)
        self.assertEqual((result["counts"]["sfx"],result["counts"]["duplicates"],result["counts"]["failed"]),(1,1,1),result)
        self.assertEqual(wav.read_bytes(),original)
        import virtual_library as flat
        self.assertEqual(flat.get_candidates(root,"sfx"),lib.get_candidates(root,"sfx"))
        self.assertEqual(api.virtual_library_request("status")["state"]["counts"],result["counts"])


if __name__ == "__main__":
    unittest.main()
