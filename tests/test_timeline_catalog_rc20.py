"""Directory operations must not activate timelines or replace live write checks."""
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from zipfile import ZipFile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from timeline_catalog import TimelineCatalog, _drt_enabled
from subtitle_workspace_worker import WorkspaceActions, _directory
from subtitle_workspace import SubtitleWorkspace


class Timeline:
    def __init__(self, key, name):
        self.key, self.name = key, name
        self.calls = 0
        self.enabled, self.audio, self.rate = True, ["clip"], "25"

    def GetUniqueId(self):
        return self.key

    def GetName(self):
        return self.name

    def GetSetting(self, _):
        return self.rate

    def GetTrackCount(self, track):
        assert track == "audio"
        self.calls += 1
        return 1

    def GetIsTrackEnabled(self, *_):
        return self.enabled

    def GetTrackName(self, *_):
        return "原声"

    def GetItemListInTrack(self, *_):
        return self.audio


class Project:
    def __init__(self):
        self.key = "p"
        self.tls = [Timeline(str(i), f"第{i}集") for i in range(1, 101)]
        self.reads = []
        self.current = self.tls[0]

    def GetUniqueId(self):
        return self.key

    def GetName(self):
        return "测试"

    def GetTimelineCount(self):
        return len(self.tls)

    def GetTimelineByIndex(self, index):
        self.reads.append(index)
        return self.tls[index - 1]

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, *_):
        raise AssertionError("在读取目录时切换时间线")


class DirectoryTests(unittest.TestCase):
    def setUp(self):
        self.p = Project()
        self.c = TimelineCatalog(lambda n: int(n[1:-1]) if n.startswith("第") else None)
        self.kit = Mock()
        self.kit.bridge.project_scope.side_effect = lambda *a: nullcontext((None, self.p, None))
        self.kit.bridge.current_project_id.side_effect = self.p.GetUniqueId
        self.kit._gate, self.kit._active = threading.RLock(), {}
        self.kit.list_presets.return_value = {"presets": ["常规"]}
        self.kit.list_timelines.side_effect = AssertionError("不应调用旧版深度扫描")
        self.w = WorkspaceActions(self.kit, nullcontext, None, self.c)
        self.request = {"project_id": "p", "timelines": ["70", "5"],
                        "timeline_names": {"70": "第70集", "5": "第5集"}}

    def start(self):
        initial = self.w.execute("score_context", {})
        self.request["catalog_revision"] = initial["catalog_revision"]
        return initial

    def test_both_directions_and_script_use_one_list(self):
        initial = self.start()
        self.assertNotIn("presets", initial)
        self.assertEqual(self.p.reads, list(range(1, 101)))
        for action in ["overview", "score_context", "overview"]:
            same = self.w.execute(action, {"refresh": False})
            self.assertEqual(same["catalog_revision"], initial["catalog_revision"])
            self.assertEqual(same["timelines"], initial["timelines"])
        self.assertEqual(same["presets"], ["常规"])
        self.assertEqual(same["timelines"][0]["episode_guess"], 1)
        self.assertFalse(same["timelines"][0]["details_loaded"])
        self.assertIsNone(same["timelines"][0]["fps"])
        self.assertEqual(_directory(self.kit.bridge, self.c)["timelines"], initial["timelines"])
        self.assertEqual(len(self.p.reads), 100)
        self.assertFalse(any(row.calls for row in self.p.tls))
        self.p.current = self.p.tls[6]
        self.assertEqual(self.w.execute("overview", {})["current_timeline"], "7")
        self.assertEqual(len(self.p.reads), 100)

    def test_detail_only_for_selection_and_live_submission(self):
        self.start()
        self.p.reads.clear()
        rows = self.w.execute("timeline_details", self.request)["timelines"]
        self.assertEqual(self.p.reads, [70, 5])
        self.assertTrue(all(r["fps"] == 25 and r["audio_tracks"][0]["enabled"] for r in rows))
        self.w.execute("timeline_details", self.request)
        self.w.execute("overview", {})
        self.assertEqual(self.p.reads, [70, 5])
        self.p.tls[4].enabled = False
        with self.assertRaisesRegex(ValueError, "停用"):
            self.w.execute("start", dict(self.request, kind="subtitles", dialogue_track=1))
        self.assertEqual(self.p.reads, [70, 5] * 2)
        self.kit.submit.assert_not_called()
        self.w.execute("start", dict(self.request, kind="subtitles"))
        self.assertEqual(self.p.reads, [70, 5] * 3)
        self.assertEqual(sum(t.calls for t in self.p.tls), 4)
        self.assertEqual(self.kit.submit.call_args.args[1]["timeline_names"], self.request["timeline_names"])

    def test_endframe_does_not_ask_for_tracks(self):
        self.start()
        with patch.object(self.w, "_tail_media", return_value="asset"):
            self.w.execute("start", dict(self.request, kind="endframe", dialogue_track=12))
        self.assertEqual(sum(t.calls for t in self.p.tls), 0)

    def test_manual_refresh_invalidates_details_and_old_confirmation(self):
        self.start()
        self.c.selection(self.p, self.request, display=True)
        after = self.w.execute("overview", {"refresh": True})
        self.assertNotEqual(self.c.revision, self.request["catalog_revision"])
        self.assertFalse(after["timelines"][4]["details_loaded"])
        with self.assertRaises(ValueError):
            self.w.execute("timeline_details", self.request)
        with self.assertRaises(ValueError):
            self.w.execute("start", dict(self.request, kind="subtitles"))
        self.kit.submit.assert_not_called()

    def test_current_change_append_deletion_and_project_change(self):
        self.start()
        self.p.reads.clear()
        self.p.tls.append(Timeline("101", "字幕_第1集"))
        self.p.current = self.p.tls[-1]
        rows = self.c.overview(self.p)["timelines"]
        self.assertEqual(self.p.reads, [100, 101])
        self.assertTrue(rows[-1]["kit_output"])
        self.p.tls.pop(0)
        self.assertEqual(self.c.overview(self.p)["timelines"][0]["id"], "2")
        self.p.current.name = "改名"
        self.assertEqual(self.c.overview(self.p)["timelines"][-1]["name"], "改名")
        self.p.key = "other"
        self.assertEqual(self.c.overview(self.p)["project_id"], "other")
        with self.assertRaises(ValueError):
            self.c.selection(self.p, self.request)

    def test_insertion_requires_rebuild_and_reorder_rejected(self):
        self.start()
        self.p.tls.insert(55, Timeline("new", "新时间线"))
        self.assertEqual(self.c.overview(self.p)["timelines"][55]["id"], "new")
        self.request["catalog_revision"] = self.c.revision
        self.p.tls[4], self.p.tls[6] = self.p.tls[6], self.p.tls[4]
        with self.assertRaises(ValueError):
            self.c.selection(self.p, self.request)

    def test_renamed_or_replaced_inactive_timeline_cannot_submit(self):
        self.start()
        self.p.tls[4].name = "已改名"
        with self.assertRaises(ValueError):
            self.w.execute("start", dict(self.request, kind="endframe"))
        self.assertIsNone(self.c.revision)
        self.p.tls[4].name = "第5集"
        self.start()
        self.p.tls[4] = Timeline("new", "第5集")
        with self.assertRaises(ValueError):
            self.w.execute("start", dict(self.request, kind="subtitles"))
        self.kit.submit.assert_not_called()

    def test_duplicate_names_valid_bad_identity_or_version_not_valid(self):
        self.p.tls[5].name = "第5集"
        self.start()
        self.assertEqual(self.c.selection(self.p, self.request)["timelines"][1]["id"], "5")
        for changes in ({"timelines": []}, {"timelines": ["5", "5"]}, {"timelines": ["第5集"]},
                        {"timelines": ["5"], "timeline_names": {"5": "第6集"}}, {"project_id": "other"},
                        {"timeline_names": []}, {"catalog_revision": "old"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.c.selection(self.p, dict(self.request, **changes))
        self.p.tls[4].key = "6"
        with self.assertRaises(ValueError):
            self.c.overview(self.p, refresh=True)
        self.assertIsNone(self.c.revision)

    def test_incomplete_or_disconnected_result_not_reused(self):
        self.start()
        self.kit.bridge.current_project_id.side_effect = lambda: "other"
        with self.assertRaises(ValueError):
            self.w.execute("overview", {})
        self.assertIsNone(self.c.revision)
        with patch.object(self.p, "GetTimelineCount", side_effect=[100, 99]):
            with self.assertRaises(ValueError):
                self.c.overview(self.p)
        self.assertEqual(self.c.rows, {})
        self.p.current = None
        self.p.tls.clear()
        self.assertEqual(self.c.overview(self.p)["timelines"], [])

    def test_busy_workspace_rejects_all_directory_calls(self):
        self.kit._active = {"a": True}
        for action in ("timeline_details", "overview", "score_context", "parse_script"):
            with self.assertRaises(RuntimeError):
                self.w.execute(action, self.request)
        self.assertFalse(self.p.reads)

    def test_display_may_not_promote_bad_audio_or_bad_fps(self):
        self.start()
        self.p.tls[4].enabled = None
        with self.assertRaises(ValueError):
            self.c.selection(self.p, self.request, display=True)
        self.assertFalse(self.c.details)
        self.p.tls[4].rate = "nan"
        with self.assertRaises(ValueError):
            self.c.selection(self.p, self.request)

    def test_worker_does_not_switch_connection_while_busy(self):
        with TemporaryDirectory() as directory:
            client = SubtitleWorkspace(Path(directory))
            client.process = Mock()
            client.process.poll.return_value = None
            client.busy = True
            client._connection = client._paths("", "first")
            with self.assertRaises(RuntimeError):
                client.request("overview", {}, "", "second")
            client.process.stdin.close.assert_not_called()

    def test_noncurrent_tracks_use_verified_snapshot_and_not_false_sdk_status(self):
        self.start()
        app = SimpleNamespace(EXPORT_DRT=1)
        self.request["timelines"] = ["5"]
        tl = self.p.tls[4]
        tl.enabled = False
        def export(path, kind):
            self.assertEqual(kind, 1)
            self.write_drt(path, [0 if export.count == 0 else 2])
            export.count += 1
            export.path = Path(path)
            return True
        export.count = 0
        tl.Export = export
        first = self.c.selection(self.p, self.request, display=True, app=app)
        self.assertTrue(first["timelines"][0]["audio_tracks"][0]["enabled"])
        self.assertFalse(export.path.exists())
        self.c.selection(self.p, self.request, display=True, app=app)
        self.assertEqual(export.count, 1)
        second = self.c.selection(self.p, self.request, audio=True, app=app)
        self.assertFalse(second["timelines"][0]["audio_tracks"][0]["enabled"])
        self.assertEqual(export.count, 2)
        self.assertFalse(export.path.exists())

    @staticmethod
    def write_drt(path, flags, version="21.1.0.0014", duplicate=False):
        text = f'<!--DbAppVer="{version}"--><ListMgt::Table/><AudioTrackVec>'
        for flag in flags:
            text += (f"<Element><Sm2TiTrack><Type>1</Type><Flags>{flag}</Flags>"
                     "<Items><Element><Flags>2</Flags></Element></Items>"
                     "<UserDefinedName>原声</UserDefinedName></Sm2TiTrack></Element>")
        with ZipFile(path, "w") as archive:
            archive.writestr("SeqContainer/track.xml", text + "</AudioTrackVec>")
            if duplicate:
                archive.writestr("SeqContainer/other.xml", text + "</AudioTrackVec>")

    def test_track_flags_locked_muted_and_unknown_formats(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "test.drt"
            self.write_drt(target, [0, 1, 2, 3, 256, 258])
            self.assertEqual(_drt_enabled(target, 6, ["原声"] * 6), [True, True, False, False, True, False])
            for flags, names, options in [([4], ["原声"], {}), ([0], ["其他"], {}), ([], ["原声"], {}),
                                         ([0], ["原声"], {"version": "19.1"}),
                                         ([0], ["原声"], {"duplicate": True})]:
                self.write_drt(target, flags, **options)
                with self.assertRaises(ValueError):
                    _drt_enabled(target, len(names), names)

    def test_unreadable_snapshot_never_deactivates_or_authorizes_manual_track(self):
        self.start()
        self.p.tls[69].Export = Mock(return_value=False)
        self.kit.bridge.project_scope.side_effect = lambda *a: nullcontext(
            (SimpleNamespace(EXPORT_DRT=1), self.p, None))
        with self.assertRaisesRegex(ValueError, "自动识别"):
            self.w.execute("start", dict(self.request, kind="subtitles", dialogue_track=1))
        self.kit.submit.assert_not_called()
        self.w.execute("start", dict(self.request, kind="subtitles", dialogue_track=0))
        self.kit.submit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
