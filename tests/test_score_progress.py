"""Offline standalone scoring progress. No real media, model, host or Resolve session."""
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path[:0] = [str(ENGINE), str(ENGINE / "resolve_components" / "scripts")]
import score_workspace_worker as worker
from native.state import read, write
from score_progress import report_window, window_progress
from score_workspace import ScoreWorkspace


class ScoreWindowTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.job = dict(id=self.root.name, _score_workspace=True, model_profile={"label":"offline"},
                        music_file="music.wav", sfx_file="effect.wav")
        self.seconds = 0
        self.clock = SimpleNamespace(monotonic=lambda: self.seconds,
                                     time_ns=lambda: (1700000000 + self.seconds) * 10**9)
        self.stack.enter_context(patch.object(worker, "time", self.clock))
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(redirect_stderr(io.StringIO()))

    def status(self):
        # Exercise the same file reader and status envelope used on UI re-entry.
        return ScoreWorkspace._job_data(self.root, ScoreWorkspace._status(self.root), 0)

    def test_listener_scope_validation_and_no_persisted_callback(self):
        called = Mock()
        before = json.dumps(self.job)
        report_window(self.job, "sfx", 0, 2)
        with self.assertRaisesRegex(ValueError, "stop"):
            with window_progress(self.job, called):
                self.assertEqual(json.dumps(self.job), before)
                for args in (("other",0,1), ("music",0,0), ("music",1,0), ("sfx",False,1),
                             ("sfx",0,1.5), ("sfx",-1,3), ("sfx",4,3)):
                    report_window(self.job, *args)
                report_window(dict(self.job,id="other"), "sfx", 1, 2)
                report_window(dict(self.job,_score_workspace=False), "sfx", 1, 2)
                called.assert_not_called()
                report_window(deepcopy(self.job), "sfx", 1, 2)
                raise ValueError("stop")
        report_window(self.job, "sfx", 2, 2)
        called.assert_called_once_with("sfx",1,2)
        self.assertEqual(json.dumps(self.job), before)

    def progress(self, music=True, sfx=True):
        progress = worker.Progress(self.root, dict(job_id=self.job["id"],project_id="project",
            timeline_ids=["a"],include_music=music,include_sfx=sfx))
        progress.start_item(0)
        progress.publish("planning","开始规划",45)
        return progress

    def test_true_completed_counts_and_no_premature_completion(self):
        p = self.progress()
        with window_progress(self.job,p.window):
            report_window(self.job,"sfx",0,2)
            first = self.status()
            self.assertEqual(first["progress"],45)
            self.assertIn("第 1 / 2 组，已完成 0 组", first["message"])
            self.seconds += 133
            report_window(self.job,"sfx",0,2)
            self.assertEqual(self.status(),first)
            report_window(self.job,"sfx",1,2)
            second = self.status()
            self.assertEqual(second["progress"],51)
            self.assertEqual(second["window_progress"]["started_at_ms"] - first["window_progress"]["started_at_ms"],133000)
            report_window(self.job,"sfx",2,2)
            self.assertNotIn("started_at_ms",self.status()["window_progress"])
            self.assertNotIn("正在核对音效与原声",self.status()["message"])
            report_window(self.job,"music",0,3)
            self.assertEqual(self.status()["progress"],57)
            report_window(self.job,"music",1,3)
            report_window(self.job,"music",0,3)
            report_window(self.job,"sfx",2,2)
            self.assertEqual(self.status()["progress"],61)
            self.assertIn("配乐分析 · 正在处理第 2 / 3 组",self.status()["message"])
            report_window(self.job,"music",3,3)
            self.assertEqual(self.status()["progress"],69)
            self.assertIn("已完成 3 / 3 组", self.status()["message"])
            self.assertIn("正在选曲并核对混音", self.status()["message"])
            p.publish("preparing_write","准备写入",70)
            report_window(self.job,"music",1,3)
            self.assertNotIn("window_progress", self.status())

    def test_single_role_uses_whole_planning_interval_and_ignores_the_other_role(self):
        for phase, other in (("sfx","music"),("music","sfx")):
            with self.subTest(phase=phase):
                p = self.progress(music=phase=="music",sfx=phase=="sfx")
                with window_progress(self.job,p.window):
                    report_window(self.job,other,1,1)
                    self.assertNotIn("window_progress",self.status())
                    report_window(self.job,phase,1,2)
                    self.assertEqual(self.status()["progress"],57)
                    report_window(self.job,phase,2,2)
                    self.assertEqual(self.status()["progress"],69)

    def test_one_unwritable_status_does_not_retry_or_break_the_model(self):
        p = self.progress()
        with window_progress(self.job,p.window):
            with patch.object(worker,"write",side_effect=PermissionError("busy")):
                report_window(self.job,"sfx",0,2)
            report_window(self.job,"sfx",1,2)
            self.assertEqual(self.status()["window_progress"]["done"],1)

    def test_reopen_live_worker_then_cancel_and_reconcile_exit(self):
        work = self.root / uuid4().hex
        work.mkdir()
        job = dict(self.job, id=work.name)
        request = dict(job_id=work.name, project_id="project", timeline_ids=["a"])
        write(work / "request.json", request)
        write(self.root / "active.json", dict(job_id=work.name, pid=123, process_token="live"))
        progress = worker.Progress(work, request)
        progress.start_item(0)
        progress.publish("planning", "开始规划", 45)
        with patch("score_workspace._live_process_token", return_value="live") as token, \
             window_progress(job, progress.window):
            report_window(job, "sfx", 0, 3)
            first = ScoreWorkspace(self.root, work_root=self.root).request("status", None, "", "")
            self.assertTrue(first["ok"] and first["busy"], first)
            self.seconds += 93
            report_window(job, "sfx", 1, 3)
            self.seconds += 20
            reopened = ScoreWorkspace(self.root, work_root=self.root)
            resumed = reopened.request("status", None, "", "")
            self.assertEqual(resumed["active_job_id"], work.name)
            self.assertEqual(resumed["data"]["items"][0]["started_at_ms"],
                             first["data"]["items"][0]["started_at_ms"])
            self.assertEqual(resumed["data"]["window_progress"],
                             dict(phase="sfx", done=1, total=3, started_at_ms=1700000093000))
            payload = {"job_id": work.name}
            self.assertTrue(reopened.request("cancel", payload, "", "")["data"]["cancel_requested"])
            with self.assertRaises(worker.CancelledError):
                report_window(job, "sfx", 2, 3)
            # No final snapshot from the simulated worker. A dead PID must not stay busy.
            token.return_value = None
            stopped = reopened.request("status", payload, "", "")
            self.assertFalse(stopped["busy"])
            self.assertEqual(stopped["data"]["state"], "failed")
            self.assertEqual(stopped["data"]["items"][0]["state"], "failed")

    def run_batch(self, on_request, ids=("a","b","c"), *, api=False):
        # Preserve real run_task -> run_item -> sound(job) wiring and the real status writer.
        # Its transitive planner imports must see the real local_evidence even
        # when this test module runs in a fresh interpreter.
        import score_timeline
        if api:
            self.job["model_profile"] = dict(provider="model_api",label="offline")
        request = dict(job_id=self.job["id"],project_id="project",timeline_ids=list(ids),
                       include_music=False,include_sfx=True)
        write(self.root/"request.json",request)
        def prepare(editor, library):
            editor.source_name = editor.source_id
            editor.baseline = {"tracks":[]}
            editor.selection = {"remove":[]}
            return {}

        def sound(job, work, lines, cues, frames, report, **kw):
            report["editorial_sound_spots"] = {"model_used":True}
            on_request(job,work)
            return []

        evidence = dict(lines=[],cues=[],frames=25,dialogue=[],picture=[],rows=[])
        modules = dict(cut_decisions=SimpleNamespace(sound=sound),
                       local_evidence=SimpleNamespace(ModelPool=lambda _:nullcontext(None)),
                       score_evidence=SimpleNamespace(prepare=lambda *a,**kw:dict(evidence),
                                                     protected_effect_context=lambda *_:{}))
        with patch.dict(sys.modules,modules), patch.object(worker,"build_job",return_value=self.job), \
             patch.object(worker.EditCopy,"prepare",prepare), patch.object(worker.EditCopy,"rollback"), \
             patch.object(worker.EditCopy,"apply",return_value=({"timeline_id":"saved","sound_effects":0},[])), \
             patch("model_transport.episode_detail",return_value="API 汇总"):
            code = worker.run_task(self.root)
        self.assertNotIn("_model_pool",self.job)
        status = self.status()
        self.assertNotIn("window_progress",status)
        self.assertTrue(all("started_at_ms" not in row for row in status["items"]))
        return code,status

    def test_batch_restarts_clocks_keeps_failures_and_does_not_contaminate_plan(self):
        snapshots = []
        def request(job, work):
            report_window(job,"sfx",0,2)
            snapshots.append(self.status())
            self.seconds += len(snapshots)*10
            if len(snapshots)==2:
                raise RuntimeError("offline failure")
            report_window(dict(job),"sfx",2,2)

        code,status = self.run_batch(request)
        self.assertEqual((code,status["state"]),(1,"failed"))
        self.assertEqual([row["state"] for row in status["items"]],["completed","failed","completed"])
        self.assertEqual([row["elapsed_seconds"] for row in status["items"]],[10,20,30])
        self.assertEqual([s["progress"] for s in snapshots],[15,48,82])
        self.assertTrue(all(f"{i}/3" in s["message"] for i,s in enumerate(snapshots,1)))
        self.assertEqual([s["window_progress"]["started_at_ms"] for s in snapshots],
                         [1700000000000,1700000010000,1700000030000])
        self.assertEqual(status["items"][1]["error"],"offline failure")
        plan = (self.root/"时间线_001"/"配乐音效计划.json").read_text(encoding="utf8")
        self.assertNotIn("window_progress",plan)
        self.assertNotIn("started_at_ms",plan)

    def test_cancellation_at_window_boundary_stops_the_batch(self):
        def request(job, work):
            report_window(job,"sfx",0,2)
            self.seconds += 16
            (self.root/"cancel.requested").touch()
            report_window(job,"sfx",1,2)

        code,status = self.run_batch(request)
        self.assertEqual((code,status["state"]),(2,"cancelled"))
        self.assertEqual([row["state"] for row in status["items"]],["cancelled","skipped","skipped"])
        self.assertEqual(status["items"][0]["elapsed_seconds"],16)
        self.assertNotIn("elapsed_seconds",status["items"][1])
        self.assertNotIn("第 2 /",status["message"])

    def test_api_keeps_its_request_callback_and_summary(self):
        def request(job,work):
            import model_transport
            model_transport._notify({"schema":"episode_sound","attempts":1},finished=False)
            report_window(job,"sfx",0,3)
            current = self.status()
            self.assertIn("API 第1次",current["message"])
            self.assertNotIn("window_progress",current)
            self.seconds += 12

        code,status = self.run_batch(request,("one",),api=True)
        self.assertEqual((code,status["state"]),(0,"completed"))
        self.assertEqual(status["items"][0]["model_detail"],"API 汇总")
        self.assertEqual(status["items"][0]["elapsed_seconds"],12)
        self.assertEqual(status["progress"],100)


if __name__ == "__main__":
    unittest.main()
