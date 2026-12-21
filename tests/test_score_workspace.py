import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from engine.native.state import read, write
from engine.score_workspace import ScoreWorkspace, _complete_log_lines


ROOT = Path(__file__).resolve().parents[1]
FAKE_WORKER = """
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, ROOT)
from engine.native.state import read, write
from engine.score_workspace import confirm_worker_launch

def wait_for_cancel(work):
    cancel = work / 'cancel.requested'
    deadline = time.monotonic() + 8
    while not cancel.exists() and time.monotonic() < deadline:
        time.sleep(.03)
    return 'cancelled' if cancel.exists() else 'failed'

if '--context' in sys.argv:
    print('读取工程')
    print(json.dumps({'project_id': '工程', 'current_timeline': '原时间线',
                      'timelines': [{'id': '原时间线', 'name': '第 1 集'}]}, ensure_ascii=False))
    sys.exit(0)

work = Path(sys.argv[sys.argv.index('--work') + 1])
confirm_worker_launch(work)
request = read(work / 'request.json')
job_id = request['job_id']
print('开始配乐', flush=True)
write(work / 'status.json', {'job_id': job_id, 'state': 'running'})
if request['project_id'] == '意外退出':
    sys.exit(7)
if len(request['timeline_ids']) > 1:
    first, second = request['timeline_ids']
    result = {'source_timeline_id': first, 'timeline_id': '已保存的副本'}
    items = [{'source_timeline_id': first, 'source_timeline_name': '真实第二集', 'state': 'completed', 'result': result},
             {'source_timeline_id': second, 'source_timeline_name': '真实第一集', 'state': 'running'}]
    write(work / 'status.json', {'job_id': job_id, 'state': 'running', 'items': items})
    print('首条时间线已保存', flush=True)
    if request['project_id'] == '批量退出':
        sys.exit(7)
    state = wait_for_cancel(work) if request['project_id'] == '批量取消' else 'failed'
    items[1].update(state=state, error='第二条时间线未完成')
    write(work / 'status.json', {'job_id': job_id, 'state': state, 'items': items})
elif request['project_id'] == '等待取消':
    state = wait_for_cancel(work)
    print('安全取消', flush=True)
    write(work / 'status.json', {'job_id': job_id, 'state': state})
else:
    result = {'project_id': request['project_id'], 'source_timeline_id': request['timeline_id'],
              'timeline_id': '配乐时间线', 'timeline_name': '第 1 集_配乐'}
    write(work / 'status.json', {'job_id': job_id, 'state': 'completed', 'result': result})
"""


class ScoreWorkerStartupTests(unittest.TestCase):
    def test_refresh_in_fresh_process_without_development_paths(self):
        # Exercise the actual desktop subprocess and bundled executor. Only the
        # Resolve SDK is simulated, so the test cannot touch an open project.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            modules = root / 'Modules'
            modules.mkdir()
            (root / 'fusionscript.dll').touch()
            (modules / 'DaVinciResolveScript.py').write_text("""
from types import SimpleNamespace as Obj
def scriptapp(name):
    first = Obj(GetUniqueId=lambda: 't1', GetName=lambda: '1-1')
    second = Obj(GetUniqueId=lambda: 't2', GetName=lambda: '1-2')
    project = Obj(GetUniqueId=lambda: 'p', GetName=lambda: 'example',
                  GetCurrentTimeline=lambda: second, GetTimelineCount=lambda: 2,
                  GetTimelineByIndex=lambda i: (first, second)[i-1])
    return Obj(GetProjectManager=lambda: Obj(GetCurrentProject=lambda: project))
""", encoding='utf-8')
            worker = ROOT / 'engine' / 'score_workspace_worker.py'
            command = [sys.executable, '-X', 'utf8', '-B', '-u', str(worker)]
            workspace = ScoreWorkspace(root)
            with mock.patch.dict(os.environ, RESOLVE_SCRIPT_API=str(root), TEMP=str(root), TMP=str(root)), \
                    mock.patch.object(workspace, '_command', return_value=(command, root, root)):
                os.environ.pop('PYTHONPATH', None)
                result = workspace._context(root, root)
                self.assertEqual(result['current_timeline'], 't2')
                self.assertEqual(result['timelines'], [dict(id='t1', name='1-1'), dict(id='t2', name='1-2')])
                work = root / 'unregistered'
                work.mkdir()
                # A missing launch record must reject a real --work invocation
                # before it could execute a job, after all startup imports.
                attempt = subprocess.run([*command, '--work', str(work)], cwd=root, capture_output=True,
                                         encoding='utf-8', timeout=15)
                self.assertNotEqual(attempt.returncode, 0)
                self.assertIn('未完成登记', attempt.stderr)


class ScoreWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = Path(temp.name)
        self.work_root = self.app / "配乐音效任务"
        fake = self.app / "fake_score_worker.py"
        fake.write_text(f"ROOT = {str(ROOT)!r}\n{FAKE_WORKER}", encoding="utf-8")
        command = [sys.executable, "-X", "utf8", "-B", "-u", str(fake)]
        patched = mock.patch.object(ScoreWorkspace, "_command", return_value=(command, self.app, self.app))
        patched.start()
        self.addCleanup(patched.stop)
        self.workspace = ScoreWorkspace(self.app, work_root=self.work_root)

    def request(self, workspace, action, payload=None):
        return workspace.request(action, payload, self.app, self.app)

    def until(self, workspace, job_id, states, after=0, *, idle=False):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = self.request(workspace, "status", {"job_id": job_id, "after": after})
            self.assertTrue(response["ok"], response)
            if response["data"]["state"] in states and (not idle or not response["busy"]):
                return response
            time.sleep(.03)
        self.fail(f"Job {job_id} did not reach {states}. Last response was {response}.")

    def test_context_reads_the_final_json_line(self):
        response = self.request(self.workspace, "context")
        self.assertTrue(response["ok"], response)
        self.assertFalse(response["busy"])
        self.assertEqual(response["data"]["project_id"], "工程")
        self.assertEqual(response["data"]["timelines"], [{"id": "原时间线", "name": "第 1 集"}])

    def test_discover_idle_worker_is_read_only(self):
        self.assertEqual(self.request(self.workspace, "status"), {
            "ok": True, "data": None, "busy": False, "active_job_id": None,
        })
        self.assertFalse(self.work_root.exists())

    def test_concurrent_start_reopen_cancel_and_run_again(self):
        music = self.app / "配乐文件夹"
        music.mkdir()
        sfx = self.app / "音效库.md"
        sfx.write_text("# 音效", encoding="utf-8")
        cache = self.app / "证据缓存" / "本剧"
        payload = {"project_id": "等待取消", "timeline_id": "原时间线", "music_file": str(music),
                   "sfx_file": str(sfx), "cache_root": str(cache), "ignored": "only known keys"}
        reopened = ScoreWorkspace(self.app, work_root=self.work_root)
        barrier = threading.Barrier(2)

        def start(workspace):
            barrier.wait(timeout=5)
            return self.request(workspace, "start", payload)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(start, self.workspace)
            second = pool.submit(start, reopened)
            started, rejected = sorted((first.result(timeout=15), second.result(timeout=15)),
                                       key=lambda item: item["ok"], reverse=True)
        self.assertTrue(started["ok"], started)
        self.assertFalse(rejected["ok"], rejected)
        data = started["data"]
        job_id = data["job_id"]
        self.assertEqual(data["state"], "queued")
        self.assertEqual(data["items"], [{"source_timeline_id": "原时间线", "source_timeline_name": "",
                                          "state": "queued"}])
        self.assertEqual(rejected["active_job_id"], job_id)
        selected = json.loads((self.work_root / job_id / "request.json").read_text(encoding="utf-8"))
        self.assertEqual(selected, {"job_id": job_id, "installation": str(self.app),
                                    "resolve_home": str(self.app), "timeline_ids": ["原时间线"],
                                    "analysis_mode": "balanced",
                                    "include_music": True, "include_sfx": True, **{key: payload[key] for key in (
                                        "project_id", "timeline_id", "music_file", "sfx_file", "cache_root")}})

        client = ScoreWorkspace(self.app, work_root=self.work_root)
        active = self.request(client, "status")
        self.assertTrue(active["busy"], active)
        self.assertEqual(active["data"]["job_id"], job_id)
        running = self.until(client, job_id, {"running"})["data"]
        self.assertEqual(running["log_lines"], ["开始配乐"])
        cancelled = self.request(client, "cancel", {"job_id": job_id, "after": running["next_after"]})
        self.assertTrue(cancelled["data"]["cancel_requested"])
        settled = self.until(client, job_id, {"cancelled"}, after=running["next_after"], idle=True)
        self.assertEqual(settled["data"]["log_lines"], ["安全取消"])
        self.assertIsNone(self.request(client, "status")["data"])

        next_job = self.request(client, "start", {"project_id": "工程", "timeline_id": "原时间线"})
        self.assertTrue(next_job["ok"], next_job)
        self.assertNotEqual(next_job["data"]["job_id"], job_id)
        finished = self.until(client, next_job["data"]["job_id"], {"completed"}, idle=True)["data"]
        result = finished["result"]
        self.assertEqual(result, {"project_id": "工程", "source_timeline_id": "原时间线",
                                  "timeline_id": "配乐时间线", "timeline_name": "第 1 集_配乐"})
        self.assertEqual(finished["items"][0]["result"], result)

    def test_order_flags_and_results_survive_failed_or_cancelled_items(self):
        sfx = self.app / "音效库.md"
        sfx.write_text("# 音效", encoding="utf-8")
        timeline_ids = ["时间线 2", "时间线 1"]
        names = {"时间线 1": "第一集", "时间线 2": "第二集"}
        payload = {"timeline_ids": timeline_ids, "timeline_names": names, "include_music": False, "include_sfx": True,
                   "music_file": str(self.app / "已失效的音乐路径"), "sfx_file": str(sfx)}
        for project, terminal in (("批量失败", "failed"), ("批量退出", "failed"), ("批量取消", "cancelled")):
            with self.subTest(project=project):
                started = self.request(self.workspace, "start", {"project_id": project, **payload})
                self.assertTrue(started["ok"], started)
                queued = started["data"]
                self.assertEqual(queued["items"], [
                    {"source_timeline_id": timeline_id, "source_timeline_name": names[timeline_id], "state": "queued"}
                    for timeline_id in timeline_ids
                ])
                manifest = read(self.work_root / queued["job_id"] / "request.json")
                self.assertEqual(manifest["timeline_ids"], timeline_ids)
                self.assertEqual(manifest["timeline_names"], names)
                self.assertIs(manifest["include_music"], False)
                self.assertIs(manifest["include_sfx"], True)
                self.assertEqual(manifest["sfx_file"], str(sfx))
                self.assertNotIn("music_file", manifest)
                self.assertNotIn("timeline_id", manifest)

                client = ScoreWorkspace(self.app, work_root=self.work_root)
                if terminal == "cancelled":
                    cancelled = self.request(client, "cancel", {"job_id": queued["job_id"]})
                    self.assertTrue(cancelled["data"]["cancel_requested"])
                finished = self.until(client, queued["job_id"], {terminal}, idle=True)["data"]
                self.assertNotIn("result", finished)
                first, second = finished["items"]
                self.assertEqual(first, {"source_timeline_id": timeline_ids[0], "source_timeline_name": "真实第二集",
                                         "state": "completed", "result": {"source_timeline_id": timeline_ids[0],
                                                                          "timeline_id": "已保存的副本"}})
                self.assertEqual(second["source_timeline_id"], timeline_ids[1])
                self.assertEqual(second["source_timeline_name"], "真实第一集")
                self.assertEqual(second["state"], terminal)
                self.assertTrue(second["error"])

    def test_completed_manifest_from_before_batch_support_can_be_reopened(self):
        job_id = "0" * 32
        work = self.work_root / job_id
        work.mkdir(parents=True)
        write(work / "request.json", {"job_id": job_id, "project_id": "旧工程", "timeline_id": "旧时间线"})
        result = {"source_timeline_id": "旧时间线", "timeline_id": "旧时间线_配乐"}
        write(work / "status.json", {"job_id": job_id, "state": "completed", "result": result})
        response = self.request(self.workspace, "status", {"job_id": job_id})
        self.assertTrue(response["ok"], response)
        data = response["data"]
        self.assertEqual(data["result"], result)
        self.assertEqual(data["items"], [{"source_timeline_id": "旧时间线", "source_timeline_name": "",
                                         "state": "completed", "result": result}])
        self.assertEqual(data["timeline_ids"], ["旧时间线"])
        self.assertIs(data["include_music"], True)
        self.assertIs(data["include_sfx"], True)

    def test_worker_exit_is_terminal_even_after_reopening(self):
        started = self.request(self.workspace, "start", {"project_id": "意外退出", "timeline_id": "原时间线"})
        self.assertTrue(started["ok"], started)
        job_id = started["data"]["job_id"]
        reopened = ScoreWorkspace(self.app, work_root=self.work_root)
        response = self.until(reopened, job_id, {"failed"})
        self.assertFalse(response["busy"])
        self.assertIn("意外退出", response["data"]["error"])
        self.assertEqual(response["data"]["log_lines"], ["开始配乐"])

    def test_failed_spawn_keeps_a_pollable_failed_job(self):
        with mock.patch("engine.score_workspace.subprocess.Popen", side_effect=OSError("启动失败")):
            start = self.request(self.workspace, "start", {"project_id": "工程", "timeline_id": "原时间线"})
        self.assertTrue(start["ok"], start)
        self.assertFalse(start["busy"])
        self.assertEqual(start["data"]["state"], "failed")
        self.assertIn("启动失败", start["data"]["error"])
        self.assertEqual(start["data"]["items"][0]["state"], "skipped")
        self.assertIsNone(start["data"]["items"][0]["error"])
        status = self.request(self.workspace, "status", {"job_id": start["data"]["job_id"]})
        self.assertEqual(status, start)

    def test_rejects_invalid_timeline_lists_and_options_before_starting(self):
        for fields in ({"timeline_ids": []}, {"timeline_ids": None}, {"timeline_ids": "时间线"},
                       {"timeline_ids": [False]}, {"timeline_ids": [""]}, {"timeline_ids": [" 时间线"]},
                       {"timeline_ids": ["时间\n线"]}, {"timeline_ids": ["时间线", "时间线"]},
                       {"include_music": False, "include_sfx": False}, {"include_music": 1}, {"include_sfx": None}):
            with self.subTest(fields=fields):
                payload = {"project_id": "工程", "timeline_id": "原时间线", **fields}
                response = self.request(self.workspace, "start", payload)
                self.assertFalse(response["ok"], response)
                self.assertFalse(response["busy"])
        self.assertFalse(any(path.is_dir() for path in self.work_root.iterdir()))

    def test_invalid_profile_and_task_id_fail_without_starting(self):
        profile = self.app / "配置.json"
        profile.write_text("{}", encoding="utf-8")
        start = self.request(self.workspace, "start", {"project_id": "工程", "timeline_id": "原时间线",
                                                        "model_profile_file": str(profile)})
        self.assertFalse(start["ok"], start)
        self.assertIn("label", start["error"])
        result = self.request(self.workspace, "cancel", {"job_id": ".."})
        self.assertFalse(result["ok"], result)
        self.assertFalse(any(path.is_dir() for path in self.work_root.iterdir()))

    def test_log_cursor_waits_for_complete_utf8_lines(self):
        log = self.app / "运行日志.txt"
        first = "第一行\r\n".encode()
        second = "第二行\n".encode()
        log.write_bytes(first + second[:2])
        self.assertEqual(_complete_log_lines(log, 0), (["第一行"], len(first), False))
        self.assertEqual(_complete_log_lines(log, len(first)), ([], len(first), False))
        with log.open("ab") as stream:
            stream.write(second[2:])
        self.assertEqual(_complete_log_lines(log, len(first)), (["第二行"], len(first + second), False))
        with self.assertRaises(ValueError):
            _complete_log_lines(log, len(first) + 1)
