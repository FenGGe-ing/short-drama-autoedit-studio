import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
UI_MODULE_PATH = ROOT / "界面.py"


def load_ui_module():
    spec = importlib.util.spec_from_file_location("autoedit_ui_bridge", UI_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ui = load_ui_module()


class UiHygieneTests(unittest.TestCase):
    def test_no_tkinter_import_and_no_legacy_brand_in_ui_labels(self):
        source = UI_MODULE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("import tkinter", source)
        self.assertNotIn("from tkinter", source)
        self.assertNotIn("小吱", ui.APP_TITLE)
        for key, (label, _kind) in ui.PATH_TYPES.items():
            self.assertNotIn("小吱", label, f"Legacy brand leaked in PATH_TYPES[{key}]")
        for key, filters in ui.FILE_TYPES.items():
            for entry in filters:
                self.assertNotIn("小吱", entry)
                self.assertRegex(
                    entry,
                    r"^([\w ]+)\((\*(?:\.(?:\w+|\*))*(?:;\*(?:\.(?:\w+|\*))*)*)\)$",
                    f"Filter incompatible with pywebview parse_file_type: {entry}",
                )


class ValidationTests(unittest.TestCase):
    def _make_valid_env(self, root: Path):
        install = root / "portable"
        (install / ui.RUNTIME_PATH).parent.mkdir(parents=True, exist_ok=True)
        (install / ui.RUNTIME_PATH).write_bytes(b"")
        (install / ui.GUI_RUNTIME_PATH).parent.mkdir(parents=True, exist_ok=True)
        (install / ui.GUI_RUNTIME_PATH).write_bytes(b"")

        resolve_home = root / "resolve"
        resolve_home.mkdir()
        (resolve_home / "fusionscript.dll").write_bytes(b"")

        script = root / "script.docx"
        script.write_text("demo", encoding="utf-8")
        media = root / "media"
        media.mkdir()
        output = root / "output"
        output.mkdir()

        return {
            **ui.DEFAULT_VALUES,
            "installation": str(install),
            "resolve_home": str(resolve_home),
            "script": str(script),
            "media_root": str(media),
            "episode_selection": "1-3",
            "output_root": str(output),
        }

    def test_plan_only_relaxes_resolve_home_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = self._make_valid_env(Path(tmp))
            values["plan_only"] = True
            values["resolve_home"] = ""
            settings, runtime = ui.validated_settings(values)
            self.assertTrue(settings["plan_only"])
            self.assertEqual(settings["resolve_home"], "")
            self.assertTrue(runtime.is_file())

            # Non-existent resolve path is also tolerated when plan_only=True
            values["resolve_home"] = str(Path(tmp) / "missing_resolve")
            settings2, _ = ui.validated_settings(values)
            self.assertEqual(settings2["resolve_home"], str((Path(tmp) / "missing_resolve").resolve()))

    def test_full_mode_requires_valid_resolve_dll(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = self._make_valid_env(root)
            values["plan_only"] = False
            empty_resolve = root / "empty_resolve"
            empty_resolve.mkdir()
            values["resolve_home"] = str(empty_resolve)
            with self.assertRaises(ValueError) as ctx:
                ui.validated_settings(values)
            self.assertIn("fusionscript.dll", str(ctx.exception))
            self.assertNotIn("小吱", str(ctx.exception))

    def test_missing_installation_or_runtime_has_clean_error_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = self._make_valid_env(root)
            values["installation"] = ""
            with self.assertRaises(ValueError) as ctx:
                ui.validated_settings(values)
            self.assertIn("本地组件目录", str(ctx.exception))
            self.assertNotIn("小吱", str(ctx.exception))

            bad_install = root / "bad_install"
            bad_install.mkdir()
            values["installation"] = str(bad_install)
            with self.assertRaises(ValueError) as ctx2:
                ui.validated_settings(values)
            self.assertIn("本地组件目录", str(ctx2.exception))
            self.assertNotIn("小吱", str(ctx2.exception))

    def test_output_inside_media_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = self._make_valid_env(root)
            nested = Path(values["media_root"]) / "nested_output"
            nested.mkdir()
            values["output_root"] = str(nested)
            with self.assertRaises(ValueError) as ctx:
                ui.validated_settings(values)
            self.assertIn("分集素材目录之外", str(ctx.exception))

    def test_relative_picture_fixes_resolves_against_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = self._make_valid_env(root)
            fix_file = Path(values["installation"]) / "fixes" / "ep2.json"
            fix_file.parent.mkdir(parents=True)
            fix_file.write_text("[]", encoding="utf-8")
            values["picture_fixes_file"] = "fixes/ep2.json"
            settings, _ = ui.validated_settings(values)
            self.assertEqual(Path(settings["picture_fixes_file"]), fix_file.resolve())


class RecoveryOptionsTests(unittest.TestCase):
    def _write_task(self, job_dir: Path, *, state: str, plan_only: bool, job_id="job-123", mismatch_id=False):
        job_dir.mkdir(parents=True, exist_ok=True)
        work = job_dir / ui.WORK_DIR
        work.mkdir(exist_ok=True)
        status_path = job_dir / "status.json"
        ui.write_json(status_path, {"id": job_id, "state": state, "progress": 100, "message": "done"})
        ui.write_json(job_dir / ui.SNAPSHOT_PATH, {"job_dir": str(job_dir), "installation": str(job_dir)})
        ui.write_json(
            work / "job.json",
            {
                "id": "other-id" if mismatch_id else job_id,
                "status_file": str(status_path),
                "plan_only": plan_only,
            },
        )

    def test_recovery_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            for state in ("failed", "partial", "cancelled"):
                d = root / f"task_{state}"
                self._write_task(d, state=state, plan_only=False)
                opt = ui.recovery_options(d)
                self.assertIsNotNone(opt)
                self.assertEqual(opt[0], "--resume")

            d_plan = root / "task_plan_completed"
            self._write_task(d_plan, state="completed", plan_only=True)
            opt_plan = ui.recovery_options(d_plan)
            self.assertIsNotNone(opt_plan)
            self.assertEqual(opt_plan[0], "--resume-native")

            d_done = root / "task_full_completed"
            self._write_task(d_done, state="completed", plan_only=False)
            self.assertIsNone(ui.recovery_options(d_done))

            d_running = root / "task_running"
            self._write_task(d_running, state="running", plan_only=True)
            self.assertIsNone(ui.recovery_options(d_running))

            d_mismatch = root / "task_mismatch"
            self._write_task(d_mismatch, state="failed", plan_only=False, mismatch_id=True)
            self.assertIsNone(ui.recovery_options(d_mismatch))


class IncrementalLogReaderTests(unittest.TestCase):
    def test_utf8_multibyte_and_crlf_split_across_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "运行日志.txt"
            original = "第一行：自动剪辑工作台启动\r\n第二行：第 4 集对白对齐完成 ✓\r\n第三行：中文边界测试🎉\n"
            # Write with UTF-8 BOM to also test utf-8-sig stripping
            log.write_bytes(b"\xef\xbb\xbf" + original.encode("utf-8"))

            for chunk_size in (1, 2, 5, 7, 13):
                reader = ui.IncrementalLogReader(chunk_bytes=chunk_size)
                pieces = []
                offset = 0
                safety = 0
                while True:
                    safety += 1
                    self.assertLess(safety, 500)
                    res = reader.read_chunk(log, requested_offset=offset)
                    pieces.append(res["chunk"])
                    offset = res["offset"]
                    if not res["hasMore"]:
                        break
                reconstructed = "".join(pieces)
                self.assertNotIn("\ufffd", reconstructed)
                self.assertNotIn("\r", reconstructed)
                self.assertEqual(reconstructed, original.replace("\r\n", "\n"))

    def test_truncation_and_replacement_trigger_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "运行日志.txt"
            log.write_text("line1\nline2\nline3\n", encoding="utf-8")
            reader = ui.IncrementalLogReader()

            first = reader.read_chunk(log, requested_offset=0)
            self.assertTrue(first["reset"])
            self.assertEqual(first["chunk"], "line1\nline2\nline3\n")
            self.assertFalse(first["hasMore"])

            # Append incremental line
            with log.open("ab") as fh:
                fh.write("新增中文行\n".encode("utf-8"))
            second = reader.read_chunk(log, requested_offset=first["offset"])
            self.assertFalse(second["reset"])
            self.assertEqual(second["chunk"], "新增中文行\n")

            # Truncate to shorter content -> must reset cleanly
            log.write_bytes(b"short\n")
            third = reader.read_chunk(log, requested_offset=second["offset"])
            self.assertTrue(third["reset"])
            self.assertEqual(third["chunk"], "short\n")
            self.assertEqual(third["offset"], len(b"short\n"))


class PreferenceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "界面设置.json"
        self.enterContext(mock.patch.object(ui, "APP_DIR", self.root))
        self.enterContext(mock.patch.object(ui, "SETTINGS_PATH", self.path))
        self.enterContext(mock.patch.object(ui, "default_installation", return_value=""))
        self.enterContext(mock.patch.object(ui, "default_resolve_home", return_value=""))
        self.enterContext(mock.patch.object(ui, "probe_environment", return_value={}))
        ui.write_json(self.path, {"title": "已保存", "plan_only": True, "analysis_mode": "thorough"})

    def test_unreadable_settings_never_replaced_by_defaults_on_autosave_or_close(self):
        original = self.path.read_bytes()
        with mock.patch.object(ui, "_read_preferences", side_effect=PermissionError("locked")):
            api = ui.DesktopApi()
            with self.assertRaisesRegex(RuntimeError, "读取界面设置"):
                api.get_initial_state()
        self.assertFalse(api.save_preferences({"title": "默认值"})["ok"])
        self.assertTrue(api.handle_native_closing())
        self.assertEqual(self.path.read_bytes(), original)

    def test_initial_read_retried_and_original_preferences_restored(self):
        with mock.patch.object(ui, "_read_preferences", side_effect=PermissionError("locked")):
            api = ui.DesktopApi()
        state = api.get_initial_state()
        self.assertEqual(state["preferences"]["title"], "已保存")
        self.assertIs(state["preferences"]["plan_only"], True)
        self.assertEqual(state["preferences"]["analysis_mode"], "thorough")
        self.assertTrue(api.save_preferences({"title": "修改后"})["ok"])
        self.assertEqual(ui.read_json(self.path)["title"], "修改后")

    def test_malformed_settings_backed_up_only_on_edit(self):
        original = b'{"title": "broken'
        self.path.write_bytes(original)
        idle = ui.DesktopApi()
        self.assertIn("损坏", idle.footer_notice)
        self.assertFalse(idle.window_request_close()["needsConfirm"])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.root.glob("*.bak")), [])
        api = ui.DesktopApi()
        self.assertTrue(api.save_preferences({"title": "改过"})["ok"])
        self.assertEqual(ui.read_json(self.path)["title"], "改过")
        self.assertEqual([b.read_bytes() for b in self.root.glob("*.bak")], [original])

    def test_save_error_retries_dirty_values_after_read_recovers(self):
        api = ui.DesktopApi()
        with mock.patch.object(ui, "_read_preferences", side_effect=PermissionError("locked")):
            self.assertFalse(api.save_preferences({"title": "新值"})["ok"])
        self.assertEqual(ui.read_json(self.path)["title"], "已保存")
        self.assertTrue(api.save_preferences({})["ok"])
        self.assertEqual(ui.read_json(self.path)["title"], "新值")

    def test_windows_merge_actual_changes_and_idle_exit_keeps_latest_task(self):
        idle, first, second = (ui.DesktopApi() for _ in range(3))
        first.job_dir = self.root / "新任务"
        self.assertTrue(first.save_preferences({"title": "新标题"})["ok"])
        self.assertTrue(second.save_preferences({**second._preferences, "ui_theme": "light"})["ok"])
        self.assertTrue(second.save_preferences({"episode_selection": "12"})["ok"])
        self.assertTrue(first.save_preferences({"script": "台词"})["ok"])
        before = self.path.read_bytes()
        with mock.patch.object(ui, "write_json") as write:
            self.assertTrue(idle.handle_native_closing())
            write.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)
        saved = ui.read_json(self.path)
        self.assertEqual(saved["last_job"], str(first.job_dir))
        self.assertEqual(saved["title"], "新标题")
        self.assertEqual(saved["ui_theme"], "light")
        self.assertEqual(saved["script"], "台词")
        self.assertEqual(saved["episode_selection"], "12")

    def test_concurrent_saves_on_two_windows_keep_distinct_updates(self):
        first, second = ui.DesktopApi(), ui.DesktopApi()
        barrier, outcomes = threading.Barrier(2), []
        def edit(api, params):
            barrier.wait(2)
            outcomes.append(api.save_preferences(params))
        t = threading.Thread(target=edit, args=(first, {"title": "并发1"}))
        t.start()
        edit(second, {"episode_selection": "77"})
        t.join(3)
        self.assertEqual([o["ok"] for o in outcomes], [True, True], outcomes)
        saved = ui.read_json(self.path)
        self.assertEqual((saved["title"], saved["episode_selection"]), ("并发1", "77"))


class SettingsAndDesktopApiTests(unittest.TestCase):
    def test_settings_json_preserves_legacy_keys_and_persists_ui_theme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"
            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()
                state = api.get_initial_state()
                self.assertEqual(state["preferences"]["ui_theme"], "dark")

                updated = {
                    **state["preferences"],
                    "title": "测试剧目",
                    "episode_selection": "1-2",
                    "analysis_mode": "thorough",
                    "plan_only": True,
                    "ui_theme": "light",
                }
                res = api.save_preferences(updated)
                self.assertTrue(res["ok"])

                saved_on_disk = json.loads(settings_file.read_text(encoding="utf-8"))
                for required_key in ui.DEFAULT_VALUES:
                    self.assertIn(required_key, saved_on_disk)
                self.assertEqual(saved_on_disk["ui_theme"], "light")
                self.assertEqual(saved_on_disk["analysis_mode"], "thorough")
                self.assertIs(saved_on_disk["plan_only"], True)

                # Re-instantiate API and verify ui_theme persisted
                api2 = ui.DesktopApi()
                state2 = api2.get_initial_state()
                self.assertEqual(state2["preferences"]["ui_theme"], "light")
                self.assertEqual(state2["preferences"]["title"], "测试剧目")

                # Invalid ui_theme falls back to default dark
                saved_on_disk["ui_theme"] = "neon-invalid"
                ui.write_json(settings_file, saved_on_disk)
                api3 = ui.DesktopApi()
                self.assertEqual(api3.get_initial_state()["preferences"]["ui_theme"], "dark")

    def test_start_poll_stop_and_close_confirm_end_to_end_with_fake_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"
            fake_job_script = root / "fake_edit_job.py"
            fake_job_script.write_text(
                """
import json, pathlib, sys, time
settings_path = pathlib.Path(sys.argv[sys.argv.index('--settings') + 1])
settings = json.loads(settings_path.read_text(encoding='utf-8'))
job_dir = pathlib.Path(settings['job_dir'])
work = job_dir / '工作记录'
cancel_file = work / 'cancel.requested'
status_path = job_dir / 'status.json'
print('假剪辑进程已启动', flush=True)
status_path.write_text(json.dumps({
    'id': 'fake-001',
    'state': 'running',
    'progress': 35,
    'message': '正在分析第 1 集',
    'episodes': [{'episode': '1', 'state': 'running', 'message': '对白与镜头核对中'}]
}, ensure_ascii=False), encoding='utf-8')
deadline = time.time() + 8
while time.time() < deadline:
    if cancel_file.exists():
        print('收到安全停止请求，正在保存记录', flush=True)
        status_path.write_text(json.dumps({
            'id': 'fake-001',
            'state': 'cancelled',
            'progress': 35,
            'message': '已安全停止。',
            'episodes': [{'episode': '1', 'state': 'cancelled', 'message': '已安全取消'}]
        }, ensure_ascii=False), encoding='utf-8')
        raise SystemExit(1)
    time.sleep(0.05)
""",
                encoding="utf-8",
            )

            install = root / "portable"
            runtime = install / ui.RUNTIME_PATH
            runtime.parent.mkdir(parents=True, exist_ok=True)
            runtime.write_bytes(b"")  # placeholder checked by validated_settings
            script = root / "s.txt"
            script.write_text("剧本内容", encoding="utf-8")
            media = root / "media"
            media.mkdir()
            output = root / "output"
            output.mkdir()

            values = {
                **ui.DEFAULT_VALUES,
                "installation": str(install),
                "script": str(script),
                "media_root": str(media),
                "episode_selection": "1",
                "output_root": str(output),
                "plan_only": True,
                "ui_theme": "dark",
            }

            with (
                mock.patch.object(ui, "SETTINGS_PATH", settings_file),
                mock.patch.object(ui, "JOB_SCRIPT", fake_job_script),
                mock.patch.object(
                    ui,
                    "validated_settings",
                    side_effect=lambda v: (ui.validated_settings.__wrapped__(v) if hasattr(ui.validated_settings, "__wrapped__") else ({**{k: v[k] for k in ui.DEFAULT_VALUES}}, Path(sys.executable))),
                ),
            ):
                api = ui.DesktopApi()
                res = api.start_job(values)
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["runtime"]["busy"])

                # Snapshot JSON written for edit_job.py must NOT contain ui_theme
                job_dir = Path(res["runtime"]["jobDir"])
                snap = json.loads((job_dir / ui.SNAPSHOT_PATH).read_text(encoding="utf-8"))
                self.assertNotIn("ui_theme", snap)
                self.assertEqual(snap["job_dir"], str(job_dir))

                # Requesting close while busy must require confirmation
                close_req = api.window_request_close(values)
                self.assertTrue(close_req["needsConfirm"])

                # Wait until running state appears in poll_runtime
                log_offset = 0
                accumulated_log = ""
                saw_running = False
                for _ in range(40):
                    polled = api.poll_runtime(log_offset)
                    accumulated_log += polled["log"]["chunk"]
                    log_offset = polled["log"]["offset"]
                    if polled["state"] == "running":
                        saw_running = True
                        break
                    time.sleep(0.05)
                self.assertTrue(saw_running)
                self.assertIn("假剪辑进程已启动", accumulated_log)

                # Safe stop creates cancel.requested and exits cleanly to cancelled
                stop_res = api.request_stop()
                self.assertTrue(stop_res["ok"])
                self.assertTrue((job_dir / ui.WORK_DIR / "cancel.requested").is_file())

                saw_cancelled = False
                for _ in range(60):
                    polled = api.poll_runtime(log_offset)
                    accumulated_log += polled["log"]["chunk"]
                    log_offset = polled["log"]["offset"]
                    if not polled["busy"] and polled["state"] == "cancelled":
                        saw_cancelled = True
                        break
                    time.sleep(0.05)
                self.assertTrue(saw_cancelled)
                self.assertIn("收到安全停止请求", accumulated_log)

                # Once finished, window_request_close no longer needs confirmation
                close_idle = api.window_request_close(values)
                self.assertFalse(close_idle["needsConfirm"])

    def test_resume_waits_for_fresh_status_and_defers_cancel_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"
            job_dir = root / "job_resume"
            work = job_dir / ui.WORK_DIR
            work.mkdir(parents=True)
            status_path = job_dir / "status.json"
            ui.write_json(status_path, {"id": "r-1", "state": "failed", "progress": 20, "message": "旧失败状态"})
            install = root / "portable"
            runtime = install / ui.RUNTIME_PATH
            runtime.parent.mkdir(parents=True)
            runtime.write_bytes(b"")
            ui.write_json(job_dir / ui.SNAPSHOT_PATH, {"job_dir": str(job_dir), "installation": str(install)})
            ui.write_json(work / "job.json", {"id": "r-1", "status_file": str(status_path), "plan_only": True})

            fake_resume_script = root / "fake_resume.py"
            fake_resume_script.write_text(
                """
import json, pathlib, sys, time
settings_path = pathlib.Path(sys.argv[sys.argv.index('--settings') + 1])
settings = json.loads(settings_path.read_text(encoding='utf-8'))
job_dir = pathlib.Path(settings['job_dir'])
work = job_dir / '工作记录'
status_path = job_dir / 'status.json'
cancel_file = work / 'cancel.requested'
time.sleep(0.35)
status_path.write_text(json.dumps({'id': 'r-1', 'state': 'running', 'progress': 50, 'message': '已进入续跑'}, ensure_ascii=False), encoding='utf-8')
deadline = time.time() + 5
while time.time() < deadline:
    if cancel_file.exists():
        status_path.write_text(json.dumps({'id': 'r-1', 'state': 'cancelled', 'progress': 50, 'message': '续跑已安全停止'}, ensure_ascii=False), encoding='utf-8')
        raise SystemExit(1)
    time.sleep(0.05)
""",
                encoding="utf-8",
            )

            with (
                mock.patch.object(ui, "SETTINGS_PATH", settings_file),
                mock.patch.object(ui, "JOB_SCRIPT", fake_resume_script),
                mock.patch.object(ui, "RUNTIME_PATH", Path("fake_py")),
            ):
                # Point runtime to current python executable
                fake_install = root / "py_inst"
                fake_install.mkdir()
                py_target = fake_install / "fake_py"
                # Copy not needed: patch subprocess.Popen command's executable instead
                orig_popen = ui.subprocess.Popen

                def patched_popen(args, *a, **kw):
                    return orig_popen([sys.executable, *args[1:]], *a, **kw)

                py_target.write_bytes(b"")
                ui.write_json(job_dir / ui.SNAPSHOT_PATH, {"job_dir": str(job_dir), "installation": str(fake_install)})

                with mock.patch.object(ui.subprocess, "Popen", side_effect=patched_popen):
                    api = ui.DesktopApi()
                    loaded = api.load_existing_task_path(str(job_dir))
                    self.assertTrue(loaded["ok"])
                    self.assertEqual(loaded["runtime"]["recoveryAction"]["flag"], "--resume")

                    started = api.resume_job(api._preferences)
                    self.assertTrue(started["ok"], started)
                    self.assertTrue(started["runtime"]["waitingForResumeStatus"])

                    # Request stop BEFORE worker publishes fresh status -> cancel.requested must be deferred!
                    stop_res = api.request_stop()
                    self.assertTrue(stop_res["ok"])
                    self.assertFalse((work / "cancel.requested").exists())

                    # Poll until worker publishes fresh running status -> UI writes cancel.requested -> worker exits cancelled
                    finished = None
                    for _ in range(80):
                        snap = api.poll_runtime(0)
                        if not snap["busy"] and snap["state"] == "cancelled":
                            finished = snap
                            break
                        time.sleep(0.05)
                    self.assertIsNotNone(finished)
                    self.assertTrue((work / "cancel.requested").is_file())
                    self.assertEqual(finished["message"], "续跑已安全停止")

    def test_load_completed_task_preserves_full_episode_detail(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The recorded DRP must be inside this job. Make a portable fixture
            # instead of depending on a previous workstation's absolute path.
            sample_dir = Path(tmp).resolve() / "历史任务"
            project = sample_dir / "成品" / "第4集.drp"
            project.parent.mkdir(parents=True)
            project.touch()
            detail = "已核对本集素材与剪点。" * 16 + "剪辑插件原版"
            binding = {"name": "第4集", "verified": True}
            ui.write_json(sample_dir / "status.json", {
                "state": "completed", "progress": 100, "drp": str(project),
                "episodes": [{"episode": "4", "state": "completed",
                              "message": detail, "binding": binding}],
            })
            with mock.patch.object(ui, "SETTINGS_PATH", Path(tmp) / "界面设置.json"):
                api = ui.DesktopApi()
                res = api.load_existing_task_path(str(sample_dir))
                self.assertTrue(res["ok"], res)
                rt = res["runtime"]
                self.assertEqual(rt["state"], "completed")
                self.assertEqual(len(rt["episodes"]), 1)
                ep = rt["episodes"][0]
                self.assertEqual(ep["name"], "第 4 集")
                # Must NOT truncate long episode details at 147 chars
                self.assertEqual(ep["detail"], detail)
                self.assertEqual(ep["binding"], binding)
                self.assertTrue(rt["hasResultDir"])
                project.unlink()
                self.assertFalse(api.poll_runtime(0)["hasResultDir"])

    def test_save_preferences_and_start_job_do_not_clobber_user_edited_installation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"
            detected_install = root / "detected_portable"
            (detected_install / ui.RUNTIME_PATH).parent.mkdir(parents=True, exist_ok=True)
            (detected_install / ui.RUNTIME_PATH).write_bytes(b"")
            (detected_install / ui.GUI_RUNTIME_PATH).parent.mkdir(parents=True, exist_ok=True)
            (detected_install / ui.GUI_RUNTIME_PATH).write_bytes(b"")

            with (
                mock.patch.object(ui, "SETTINGS_PATH", settings_file),
                mock.patch.object(ui, "default_installation", return_value=str(detected_install)),
            ):
                api = ui.DesktopApi()
                # Initial startup auto-fills detected installation
                self.assertEqual(api._preferences["installation"], str(detected_install))

                # User edits installation to an invalid/empty path: save_preferences MUST preserve it
                custom_bad = str(root / "user_custom_missing")
                res = api.save_preferences({**api._preferences, "installation": custom_bad})
                self.assertTrue(res["ok"])
                self.assertEqual(api._preferences["installation"], custom_bad)
                self.assertFalse(res["environment"]["hasAsrRuntime"])

                # Clearing installation must also stay empty and be rejected by start_job
                cleared = {**api._preferences, "installation": "", "episode_selection": "1", "plan_only": True}
                api.save_preferences(cleared)
                self.assertEqual(api._preferences["installation"], "")
                start_res = api.start_job(cleared)
                self.assertFalse(start_res["ok"])
                self.assertIn("本地组件目录", start_res["error"])

    def test_watch_and_close_respects_cleared_close_when_finished_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "界面设置.json"
            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()
                fake_proc = mock.Mock()
                fake_proc.wait.return_value = 0
                api.process = fake_proc
                api.close_when_finished = False
                with mock.patch.object(api, "_close_window_now") as close_mock:
                    api._watch_and_close(fake_proc)
                    close_mock.assert_not_called()

                # When close_when_finished IS True, repeated window_request_close reports alreadyStopping
                api.close_when_finished = True
                req = api.window_request_close()
                self.assertFalse(req["needsConfirm"])
                self.assertTrue(req.get("alreadyStopping"))

                with mock.patch.object(api, "_close_window_now") as close_mock:
                    api._watch_and_close(fake_proc)
                    close_mock.assert_called_once()

    def test_close_window_now_is_idempotent_under_concurrent_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "界面设置.json"
            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()
                api.close_when_finished = True

                destroy_events = []
                destroy_done = threading.Event()
                fake_window = mock.Mock()

                def _destroy():
                    destroy_events.append(1)
                    destroy_done.set()

                fake_window.destroy.side_effect = _destroy
                api.attach_window(fake_window)

                persist_calls = []
                orig_persist = api._persist_preferences

                def _counting_persist(*args, **kwargs):
                    persist_calls.append(1)
                    return orig_persist(*args, **kwargs)

                with mock.patch.object(api, "_persist_preferences", side_effect=_counting_persist):
                    barrier = threading.Barrier(8)
                    threads = [
                        threading.Thread(
                            target=lambda: (barrier.wait(), api._close_window_now())
                        )
                        for _ in range(8)
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=5)

                    self.assertTrue(destroy_done.wait(timeout=3))
                    time.sleep(0.05)

                    self.assertTrue(api._allow_close)
                    self.assertFalse(api.close_when_finished)
                    self.assertEqual(len(persist_calls), 1)
                    self.assertEqual(len(destroy_events), 1)

                    # Subsequent native closing callback must return True without double-saving
                    self.assertTrue(api.handle_native_closing())
                    self.assertEqual(len(persist_calls), 1)

    def test_start_job_and_resume_job_return_refreshed_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"
            install = root / "portable"
            (install / ui.RUNTIME_PATH).parent.mkdir(parents=True, exist_ok=True)
            (install / ui.RUNTIME_PATH).write_bytes(b"")
            resolve_home = root / "resolve"
            resolve_home.mkdir()
            (resolve_home / "fusionscript.dll").write_bytes(b"")
            script = root / "script.txt"
            script.write_text("demo", encoding="utf-8")
            media = root / "media"
            media.mkdir()
            output = root / "output"
            output.mkdir()

            fake_job_script = root / "quick_exit_job.py"
            fake_job_script.write_text("raise SystemExit(0)\n", encoding="utf-8")

            with (
                mock.patch.object(ui, "SETTINGS_PATH", settings_file),
                mock.patch.object(ui, "JOB_SCRIPT", fake_job_script),
                mock.patch.object(ui, "default_installation", return_value=""),
                mock.patch.object(ui, "default_resolve_home", return_value=""),
            ):
                api = ui.DesktopApi()
                self.assertFalse(api.get_initial_state()["environment"]["hasAsrRuntime"])

                # User fills installation + resolve_home and hits start_job immediately (missing script -> error)
                partial_values = {
                    **ui.DEFAULT_VALUES,
                    "installation": str(install),
                    "resolve_home": str(resolve_home),
                    "episode_selection": "1",
                    "script": "",
                    "media_root": str(media),
                    "output_root": str(output),
                    "plan_only": False,
                }
                err_res = api.start_job(partial_values)
                self.assertFalse(err_res["ok"])
                self.assertIn("environment", err_res)
                self.assertTrue(err_res["environment"]["hasAsrRuntime"])
                self.assertTrue(err_res["environment"]["hasResolve"])

                # Success path also returns refreshed environment
                full_values = {**partial_values, "script": str(script)}
                orig_popen = ui.subprocess.Popen
                with mock.patch.object(
                    ui.subprocess,
                    "Popen",
                    side_effect=lambda args, *a, **kw: orig_popen([sys.executable, *args[1:]], *a, **kw),
                ):
                    ok_res = api.start_job(full_values)
                    self.assertTrue(ok_res["ok"], ok_res)
                    self.assertIn("environment", ok_res)
                    self.assertTrue(ok_res["environment"]["hasAsrRuntime"])
                    self.assertTrue(ok_res["environment"]["hasResolve"])
                    if api.process is not None:
                        api.process.wait(timeout=5)
                        api.poll_runtime(0)

                # resume_job returns refreshed environment even when clearing resolve_home
                resume_res = api.resume_job({**full_values, "resolve_home": ""})
                self.assertFalse(resume_res["ok"])
                self.assertIn("environment", resume_res)
                self.assertFalse(resume_res["environment"]["hasResolve"])

    def test_window_set_theme_updates_preferences_under_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "界面设置.json"
            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()

                lock_entries = []
                real_lock = api._lock

                class TrackingLock:
                    def __enter__(self):
                        real_lock.acquire()
                        lock_entries.append("enter")
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        real_lock.release()
                        return False

                api._lock = TrackingLock()
                res_light = api.window_set_theme("light")
                self.assertTrue(res_light["ok"])
                self.assertEqual(api._preferences["ui_theme"], "light")
                self.assertGreaterEqual(len(lock_entries), 1)

                res_invalid = api.window_set_theme("invalid-theme")
                self.assertTrue(res_invalid["ok"])
                self.assertEqual(api._preferences["ui_theme"], "dark")
                self.assertGreaterEqual(len(lock_entries), 2)

                # Concurrent theme flips + save_preferences should not raise or corrupt state
                api._lock = real_lock
                errors = []

                def _worker(idx):
                    try:
                        for step in range(25):
                            mode = "light" if (idx + step) % 2 == 0 else "dark"
                            api.window_set_theme(mode)
                            if step % 5 == 0:
                                api.save_preferences({"ui_theme": mode})
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5)
                self.assertEqual(errors, [])
                self.assertIn(api._preferences["ui_theme"], ("dark", "light"))

    def test_loading_task_without_log_file_emits_reset_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_file = root / "界面设置.json"

            task_a = root / "task_a"
            (task_a / ui.WORK_DIR).mkdir(parents=True)
            ui.write_json(task_a / "status.json", {"id": "a", "state": "completed", "progress": 100, "message": "A"})
            (task_a / ui.WORK_DIR / ui.LOG_NAME).write_text("line A1\nline A2\n", encoding="utf-8")

            task_b = root / "task_b"
            (task_b / ui.WORK_DIR).mkdir(parents=True)
            ui.write_json(task_b / "status.json", {"id": "b", "state": "failed", "progress": 0, "message": "B"})
            # Intentionally no 运行日志.txt in task_b

            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()
                res_a = api.load_existing_task_path(str(task_a))
                self.assertTrue(res_a["ok"])
                self.assertTrue(res_a["runtime"]["log"]["reset"])
                self.assertIn("line A1", res_a["runtime"]["log"]["chunk"])

                res_b = api.load_existing_task_path(str(task_b))
                self.assertTrue(res_b["ok"])
                self.assertTrue(res_b["runtime"]["log"]["reset"])
                self.assertEqual(res_b["runtime"]["log"]["chunk"], "")
                self.assertEqual(res_b["runtime"]["log"]["offset"], 0)

                # Subsequent poll while task_b still lacks a log file must NOT emit spurious repeated resets
                polled = api.poll_runtime(0)
                self.assertFalse(polled["log"]["reset"])
                self.assertEqual(polled["log"]["chunk"], "")

                # Once task_b's log file appears, reading it emits reset=True with the new content
                (task_b / ui.WORK_DIR / ui.LOG_NAME).write_text("line B1\n", encoding="utf-8")
                polled2 = api.poll_runtime(0)
                self.assertTrue(polled2["log"]["reset"])
                self.assertEqual(polled2["log"]["chunk"], "line B1\n")

    def test_native_acrylic_backdrop_and_window_bounds_contract(self):
        self.assertEqual(ui.WINDOW_SHADOW_PAD, 0)
        self.assertEqual(ui.WINDOW_CORNER_RADIUS, 24)
        self.assertGreaterEqual(ui.SHADOW_HALO_PAD, 28)
        self.assertEqual(ui.DEFAULT_WINDOW_SIZE, (1180, 760))
        self.assertEqual(ui.MIN_WINDOW_SIZE, (960, 640))
        self.assertEqual(ui._ACCENT_FLAG_RESPECT_RGN, 0x10)
        self.assertEqual(ui._ACCENT_FLAG_COLOR_AND_RGN, 0x12)
        self.assertEqual(ui._ACRYLIC_TINT_DARK >> 24, 1)
        self.assertEqual(ui._ACRYLIC_TINT_LIGHT >> 24, 1)

        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "界面设置.json"
            with mock.patch.object(ui, "SETTINGS_PATH", settings_file):
                api = ui.DesktopApi()
                backdrop = api.get_desktop_backdrop()
                self.assertTrue(backdrop["ok"])
                self.assertEqual(backdrop["mode"], "acrylic")
                self.assertEqual(backdrop["nativeMaterial"], "pending")
                self.assertIsInstance(backdrop["osBuild"], int)

    def test_build_ui_update_source_hygiene_passes(self):
        spec = importlib.util.spec_from_file_location(
            "autoedit_build_ui_update",
            ROOT / "benchmarks" / "build_ui_update.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        mod.verify_source_hygiene()


class ScoreWorkspaceBridgeTests(unittest.TestCase):
    def setUp(self):
        self.app = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(sys, "path", sys.path.copy()))
        self.enterContext(mock.patch.object(ui, "APP_DIR", self.app))
        self.enterContext(mock.patch.object(ui, "SETTINGS_PATH", self.app / "界面设置.json"))
        self.detect_installation = self.enterContext(mock.patch.object(ui, "default_installation", return_value=""))
        self.detect_resolve = self.enterContext(mock.patch.object(ui, "default_resolve_home", return_value=""))
        self.api = ui.DesktopApi()
        self.work_root = self.app / "数据" / "配乐音效任务"

    def _registered_job(self):
        job_id = "a" * 32
        work = self.work_root / job_id
        work.mkdir(parents=True)
        ui.write_json(work / "request.json", {"job_id": job_id})
        ui.write_json(work / "status.json", {"job_id": job_id, "state": "running"})
        ui.write_json(self.work_root / "active.json", {"job_id": job_id, "pid": 1234, "process_token": "worker"})
        return job_id, work

    def test_context_and_start_use_current_paths_without_persisting_them(self):
        self.api._preferences.update(installation="保存的组件", resolve_home="保存的 Resolve")
        client = mock.Mock()
        self.api._score_workspace = client
        self.api.score_workspace_request("context")
        client.request.assert_called_once_with("context", {}, "保存的组件", "保存的 Resolve")

        payload = {"project_id": "工程", "timeline_id": "时间线", "installation": ' "新组件" ',
                   "resolve_home": "新 Resolve"}
        self.api.score_workspace_request("start", payload)
        client.request.assert_called_with("start", {"project_id": "工程", "timeline_id": "时间线"},
                                          "新组件", "新 Resolve")
        self.assertEqual(self.api._preferences["installation"], "保存的组件")
        self.assertIn("installation", payload)
        self.assertFalse(ui.SETTINGS_PATH.exists())

        self.detect_installation.return_value = "探测到的组件"
        self.detect_resolve.return_value = "探测到的 Resolve"
        self.api.score_workspace_request("overview", {"installation": "", "resolve_home": None})
        client.request.assert_called_with("overview", {}, "探测到的组件", "探测到的 Resolve")

    def test_reconnect_finds_active_score_and_blocks_conflicting_actions(self):
        idle = self.api.score_workspace_request("status")
        self.assertEqual(idle, {"ok": True, "data": None, "busy": False, "active_job_id": None})
        self.assertFalse(self.work_root.exists())

        job_id, _ = self._registered_job()
        reopened = ui.DesktopApi()
        with mock.patch("engine.score_workspace._live_process_token", return_value="worker"):
            active = reopened.score_workspace_request("status")
            self.assertTrue(active["ok"], active)
            self.assertTrue(active["busy"])
            self.assertEqual(active["active_job_id"], job_id)
            self.assertEqual(active["data"]["job_id"], job_id)
            self.assertIn("配乐音效", reopened.start_job({})["error"])
            self.assertIn("配乐音效", reopened.resume_job({})["error"])
            self.assertIn("无法载入", reopened.load_existing_task_path(self.app)["error"])
            self.assertIn("无法载入", reopened.load_existing_task()["error"])
            self.assertIn("配乐音效", reopened.subtitle_workspace("start", {})["error"])
        with mock.patch("engine.score_workspace._live_process_token", return_value=None):
            self.assertFalse(reopened.score_workspace_request("status")["busy"])
            self.assertFalse(reopened.window_request_close()["needsConfirm"])

    def test_score_start_waits_for_edit_and_subtitle_tasks(self):
        payload = {"project_id": "工程", "timeline_id": "时间线"}
        self.api.process = mock.Mock()
        blocked = self.api.score_workspace_request("start", payload)
        self.assertFalse(blocked["ok"])
        self.assertIn("剪辑任务", blocked["error"])
        self.api.process = None
        self.api._subtitle_workspace = SimpleNamespace(busy=True, process=mock.Mock())
        self.api._subtitle_workspace.process.poll.return_value = None
        blocked = self.api.score_workspace_request("start", payload)
        self.assertFalse(blocked["ok"])
        self.assertIn("字幕尾帧任务", blocked["error"])
        self.assertFalse(self.work_root.exists())

    def test_two_windows_serialize_all_submissions_until_edit_exits(self):
        first, second = self.api, ui.DesktopApi()
        proc = mock.Mock()
        proc.poll.return_value = None
        values = {"output_root": str(self.app / "out")}
        with (mock.patch.object(ui, "validated_settings", return_value=(values, "test-python")),
              mock.patch.object(ui, "probe_environment", return_value={}),
              mock.patch.object(ui.subprocess, "Popen", return_value=proc) as launch):
            self.assertTrue(first.start_job({})["ok"])
            try:
                for attempt in (second.start_job({}), second.resume_job({}),
                                second.score_workspace_request("start", {}),
                                second.subtitle_workspace("commit", {})):
                    self.assertFalse(attempt["ok"])
                    self.assertIn("其他工作台窗口", attempt["error"])
                self.assertEqual(launch.call_count, 1)
                self.assertFalse(self.work_root.exists())
                self.assertEqual(len(list((self.app / "out").iterdir())), 1)
            finally:
                proc.poll.return_value = 0
                first.poll_runtime()
            self.assertIsNone(first._task_lock)
            self.assertTrue(second.start_job({})["ok"])
            second.poll_runtime()
            self.assertEqual(launch.call_count, 2)

    def test_subtitle_lock_released_when_poll_reports_idle(self):
        other = ui.DesktopApi()
        client = self.api._subtitle_workspace = mock.Mock()
        client.process.poll.return_value = None
        client.request.return_value = {"ok": True}
        client.busy = True
        self.assertTrue(self.api.subtitle_workspace("start", {})["ok"])
        try:
            self.assertIn("其他工作台窗口", other.start_job({})["error"])
        finally:
            client.busy = False
            self.api.subtitle_workspace("poll", {})
        self.assertIsNone(self.api._task_lock)
        with mock.patch.object(ui, "validated_settings", side_effect=ValueError("未选择剧本")):
            self.assertEqual(other.start_job({})["error"], "未选择剧本")
        self.assertIsNone(other._task_lock)

    def test_unreadable_status_does_not_hide_a_registered_live_worker(self):
        job_id, work = self._registered_job()
        ui.write_json(work / "status.json", {})
        with mock.patch("engine.score_workspace._live_process_token", return_value="worker"):
            activity = self.api.score_workspace_request("status")
            self.assertFalse(activity["ok"])
            self.assertTrue(activity["busy"])
            self.assertEqual(activity["active_job_id"], job_id)
            self.assertTrue(self.api.window_request_close()["needsConfirm"])
            self.assertFalse(self.api.window_confirm_stop_and_close()["ok"])
            self.assertFalse(self.api.close_when_finished)

    def test_owned_worker_still_blocks_when_registration_disappears(self):
        job_id, work = self._registered_job()
        with mock.patch("engine.score_workspace._live_process_token", return_value="worker"):
            self.assertTrue(self.api.score_workspace_request("status")["busy"])
        proc = mock.Mock()
        proc.poll.return_value = None
        self.api._score_workspace._worker = (work, proc)
        (self.work_root / "active.json").unlink()
        with mock.patch.object(self.api, "_start_worker") as launch:
            status = self.api.score_workspace_request("status")
            self.assertEqual(status["active_job_id"], job_id)
            self.assertTrue(status["busy"])
            self.assertFalse(self.api.start_job({})["ok"])
            self.assertFalse(self.api.subtitle_workspace("start", {})["ok"])
            self.assertTrue(self.api.window_request_close()["needsConfirm"])
            launch.assert_not_called()
        proc.poll.return_value = 0
        self.assertFalse(self.api.score_workspace_request("status")["busy"])

    def test_corrupt_registration_blocks_competing_work_and_recovers(self):
        job_id, work = self._registered_job()
        registration = self.work_root / "active.json"
        saved = registration.read_bytes()
        registration.write_bytes(b'{')
        for action in ("status", "context", "start"):
            activity = self.api.score_workspace_request(action, {})
            self.assertFalse(activity["ok"])
            self.assertTrue(activity["busy"])
            self.assertTrue(activity["status_unknown"])
            self.assertIsNone(activity["active_job_id"])
        self.assertIn("核实", self.api.start_job({})["error"])
        self.assertIn("核实", self.api.subtitle_workspace("overview", {})["error"])
        self.assertEqual(registration.read_bytes(), b'{')
        self.assertFalse((work / "cancel.requested").exists())
        registration.write_bytes(saved)
        with mock.patch("engine.score_workspace._live_process_token", return_value="worker"):
            status = self.api.score_workspace_request("status")
            self.assertTrue(status["ok"])
            self.assertEqual(status["active_job_id"], job_id)

    def test_inaccessible_registration_allows_idle_close_without_cancel(self):
        _, work = self._registered_job()
        with mock.patch("engine.score_workspace._read_launch", side_effect=PermissionError("locked")):
            self.assertTrue(self.api.score_workspace_request("status")["busy"])
            self.assertFalse(self.api.window_request_close()["needsConfirm"])
        self.assertFalse((work / "cancel.requested").exists())

    def test_lock_error_preserves_known_live_worker_identity(self):
        job_id, work = self._registered_job()
        with mock.patch("engine.score_workspace._live_process_token", return_value="worker"):
            self.api.score_workspace_request("status")
        proc = mock.Mock()
        proc.poll.return_value = None
        self.api._score_workspace._worker = (work, proc)
        with mock.patch("engine.score_workspace._workspace_lock", side_effect=PermissionError("locked")):
            status = self.api.score_workspace_request("status")
            self.assertTrue(status["busy"])
            self.assertTrue(status["status_unknown"])
            self.assertEqual(status["active_job_id"], job_id)
            self.assertTrue(self.api.window_request_close()["needsConfirm"])

    def test_close_requests_cancellation_and_waits_for_registered_process_to_exit(self):
        job_id, work = self._registered_job()
        exited = threading.Event()
        terminal_status_written = threading.Event()
        verified_liveness_after_terminal_status = threading.Event()

        def token(_pid):
            if terminal_status_written.is_set():
                verified_liveness_after_terminal_status.set()
            return None if exited.is_set() else "worker"

        destroyed = threading.Event()
        window = mock.Mock()
        window.destroy.side_effect = destroyed.set
        with mock.patch("engine.score_workspace._live_process_token", side_effect=token):
            self.assertFalse(self.api.handle_native_closing())
            self.api.attach_window(window)
            self.assertTrue(self.api.window_request_close()["needsConfirm"])
            try:
                stop = self.api.window_confirm_stop_and_close()
                self.assertTrue(stop["ok"], stop)
                self.assertTrue((work / "cancel.requested").is_file())
                ui.write_json(work / "status.json", {"job_id": job_id, "state": "cancelled"})
                terminal_status_written.set()
                self.assertTrue(verified_liveness_after_terminal_status.wait(timeout=3))
                self.assertTrue(self.api.window_request_close().get("alreadyStopping"))
                self.assertFalse(self.api.handle_native_closing())
                self.assertFalse(destroyed.is_set())
                self.assertTrue(self.api.score_workspace_request("poll", {"job_id": job_id})["busy"])
            finally:
                exited.set()
                finished = destroyed.wait(timeout=3)
                with self.api._lock:
                    self.api.close_when_finished = False
            self.assertTrue(finished)
            window.destroy.assert_called_once()

    def test_missing_component_returns_a_bridge_error(self):
        with mock.patch.dict(sys.modules, {"engine.score_workspace": None}):
            response = self.api.score_workspace_request("status")
            self.assertTrue(ui.DesktopApi().handle_native_closing())
            self.assertFalse(self.api.window_request_close()["needsConfirm"])
        self.assertFalse(response["ok"])
        self.assertFalse(response["busy"])
        self.assertIsNone(response["active_job_id"])
        self.assertIn("组件缺失", response["error"])


class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        self.handlers.remove(handler)
        return self

    def fire(self, sender):
        for handler in tuple(self.handlers):
            handler(sender, None)


@unittest.skipUnless(sys.platform == "win32", "Windows window-backdrop API contracts")
class WindowBackdropTests(unittest.TestCase):
    def setUp(self):
        import winreg

        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(ui, "SETTINGS_PATH", Path(directory) / "settings.json"))
        self.os_build = self.enterContext(mock.patch.object(ui, "_win_build_number", return_value=19045))
        self.enterContext(mock.patch.object(winreg, "OpenKey"))
        self.registry_query = self.enterContext(
            mock.patch.object(winreg, "QueryValueEx", return_value=(0, winreg.REG_DWORD))
        )
        self.api = ui.DesktopApi()
        self.hwnd = 0x12345
        self.form = mock.Mock(
            Handle=SimpleNamespace(ToInt64=lambda: self.hwnd),
            Width=1180,
            Height=760,
            ClientSize=SimpleNamespace(Width=1180, Height=760),
            IsDisposed=False,
            IsHandleCreated=True,
            InvokeRequired=False,
            UseRedirectionBitmap=False,
        )
        for event in (
            "ResizeBegin", "ResizeEnd", "LocationChanged", "SizeChanged",
            "VisibleChanged", "DpiChanged", "Activated", "HandleCreated",
            "HandleDestroyed", "FormClosed", "Disposed",
        ):
            setattr(self.form, event, _Event())
        self.api.attach_window(SimpleNamespace(native=self.form))
        self.scale = self.enterContext(mock.patch.object(self.api, "_dpi_scale", return_value=1.0))
        self.shadow = mock.Mock()
        self.enterContext(mock.patch.object(self.api, "_shadow_halo", self.shadow))

        self.target = mock.Mock(IsDisposed=False)
        self.create_target = mock.Mock(return_value=self.target)
        self.wuc_types = self.enterContext(mock.patch.object(
            ui, "_ensure_wuc_types",
            return_value=SimpleNamespace(AppBackdropTarget=self.create_target),
        ))
        self.system_events = SimpleNamespace(UserPreferenceChanged=_Event())
        self.enterContext(mock.patch.dict(sys.modules, {
            "System": SimpleNamespace(IntPtr=int, Action=lambda callback: callback),
            "System.Drawing": SimpleNamespace(
                Color=SimpleNamespace(Black="black", Transparent="transparent"),
                ColorTranslator=SimpleNamespace(FromHtml=lambda color: color.upper()),
            ),
            "Microsoft.Win32": SimpleNamespace(
                SystemEvents=self.system_events,
                UserPreferenceChangedEventHandler=lambda callback: callback,
            ),
        }))

        self.native_calls = []
        self.native_hwnds = []
        self.dwm_attributes = {}
        self.reject_acrylic = False

        def set_attribute(_hwnd, attribute, value, _size):
            self.dwm_attributes[attribute] = value._obj.value
            return 0

        def set_accent(hwnd, data_ptr):
            data = data_ptr._obj
            policy = ui._ACCENT_POLICY.from_address(data.Data)
            self.native_calls.append(
                ("accent", data.Attribute, policy.AccentState, policy.AccentFlags, policy.GradientColor)
            )
            self.native_hwnds.append(hwnd)
            return int(not (policy.AccentState == 4 and self.reject_acrylic))

        def set_region(hwnd, region, _redraw):
            self.native_calls.append(("region", region))
            self.native_hwnds.append(hwnd)
            return 1

        def restore_redirection():
            self.form.UseRedirectionBitmap = True
            self.hwnd = 0x12346
            self.native_calls.append(("redirection", self.hwnd))

        self.form.RestoreRedirectionBitmap.side_effect = restore_redirection
        dwm = mock.Mock(
            DwmSetWindowAttribute=mock.Mock(side_effect=set_attribute),
            DwmExtendFrameIntoClientArea=mock.Mock(return_value=0),
        )
        user32 = mock.Mock(
            SetWindowCompositionAttribute=mock.Mock(side_effect=set_accent),
            SetWindowRgn=mock.Mock(side_effect=set_region),
            IsIconic=mock.Mock(return_value=0),
        )
        self.gdi = mock.Mock(CreateRoundRectRgn=mock.Mock(return_value=0x321))
        self.enterContext(mock.patch.object(ui.ctypes, "windll", SimpleNamespace(dwmapi=dwm, user32=user32)))
        self.enterContext(mock.patch.object(ui, "_GLASS_USER32", user32))
        self.enterContext(mock.patch.object(ui, "_GLASS_GDI32", self.gdi))

    def test_win10_wuc_resizes_at_current_dpi_without_region_or_drag_accent(self):
        self.api._bind_drag_guard(self.form)
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.create_target.assert_called_once_with(self.hwnd)
        self.target.Sync.assert_called_with(1180, 760, 24.0, False)

        self.form.ResizeBegin.fire(self.form)
        self.form.ClientSize.Width = self.form.Width = 1440
        self.form.ClientSize.Height = self.form.Height = 900
        self.form.SizeChanged.fire(self.form)
        self.target.Sync.assert_called_with(1440, 900, 24.0, False)
        self.scale.return_value = 1.5
        self.form.DpiChanged.fire(self.form)
        self.target.Sync.assert_called_with(1440, 900, 36.0, False)
        self.form.ResizeEnd.fire(self.form)

        self.api._is_maximized = True
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.assertTrue(self.target.Sync.call_args.args[3])
        self.shadow.sync.assert_called_with(
            self.form, scale=1.5, dark=True, maximized=True, dragging=False
        )
        self.api._is_maximized = False
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.target.Sync.assert_called_with(1440, 900, 36.0, False)

        self.assertEqual(self.native_calls, [])
        self.assertEqual(self.dwm_attributes[2], 1)
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "app-composition")
        self.gdi.CreateRoundRectRgn.assert_not_called()
        self.create_target.assert_called_once()

    def test_app_material_stays_active_with_windows_transparency_disabled(self):
        self.api._bind_drag_guard(self.form)
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.target.Sync.assert_called_once_with(1180, 760, 24.0, False)
        self.assertEqual(self.dwm_attributes[20], 1)

        self.assertTrue(self.api.window_set_theme("light")["ok"])
        self.system_events.UserPreferenceChanged.fire(self.form)
        self.form.BeginInvoke.assert_called_once()
        self.form.BeginInvoke.call_args.args[0]()
        self.registry_query.assert_not_called()
        self.assertEqual(self.native_calls, [])
        self.assertEqual(self.dwm_attributes[20], 0)
        self.assertEqual(self.form.webview.DefaultBackgroundColor, "transparent")
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "app-composition")
        self.create_target.assert_called_once()
        self.target.Dispose.assert_not_called()

    def test_window_close_releases_material_and_drops_queued_preference_refresh(self):
        self.api._bind_drag_guard(self.form)
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.system_events.UserPreferenceChanged.fire(self.form)
        queued_refresh = self.form.BeginInvoke.call_args.args[0]
        self.form.FormClosed.fire(self.form)
        self.target.Dispose.assert_called_once_with()
        self.create_target.ShutdownDispatcherQueue.assert_called_once_with()
        self.shadow.dispose.assert_called_once_with()
        self.assertFalse(self.system_events.UserPreferenceChanged.handlers)
        self.target.Sync.reset_mock()
        queued_refresh()
        self.system_events.UserPreferenceChanged.fire(self.form)
        self.target.Sync.assert_not_called()
        self.create_target.assert_called_once()

    def test_win10_fallback_applies_region_first_and_restores_acrylic_after_drag(self):
        self.form.UseRedirectionBitmap = True
        self.api._bind_drag_guard(self.form)
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.gdi.CreateRoundRectRgn.assert_called_once_with(0, 0, 1181, 761, 48, 48)
        self.assertEqual(self.native_calls, [
            ("region", 0x321),
            ("accent", 19, 4, 0x12, ui._ACRYLIC_TINT_DARK),
        ])
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "legacy-acrylic")
        self.form.ResizeBegin.fire(self.form)
        self.assertEqual(self.native_calls[-1], ("accent", 19, 3, 0x10, 0))
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "legacy-blur")
        self.form.ResizeEnd.fire(self.form)
        self.assertEqual(self.native_calls[-1], ("accent", 19, 4, 0x12, ui._ACRYLIC_TINT_DARK))

        self.api.window_set_theme("light")
        self.native_calls.clear()
        self.api._is_maximized = True
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.assertEqual(self.native_calls, [
            ("region", None),
            ("accent", 19, 4, 0x12, ui._ACRYLIC_TINT_LIGHT),
        ])

    def test_win10_target_creation_failure_falls_back_to_region_and_acrylic(self):
        self.create_target.side_effect = OSError("CreateDesktopWindowTarget failed")
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.assertEqual(self.native_calls, [
            ("redirection", 0x12346),
            ("region", 0x321),
            ("accent", 19, 4, 0x12, ui._ACRYLIC_TINT_DARK),
        ])
        self.assertEqual(self.native_hwnds, [0x12346, 0x12346])
        self.assertTrue(self.form.UseRedirectionBitmap)
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "legacy-acrylic")

    def test_win10_wuc_unavailable_and_acrylic_rejected_uses_solid_backing(self):
        self.wuc_types.return_value = None
        self.reject_acrylic = True
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.assertEqual(self.native_calls, [
            ("redirection", 0x12346),
            ("region", 0x321),
            ("accent", 19, 4, 0x12, ui._ACRYLIC_TINT_DARK),
            ("accent", 19, 0, 0, 0),
        ])
        self.assertEqual(self.native_hwnds, [0x12346, 0x12346, 0x12346])
        self.assertEqual(self.form.webview.DefaultBackgroundColor, "#111216")
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "solid")
        self.assertTrue(self.api.window_set_theme("light")["ok"])
        self.assertEqual(self.form.webview.DefaultBackgroundColor, "#F4F3EF")

    def test_win10_wuc_unavailable_and_region_rejected_uses_solid_backing(self):
        self.wuc_types.return_value = None
        self.gdi.CreateRoundRectRgn.return_value = 0
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.assertEqual(self.native_calls, [
            ("redirection", 0x12346),
            ("accent", 19, 0, 0, 0),
        ])
        self.assertEqual(self.form.webview.DefaultBackgroundColor, "#111216")
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "solid")

    def test_win11_keeps_native_window_rounding_and_app_backdrop(self):
        self.os_build.return_value = 22631
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.assertEqual(self.dwm_attributes[2], 1)
        self.assertEqual(self.dwm_attributes[33], 2)
        self.assertEqual(self.dwm_attributes[38], 1)
        self.api._is_maximized = True
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.assertEqual(self.dwm_attributes[33], 1)
        self.assertEqual(self.native_calls, [])
        self.create_target.assert_called_once()
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "app-composition")

    def test_win11_wuc_unavailable_falls_back_to_native_dwm_backdrop(self):
        self.os_build.return_value = 22631
        self.form.UseRedirectionBitmap = True
        self.api._sync_window_backdrop_and_shape(self.form, refresh_wca=True)
        self.assertEqual(self.dwm_attributes[2], 2)
        self.assertEqual(self.dwm_attributes[33], 2)
        self.assertEqual(self.dwm_attributes[38], 3)
        self.api._is_maximized = True
        self.api._sync_window_backdrop_and_shape(self.form, force_rgn=True, refresh_wca=True)
        self.assertEqual(self.dwm_attributes[33], 1)
        self.assertEqual(self.native_calls, [])
        self.create_target.assert_not_called()
        self.shadow.sync.assert_not_called()
        self.assertEqual(self.api.get_desktop_backdrop()["nativeMaterial"], "system-acrylic")


@unittest.skipUnless(sys.platform == "win32", "Windows WUC and GDI+ runtime contracts")
class WindowBackdropRuntimeTests(unittest.TestCase):
    def setUp(self):
        try:
            import clr
        except ImportError:
            self.skipTest("pythonnet (clr) not installed in this Python interpreter")
        clr.AddReference("System.Drawing")

    def test_hidden_app_backdrop_resize_maximize_restore_and_disposal(self):
        if ui._win_build_number() < 17763:
            self.skipTest("The application backdrop needs Windows build 17763 or later")
        wuc_mod = ui._ensure_wuc_types()
        self.assertIsNotNone(wuc_mod, f"WUC C# bridge failed to compile: {ui._WUC_STATE.get('error')}")

        from System.Threading import ApartmentState, Thread, ThreadStart

        probe = {}

        def read_geometry(target):
            return (
                target.OffsetX, target.OffsetY, target.GeomWidth, target.GeomHeight,
                target.CornerRadiusX, target.CornerRadiusY,
            )

        def run_on_sta():
            form = None
            target = None
            try:
                form = wuc_mod.NoRedirForm()
                hwnd = form.Handle.ToInt64()
                ex_style = ui._GLASS_USER32.GetWindowLongPtrW(hwnd, -20) or 0
                probe["noredir"] = bool(ex_style & 0x00200000)
                target = wuc_mod.AppBackdropTarget(form.Handle)
                target.Sync(1180, 760, 24.0, False)
                probe["normal"] = read_geometry(target)
                target.Sync(1440, 900, 36.0, False)
                probe["resized"] = read_geometry(target)
                target.Sync(1500, 920, 36.0, True)
                probe["maximized"] = read_geometry(target)
                target.Sync(1440, 900, 36.0, False)
                probe["restored"] = read_geometry(target)
            except Exception as exc:
                probe["error"] = repr(exc)
            finally:
                try:
                    if target is not None:
                        target.Dispose()
                        probe["disposed"] = target.IsDisposed
                    if form is not None:
                        form.RestoreRedirectionBitmap()
                        replacement = form.Handle.ToInt64()
                        ex_style = ui._GLASS_USER32.GetWindowLongPtrW(replacement, -20) or 0
                        probe["restored_redirection"] = (
                            form.UseRedirectionBitmap,
                            replacement != hwnd,
                            bool(ex_style & 0x00200000),
                        )
                    wuc_mod.AppBackdropTarget.ShutdownDispatcherQueue()
                except Exception as exc:
                    probe["cleanup_error"] = repr(exc)
                finally:
                    if form is not None:
                        form.Dispose()

        thread = Thread(ThreadStart(run_on_sta))
        thread.IsBackground = True
        thread.SetApartmentState(ApartmentState.STA)
        thread.Start()
        self.assertTrue(thread.Join(15000), "Hidden WUC creation and disposal timed out")
        self.assertNotIn("error", probe, probe)
        self.assertNotIn("cleanup_error", probe, probe)
        self.assertTrue(probe["noredir"])
        self.assertEqual(probe["normal"], (0.5, 0.5, 1179.0, 759.0, 23.5, 23.5))
        self.assertEqual(probe["resized"], (0.5, 0.5, 1439.0, 899.0, 35.5, 35.5))
        self.assertEqual(probe["maximized"], (0.0, 0.0, 1500.0, 920.0, 0.0, 0.0))
        self.assertEqual(probe["restored"], (0.5, 0.5, 1439.0, 899.0, 35.5, 35.5))
        self.assertTrue(probe["disposed"])
        self.assertEqual(probe["restored_redirection"], (True, True, False))

    def test_24px_shadow_bitmap_has_transparent_edges_and_feathered_rim(self):
        from System.Drawing import Rectangle
        from System.Drawing.Imaging import ImageLockMode, PixelFormat

        for dark_mode in (True, False):
            with self.subTest(dark=dark_mode):
                bmp = ui._build_rounded_shadow_bitmap(1180, 760, 24, 32, dark=dark_mode)
                try:
                    width, height = bmp.Width, bmp.Height
                    self.assertEqual((width, height), (1244, 824))
                    data = bmp.LockBits(
                        Rectangle(0, 0, width, height), ImageLockMode.ReadOnly, PixelFormat.Format32bppPArgb
                    )
                    try:
                        stride = data.Stride
                        raw = ui.ctypes.string_at(data.Scan0.ToInt64(), stride * height)
                    finally:
                        bmp.UnlockBits(data)

                    def pixel_at(x, y):
                        start = y * stride + x * 4
                        return raw[start:start + 4]

                    clear = b"\0" * 4
                    for x in range(width):
                        self.assertEqual(pixel_at(x, 0), clear)
                        self.assertEqual(pixel_at(x, height - 1), clear)
                    for y in range(height):
                        self.assertEqual(pixel_at(0, y), clear)
                        self.assertEqual(pixel_at(width - 1, y), clear)
                    self.assertEqual(pixel_at(width // 2, height // 2), clear)
                    self.assertEqual(pixel_at(56, 56), clear)
                    self.assertEqual(pixel_at(width // 2, height - 34), clear)

                    inner_rim = pixel_at(width // 2, height - 33)[3]
                    outer_rim = pixel_at(width // 2, height - 32)[3]
                    self.assertGreater(inner_rim, 0)
                    self.assertGreater(outer_rim, inner_rim)
                    self.assertEqual(pixel_at(95, height - 31), pixel_at(96, height - 31))
                    self.assertEqual(pixel_at(31, 105), pixel_at(31, 106))
                finally:
                    bmp.Dispose()


if __name__ == "__main__":
    unittest.main()
