"""Check bundled model metadata before a new local job without touching any weights."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import edit_job
from engine import bundled_readiness as readiness
from engine import model_policy


class BundledReadinessTests(unittest.TestCase):
    def setUp(self):
        self.top = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.app = self.top / "源码"
        self.enterContext(patch.object(edit_job, "ROOT", self.app))
        self.root = self.top / "便携 组件"
        self.folder = self.root / "autoedit/qwen4"
        self.profile = self.folder / "profile.json"
        self.paths = ("runtime/llama-server.exe", "models/main.gguf", "models/mmproj.gguf", "models/第二 部分.gguf")
        for name in self.paths:
            self.put(self.folder / name)
        self.config = dict(label="测试模型", server=self.paths[0], model=self.paths[1], projection=self.paths[2],
                           arguments=["--ple", "../" + self.paths[3]])
        self.write()

    @staticmethod
    def put(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")

    def write(self, **values):
        self.profile.write_text(json.dumps({**self.config, **values}), encoding="utf-8-sig")

    def error(self):
        return readiness.bundled_error(self.root)

    def test_no_weight_reads_no_walks_no_task_directory(self):
        before = set(self.top.rglob("*"))
        original = Path.open

        def only_json(path, *args, **kwargs):
            self.assertEqual(path, self.profile)
            return original(path, *args, **kwargs)

        with (patch.object(Path, "open", only_json), patch.object(Path, "glob", side_effect=AssertionError),
              patch.object(Path, "rglob", side_effect=AssertionError),
              patch.object(Path, "iterdir", side_effect=AssertionError)):
            self.assertEqual(self.error(), "")
        self.assertEqual(set(self.top.rglob("*")), before)

    def test_missing_or_empty_service_weights_projector_and_second_part(self):
        for name in self.paths:
            path = self.folder / name
            with self.subTest(name=name):
                path.unlink()
                self.assertIn(path.name, self.error())
                path.touch()
                self.assertIn(path.name, self.error())
                self.put(path)
                self.assertEqual(self.error(), "")

    def test_file_arguments_use_server_working_directory_and_both_spellings(self):
        for option in ("--ple", "--model-ngram", "-md", "--model-draft"):
            for args in ([option, "../models/第二 部分.gguf"], [option + "=../models/第二 部分.gguf"]):
                with self.subTest(args=args):
                    self.write(arguments=args)
                    self.assertEqual(self.error(), "")
            self.write(arguments=[option, self.paths[3]])
            self.assertIn(option, self.error())

    def test_source_checkout_can_lack_a_profile_but_a_portable_copy_cannot(self):
        self.assertEqual(readiness.bundled_error(self.app), "")
        self.put(self.app / "主要文件校验.json")
        self.assertIn("profile.json", readiness.bundled_error(self.app))
        self.profile.unlink()
        self.assertIn("profile.json", self.error())

    def test_selected_components_take_precedence_over_a_stale_app_profile(self):
        first = self.app / "autoedit/qwen4/profile.json"
        self.put(first)
        selected = readiness.checked_bundled_profile(self.root)
        self.assertEqual(Path(selected["server"]), self.folder / self.paths[0])
        first.write_text(json.dumps(self.config), "utf-8")
        self.assertEqual(self.error(), "")
        # An older ASR-only installation can still use a profile from the app.
        self.profile.unlink()
        self.assertIn(str(self.app), self.error())

    def test_invalid_selected_profile_is_not_replaced_silently(self):
        working = self.app / "autoedit/qwen4/profile.json"
        self.put(working)
        working.write_text(json.dumps(dict(self.config, server=str(self.folder / self.paths[0]),
                                            model=str(self.folder / self.paths[1]),
                                            projection=str(self.folder / self.paths[2]))), "utf-8")
        self.assertEqual(readiness.bundled_error(self.app), "")
        self.profile.write_text("broken", "utf-8")
        self.assertIn("profile.json", self.error())

    def test_shipped_two_part_profile_needs_ple_and_server_implementation(self):
        self.put(self.folder / "models" / model_policy._MODEL)
        self.put(self.folder / "models" / model_policy._SHARD)
        self.put(self.folder / "models/mmproj-F16.gguf")
        profile = dict(model="models/" + model_policy._MODEL, projection="models/mmproj-F16.gguf")
        self.write(**profile, arguments=[])
        self.assertIn("--ple", self.error())
        self.write(**profile, arguments=["--ple", "../models/" + model_policy._SHARD])
        self.assertIn("llama-server-impl.dll", self.error())
        self.put(self.folder / "runtime/llama-server-impl.dll")
        self.assertEqual(self.error(), "")

    def test_malformed_and_disallowed_parameters_are_not_run(self):
        for args in (["--ple"], ["--ple="], ["--unknown", "x"], [None], ["\0"]):
            with self.subTest(args=args):
                self.write(arguments=args)
                self.assertIn("内置模型", self.error())

    def job(self):
        for name in ("runtime/ffmpeg.exe", "runtime/ffprobe.exe", "script.txt"):
            self.put(self.root / name)
        media = self.top / "media"
        media.mkdir()
        home = self.top / "job"
        home.mkdir()
        settings = dict(installation=str(self.root), script=str(self.root / "script.txt"),
                        media_root=str(media), episode_selection="1", plan_only=True,
                        cache_root=str(self.top / "cache"))
        return settings, home

    def test_new_local_job_stops_before_scanning_media_or_creating_output(self):
        settings, home = self.job()
        (self.folder / self.paths[3]).unlink()
        with patch.object(edit_job, "collect_media", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "--ple"):
                edit_job.build_job(settings, home)
        self.assertFalse((home / "成品").exists())
        self.assertFalse((self.top / "cache").exists())

    def test_desktop_reports_the_missing_shard_before_allocating_a_job(self):
        import 界面 as ui

        settings, _ = self.job()
        self.put(self.root / ui.RUNTIME_PATH)
        output = self.top / "new output"
        settings["output_root"] = str(output)
        (self.folder / self.paths[3]).unlink()
        with (patch.object(ui, "APP_DIR", self.app),
              patch.object(ui.model_api, "active_profile", return_value=None) as api):
            state = ui.probe_environment(str(self.root))
            self.assertFalse(state["hasBundledModel"])
            self.assertIn("--ple", state["bundledModelError"])
            with self.assertRaisesRegex(ValueError, "--ple"):
                ui.validated_settings(settings)
            with patch.object(readiness, "bundled_error", side_effect=AssertionError):
                explicit, _ = ui.validated_settings(dict(settings, model_profile_file=str(self.profile)))
                self.assertEqual(explicit["model_profile_file"], str(self.profile))
                api.return_value = {"label": "API"}
                remote, _ = ui.validated_settings(settings)
                self.assertEqual(remote["model_api"], api.return_value)
        self.assertFalse(output.exists())

    def test_api_and_explicit_profiles_skip_bundled_preflight(self):
        settings, home = self.job()
        custom = self.folder / "custom.json"
        custom.write_text(json.dumps(dict(self.config, label="指定模型", arguments=[])), "utf-8")
        self.profile.unlink()
        remote = {"label": "API"}
        with (patch.object(readiness, "checked_bundled_profile", side_effect=AssertionError),
              patch.object(edit_job, "collect_media", return_value=[{"episode": "1"}]),
              patch("engine.model_api.checked_profile", return_value=remote)):
            explicit = edit_job.build_job(dict(settings, model_profile_file=str(custom)), home)
            api = edit_job.build_job(dict(settings, model_api=remote, model_profile_file="missing.json"), home)
        self.assertEqual(explicit["model_profile"]["label"], "指定模型")
        self.assertEqual(api["model_profile"], remote)

    def test_saved_plan_native_write_and_resume_keep_their_original_path(self):
        settings, home = self.job()
        settings["resolve_home"] = str(self.top)
        work = home / "工作记录"
        self.put(work / "剪辑决定.json")
        job = dict(id="j", episode="1", plan_only=True, model_profile={"label": "saved"},
                   status_file=str(home / "status.json"), evidence_cache=str(work / "cache"))
        (work / "job.json").write_text(json.dumps(job), "utf-8")
        with (patch.object(readiness, "checked_bundled_profile", side_effect=AssertionError),
              patch.object(edit_job, "bundled_model_profile", side_effect=AssertionError),
              patch.dict(os.environ)):
            for native, state in ((True, "completed"), (False, "failed")):
                (home / "status.json").write_text(json.dumps({"id": "j", "state": state}), "utf-8")
                main = Mock(return_value=0)
                self.assertEqual(edit_job.run_locked(settings, home, work, native, not native, Mock(), main), 0)
                main.assert_called_once_with(work)


if __name__ == "__main__":
    unittest.main()
