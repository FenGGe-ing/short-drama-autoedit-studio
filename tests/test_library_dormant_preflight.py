"""Submission must not open fallback audio paths before source selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import edit_job
import 界面 as ui
from engine import score_workspace


class DormantAudioPreflight(unittest.TestCase):
    def setUp(self):
        self.app = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(ui, "APP_DIR", self.app))
        self.enterContext(patch.object(ui.model_api, "active_profile", return_value=None))
        self.enterContext(patch.object(score_workspace, "active_profile", return_value=None))
        self.enterContext(patch.object(edit_job, "bundled_model_profile", return_value=None))
        self.backups = dict(music_file="offline/music", sfx_file="offline/effects.md")
        self.expected = {key: str(self.app / name) for key, name in self.backups.items()}
        self.payload = dict(project_id="project", timeline_id="timeline", **self.backups)
        self.values = dict(installation="portable", media_root="media", script="script.txt",
                           output_root="out", episode_selection="1", plan_only=True, **self.backups)
        for name in (Path("portable") / ui.RUNTIME_PATH, "portable/runtime/ffmpeg.exe",
                     "portable/runtime/ffprobe.exe", "media/1-1.mp4", "script.txt"):
            path = self.app / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.app / "out").mkdir()

        # Even resolving a nonexistent backup can block on a disconnected network drive.
        def guard(method):
            def checked(path, *args, **kwargs):
                if "offline" in path.parts:
                    self.fail(f"Preflight called {method.__name__} on {path}")
                return method(path, *args, **kwargs)
            return checked

        for name in ("resolve", "stat"):
            self.enterContext(patch.object(Path, name, guard(getattr(Path, name))))

    def test_edit_submission_preserves_dormant_paths_without_access(self):
        settings, _ = ui.validated_settings(self.values)
        settings["cache_root"] = str(self.app / "cache")
        job = edit_job.build_job(settings, self.app / "out")
        for key, expected in self.expected.items():
            self.assertEqual(settings[key], expected)
            self.assertEqual(job[key], expected)
            self.assertEqual(self.values[key], self.backups[key])

    def test_standalone_selection_keeps_only_enabled_backup_paths(self):
        workspace = score_workspace.ScoreWorkspace(self.app)
        selected = workspace._selection(self.payload)
        for key, expected in self.expected.items():
            self.assertEqual(selected[key], expected)
            self.assertEqual(self.payload[key], self.backups[key])
        music_only = workspace._selection(dict(self.payload, include_sfx=False))
        self.assertNotIn("sfx_file", music_only)
        self.assertEqual(music_only["music_file"], self.expected["music_file"])

    def test_non_audio_checks_still_apply(self):
        with self.assertRaisesRegex(ValueError, "字幕模板"):
            ui.validated_settings(dict(self.values, subtitle_template="missing.drt"))
        with self.assertRaisesRegex(ValueError, "剧本"):
            ui.validated_settings(dict(self.values, script=""))
        workspace = score_workspace.ScoreWorkspace(self.app)
        with self.assertRaisesRegex(ValueError, "剧本"):
            workspace._selection(dict(self.payload, script="missing.txt"))
