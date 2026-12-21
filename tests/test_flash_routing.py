"""Offline policy, pinned-task compatibility and live progress for official Flash."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import local_evidence
import model_api as api
import model_transport as wire


SETTINGS = dict(enabled=True, protocol="responses", model="deepseek-flash",
                baseUrl="https://api.deepseek.com")
PLACEHOLDER = "test-credential-used-in-memory"


def payload(schema):
    answer = dict(type="object", required=["ok"], properties={"ok": dict(type="boolean")},
                  additionalProperties=False)
    return dict(messages=[dict(role="user", content="private scene")],
                max_tokens=12, reasoning_budget_tokens=100,
                response_format=dict(type="json_schema", json_schema=dict(name=schema, schema=answer)))


def reply(effort):
    return dict(status="completed", output_text='{"ok":true}', model="deepseek-flash",
                reasoning={"effort": effort}, usage=dict(input_tokens=25, output_tokens=12,
                input_tokens_details=dict(cached_tokens=17), output_tokens_details=dict(reasoning_tokens=4)))


class AutoFlashTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(api, "APP", self.root))
        stack.enter_context(patch.object(api, "_protect", side_effect=lambda raw, *a, **kw: raw[::-1]))
        stack.enter_context(patch("urllib.request.build_opener", side_effect=AssertionError("no network")))
        self.profile = api._profile(SETTINGS)

    def test_modes_and_limits(self):
        self.assertEqual(self.profile["reasoningEffort"], "auto")
        groups = {
            "none": ("connection_test", "camera_decision", "camera_detail", "heard_variants", "music_locations"),
            "low": ("script_links", "music_sections", "sound_spots", "timeline_sound_spots",
                    "interior_choice", "music_cues", "picture_cutaway", "action_match", "object_continuity"),
            "high": ("story_focus", "story_contrast", "music_narrative"),
        }
        for effort, names in groups.items():
            for name in names:
                for structured in (True, False):
                    body = wire.build_body(self.profile, payload(name), structured=structured)
                    self.assertEqual(body["reasoning"], {"effort": effort}, name)
                    self.assertFalse({"max_tokens", "max_output_tokens", "max_input_tokens",
                                      "reasoning_budget_tokens"} & body.keys())
        for selected in ("none", "max", "high", "low", "medium", "xhigh", "off"):
            profile = dict(self.profile, reasoningEffort=selected)
            body = wire.build_body(profile, payload("camera_detail"))
            if selected == "off":
                self.assertNotIn("reasoning", body)
            else:
                self.assertEqual(body["reasoning"]["effort"], "high" if selected in ("medium", "xhigh") else selected)
            self.assertNotEqual(wire.cache_identity(profile), wire.cache_identity(self.profile))

    def test_changes_are_confined_to_official_flash_responses(self):
        for url in ("https://api.deepseek.com:443/v1/responses", "https://api.deepseek.com/responses"):
            self.assertEqual(api._profile(dict(SETTINGS, baseUrl=url))["reasoningEffort"], "auto")
        for alternate in (dict(baseUrl="https://api.deepseek.com.invalid"),
                          dict(baseUrl="https://api.deepseek.com/proxy/v1"),
                          dict(protocol="anthropic"), dict(model="deepseek-v4-pro")):
            other = dict(SETTINGS, **alternate)
            fixed = api._profile(dict(other, reasoningEffort="max"))
            self.assertEqual(wire.request_effort(fixed, "camera_decision"), "max")
            for mode in ("auto", "none"):
                with self.assertRaises(api.ConfigError):
                    api._profile(dict(other, reasoningEffort=mode))
                with self.assertRaises(wire.ModelApiError):
                    wire.build_body(dict(fixed, reasoningEffort=mode), payload("camera_decision"))

    def test_old_max_first_launch_does_not_rewrite_or_retarget_old_jobs(self):
        def save(effort):
            api.save(self.root, dict(SETTINGS, reasoningEffort=effort, apiKey=PLACEHOLDER))
        save("max")
        pinned = api.active_profile(self.root)
        self.assertEqual(pinned["reasoningEffort"], "max")
        path = api._path(self.root)
        data = json.loads(path.read_text("utf-8-sig"))
        data.pop("effortPolicyVersion")
        path.write_text(json.dumps(data), "utf8")
        original = path.read_bytes()
        self.assertEqual(api.status(self.root)["reasoningEffort"], "auto")
        self.assertEqual(api.active_profile(self.root), self.profile)
        self.assertEqual(api.credential(self.profile), PLACEHOLDER)
        self.assertEqual(api.credential(pinned), PLACEHOLDER)
        self.assertEqual(path.read_bytes(), original)
        for change in (dict(reasoningEffort="none"), dict(endpoint="https://other.invalid/v1/responses"),
                       dict(model="different")):
            with self.assertRaises(api.ConfigError):
                api.credential(dict(self.profile, **change))
        api.save(self.root, dict(SETTINGS, reasoningEffort="max"))
        self.assertEqual(api.active_profile(self.root), pinned)
        with self.assertRaises(api.ConfigError):
            api.credential(self.profile)
        api.save(self.root, dict(SETTINGS, reasoningEffort="auto"))
        self.assertEqual(api.active_profile(self.root), self.profile)
        with self.assertRaises(api.ConfigError):
            api.credential(pinned)

    def test_cache_hit_has_no_extra_paid_call_or_progress_and_no_auth_bypass(self):
        api.save(self.root, dict(SETTINGS, reasoningEffort="auto", apiKey=PLACEHOLDER))
        job = dict(model_profile=self.profile, model_root=str(self.root / "model"),
                   evidence_cache=str(self.root / "cache/source-v1"), episode="12")
        events = []
        before = deepcopy(job)
        with wire.request_progress(lambda text, done: events.append((text, done))), \
             patch.object(wire, "_post", return_value=reply("low")) as post, \
             local_evidence.task_model(job, self.root, False) as send:
            answer = send("test", payload("sound_spots"))
            self.assertEqual(send("test", payload("sound_spots")), answer)
            self.assertEqual([done for _, done in events], [False, True])
            self.assertIn("low", events[0][0])
            self.assertIn("17", events[1][0])
            self.assertIn("4", events[1][0])
            api.save(self.root, {"enabled": False})
            with self.assertRaises(wire.ModelApiError):
                send("test", payload("sound_spots"))
            post.assert_called_once()
        self.assertEqual(before, job)
        self.assertNotIn(PLACEHOLDER, str(events))
        self.assertNotIn("private scene", str(events))
        entry = json.loads((self.root / "模型请求测时.jsonl").read_text("utf8").splitlines()[0])
        self.assertEqual((entry["reasoningEffort"], entry["reasoning_effort"], entry["effortConfirmed"]),
                         ("auto", "low", True))
        self.assertEqual(entry["usage"]["cached_tokens"], 17)

    def test_no_retries_on_bad_effort_or_locked_progress(self):
        def busy(*args):
            raise PermissionError("progress file is temporarily locked")

        events = []
        with patch.object(wire, "_credential", return_value=PLACEHOLDER), \
             patch.object(wire, "_post", side_effect=[reply("max"), reply("none"), reply("low")]) as post:
            with wire.request_progress(lambda text, done: events.append((text, done))):
                with self.assertRaises(wire.ModelApiError) as ctx:
                    wire.request(self.profile, payload("camera_decision"), self.root)
                self.assertEqual(ctx.exception.code, "effort_mismatch")
            with wire.request_progress(busy):
                wire.request(self.profile, payload("camera_decision"), self.root)
            wire.request(self.profile, payload("music_sections"), self.root)
            self.assertEqual(post.call_count, 3)
            self.assertEqual([done for _, done in events], [False, True])

    def test_unavailable_cache_and_reasoning_are_not_recorded_as_zero(self):
        for invalid in (-1, True, 6, "4", None):
            usage = dict(input_tokens=5, output_tokens=5, input_tokens_details=dict(cached_tokens=invalid),
                         output_tokens_details=dict(reasoning_tokens=invalid))
            self.assertEqual(wire._usage(dict(usage=usage)), dict(input_tokens=5, output_tokens=5))
        self.assertEqual(wire._usage(dict(usage={"input_tokens_details": {"cached_tokens": 0}})), {})
