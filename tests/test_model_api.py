"""Exercise both job launchers and wire protocols without an account, model, or Resolve."""
import base64
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine"), str(ROOT / "engine/resolve_components/scripts")]
import edit_job
import local_evidence
import model_api
import model_transport
import music_sections
import story_edit
import sound_spotting
import score_workspace_worker
from engine import model_api as desktop_api
from engine.score_workspace import ScoreWorkspace

spec = importlib.util.spec_from_file_location("api_bridge", ROOT / "界面.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)
KEY = "offline-fake-access-value"


def read_probe(body):
    """Resolve the check from the actual wire input, without the expected answer or original prompt."""
    from PIL import Image
    text, picture = (body.get("input") or body["messages"])[0]["content"]
    code = re.search(r"\b[0-9]{5}\b", text["text"])[0]
    blob = (picture["image_url"].split(",")[1] if "image_url" in picture else picture["source"]["data"])
    colors = {(255, 0, 0): "red", (0, 255, 0): "green", (0, 0, 255): "blue",
              (255, 255, 0): "yellow", (0, 0, 0): "black", (255, 255, 255): "white"}
    with Image.open(BytesIO(base64.b64decode(blob, validate=True))) as image:
        assert image.format == "PNG" and image.width < 512 and image.height < 512
        return json.dumps(dict(code=code, colors=[
            colors[image.getpixel((image.width * column // 6, image.height // 2))] for column in (1, 3, 5)]))


def fixture_payload():
    return dict(messages=[dict(role="user", content=[
                    dict(type="text", text="某个镜头"),
                    dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,/9j/2Q=="))])],
                max_tokens=220, temperature=0, chat_template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": dict(
                    name="fixture_observation", strict=True, schema=dict(type="object", required=["note"],
                    additionalProperties=False, properties=dict(note=dict(type="string", maxLength=30))))})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, self.headers, body))
        code = self.server.codes.pop(0) if self.server.codes else 200
        if code == 200:
            response = self.server.answer(body) if callable(self.server.answer) else self.server.answer
            if "input" in body:
                reply = dict(status="completed", output=[dict(type="reasoning"), dict(type="message",
                             content=[dict(type="output_text", text=response)])])
            else:
                reply = dict(stop_reason="end_turn", content=[dict(type="thinking", thinking="private"),
                             dict(type="text", text=response)])
            reply["usage"] = dict(input_tokens=6, output_tokens=3, ignored=KEY)
            reply.update(self.server.metadata)
        else:
            reply = dict(error=dict(message="unsupported output_config.format; echoed " + KEY))
        self.send_response(code)
        if code in (301, 302, 303, 307, 308):
            self.send_header("Location", "/redirected")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())


class ApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        # Real DPAPI has its own lifecycle test. Keep protocol tests portable.
        for module in (model_api, desktop_api):
            stack.enter_context(patch.object(module, "APP", self.root))
            stack.enter_context(patch.object(module, "_protect", lambda b, p, **kw: b[::-1]))
        stack.enter_context(patch.object(ui, "APP_DIR", self.root))
        stack.enter_context(patch.object(ui, "SETTINGS_PATH", self.root / "界面设置.json"))
        stack.enter_context(patch.dict("os.environ"))
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.server.codes = []
        self.server.calls = []
        self.server.metadata = {}
        self.server.answer = '{"note":"人物入场"}'
        self.address = "http://127.0.0.1:%s/v1" % self.server.server_port
        thread = Thread(target=self.server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        stack.callback(self.server.server_close)
        stack.callback(self.server.shutdown)
        self.bridge = ui.DesktopApi()

    def enable(self, protocol="responses", model="fixture-model", **settings):
        result = self.bridge.save_model_api(dict(apiKey=KEY, enabled=True, model=model, protocol=protocol,
                                                  baseUrl=self.address, **settings))
        self.assertTrue(result["ok"], result)
        self.assertNotIn(KEY, str(result))
        self.assertTrue(result["environment"]["modelApi"]["hasKey"])
        profile = model_api.active_profile(self.root)
        return dict(model_profile=profile, model_root=str(self.root / "no-qwen-files"),
                    evidence_cache=str(self.root / "cache/source-v1"))

    def assert_private(self):
        for f in self.root.rglob("*"):
            if f.is_file():
                self.assertNotIn(KEY.encode(), f.read_bytes(), f.name)

    def test_draft_probe_decodes_synthetic_image_and_text_without_saving_or_reading_originals(self):
        self.server.answer = read_probe
        submitted = dict(enabled=True, model="new-model", apiKey=KEY, baseUrl=self.address,
                         reasoningEffort="max", messages=[dict(role="user", content="私有台词")],
                         image_url="file:///secret.mp4", script="private.docx")
        for protocol in ("responses", "anthropic"):
            field = "reasoning" if protocol == "responses" else "output_config"
            self.server.metadata = {field: {"effort": "max"}, "model": "new-model"}
            result = self.bridge.test_model_api(dict(submitted, protocol=protocol))
            self.assertTrue(result["ok"], result)
            for token in ("文字", "图片", "结构化", "new-model", "max", "已确认"):
                self.assertIn(token, result["message"])
            body = self.server.calls[-1][-1]
            self.assertFalse({"max_tokens", "max_output_tokens", "max_input_tokens"} & body.keys())
            for value in (KEY, "私有台词", "secret.mp4", "private.docx"):
                self.assertNotIn(value, str(body) + str(result))
            self.assertEqual(body[field]["effort"], "max")
            self.assertFalse(model_api._path(self.root).exists())
            self.assertFalse((self.root / "模型请求测时.jsonl").exists())
        self.assertEqual(len(self.server.calls), 2)

    def test_deepseek_model_id_can_be_corrected_without_losing_a_saved_key_or_retargeting_old_jobs(self):
        settings = dict(enabled=True, protocol="responses", baseUrl="https://api.deepseek.com/v1",
                        model="deepseek-v4.1-flash", reasoningEffort="max")
        original = model_api._profile(settings)
        # Simulate a settings file saved by 0.4.0. No live credential or network.
        path = model_api._path(self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(settings, protected=base64.b64encode(KEY.encode()[::-1]).decode())))
        before = path.read_bytes()
        self.assertTrue(model_api.status(self.root)["hasKey"])
        with patch("urllib.request.build_opener") as opener:
            for method in (self.bridge.test_model_api, self.bridge.save_model_api):
                result = method(settings)
                self.assertFalse(result["ok"])
                self.assertIn("deepseek-flash", result["error"])
                self.assertNotIn(KEY, str(result))
            with self.assertRaisesRegex(model_api.ConfigError, "deepseek-flash"):
                model_api.active_profile(self.root)
            self.assertEqual(before, path.read_bytes())
            corrected = dict(settings, model="deepseek-flash")
            self.assertTrue(self.bridge.save_model_api(corrected)["ok"])
            current = model_api.active_profile(self.root)
            self.assertEqual(model_api.credential(current), KEY)
            self.assertEqual(current["reasoningEffort"], "max")
            with self.assertRaisesRegex(model_api.ConfigError, "新建剪辑"):
                model_api.credential(original)
            opener.assert_not_called()
        self.assert_private()
        self.enable(model=settings["model"])  # The ID can be valid on another provider.

    def test_probe_uses_bound_key_and_draft_model_and_rejects_changes_to_destination(self):
        job = self.enable()
        self.server.answer = read_probe
        original = model_api._path(self.root).read_bytes()
        payload = dict(enabled=True, model="draft", baseUrl=self.address + "/responses", apiKey="",
                       protocol="responses", reasoningEffort="off")
        result = self.bridge.test_model_api(payload)
        self.assertTrue(result["ok"], result)
        self.assertIn("未发送", result["message"])
        self.assertIn("draft", result["message"])
        path, headers, body = self.server.calls[0]
        self.assertEqual(path, "/v1/responses")
        self.assertEqual(headers["Authorization"], "Bearer " + KEY)
        self.assertNotIn("reasoning", body)
        self.assertEqual(body["model"], "draft")
        for invalid in (dict(payload, protocol="anthropic", baseUrl=self.address),
                        dict(payload, baseUrl=self.address + "/new"), dict(payload, reasoningEffort="unverified"),
                        dict(payload, clearKey=True), dict(payload, enabled=False),
                        dict(payload, model=KEY), dict(payload, model=("sk-" + "x" * 32))):
            result = self.bridge.test_model_api(invalid)
            self.assertFalse(result["ok"], result)
            self.assertNotIn(KEY, str(result))
        self.assertEqual(len(self.server.calls), 1)
        self.assertEqual(model_api._path(self.root).read_bytes(), original)
        self.assertEqual(model_api.active_profile(self.root), job["model_profile"])

    def test_probe_does_not_accept_a_wrong_echo_picture_or_format(self):
        self.enable("anthropic")
        draft = dict(enabled=True, model="draft", baseUrl=self.address, protocol="anthropic")
        def wrong_code(body):
            return json.dumps(dict(json.loads(read_probe(body)), code="wrong"))
        def wrong_image(body):
            answer = json.loads(read_probe(body))
            answer["colors"].reverse()
            return json.dumps(answer)
        for expected, wrong in (("文字", wrong_code), ("图片", wrong_image), ("结构化", "{}")):
            self.server.answer = wrong
            result = self.bridge.test_model_api(draft)
            self.assertFalse(result["ok"])
            self.assertIn(expected, result["error"])
            self.assertNotIn(KEY, str(result))
        self.server.codes = [400]
        self.server.answer = read_probe
        result = self.bridge.test_model_api(draft)
        self.assertFalse(result["ok"])
        self.assertIn("结构化", result["error"])
        self.assertEqual(len(self.server.calls), 4)

    def test_cache_respects_model_effort_script_scope_and_revocation(self):
        first = self.enable()
        self.assertEqual(first["model_profile"]["reasoningEffort"], "high")
        self.assertEqual(self.bridge.probe_environment()["modelApi"]["reasoningEffort"], "high")
        for job in (first, first, self.enable(reasoningEffort="high")):
            with local_evidence.task_model(job, self.root, False) as send:
                send("/v1/chat/completions", fixture_payload())
        self.assertEqual(len(self.server.calls), 1)
        current = self.enable(reasoningEffort="xhigh")
        for scope in ([1], [1, 2], [2, 1]):
            current["_script_scope"] = scope
            with local_evidence.task_model(current, self.root, False) as send:
                send("/v1/chat/completions", fixture_payload())
        self.assertEqual(len(self.server.calls), 3)
        profile = current["model_profile"]
        with self.assertRaisesRegex(model_transport.ModelApiError, "设置不一致"), \
                local_evidence.task_model(first, self.root, False) as send:
            send("/v1/chat/completions", fixture_payload())
        self.assertTrue(self.bridge.save_model_api({"enabled": False, "clearKey": True})["ok"])
        with self.assertRaisesRegex(model_transport.ModelApiError, "撤销"), \
                local_evidence.task_model(current, self.root, False) as send:
            send("/v1/chat/completions", fixture_payload())
        self.assertEqual(len(self.server.calls), 3)
        info = model_transport.episode_detail(self.root, profile)
        self.assertIn("xhigh", info)
        self.assertIn("撤销", info)
        self.assertIn("成功 2 次", info)
        self.assertNotIn("设置不一致", info)
        self.assert_private()

    def test_legacy_job_keeps_omitted_effort_and_still_requires_original_authorization(self):
        profile = self.enable()["model_profile"]
        legacy = dict(profile)
        legacy.pop("reasoningEffort")
        path = model_api._path(self.root)
        old = json.loads(path.read_bytes())
        old.pop("reasoningEffort")
        path.write_text(json.dumps(old), encoding="utf8")
        self.assertEqual(model_api.active_profile(self.root), profile)
        self.assertEqual(model_api.checked_profile(legacy), legacy)
        model_transport.request(legacy, fixture_payload(), self.root)
        self.assertNotIn("reasoning", self.server.calls[0][2])
        self.assertIn("未发送", model_transport.episode_detail(self.root, legacy))
        self.assertNotIn("成功", model_transport.episode_detail(self.root, profile))
        self.enable(reasoningEffort="max")
        with self.assertRaisesRegex(ValueError, "档位"):
            model_api.credential(legacy)
        self.enable(reasoningEffort="off")
        self.assertEqual(model_api.credential(legacy), KEY)
        for change in (dict(protocol="anthropic"), dict(endpoint=self.address + "/next/responses"),
                       dict(model="other"), dict(reasoningEffort="xhigh")):
            with self.assertRaises(ValueError):
                model_api.checked_profile(dict(legacy, **change))
        self.assertEqual(len(self.server.calls), 1)
        self.assert_private()

    def test_ui_save_preferences_task_snapshots_and_both_workers(self):
        self.assertFalse(self.bridge.get_initial_state()["environment"]["modelApi"]["enabled"])
        remote = self.enable("anthropic")["model_profile"]
        for name in ("runtime/ffmpeg.exe", "runtime/ffprobe.exe", "resolve/fusionscript.dll",
                     "剧本.txt", "素材/1-1-1.mp4", str(ui.RUNTIME_PATH)):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        values = dict(installation=str(self.root), script=str(self.root / "剧本.txt"),
                      media_root=str(self.root / "素材"), plan_only=True, episode_selection="1",
                      output_root=str(self.root / "out"), model_profile_file="missing.json", apiKey=KEY)
        self.bridge.save_preferences(values)
        with patch.object(self.bridge, "_start_worker") as start:
            self.assertTrue(self.bridge.start_job(values)["ok"])
        home = start.call_args.args[0]
        settings = json.loads((home / ui.SNAPSHOT_PATH).read_bytes())
        self.assertEqual(settings["model_api"], remote)
        self.assertFalse(settings["model_profile_file"])
        self.assertNotIn(KEY, str(self.bridge.get_initial_state()))
        self.assertEqual(self.bridge._preferences["model_profile_file"], "missing.json")
        settings["cache_root"] = str(self.root / "cache")
        job = edit_job.build_job(settings, home)
        self.assertEqual(job["model_profile"], remote)
        (home / "job.json").write_text(json.dumps(job), encoding="utf8")
        selected = ScoreWorkspace(self.root)._selection(dict(project_id="p", timeline_ids=["a", "b"],
                                                  model_profile_file="missing.json", apiKey=KEY))
        self.assertNotIn("apiKey", selected)
        self.assertEqual(selected["model_api"], remote)
        request = dict(selected, job_id="offline", installation=str(self.root),
                       resolve_home=str(self.root / "resolve"), cache_root=str(self.root / "cache"))
        with patch("run_job.configure_libraries"):
            self.assertEqual(score_workspace_worker.build_job(request)["model_profile"], remote)
        self.assertEqual(self.server.calls, [])
        self.assert_private()
        self.assertTrue(self.bridge.save_model_api({"enabled": False})["ok"])
        with self.assertRaises(ValueError):
            edit_job.build_job(settings, home)
        with self.assertRaisesRegex(ValueError, "实验模型"):
            ui.validated_settings(values)
        self.assertTrue(self.bridge.save_model_api({"enabled": False, "clearKey": True})["ok"])
        self.assertFalse(self.bridge.probe_environment()["modelApi"]["hasKey"])

    def test_wire_text_images_auth_cache_and_no_local_server(self):
        for protocol in ("responses", "anthropic"):
            job = self.enable(protocol)
            self.assertFalse(local_evidence.model_can_use_gpu(job))
            with patch.object(local_evidence, "vision_session", side_effect=AssertionError), \
                    local_evidence.task_model(job, self.root, True) as send:
                for _ in range(2):
                    result = send("/v1/chat/completions", fixture_payload())
                    self.assertEqual(result["choices"][0]["message"]["content"], self.server.answer)
                    self.assertNotIn(KEY, str(result))
            path, headers, body = self.server.calls[-1]
            self.assertNotIn(KEY, str(body))
            self.assertNotIn("chat_template_kwargs", body)
            self.assertFalse({"max_tokens", "max_output_tokens", "max_input_tokens"} & body.keys())
            self.assertNotIn("temperature", body)
            self.assertEqual(body["model"], "fixture-model")
            if protocol == "responses":
                self.assertEqual(path, "/v1/responses")
                self.assertEqual(headers["Authorization"], "Bearer " + KEY)
                self.assertIsNone(headers["x-api-key"])
                self.assertFalse(body["store"])
                self.assertEqual(body["reasoning"], {"effort": "high"})
                self.assertEqual(body["text"]["format"]["type"], "json_schema")
                content = body["input"][0]["content"]
                self.assertEqual([p["type"] for p in content], ["input_text", "input_image"])
                self.assertEqual(content[1]["image_url"], "data:image/jpeg;base64,/9j/2Q==")
            else:
                self.assertEqual(path, "/v1/messages")
                self.assertEqual(headers["x-api-key"], KEY)
                self.assertEqual(headers["anthropic-version"], "2023-06-01")
                self.assertIsNone(headers["Authorization"])
                self.assertEqual(body["output_config"]["format"]["type"], "json_schema")
                self.assertEqual(body["output_config"]["effort"], "high")
                content = body["messages"][0]["content"]
                self.assertEqual([p["type"] for p in content], ["text", "image"])
                self.assertEqual(content[1]["source"], dict(type="base64", media_type="image/jpeg", data="/9j/2Q=="))
            self.assertEqual(content[0]["text"], "某个镜头")
        self.assertEqual(len(self.server.calls), 2)
        job = self.enable("anthropic", "different-model")
        with local_evidence.task_model(job, self.root, False) as send:
            send("/v1/chat/completions", fixture_payload())
        self.assertEqual(len(self.server.calls), 3)
        self.assert_private()

    def test_local_job_does_not_switch_to_a_saved_remote_if_local_inference_is_offline(self):
        self.enable()
        local = dict(model_root=str(self.root))
        with patch.object(local_evidence, "vision_session", side_effect=OSError("offline")), \
                local_evidence.task_model(local, self.root, False) as send:
            with self.assertRaisesRegex(OSError, "offline"):
                send("/v1/chat/completions", fixture_payload())
        self.assertEqual(self.server.calls, [])
        self.assertFalse((self.root / "模型请求测时.jsonl").exists())

    def test_music_sections_reach_remote_even_without_any_local_model(self):
        lines = [dict(speaker="甲", text="你还记得我吗", action_before="", scene="室内")]
        cues = [dict(line=1, text=lines[0]["text"], start_s=0., end_s=1.,
                     speech_start_frame=0, speech_end_frame=25)]
        self.server.answer = json.dumps({"first":dict(e="F00000/D", k="neutral", i="soft", b="carry", r="对白")})
        for protocol in ("anthropic", "responses"):
            job = self.enable(protocol)
            sections, report = music_sections.plan_sections(job, self.root, lines, cues, [], 30)
            self.assertTrue(report["model_used"], report)
            self.assertEqual(report["mode"], "api_context")
            self.assertEqual(report["model"], job["model_profile"]["label"])
            self.assertEqual(sections[-1]["end_frame"], 30)
        self.assertEqual(len(self.server.calls), 2)

    def test_gateway_rejects_schema_but_accepts_instruction(self):
        job = self.enable("anthropic")
        self.server.codes = [400, 200]
        with local_evidence.task_model(job, self.root, False) as send:
            result = send("/v1/chat/completions", fixture_payload())
        self.assertEqual(len(self.server.calls), 2)
        body = self.server.calls[-1][-1]
        self.assertEqual(body["output_config"], {"effort": "high"})
        self.assertIn("JSON Schema", body["messages"][0]["content"][-1]["text"])
        self.assertEqual(result["choices"][0]["message"]["content"], self.server.answer)
        detail = model_transport.episode_detail(self.root, job["model_profile"])
        self.assertIn("兼容 JSON", detail)
        self.assertIn("服务端未确认档位", detail)

    def test_silent_action_cache_changes_with_model(self):
        from PIL import Image
        row = dict(path="silent.mp4", fps=25, cache=self.root, units=[], visual={})
        groups = [dict(line=1, row=dict(path="talking.mp4"))]
        lines = [dict(action_before="打开信封")]
        with patch.object(story_edit, "shot_bounds", return_value=[0, 50]), \
                patch.object(story_edit, "strip_frames", return_value=Image.new("RGB", (576, 208))):
            for model in ("first", "first", "second"):
                job = dict(self.enable(model=model), ffmpeg="unused")
                self.server.answer = json.dumps(dict(shot=1, line=1, note=model))
                report = dict(warnings=[])
                story_edit.anchor_actions(job, self.root, [row.copy()], groups, lines, report)
                self.assertEqual(report["action_placements"][0]["observation"], model)
        self.assertEqual(len(self.server.calls), 2)
        self.assertEqual(len(list(self.root.glob("action_*.json"))), 2)

    def test_api_errors_do_not_reflect_secrets_or_follow_redirects(self):
        job = self.enable()
        codes = (401, 403, 429, 500, 301, 302, 303, 307, 308)
        for code in codes:
            self.server.codes = [code]
            with self.assertRaisesRegex(model_transport.ModelApiError, f"HTTP {code}") as caught, \
                    local_evidence.task_model(job, self.root, False) as send:
                send("/v1/chat/completions", fixture_payload())
            self.assertNotIn(KEY, str(caught.exception))
        self.assertEqual(len(self.server.calls), len(codes))
        for value in ("truncated", json.dumps({"note":KEY})):
            self.server.answer = value
            with self.assertRaises(model_transport.ModelApiError) as caught, \
                    local_evidence.task_model(job, self.root, False) as send:
                send("/v1/chat/completions", fixture_payload())
            self.assertNotIn(KEY, str(caught.exception))
        for value in ("{}", '{"note":25}', json.dumps({"note": "X" * 31})):
            self.server.answer = value
            with self.assertRaises(ValueError), local_evidence.task_model(job, self.root, False) as send:
                send("/v1/chat/completions", fixture_payload())
        self.assertFalse(list(self.root.rglob("model-requests-*/*.json")))
        self.assert_private()

    def test_invalid_settings_are_clearable_without_a_saved_key(self):
        self.enable()
        path = desktop_api._path(self.root)
        for bad in (b"invalid", b'{"enabled":true,"model":{}}', b'{"enabled":true}'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bad)
            status = self.bridge.probe_environment()["modelApi"]
            self.assertTrue(status["invalid"])
            self.assertFalse(status["hasKey"])
            cleared = self.bridge.save_model_api(dict(enabled=False, clearKey=True))
            self.assertFalse(cleared["environment"]["modelApi"]["invalid"])
            self.assertIsNone(model_api.active_profile(self.root))

    def test_ui_and_model_settings_retry_brief_windows_read_locks(self):
        original = Path.replace
        attempts = {}
        def held_once(source, target):
            attempts[target] = attempts.get(target, 0) + 1
            if attempts[target] == 1:
                error = PermissionError("synthetic sharing conflict")
                error.winerror = 5
                raise error
            return original(source, target)
        with patch.object(Path, "replace", held_once):
            self.assertTrue(self.bridge.save_preferences({"title":"示例"})["ok"])
            self.enable()
        self.assertEqual(attempts[ui.SETTINGS_PATH], 2)
        self.assertEqual(attempts[desktop_api._path(self.root)], 2)
        self.assertFalse(list(self.root.rglob("*.tmp")))
        self.assert_private()

    def test_short_local_token_is_not_confused_with_json_field_names(self):
        job = self.enable()
        with patch.object(model_api, "credential", return_value="n"), \
                local_evidence.task_model(job, self.root, False) as send:
            self.assertTrue(send("/v1/chat/completions", fixture_payload())["choices"])

    def test_sound_spots_do_not_export_source_filenames(self):
        job = self.enable()
        edge = dict(before_scene="屋内", after_scene="门口", before_source="private-a.mp4", after_source="private-b.mp4")
        mark = dict(kind="picture", frame=30, comparison=True, scene_change=edge, props=[], label="剪点")
        block = dict(line=1, heard="", before="", after="", speaker="甲", scene="门口", points={"L1V1":mark})
        self.server.answer = '{"hits":[],"scene_moves":[],"clues":[]}'
        with patch.object(sound_spotting, "_pictures", return_value=("/9j/2Q==", {"L1V1"})), \
                local_evidence.task_model(job, self.root, False) as send:
            sound_spotting._request(job, send, [block], [], [])
        sent = self.server.calls[0][2]["input"][0]["content"][0]["text"]
        self.assertIn("屋内", sent)
        self.assertNotIn("private-", sent)
        self.assertIn("before_source", edge)

    def test_standalone_sfx_uses_both_protocols_for_a_visual_hit(self):
        mark = dict(kind="picture", frame=210, native_frame=90210, comparison=True, line=0,
                    image=dict(path="private.mov"), label="实帧")
        block = dict(heard="", captions=[], points={"F00210V":mark})
        hit = dict(id="F00210V", beat="F00210V", cue="pressure_hit/hit/control", strength=3,
                   proof="左图男子站立，右图保安忽然上前按住他的肩膀", q="", r="保安开始控制男子")
        self.server.answer = json.dumps(dict(views=[dict(id="F00210V", seen="保安上前按住男子的肩膀")],
                                             hits=[hit]), ensure_ascii=False)
        for protocol in ("responses", "anthropic"):
            job = self.enable(protocol)
            with patch.object(sound_spotting, "_pictures", return_value=("/9j/2Q==", {"F00210V"})), \
                    local_evidence.task_model(job, self.root, False) as send:
                spots = sound_spotting._score_request(job, send, [block], [], [], [], {})
            self.assertEqual([(x["effect"], x["family"], x["evidence"], x["frame"], x["native_frame"])
                              for x in spots], [("pressure_hit", "hit", "control", 210, 90210)])
            path, _, body = self.server.calls[-1]
            self.assertEqual(path, "/v1/responses" if protocol == "responses" else "/v1/messages")
            self.assertNotIn("private.mov", str(body))
            schema = body["text" if protocol == "responses" else "output_config"]["format"]["schema"]
            item = schema["properties"]["hits"]["items"]
            self.assertIn(hit["cue"], item["properties"]["cue"]["enum"])
            self.assertNotIn("basis", item["properties"])
        self.assert_private()

    def test_bad_addresses_and_busy_save_leave_settings_unchanged(self):
        job = self.enable()
        for url in ("https://host/v1/messages", "http://host", "file:///tmp", "https://u:p@host",
                    "https://host?key=secret", "https://host/v1/chat/completions"):
            with self.assertRaises(ValueError):
                model_api.endpoint("responses", url)
        for url in ("https://host", "https://host/v1/", "https://host/v1/responses"):
            self.assertEqual(model_api.endpoint("responses", url), "https://host/v1/responses")
        self.assertEqual(model_api.endpoint("anthropic", "https://host/gateway/v1/messages/"),
                         "https://host/gateway/v1/messages")
        self.bridge.process = object()
        self.assertFalse(self.bridge.save_model_api(dict(enabled=False, clearKey=True))["ok"])
        self.assertEqual(model_api.active_profile(self.root), job["model_profile"])

    def test_incomplete_or_refused_content_is_not_a_normal_response(self):
        for response, anthropic in ((dict(status="incomplete", output_text="{}"), False),
                                    (dict(stop_reason="max_tokens", content=[]), True),
                                    (dict(stop_reason="refusal", content=[]), True)):
            with self.assertRaises(model_transport.ModelApiError):
                model_transport._extract(response, anthropic)


if __name__ == "__main__":
    unittest.main()
