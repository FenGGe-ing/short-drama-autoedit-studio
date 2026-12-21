"""Offline checks for cached decisions, gateway compatibility and private settings."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import model_api
import model_transport as transport


KEY = "offline-synthetic-value"
GOOD = '{"note":"回头"}'


def payload(text="当前镜头", limit=12):
    schema = dict(type="object", required=["note"], additionalProperties=False,
                  properties=dict(note=dict(type="string", minLength=1, maxLength=limit)))
    return dict(messages=[dict(role="user", content=text)], max_tokens=160,
                response_format=dict(type="json_schema", json_schema=dict(name="scene", schema=schema)))


def cached(text=GOOD, finish="stop"):
    return dict(choices=[dict(finish_reason=finish, message=dict(content=text))])


def wire(obj):
    return BytesIO(json.dumps(obj).encode())


def rejected(error, code=400):
    return HTTPError("https://offline.invalid", code, "fixture", {}, wire(error))


class DecisionChecks(unittest.TestCase):
    def test_cache_accepts_existing_decisions_but_rejects_bad_structure_and_unusable_content(self):
        self.assertTrue(transport.valid_cached_result(cached(), payload()))
        self.assertTrue(transport.valid_cached_result(cached(), {}))
        for result in (None, [], dict(choices="bad"), dict(choices=[None]),
                       dict(choices=[dict(finish_reason="stop", message=[])]),
                       dict(choices=[dict(finish_reason="stop", message=dict(role="user", content=GOOD))]),
                       dict(cached(), error="gateway"), cached(finish="length"),
                       cached(None), cached("invalid"), cached("{}"), cached('{"note":5}'),
                       cached('{"note":""}'), cached('{"note":"ok","extra":false}'),
                       cached('{"note":"a","note":"b"}'), cached(r'{"note":"\ud800"}')):
            with self.subTest(result=result):
                self.assertFalse(transport.valid_cached_result(result, payload()))
        self.assertFalse(transport.valid_cached_result(cached(), payload(limit=1)))

    def test_nested_duplicates_and_non_finite_numbers_are_unusable(self):
        data = payload()
        data["response_format"]["json_schema"]["schema"]["properties"]["note"] = dict(
            type="array", minItems=1, items=dict(type="object", properties=dict(n=dict(type="number"))))
        for token in ("NaN", "Infinity", "-Infinity", "1e999", '1,"n":2', "true"):
            self.assertFalse(transport.valid_cached_result(cached('{"note":[{"n":' + token + '}]}'), data))
        self.assertTrue(transport.valid_cached_result(cached('{"note":[{"n":0.5}]}'), data))

    def test_invalid_settings_never_copy_unverified_public_fields_to_ui_or_jobs(self):
        saved = dict(enabled=True, protocol="responses", model="example",
                     baseUrl="https://offline.invalid", protected="YQ==")
        for invalid in (dict(saved, model="wrong-" + KEY),
                        dict(saved, baseUrl="https://offline.invalid/?key=" + KEY)):
            with patch.object(model_api, "_read", return_value=invalid), \
                    patch.object(model_api, "_protect", return_value=KEY.encode()):
                public = model_api.status(None)
                self.assertTrue(public["invalid"])
                self.assertFalse(public["hasKey"])
                self.assertNotIn(KEY, str(public))
                with self.assertRaises(ValueError) as failure:
                    model_api.active_profile(None)
                self.assertNotIn(KEY, str(failure.exception))


class GatewayChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.opener = Mock()
        self.enterContext(patch.object(transport.urllib.request, "build_opener", return_value=self.opener))
        self.enterContext(patch.object(model_api, "credential", return_value=KEY))
        self.enterContext(patch.object(transport, "_last_plain_success", (None, 0.)))
        self.enterContext(patch.object(transport, "_last_claude_maximum", (None, None, 0.)))
        self.profile = dict(protocol="responses", endpoint="https://offline.invalid/v1/responses", model="a")
        self.other = dict(protocol="anthropic", endpoint="https://offline.invalid/v1/messages", model="a")

    def bodies(self):
        return [json.loads(call.args[0].data) for call in self.opener.open.call_args_list]

    def assert_only_safe_failures(self, codes):
        path = self.work / "模型请求测时.jsonl"
        self.assertEqual(list(self.work.iterdir()), [path])
        raw = path.read_text("utf8")
        self.assertNotIn(KEY, raw)
        self.assertNotIn("当前镜头", raw)
        self.assertNotIn("offline.invalid", raw)
        self.assertEqual([json.loads(line)["errorCode"] for line in raw.splitlines()], codes)

    def test_request_efforts_match_protocol_and_cannot_be_changed_by_payload_or_plain_mode(self):
        private = dict(payload(), reasoning_effort="ignore", reasoning_budget_tokens=47,
                       chat_template_kwargs={"enable_thinking": True}, speed="fast", apiKey=KEY)
        identities = set()
        for profile, field in ((self.profile, "reasoning"), (self.other, "output_config")):
            for effort in ("off", "low", "medium", "high", "xhigh", "max"):
                remote = dict(profile, reasoningEffort=effort)
                identities.add(tuple(transport.cache_identity(remote)))
                for structured in (False, True):
                    body = transport.build_body(remote, private, structured=structured)
                    self.assertEqual(body.get(field, {}).get("effort"), None if effort == "off" else effort)
                    self.assertNotIn(KEY, str(body))
                    self.assertFalse({"speed", "reasoning_budget_tokens", "chat_template_kwargs",
                                      "max_tokens", "max_input_tokens", "max_output_tokens", "max_completion_tokens",
                                      "reasoning_effort", "apiKey", "thinking"} & set(body))
                    self.assertEqual("format" in body.get("output_config" if field == "output_config" else "text", {}),
                                     structured)
        self.assertEqual(len(identities), 12)
        with self.assertRaises(ValueError):
            transport.build_body(dict(self.other, reasoningEffort="unknown"), private)

    def test_api_payload_has_no_editor_token_limits_and_keeps_all_selected_input(self):
        import visual_review
        text = "完整保留入选对白。" * 12000 + "最末一句"
        request = payload(text)
        request.update(visual_review._settings("camera_decision", visual_review.decision_schema([(1,"H"),(41,"T")], "ultra")))
        for protocol, url in (("responses", "https://api.deepseek.com"), ("responses", "https://api.openai.com/v1"),
                              ("responses", "https://other.invalid/v1/responses"),
                              ("anthropic", "https://api.deepseek.com/anthropic/v1")):
            flash = protocol == "responses" and url == "https://api.deepseek.com"
            for effort in model_api.REASONING_EFFORTS:
                settings = dict(protocol=protocol, baseUrl=url, model="deepseek-flash", reasoningEffort=effort)
                if not flash and effort in ("auto", "none"):
                    with self.assertRaises(model_api.ConfigError):
                        model_api._profile(settings)
                    continue
                profile = model_api._profile(settings)
                # camera_decision is a direct visual task on the official Flash route.
                expected = None if effort == "off" else effort
                if flash:
                    expected = {"medium": "high", "xhigh": "high", "auto": "none"}.get(effort, expected)
                for structured in (True, False):
                    body = transport.build_body(profile, dict(request, max_input_tokens=8, max_output_tokens=2,
                                                max_completion_tokens=7, reasoning_budget_tokens=1), structured=structured)
                    self.assertFalse(any("tokens" in key for key in body))
                    items = body["input" if protocol == "responses" else "messages"]
                    self.assertEqual(items[0]["content"][0]["text"], text)
                    config = body.get("reasoning" if protocol == "responses" else "output_config", {})
                    self.assertEqual(config.get("effort"), expected)
                    self.assertEqual("effort" in config, effort != "off")
                self.assertEqual(profile["reasoningEffort"], effort)
                self.assertNotEqual(transport.cache_identity(profile)[0], "model-api-v2")
        self.assertEqual(request["max_tokens"], 384)
        del request["max_tokens"]
        self.assertNotIn("max_output_tokens", transport.build_body(self.profile, request))

    def test_reasoning_exhaustion_is_reported_without_retry_and_success_above_old_limit_is_usable(self):
        profile = model_api._profile(dict(protocol="responses", baseUrl="https://api.deepseek.com",
                                          model="deepseek-flash", reasoningEffort="max"))
        incomplete = dict(status="incomplete", incomplete_details={"reason": "max_output_tokens"},
                          usage=dict(output_tokens=16384, output_tokens_details={"reasoning_tokens": 16384}))
        self.opener.open.side_effect = [
            wire(incomplete),
            wire(dict(status="completed", output_text=GOOD, reasoning=dict(effort="max"),
                      usage=dict(output_tokens=64008, output_tokens_details={"reasoning_tokens": 64000}))),
        ]
        with self.assertRaisesRegex(transport.CapabilityError, "思考已用完"):
            transport.request(profile, payload(), self.work)
        self.assertEqual(self.opener.open.call_count, 1)
        self.assertIn("思考已用完", transport.episode_detail(self.work, profile))
        answer = transport.request(profile, payload(), self.work)
        self.assertTrue(transport.valid_cached_result(answer, payload()))
        first, second = map(json.loads, (self.work / "模型请求测时.jsonl").read_text("utf8").splitlines())
        self.assertEqual(first["errorCode"], "reasoning_limit")
        self.assertTrue(first["truncated"])
        self.assertFalse(first["reusable"])
        self.assertTrue(second["reusable"])
        self.assertTrue(second["effortConfirmed"])
        self.assertEqual(second["tokenPolicy"], "service_default")
        self.assertNotIn("max_tokens", second)
        self.assertNotIn("answer_budget_tokens", second)
        self.assertEqual(second["usage"]["reasoning_tokens"], 64000)
        self.assertTrue(first["at_token_limit"])
        self.assertFalse(second["at_token_limit"])
        self.assertTrue(all("max_output_tokens" not in body for body in self.bodies()))

    def test_official_messages_uses_advertised_maximum_without_sending_a_prompt_to_discovery(self):
        profile = dict(self.other, model="claude-example", endpoint="https://api.anthropic.com/v1/messages")
        success = dict(content=[dict(type="text", text=GOOD)], stop_reason="end_turn", usage={"output_tokens": 98765})
        self.opener.open.side_effect = [
            wire(dict(max_tokens=98765, max_input_tokens=123, internal=KEY)),
            wire(success), wire(success)]
        for n in (1, 80000):
            transport.request(profile, dict(payload(), max_tokens=n), self.work)
        lookup, first, second = [c.args[0] for c in self.opener.open.call_args_list]
        self.assertEqual(lookup.full_url, "https://api.anthropic.com/v1/models/claude-example")
        self.assertEqual(lookup.get_method(), "GET")
        self.assertIsNone(lookup.data)
        for request in (first, second):
            self.assertEqual(request.full_url, profile["endpoint"])
            body = json.loads(request.data)
            self.assertEqual(body["max_tokens"], 98765)
            self.assertNotIn("max_input_tokens", body)
            self.assertNotIn(KEY, str(body))
        logged = (self.work / "模型请求测时.jsonl").read_text("utf8")
        self.assertNotIn(KEY, logged + str(transport._last_claude_maximum))
        self.assertTrue(all(json.loads(line)["tokenPolicy"] == "model_maximum" for line in logged.splitlines()))

    def test_messages_unknown_limits_and_revocation_never_start_a_generation(self):
        profile = dict(self.other, model="claude-example", endpoint="https://api.anthropic.com/v1/messages")
        self.opener.open.side_effect = [wire(dict(max_tokens=v)) for v in (None, True, -3, KEY, 99999)]
        for _ in range(4):
            with self.assertRaisesRegex(transport.ModelApiError, "最大输出长度"):
                transport.request(profile, payload(), self.work)
        with patch.object(model_api, "credential", side_effect=[KEY, model_api.ConfigError("revoked", code="revoked")]):
            with self.assertRaisesRegex(transport.ModelApiError, "撤销"):
                transport.request(profile, payload(), self.work)
        self.assertTrue(all(c.args[0].get_method() == "GET" for c in self.opener.open.call_args_list))
        self.assert_only_safe_failures(["model_maximum"] * 4 + ["revoked"])

    def test_no_discovery_or_new_limits_on_messages_gateways_or_deepseek(self):
        urls = ("https://api.anthropic.com.proxy.invalid/v1/messages",
                "https://api.anthropic.com:8443/v1/messages",
                "https://api.deepseek.com/anthropic/v1/messages")
        self.opener.open.side_effect = [wire(dict(content=[dict(type="text", text=GOOD)])) for _ in urls]
        for url in urls:
            transport.request(dict(self.other, endpoint=url), payload(), self.work)
        self.assertEqual([call.args[0].full_url for call in self.opener.open.call_args_list], list(urls))
        self.assertTrue(all("max_tokens" not in body for body in self.bodies()))

    def test_strict_gateway_or_context_failure_does_not_trigger_schema_retry(self):
        self.opener.open.side_effect = [
            rejected(dict(error=dict(message="max_tokens is required", echo=KEY))),
            rejected(dict(error=dict(code="context_length_exceeded", message="input image and JSON schema")))]
        for label in ("指定输出上限", "上下文"):
            with self.assertRaisesRegex(transport.ModelApiError, label):
                transport.request(self.other, payload(), self.work)
        self.assertEqual(self.opener.open.call_count, 2)
        self.assert_only_safe_failures(["tokens_required", "context"])

    def test_invalid_model_error_is_safe_and_does_not_resend(self):
        self.opener.open.side_effect = [rejected(dict(error=dict(code="model_not_found", message=KEY)))]
        with self.assertRaisesRegex(transport.ModelApiError, "模型 ID"):
            transport.request(self.profile, payload(), self.work)
        self.assert_only_safe_failures(["model_id"])
        self.assertEqual(self.opener.open.call_count, 1)

    def test_disallowed_media_inputs_are_blocked_before_network_access(self):
        profile = dict(self.profile, provider="model_api", reasoningEffort="high")
        for part in (dict(type="audio", data=KEY), dict(type="input_audio", input_audio={"data": KEY}),
                     dict(type="video_url", video_url={"url": "file:///source.mp4"}),
                     dict(type="text", text="data:audio/wav;base64,AAAA"),
                     dict(type="text", text={"file": "private.mov"}),
                     dict(type="image_url", image_url={"url": "https://example.invalid/" + KEY}),
                     dict(type="image_url", image_url={"url": "data:image/jpeg;base64,UklGRg=="})):
            request = payload()
            request["messages"][0]["content"] = [part]
            with self.assertRaisesRegex(transport.ModelApiError, "仅支持文字"):
                transport.request(profile, request, self.work)
        self.opener.open.assert_not_called()
        self.assert_only_safe_failures(["input"] * 7)
        self.assertNotIn("成功", transport.episode_detail(self.work, profile))

    def test_unsupported_effort_ambiguous_container_and_vision_error_never_trigger_downgrade(self):
        for profile, error, match in (
                (self.profile, "reasoning.effort is unsupported", "思考档位"),
                (self.other, "output_config.effort invalid", "思考档位"),
                (self.other, "unsupported output_config", "输出配置"),
                (self.profile, "input_image is not supported", "图片")):
            remote = dict(profile, reasoningEffort="max")
            self.opener.open.side_effect = [rejected(dict(error=dict(message=error + KEY)))]
            with self.assertRaisesRegex(transport.ModelApiError, match):
                transport.request(remote, payload(), self.work)
        self.assertEqual(self.opener.open.call_count, 4)
        self.assert_only_safe_failures(["effort", "effort", "output_config", "image"])

    def test_same_service_schema_retry_rechecks_authorization_before_sending(self):
        profile = dict(self.profile, provider="model_api", reasoningEffort="low")
        self.opener.open.side_effect = [rejected(dict(error=dict(param="text.format")))]
        with patch.object(model_api, "credential", side_effect=[KEY, model_api.ConfigError("撤销", code="revoked")]):
            with self.assertRaisesRegex(transport.ModelApiError, "撤销"):
                transport.request(profile, payload(), self.work)
        self.assertEqual(self.opener.open.call_count, 1)
        self.assert_only_safe_failures(["revoked"])

    def test_failures_include_service_reason_and_usage_without_reflecting_service_fields(self):
        completed = dict(output_text=GOOD)
        profile = dict(self.profile, provider="model_api", reasoningEffort="max")
        self.opener.open.side_effect = [
            wire(dict(completed, reasoning={"effort": KEY})),
            wire(dict(completed, incomplete_details={"reason": "max_output_tokens"},
                      usage={"output_tokens": 2048, "details": KEY})),
            wire(dict(completed, incomplete_details={"reason": "model_context_window_exceeded"})),
            wire(dict(completed, incomplete_details={"reason": "content_filter"})),
            wire(dict(completed, error={"message": KEY})),
            OSError("network failure with " + KEY)]
        for match in ("档位", "截断", "上下文", "拒答", "拒绝", "网络"):
            with self.assertRaisesRegex(transport.ModelApiError, match):
                transport.request(profile, payload(), self.work)
        self.assert_only_safe_failures(["effort_mismatch", "length", "context", "refusal", "request", "network"])
        log = (self.work / "模型请求测时.jsonl").read_text("utf8")
        truncated = json.loads(log.splitlines()[1])
        self.assertTrue(truncated["truncated"])
        self.assertNotIn("max_tokens", truncated)
        self.assertNotIn("answer_budget_tokens", truncated)
        self.assertEqual(truncated["tokenPolicy"], "service_default")
        self.assertEqual(truncated["reasoning_effort"], "max")
        self.assertEqual(truncated["usage"], {"output_tokens": 2048})
        summary = transport.episode_detail(self.work, profile)
        self.assertNotIn("成功", summary)
        self.assertIn("6 次", summary)
        self.assertIn("网络", summary)
        self.assertNotIn(KEY, summary)

    def test_confirmation_requires_server_field_and_details_are_scoped_to_one_profile_and_episode(self):
        profile = dict(self.profile, provider="model_api", reasoningEffort="medium")
        confirmed = dict(output_text=GOOD, reasoning=dict(effort="medium"), model="a")
        usage = dict(output_tokens=31, output_tokens_details=dict(reasoning_tokens=15, text=KEY))
        self.opener.open.side_effect = [wire(dict(output_text=GOOD, model=KEY, usage=usage)),
                                        wire(confirmed), wire(dict(confirmed, output_text='{"note":"完整"}'))]
        report = self.work / "模型请求测时.jsonl"
        self.assertNotIn("成功", transport.episode_detail(self.work, profile))
        self.assertEqual(transport.episode_detail(self.work, dict(provider="local")), "")
        transport.request(profile, payload(), self.work)
        self.assertIn("服务端未确认", transport.episode_detail(self.work, profile))
        self.assertEqual(json.loads(report.read_text("utf8"))["usage"]["reasoning_tokens"], 15)
        transport.request(profile, payload(), self.work)
        transport.request(profile, payload(limit=2), self.work)
        info = transport.episode_detail(self.work, profile)
        self.assertIn("medium", info)
        self.assertIn("2/3", info)
        self.assertIn("需复核", info)
        self.assertNotIn("成功", transport.episode_detail(self.work / "other", profile))
        self.assertNotIn("成功", transport.episode_detail(self.work, dict(profile, model="other")))
        self.assertNotIn("成功", transport.episode_detail(self.work, dict(profile, endpoint="https://other.invalid")))
        raw = report.read_text("utf8")
        self.assertNotIn(KEY, raw)
        self.assertNotIn("回头", raw)
        last = json.loads(raw.splitlines()[-1])
        self.assertFalse(last["reusable"])
        self.assertEqual(last["suspect_fields"], ["note"])
        last.update(finish="error", errorCode="image", error=KEY)
        with report.open("ab") as stream:
            stream.write(b"\xff\n" + json.dumps(last).encode() + b"\n{")
        after = transport.episode_detail(self.work, profile)
        self.assertNotIn(KEY, after)
        self.assertIn("图片", after)

    def test_refusal_and_partial_items_override_otherwise_valid_text_without_retry(self):
        valid = dict(type="output_text", text=GOOD)
        refusal = dict(type="refusal", refusal=KEY)
        for item in (dict(type="message", status="incomplete", content=[valid]),
                     dict(type="message", content=[dict(valid, truncated=True)]),
                     dict(type="message", content=[dict(valid, finish_reason="length")]),
                     dict(type="message", content=[valid, refusal]),
                     dict(type="message", content=[refusal]),
                     dict(type="message", content=[dict(type="output_text", text=None)])):
            self.opener.open.return_value = wire(dict(status="completed", output=[item], output_text=GOOD))
            with self.assertRaises(transport.ModelApiError) as failed:
                transport.request(self.profile, payload(), self.work)
            self.assertNotIn(KEY, str(failed.exception))
        with self.assertRaises(transport.ModelApiError):
            transport._extract(dict(stop_reason="end_turn", content=[dict(type="text", text=GOOD), refusal]), True)
        self.assertEqual(self.opener.open.call_count, 6)
        self.assert_only_safe_failures(["incomplete", "length", "length", "refusal", "refusal", "invalid"])

    def test_valid_split_text_fallback_and_locked_telemetry(self):
        self.opener.open.side_effect = [
            wire(dict(output=None, output_text="```JSON\n" + GOOD + "\n```")),
            wire(dict(stop_reason="end_turn", content=[dict(type="thinking", thinking=KEY),
                      dict(type="text", text=GOOD[:4]), dict(type="text", text=GOOD[4:])]))]
        with patch.object(Path, "open", side_effect=PermissionError("busy")):
            for profile in (self.profile, self.other):
                answer = transport.request(profile, payload(), self.work)
                self.assertEqual(answer["choices"][0]["message"]["content"], GOOD)
                self.assertNotIn(KEY, str(answer))
        self.assertEqual(self.opener.open.call_count, 2)

    def test_shadowed_secret_and_unrelated_gateway_errors_do_not_trigger_retries(self):
        self.opener.open.side_effect = [
            wire(dict(output_text='{"note":"' + KEY + '","note":"ok"}')),
            rejected(dict(error=dict(message="bad image", input=dict(text=dict(format="json_schema")))))]
        for _ in range(2):
            with self.assertRaises(transport.ModelApiError) as failure:
                transport.request(self.profile, payload(), self.work)
            self.assertNotIn(KEY, str(failure.exception))
        self.assertEqual(self.opener.open.call_count, 2)
        self.assert_only_safe_failures(["invalid", "image"])

    def test_successful_fallback_is_limited_to_same_profile_and_schema_and_expires(self):
        self.opener.open.side_effect = [
            rejected(dict(error=dict(message="unsupported text.format", echoed=KEY))),
            *(wire(dict(output_text=GOOD)) for _ in range(6))]
        with patch.object(transport.time, "monotonic", return_value=10) as clock:
            transport.request(self.profile, payload("A"), self.work)
            transport.request(self.profile, payload("B"), self.work)
            transport.request(dict(self.profile, model="b"), payload(), self.work)
            transport.request(dict(self.profile, endpoint="https://other.invalid/v1/responses"), payload(), self.work)
            transport.request(self.profile, payload(limit=10), self.work)
            clock.return_value += 301
            transport.request(self.profile, payload(), self.work)
        self.assertEqual(["text" in body for body in self.bodies()], [True, False, False, True, True, True, True])
        self.assertEqual(self.bodies()[2]["input"][0]["content"][0]["text"], "B")
        self.assertNotIn(KEY, str(transport._last_plain_success))
        self.assertNotIn(KEY, (self.work / "模型请求测时.jsonl").read_text("utf8"))

    def test_failed_fallback_does_not_disable_structured_output(self):
        self.opener.open.side_effect = [
            rejected(dict(detail=[dict(loc=["body", "output_config"], type="extra_forbidden")]), 422),
            wire(dict(content=[dict(type="text", text="{}")])),
            wire(dict(content=[dict(type="text", text=GOOD)]))]
        with self.assertRaises(ValueError):
            transport.request(self.other, payload(), self.work)
        transport.request(self.other, payload(), self.work)
        self.assertEqual(["output_config" in body for body in self.bodies()], [True, False, True])

    def test_user_echo_conflicting_status_and_large_error_echo_are_not_decisions_or_retry_signals(self):
        self.opener.open.side_effect = [
            wire(dict(output=[dict(type="message", role="user", content=[dict(type="output_text", text=GOOD)])])),
            BytesIO(b'{"status":"incomplete","status":"completed","output_text":"{\\"note\\":\\"ok\\"}"}'),
            rejected(dict(error=dict(message="invalid image",
                                     input=dict(response_format="json_schema", image="x" * 20000))))]
        for _ in range(3):
            with self.assertRaises(transport.ModelApiError):
                transport.request(self.profile, payload(), self.work)
        self.assertEqual(self.opener.open.call_count, 3)


if __name__ == "__main__":
    unittest.main()
