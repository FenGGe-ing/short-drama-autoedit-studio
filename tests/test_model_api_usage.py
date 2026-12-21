"""Synthetic API progress receipts only. No desktop, credentials, media or network."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import model_api_log as audit


PROFILE = dict(provider="model_api", protocol="responses", endpoint="https://fixture.invalid/v1/responses",
               model="fixture-model", reasoningEffort="high")
USAGE = dict(input_tokens=100, cached_tokens=45, output_tokens=32, reasoning_tokens=8)
SECRET = ("sk-" + "x" * 32)


def receipt(profile=PROFILE, **fields):
    row = audit.start_entry(profile)
    row.update(schema="camera_decision", attempts=1, seconds=1.125, finish="stop", valid=True,
               model=profile["model"], reasoning_effort="high", usage=USAGE, effortConfirmed=True)
    row.update(fields)
    return row


class UsageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)

    def report(self, *rows, profile=PROFILE):
        path = self.work / audit.LOG_NAME
        with path.open("wb") as handle:
            for row in rows:
                handle.write(json.dumps(row).encode() + b"\n")
        return audit.episode_detail(self.work, profile)

    def test_token_subsets_are_included_and_zero_is_distinct_from_absence(self):
        entry = receipt(usage=dict(USAGE, total_tokens=132, cached_tokens=0))
        for message in (audit.request_detail(entry), self.report(entry)):
            for field in ("输入 100", "含缓存命中 0", "输出 32", "含思考 8", "耗时 1.125 秒"):
                self.assertIn(field, message)
            self.assertNotIn("输出 40", message)
        entry = receipt(usage=dict(input_tokens=100, output_tokens=32))
        for message in (audit.request_detail(entry), self.report(entry)):
            self.assertIn("缓存命中未返回", message)
            self.assertIn("思考未返回", message)
            self.assertNotIn("命中 0", message)
            self.assertNotIn("思考 0", message)

    def test_auto_breakdown_includes_charged_failures_without_claiming_confirmation(self):
        profile = dict(PROFILE, reasoningEffort="auto")
        first = receipt(profile, reasoning_effort="none", seconds=0.11)
        second = receipt(profile, reasoning_effort="low", seconds=0.25, effortConfirmed=False)
        third = receipt(profile, reasoning_effort="low", finish="length", valid=False, seconds=0.64,
                        errorCode="reasoning_limit", usage=dict(USAGE, reasoning_tokens=32))
        info = self.report(first, second, third, profile=profile)
        for item in ("自动选档", "none×1", "low×2", "成功 2 次", "1/2", "累计耗时 1 秒", "输入 300",
                     "缓存命中 135", "输出 96", "思考 48", "思考已用完"):
            self.assertIn(item, info)
        self.assertNotIn("auto", info)
        self.assertLessEqual(len(info), 240)
        self.assertIn("请求档位 none", audit.request_detail(first))
        self.assertIn("请求档位 low", audit.request_detail(second))
        self.assertNotIn("auto", audit.request_detail(third))

    def test_missing_usage_or_duration_is_not_presented_as_an_episode_total(self):
        mixed = receipt(usage=dict(input_tokens=60, output_tokens=20, reasoning_tokens=0))
        failed = receipt(finish="error", valid=False, errorCode="network", seconds=None, usage=None)
        info = self.report(receipt(), mixed, failed)
        for part in ("输入 160 token〔仅2/3次〕", "缓存命中 45〔仅1/3次〕",
                     "输出 52 token〔仅2/3次〕", "思考 8〔仅2/3次〕", "2.25 秒〔仅2/3次〕", "网络"):
            self.assertIn(part, info)
        self.assertNotIn("累计耗时", info)
        self.assertLessEqual(len(info), 240)
        blank = self.report(failed)
        self.assertIn("用量未返回", blank)
        self.assertNotIn("输入 0", blank)

    def test_bad_counts_and_times_are_not_coerced_or_reflected(self):
        for bad in (True, -4, 1.9, "37", 2**40, [], {}, None):
            entry = receipt(usage=dict(input_tokens=bad, output_tokens=bad,
                                       cached_tokens=10, reasoning_tokens=5))
            self.assertIn("用量未返回", self.report(entry))
            self.assertIn("用量未返回", audit.request_detail(entry))
        for bad in (True, -0.03, "2", float("nan"), float("inf"), 2**999):
            self.assertIn("耗时未记录", audit.request_detail(receipt(seconds=bad)))
        over = receipt(usage=dict(USAGE, cached_tokens=101, reasoning_tokens=33))
        info = self.report(over)
        self.assertIn("输入 100", info)
        self.assertIn("输出 32", info)
        self.assertNotIn("命中 101", info)
        self.assertNotIn("思考 33", info)

    def test_profile_and_model_mismatch_and_unissued_requests_cannot_raise_totals(self):
        others = [receipt(dict(PROFILE, **fields)) for fields in (
            {"protocol": "anthropic"}, {"endpoint": "https://other.invalid/"},
            {"model": "other"}, {"reasoningEffort": "low"})]
        others += [receipt(model="wrong"), receipt(provider="local"), receipt(attempts=0),
                   receipt(valid=False), receipt(profileId="bad"), receipt(attempts=True)]
        self.assertNotIn("成功", self.report(*others))
        revoked = dict(audit.start_entry(PROFILE), errorCode="revoked", usage=USAGE, seconds=0)
        info = self.report(receipt(), *others, revoked)
        for token in ("成功 1 次", "累计耗时 1.125 秒", "输入 100", "授权已撤销"):
            self.assertIn(token, info)
        self.assertNotIn("仅1/", info)
        self.assertIn("未发送模型请求", audit.request_detail(revoked))
        self.assertNotIn("输入", audit.request_detail(revoked))

    def test_off_and_none_differ_and_older_receipts_still_show_the_pinned_effort(self):
        old = receipt()
        old.pop("reasoning_effort")
        self.assertIn("请求档位 high", audit.request_detail(old))
        off = dict(PROFILE, reasoningEffort="off")
        omitted = receipt(off, reasoning_effort=None)
        none = dict(PROFILE, reasoningEffort="none")
        explicit = receipt(none, reasoning_effort="none")
        for message in (self.report(omitted, profile=off), audit.request_detail(omitted)):
            self.assertIn("未发送", message)
            self.assertNotIn("none", message)
        for message in (self.report(explicit, profile=none), audit.request_detail(explicit)):
            self.assertIn("请求档位 none", message)
            self.assertNotIn("未发送", message)

    def test_action_labels_are_allowlisted_in_both_start_and_finish_lines(self):
        for schema in ("camera_decision", "camera_detail", "action_match", "picture_cutaway", "interior_choice",
                       "object_continuity", "heard_variants", "script_links", "story_focus", "story_contrast",
                       "music_sections", "music_locations", "music_narrative", "music_cues", "sound_spots",
                       "timeline_sound_spots", "connection_test"):
            label = audit.request_label(schema)
            self.assertNotEqual(label, "模型判断")
            self.assertTrue(audit.request_detail(receipt(schema=schema)).startswith(label))
        for value in (None, [], {}, 9, SECRET):
            self.assertEqual(audit.request_label(value), "模型判断")

    def test_forged_response_fields_never_reach_either_progress_line(self):
        profile = dict(PROFILE, model=SECRET)
        forged = receipt(profile, schema=SECRET + "\n", reasoning_effort=SECRET, httpStatus=403,
                         errorCode="auth", finish="error", valid=False, error=SECRET, prompt=SECRET,
                         message=SECRET, modelConfirmed=SECRET, endpoint="https://fixture.invalid/" + SECRET,
                         usage=dict(USAGE, raw=SECRET))
        for message in (self.report(forged, profile=profile), audit.request_detail(forged)):
            self.assertIn("HTTP 403", message)
            self.assertNotIn(SECRET, message)
            self.assertNotIn("fixture.invalid", message)
            self.assertNotIn("\n", message)
        self.assertEqual(audit.request_detail(None), "")


if __name__ == "__main__":
    unittest.main()
