"""Text-only regressions for portable subtitle references and complete writeback."""

import importlib.util
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock, Mock


# Put the overlay above the delivered base without changing any other suite's imports.
_root = Path(__file__).resolve().parents[1]
_base = _root / "subtitle_kit/app/resolve_kit"


def _package(name, subdir):
    paths = [str(_base / subdir)]
    spec = importlib.util.spec_from_file_location(
        name, _base / subdir / "__init__.py", submodule_search_locations=paths,
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_package("_rc19_reference", "")
_package("_rc19_reference.core", "core")
_package("_rc19_reference.engines", "engines")
from _rc19_reference.core.linebreak_engine import segment_timed_tokens
from _rc19_reference.core.phrase_display import recover_display
from _rc19_reference.core.pipeline_subtitles import refresh_script_references
from _rc19_reference.core.reference_context import ScriptLines, episode_lines, resolve_reference
from _rc19_reference.core.script_parser import parse_script_text, script_diff, workspace_dialogue
from _rc19_reference.service import KitService


PREVIOUS = "我已托白果带着账本赶去北边的码头"
CURRENT = "城南市场刚刚开门咱们去那边买点东西"
NEXT = "车票早就准备好了明早一起坐车去省城"
DIALOGUE = {"3": ["没有念出的旧台词", PREVIOUS], "4": [CURRENT], "5": [NEXT, "还有一句也没有念"]}
ROLES = {"3": ["甲", "乙"], "4": ["丙"], "5": ["丁", "戊"]}


class ScriptContextTests(unittest.TestCase):
    def test_roles_and_continuations_survive_parsing_without_becoming_hotwords(self):
        raw = (
            "第1集\u2029陆青 内心OS：下雨了，\n记得带伞。\u2029陆青：走吧。\u2029"
            "△两人离开。\u2029许明（VO）：你们先走。\u2029许明 V.O.：我随后到。\u2029"
            "旁白：第二天。\u2029画外音：快上车！\u2029O.S.：还好来得及。\u2029"
            "陆青【内心OS】：又是这里。\u2029镜头：窗外大雨。\u2029第2集\u2029陆青 内心OS：结束了。"
        )
        parsed = parse_script_text("例.docx", raw)
        self.assertEqual(parsed["speakers"]["1"], [
            "陆青 OS", "陆青 OS", "陆青", "许明 VO", "许明 VO", "旁白", "VO", "OS", "陆青 OS",
        ])
        self.assertEqual(parsed["episodes"]["1"], [
            "下雨了,", "记得带伞。", "走吧。", "你们先走。", "我随后到。", "第二天。", "快上车!",
            "还好来得及。", "又是这里。",
        ])
        self.assertEqual(parsed["episodes"]["2"], ["结束了。"])
        self.assertCountEqual(parsed["hotwords"], ["陆青", "许明"])
        self.assertEqual(parsed["raw_text"], raw)

    def test_plain_lines_and_old_dialogue_interface(self):
        script = parse_script_text("例.txt", "别着急。\n我们一起走。")
        self.assertEqual(script["speakers"]["1"], ["", ""])
        lines = script["episodes"]["1"]
        result = resolve_reference(lines, "别着急，我们一起走。", [])
        self.assertEqual(result[2:5], workspace_dialogue(lines, "别着急我们一起走", []))
        self.assertEqual(result[5:], (set(), {3}))

    def test_acting_notes_can_include_a_delivery_label_in_either_order(self):
        parsed = parse_script_text("例.txt", (
            "陆青（屏息、OS）：怎么会这样？\n陆青（轻声）内心OS：他来了。\n"
            "许明（画外音，喊）：我来拿伞。\n【旁白】内外一片安静。\n许明（语气：低声）：别告诉旁白。"
        ))
        self.assertEqual(parsed["speakers"]["1"], ["陆青 OS", "陆青 OS", "许明 VO", "旁白", "许明"])
        self.assertEqual(parsed["episodes"]["1"][-2], "内外一片安静。")
        self.assertEqual(parsed["episodes"]["1"][-1], "别告诉旁白。")
        self.assertCountEqual(parsed["hotwords"], ["陆青", "许明"])

    def test_weak_strong_and_turn_offsets_are_aligned_to_spoken_characters(self):
        script = parse_script_text("例.txt", "陆青：你看，车来了！\n陆青 内心OS：终于到了。\n许明：快上车。")
        lines = episode_lines(script["episodes"], 1, script["speakers"])
        selected, _, revised, breaks, supported, turns, ends = resolve_reference(lines, "你看车来了终于到了快上车", [])
        self.assertIs(lines.resolved, selected)
        self.assertEqual(revised, "你看车来了终于到了快上车")
        self.assertTrue(supported)
        self.assertEqual(breaks, [2, 5, 9])
        self.assertEqual(turns, {5, 9})
        self.assertEqual(ends, {5, 9})

    def test_a_complete_one_character_turn_at_a_cut_needs_unique_support(self):
        speakers = {"4": ["甲", "乙", "丙"]}
        lines = episode_lines({"4": ["走！", CURRENT + "。", "好。"]}, 4, speakers)
        result = resolve_reference(lines, "走" + CURRENT + "好", [])
        self.assertEqual(result[5], {1, len(CURRENT) + 1})
        self.assertEqual(result[6], result[5])
        self.assertTrue(result[5] <= set(result[3]))
        clipped = episode_lines({"4": ["赶快走！", CURRENT, "好好想想。"]}, 4, speakers)
        self.assertEqual(resolve_reference(clipped, "走" + CURRENT + "好", [])[5], set())

    def test_suffix_and_head_require_independent_evidence_and_are_replayable(self):
        lines = episode_lines(DIALOGUE, "4", ROLES, ["白果", "无关热词"])
        self.assertEqual(json.loads(json.dumps(lines)), [CURRENT])
        selected, words, revised, _, supported, turns, _ = resolve_reference(
            lines, PREVIOUS + CURRENT + NEXT, [],
        )
        self.assertTrue(supported)
        self.assertEqual(words, ["白果"])
        self.assertEqual(selected, [PREVIOUS, CURRENT, NEXT])
        self.assertEqual(selected.selection, (1, 1))
        self.assertEqual(turns, {len(PREVIOUS), len(PREVIOUS + CURRENT)})
        self.assertEqual(revised, PREVIOUS + CURRENT + NEXT)
        restored = episode_lines(DIALOGUE, "4", ROLES, selection=list(selected.selection))
        self.assertEqual(restored, selected)
        self.assertEqual(restored.speakers, ("乙", "丙", "丁"))
        self.assertEqual(lines, [CURRENT])
        self.assertEqual(resolve_reference(lines, CURRENT, [])[0], [CURRENT])
        self.assertEqual(episode_lines(DIALOGUE, 4, ROLES, selection=[-1, 999]), [CURRENT])

    def test_no_neighbor_without_current_or_without_both_contiguous_edges(self):
        for original in (PREVIOUS, PREVIOUS + CURRENT[:6], PREVIOUS + "闲聊内容完全不相干" + CURRENT,
                         PREVIOUS + CURRENT[9:], PREVIOUS[-7:] + CURRENT, CURRENT + NEXT[:7]):
            with self.subTest(original=original):
                lines = episode_lines(DIALOGUE, 4, ROLES)
                selected, _, revised, *_ = resolve_reference(lines, original, [])
                self.assertEqual(selected.selection, (0, 0))
                self.assertEqual(revised, original)

    def test_no_reused_or_ambiguous_reference(self):
        for episodes in (
            {**DIALOGUE, "3": [PREVIOUS, PREVIOUS]},
            {**DIALOGUE, "5": [PREVIOUS]},
            {**DIALOGUE, "3": [PREVIOUS, "中间还有一段完全没有念出来"]},
            {**DIALOGUE, "3": [PREVIOUS[:8], "中间还有一段完全没有念出来", PREVIOUS[8:]]},
            {**DIALOGUE, "3": [PREVIOUS[:8], "嗯", PREVIOUS[8:]]},
            {**DIALOGUE, "3": [PREVIOUS, "好"]},
        ):
            self.assertEqual(resolve_reference(episode_lines(episodes, 4), PREVIOUS + CURRENT, [])[0], [CURRENT])
        self.assertEqual(resolve_reference(episode_lines(DIALOGUE, 4), PREVIOUS * 2 + CURRENT, [])[0], [CURRENT])

    def test_omitted_line_is_never_generated_or_used_as_a_turn(self):
        lines = episode_lines({"2": [PREVIOUS, "有人按响了门铃。", CURRENT]}, "2", {"2": ["甲", "乙", "甲"]})
        _, _, revised, _, _, turns, _ = resolve_reference(lines, PREVIOUS + CURRENT, [])
        self.assertEqual(revised, PREVIOUS + CURRENT)
        self.assertFalse(turns)

    def test_recurring_or_low_information_utterance_does_not_identify_mapped_episode(self):
        for script, utterance in ((CURRENT * 2, CURRENT), ("哈哈" * 9, "哈哈" * 9)):
            lines = episode_lines({**DIALOGUE, "4": [script]}, 4)
            self.assertEqual(resolve_reference(lines, PREVIOUS + utterance, [])[0], [script])


class AnchoredGapTests(unittest.TestCase):
    def test_missing_penultimate_syllable_keeps_the_next_speaker_at_the_existing_token(self):
        heard = "你等我下我去门口找人"
        script = ScriptLines(["你等我一下。", "我去门口找人。"], ["甲", "乙"])
        lines, _, revised, breaks, _, turns, ends = resolve_reference(script, heard, [])
        tokens = [dict(text=ch, start_sec=i * .15, end_sec=(i + 1) * .15) for i, ch in enumerate(revised)]
        tokens, breaks, turns, ends, changes = recover_display(tokens, lines, breaks, turns, ends, heard)
        self.assertEqual((breaks, turns, ends, changes), ([4], {4}, {4}, []))
        cues = segment_timed_tokens(tokens, 25, script_breaks=breaks, speaker_breaks=turns, sentence_ends=ends)
        self.assertEqual([row["text"] for row in cues], ["你等我下", "我去门口找人"])
        self.assertEqual((cues[0]["end_frame"], cues[1]["start_frame"]), (15, 15))
        self.assertEqual([(d["cue_idx"], d["script_text"]) for d in script_diff(cues, lines)], [(0, "一")])

    def test_second_syllable_of_next_speaker_can_be_absent(self):
        lines = ScriptLines(["到门口找经理。", "我会马上过去。"], ["甲", "乙"])
        result = resolve_reference(lines, "到门口找经理我马上过去", [])
        self.assertEqual(result[5], {6})
        self.assertEqual(result[2], "到门口找经理我马上过去")

    def test_dont_infer_a_turn_from_weak_repeated_or_unlabelled_anchors(self):
        first, second = "你等我一下。", "我去门口找人。"
        for lines, heard in (
            (ScriptLines([first, second]), "你等我下我去门口找人"),
            (ScriptLines([first, second], ["甲", "甲"]), "你等我下我去门口找人"),
            (ScriptLines([first, second], ["甲", "乙"]), "你等我一我去门口找人"),
            (ScriptLines(["快一下。", second], ["甲", "乙"]), "快下我去门口找人"),
            (ScriptLines(["你等我一会。", first, second], ["甲", "甲", "乙"]), "你等我下我去门口找人"),
        ):
            with self.subTest(lines=lines, heard=heard):
                self.assertEqual(resolve_reference(lines, heard, [])[5], set())

    def test_one_missing_line_is_a_local_warning_only(self):
        first, missing, last = "证据已经锁进抽屉", "明天中午我会烧掉合同", "今晚大家都别说出去"
        lines = ScriptLines([first + "。", missing + "。", last + "。"], ["甲", "甲", "乙"])
        selected, _, revised, _, _, turns, _ = resolve_reference(lines, first + last, [])
        self.assertEqual(revised, first + last)
        self.assertEqual(turns, {len(first)})
        for texts in ([first + last], [first, last]):
            cues = [dict(text=text, start_frame=i * 30, end_frame=(i + 1) * 30) for i, text in enumerate(texts)]
            [gap] = script_diff(cues, selected)
            self.assertTrue(gap["missing_line"])
            self.assertEqual((gap["cue_idx"], gap["script_reference"]), (0, missing))
            report = refresh_script_references(cues, {}, selected)
            report = refresh_script_references(cues, report, selected)
            self.assertEqual((report["warn_count"], report["error_count"]), (1, 0))
            self.assertIn(missing, report["flagged"][0]["detail"])
            self.assertEqual([row["text"] for row in cues], texts)

    def test_neighbor_cannot_bridge_a_missing_mapped_reply_or_recapped_episode(self):
        for episodes, heard in (
            ({**DIALOGUE, "4": ["嗯", CURRENT]}, PREVIOUS + CURRENT),
            ({**DIALOGUE, "4": [CURRENT, "嗯"]}, CURRENT + NEXT),
            ({**DIALOGUE, "3": [CURRENT, PREVIOUS]}, PREVIOUS + CURRENT),
            ({**DIALOGUE, "5": [NEXT, CURRENT]}, CURRENT + NEXT),
        ):
            with self.subTest(episodes=episodes):
                selected, _, revised, *_ = resolve_reference(episode_lines(episodes, 4), heard, [])
                self.assertEqual(selected.selection, (0, 0))
                self.assertEqual(revised, heard)

    def test_short_or_consecutive_missing_replies_are_one_review_not_text_or_time(self):
        for missing in (["快走"], ["柜子已经上锁", "钥匙还在这里"], ["柜子已经上锁", "钥匙还在这里", "不要回头"]):
            lines = ScriptLines([PREVIOUS, *missing, CURRENT], ["甲"] * (len(missing) + 1) + ["乙"])
            selected, _, revised, _, _, turns, _ = resolve_reference(lines, PREVIOUS + CURRENT, [])
            self.assertEqual(revised, PREVIOUS + CURRENT)
            self.assertFalse(turns)
            for texts in ([PREVIOUS, CURRENT], [PREVIOUS + CURRENT]):
                with self.subTest(missing=missing, texts=texts):
                    cues = [dict(text=t, start_frame=i * 25, end_frame=(i + 1) * 25) for i, t in enumerate(texts)]
                    gap, = script_diff(cues, selected)
                    self.assertEqual(gap['missing_line_count'], len(missing))
                    self.assertEqual(gap['script_text'], ''.join(missing))
                    twice = refresh_script_references(cues, refresh_script_references(cues, {}, selected), selected)
                    self.assertEqual((twice['warn_count'], twice['error_count']), (1, 0))
                    self.assertEqual([(c['text'], c['start_frame'], c['end_frame']) for c in cues],
                                     [(t, i * 25, (i + 1) * 25) for i, t in enumerate(texts)])

    def test_repeated_edge_character_moves_only_review_not_cue_or_turn(self):
        for left, absent, right in (
            (PREVIOUS, ["柜子已经上锁", "不要回头"], CURRENT),
            (CURRENT, ["城里已经下雪", "钥匙还在这里"], "城外的工厂下午就会停工"),
        ):
            with self.subTest(absent=absent):
                lines = ScriptLines([left, *absent, right], ["甲", "甲", "甲", "乙"])
                cues = [dict(text=left), dict(text=right)]
                gap, = script_diff(cues, lines)
                self.assertEqual((gap['asr_start'], gap['asr_end']), (len(left), len(left)))
                self.assertEqual((gap['cue_idx'], gap['between_cues'], gap['script_text']), (0, True, ''.join(absent)))
                self.assertEqual([row['text'] for row in cues], [left, right])
                lines.selection = (2, 0)
                self.assertFalse(any(row.get('missing_line') for row in script_diff(cues, lines)))

    def test_consecutive_gaps_do_not_cross_episodes_roles_or_weak_anchors(self):
        missing = ["柜子已经上锁", "钥匙还在这里"]
        for left, roles, selection in (
            (PREVIOUS, ["甲", "甲", "甲", "乙"], (2, 0)),
            (PREVIOUS, ["甲", "甲", "乙", "乙"], (0, 0)),
            (PREVIOUS, ["甲", "丙", "丙", "乙"], (0, 0)),
            (PREVIOUS[-6:], ["甲", "甲", "甲", "乙"], (0, 0)),
        ):
            lines = ScriptLines([left, *missing, CURRENT], roles)
            lines.selection = selection
            cues = [dict(text=left), dict(text=CURRENT)]
            self.assertFalse(any(gap.get('missing_line') for gap in script_diff(cues, lines)))

    def test_shifted_gaps_are_reviewed_independently(self):
        first, second = ["柜子已经上锁", "不要回头"], ["车窗外下雪了", "快点出发"]
        for roles, expected in (("甲甲甲乙乙乙丁", [0, 1]), ("甲甲甲乙丙丙丁", [0]), ("甲丙丙乙乙乙丁", [1])):
            with self.subTest(roles=roles):
                lines = ScriptLines([PREVIOUS, *first, CURRENT, *second, NEXT], list(roles))
                cues = [dict(text=t, start_frame=i*40, end_frame=(i+1)*40)
                        for i, t in enumerate((PREVIOUS, CURRENT, NEXT))]
                gaps = script_diff(cues, lines)
                self.assertEqual([(g['cue_idx'], g['script_text']) for g in gaps],
                                 [(i, ''.join((first, second)[i])) for i in expected])
                audit = refresh_script_references(cues, {}, lines)
                self.assertEqual((audit['warn_count'], audit['error_count']), (len(expected), 0))
                self.assertEqual(''.join(c['text'] for c in cues), PREVIOUS + CURRENT + NEXT)

    def test_repeated_prefix_does_not_assign_absent_speaker_or_hide_true_turn(self):
        rows = [CURRENT, "车票别弄丢了", "回家拿伞", NEXT]
        cues = [dict(text=CURRENT), dict(text=NEXT)]
        for roles, warnings in (("甲乙乙甲", 0), ("甲甲甲甲", 1)):
            lines = ScriptLines(rows, list(roles))
            selected, _, revised, _, _, turns, _ = resolve_reference(lines, CURRENT + NEXT, [])
            self.assertEqual(revised, CURRENT + NEXT)
            self.assertEqual(turns, set())
            gaps = script_diff(cues, selected)
            self.assertEqual(len(gaps), warnings)
            if warnings:
                self.assertEqual(gaps[0]['script_text'], ''.join(rows[1:3]))
        actual = resolve_reference(ScriptLines(rows, list("甲乙乙甲")), ''.join(rows), [])
        self.assertEqual(actual[5], {len(CURRENT), len(''.join(rows[:3]))})
        self.assertEqual(actual[2], ''.join(rows))

    def test_shared_episode_seam_requires_two_occurrences_to_assign_both_roles(self):
        # One utterance ending in 码头 is not also a second person's reply.
        for before in (True, False):
            with self.subTest(before=before):
                if before:
                    episodes, roles = {'1': [PREVIOUS], '2': ['码头', CURRENT]}, {'1': ['甲'], '2': ['乙', '甲']}
                    left, overlap, right, wanted = PREVIOUS, '码头', CURRENT, (1, 0)
                else:
                    episodes, roles = {'2': [CURRENT, '车票'], '3': [NEXT]}, {'2': ['甲', '乙'], '3': ['甲']}
                    left, overlap, right, wanted = CURRENT, '车票', NEXT, (0, 1)
                context = episode_lines(episodes, 2, roles)
                once = resolve_reference(context, left + right, [])
                self.assertEqual(once[0].selection, (0, 0))
                self.assertEqual(once[5], set())
                self.assertEqual(once[2], left + right)
                twice = resolve_reference(context, left + overlap + right, [])
                self.assertEqual(twice[0].selection, wanted)
                self.assertEqual(twice[5], {len(left), len(left + overlap)})
                self.assertEqual(twice[2], left + overlap + right)
                local = resolve_reference(context, ''.join(episodes['2']), [])
                self.assertEqual(local[5], {len(episodes['2'][0])})

    def test_shared_reply_is_not_evidence_even_below_neighbor_acceptance(self):
        for neighbor, word in (('我已托白果带着账本赶去码头', '码头'), (PREVIOUS, '北边的码头'),
                               ('今天下雨了', '下雨了'), (PREVIOUS, '账本赶去北边的码头')):
            for before in (True, False):
                with self.subTest(neighbor=neighbor, word=word, before=before):
                    if before:
                        context = episode_lines({'1': [neighbor], '2': [word, CURRENT]}, 2,
                                                {'1': ['甲'], '2': ['乙', '甲']})
                        left, right = neighbor, CURRENT
                    else:
                        left, right = CURRENT, word + neighbor[:-len(word)]
                        context = episode_lines({'2': [CURRENT, word], '3': [right]}, 2,
                                                {'2': ['甲', '乙'], '3': ['甲']})
                    once = resolve_reference(context, left + right, [])
                    self.assertEqual(once[0].selection, (0, 0))
                    self.assertEqual(once[2], left + right)
                    self.assertFalse(once[5])
                    twice = resolve_reference(context, left + word + right, [])
                    expected = {len(left) + len(word) if before else len(left)}
                    if len(neighbor) >= 12:
                        expected = {len(left), len(left) + len(word)}
                    self.assertEqual(twice[5], expected)
                    self.assertEqual(twice[2], left + word + right)
                    local = resolve_reference(context, ''.join(context), [])
                    self.assertEqual(local[5], {len(context[0])})

    def test_ambiguous_turns_do_not_depend_on_missing_review_length(self):
        phrase = '回家拿伞记得带上备用的钥匙明天中午到家后再说吧'
        for length in (5, 17, 18, 19, 20, 65):
            for shared in ('车票', '车票早就准备好了'):
                absent = [shared + '别弄丢了', (phrase * 3)[:length]]
                rows = [CURRENT, *absent, NEXT]
                with self.subTest(length=length, shared=shared):
                    lines = ScriptLines(rows, list('甲乙乙甲'))
                    once = resolve_reference(lines, CURRENT + NEXT, [])
                    self.assertEqual(once[2], CURRENT + NEXT)
                    self.assertEqual(once[5], set())
                    cues = [dict(text=t, start_frame=i*40, end_frame=(i+1)*40) for i, t in enumerate((CURRENT, NEXT))]
                    refresh_script_references(cues, {}, lines)
                    self.assertEqual([(c['text'], c['start_frame'], c['end_frame']) for c in cues],
                                     [(CURRENT, 0, 40), (NEXT, 40, 80)])
                    full = resolve_reference(lines, ''.join(rows), [])
                    self.assertEqual(full[5], {len(CURRENT), len(''.join(rows[:-1]))})

    def test_missing_suffix_or_multirow_prefix_cannot_supply_a_speaker(self):
        long_line = '他让我明天中午带着所有文件回去开会再去学校接孩子放学'
        for rows, heard in (
            ([PREVIOUS, long_line, '记得到北边的码头', CURRENT], PREVIOUS + CURRENT),
            ([CURRENT, '车票', '早就准备好了但是还没拿', long_line, NEXT], CURRENT + NEXT),
        ):
            with self.subTest(rows=rows):
                roles = ['甲'] + ['乙', '丙', '乙'][:len(rows)-2] + ['甲']
                lines = ScriptLines(rows, roles)
                omitted = resolve_reference(lines, heard, [])
                self.assertEqual(omitted[2], heard)
                self.assertEqual(omitted[5], set())
                spoken = resolve_reference(lines, ''.join(rows), [])
                self.assertEqual(spoken[5], {len(''.join(rows[:i])) for i in range(1, len(rows))})

    def test_repeated_terminal_reply_has_no_independent_speaker_evidence(self):
        for word in ('车票', '车票早就准备好了'):
            for rows, heard in (([CURRENT, word + '别弄丢了', '回去取伞', word], CURRENT + word),
                                ([word, '回去取伞', '别弄丢了' + word, CURRENT], word + CURRENT)):
                with self.subTest(rows=rows):
                    lines = ScriptLines(rows, list('甲乙乙甲'))
                    result = resolve_reference(lines, heard, [])
                    self.assertEqual(result[2], heard)
                    self.assertFalse(result[5])
                    self.assertFalse(any(g.get('missing_line') for g in script_diff([dict(text=heard)], lines)))
                    self.assertEqual(resolve_reference(lines, ''.join(rows), [])[5],
                                     {len(rows[0]), len(''.join(rows[:3]))})

    def test_trailing_repeat_cannot_supply_its_own_missing_flank(self):
        lines = ScriptLines([CURRENT, NEXT + '吧', NEXT], ['甲'] * 3)
        cues = [dict(text=CURRENT), dict(text=NEXT)]
        self.assertFalse(any(g.get('missing_line') for g in script_diff(cues, lines)))
        self.assertEqual(resolve_reference(lines, CURRENT + NEXT, [])[2], CURRENT + NEXT)

    def test_partial_shared_word_does_not_silence_a_supported_local_turn(self):
        for episodes, spoken, turn in (
            ({'1': [PREVIOUS], '2': ['码头' + CURRENT, NEXT]}, PREVIOUS + CURRENT + NEXT, len(PREVIOUS + CURRENT)),
            ({'2': [PREVIOUS, CURRENT + '车票'], '3': [NEXT]}, PREVIOUS + CURRENT + NEXT, len(PREVIOUS)),
        ):
            with self.subTest(episodes=episodes):
                context = episode_lines(episodes, 2, {'1': ['甲'], '2': ['乙', '甲'], '3': ['乙']})
                result = resolve_reference(context, spoken, [])
                self.assertEqual(result[0].selection, (0, 0))
                self.assertEqual(result[2], spoken)
                self.assertEqual(result[5], {turn})

    def test_no_missing_scene_or_weak_line_warnings(self):
        first, missing, last = "证据已经锁进抽屉", "明天中午我会烧掉合同", "今晚大家都别说出去"
        cues = [{"text": first}, {"text": last}]
        for lines in (
            ScriptLines([first, missing, last]),
            ScriptLines([first, missing, last], ["甲", "丙", "乙"]),
            ScriptLines([missing, first, last, missing], ["甲", "甲", "乙", "乙"]),
            ScriptLines([first, missing, "更多没念的台词", last], ["甲", "甲", "乙", "乙"]),
            ScriptLines([first, first, missing, last], ["甲", "甲", "甲", "乙"]),
            episode_lines({"1": [first], "2": [missing, last]}, "2", {"1": ["甲"], "2": ["甲", "乙"]},
                          selection=[1, 0]),
        ):
            with self.subTest(lines=lines):
                self.assertFalse(any(d.get("missing_line") for d in script_diff(cues, lines)))


class ServiceContextTests(unittest.TestCase):
    def setUp(self):
        self.service = KitService.__new__(KitService)
        self.service.store = Mock()
        self.service.store.save_unconfirmed_locks.return_value = []
        self.service.bridge = MagicMock()
        self.service.bridge.list_timelines.return_value = []
        self.service.subtitles = Mock()
        self.service._set_episode = Mock()
        self.service._event = Mock()
        self.service._workdir = Mock()
        self.service._profile = Mock()
        self.service._profile.return_value.subtitle.name_prefix = "字幕_"
        self.params = dict(
            script_reference_version=3, script_episodes=DIALOGUE, script_mapping={"id": "4"},
            script_speakers=ROLES, script_id="script", project_id="project", hotwords=["白果"],
            dialogue_tracks=[], vocal_separation=False, use_llm=False, profile={},
        )
        self.job = dict(params=self.params, job_id="job", kind="subtitles")
        self.episode = dict(
            timeline_id="id", timeline_name="4", ep_key="4", status="review",
            plan={"subtitle": {"timeline": {"require_complete_subtitles": True}}}, result={}, audit={},
        )
        self.cues = [
            dict(source="asr", flags=[], start_frame=0, end_frame=15, text="这句正常"),
            dict(source="script", flags=[dict(level="ERROR")], start_frame=16, end_frame=21, text="需要修正"),
        ]

    def test_raw_script_reparse_is_private_and_does_not_replace_custom_words_or_stored_snapshot(self):
        raw = "第4集\n陆青 内心OS：终于到了。\n许明：快上车。"
        previous = dict(raw_text=raw, filename="例.txt", episodes={"4": ["快上车。"]}, hotwords=["用户词"])
        self.service.store.get_script.return_value = previous
        loaded = self.service.get_script("script")
        self.assertEqual(loaded["episodes"]["4"], ["终于到了。", "快上车。"])
        self.assertEqual(previous["episodes"]["4"], ["快上车。"])
        self.assertEqual(loaded["hotwords"], ["用户词"])
        self.service.store.save_script.assert_not_called()
        self.service.store.save_script.return_value = "script"
        created = self.service.parse_script(name="例.txt", data=raw.encode())
        for public in (loaded, created):
            self.assertNotIn("raw_text", public)
            self.assertNotIn("speakers", public)

    def test_legacy_snapshots_and_explicitly_unmapped_jobs_are_unchanged(self):
        self.params.pop("script_speakers")
        for version in (2, 3):
            self.params["script_reference_version"] = version
            self.assertIs(self.service._episode_script(self.params, self.episode), DIALOGUE["4"])
        self.service.store.get_script.assert_not_called()
        self.params["script_mapping"]["id"] = None
        self.assertEqual(self.service._episode_script(self.params, self.episode), [])

    def test_preparation_freezes_selection_for_review_and_commit(self):
        def prepare(*args, **kwargs):
            resolve_reference(kwargs["script_lines"], PREVIOUS + CURRENT, kwargs["hotwords"])
            return dict(cues=self.cues, audit={}, timeline=dict(fps=25, require_complete_subtitles=True))
        self.service.subtitles.prepare.side_effect = prepare
        self.service._prepare_episode(self.job, self.episode, threading.Event(), None)
        review = self.episode["plan"]["subtitle"]["script_review"]
        self.assertEqual((review["episode"], review["lines"], review["neighbor_lines"]), ("4", 2, [1, 0]))
        self.assertEqual(self.service._episode_script(self.params, self.episode), [PREVIOUS, CURRENT])
        self.assertIn("1 条", self.service._set_episode.call_args.kwargs["error"])

    def test_block_whole_generated_episode_until_fixed(self):
        for source in ("asr", "script", "llm"):
            self.cues[1].update(source=source, flags=[dict(level="ERROR"), dict(severity="ERROR")])
            message = self.service._update_subtitle_writeback(self.episode, self.cues)
            self.assertIn("1 条", message)
            status = self.service._subtitle_status(self.episode)
            self.assertTrue(status["can_edit_subtitle"])
            self.assertFalse(status["can_commit_subtitle"])
            self.assertTrue(status["subtitle_review_pending"])
            self.assertEqual(status["subtitle_writeback"]["writable_cues"], 0)
            self.cues[1]["flags"] = [dict(level="WARN")]
            self.assertIsNone(self.service._update_subtitle_writeback(self.episode, self.cues))
            self.assertTrue(self.service._subtitle_status(self.episode)["can_commit_subtitle"])

    def test_manual_and_legacy_writeback_keep_their_existing_policy(self):
        for source, enabled in (("manual", True), ("review", True), ("asr", False)):
            self.episode["plan"]["subtitle"]["timeline"]["require_complete_subtitles"] = enabled
            self.cues[1]["source"] = source
            self.assertIsNone(self.service._update_subtitle_writeback(self.episode, self.cues))
            status = self.service._subtitle_status(self.episode)
            self.assertTrue(status["can_commit_subtitle"])
            self.assertEqual(status["subtitle_writeback"]["writable_cues"], 1)
            self.assertEqual(status["subtitle_writeback"]["skipped_error_cues"], 1)

    def test_structural_error_first_discovered_at_commit_preserves_the_previous_output(self):
        self.cues[1]["flags"] = []
        self.service.store.get_cues.return_value = self.cues
        self.episode["result"]["subtitle"] = dict(timeline_id="old")
        self.service.subtitles.commit.return_value = dict(
            timeline_id=None, incomplete_subtitles=True, skipped_cue_indices=[1],
            review_audit=dict(error_count=1, flagged=[dict(cue_idx=1, level="ERROR", code="ERR_STRUCT")]),
        )
        self.assertFalse(self.service._commit_subtitle(self.job, self.episode, None))
        self.assertEqual(self.episode["result"]["subtitle"], dict(timeline_id="old"))
        self.assertIn("1 条", self.service._set_episode.call_args.kwargs["error"])
        self.assertFalse(self.service._subtitle_status(self.episode)["can_commit_subtitle"])


if __name__ == "__main__":
    unittest.main()
