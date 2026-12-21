"""Episode bins and score context agree across the workbench's copy formats."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from episode_bin import episode_number
from episode_context import timeline_episode


class EpisodeBinTests(unittest.TestCase):
    def test_all_steps_keep_the_original_episode(self):
        for name in ('1', '１', '字幕_1', '尾帧_字幕_1', '配乐_尾帧_字幕_1',
                     '音效_配乐_尾帧_字幕_1', '字幕_配乐_字幕_尾帧_1'):
            with self.subTest(name=name):
                self.assertEqual(episode_number(name), 1)
                self.assertEqual(timeline_episode(name), 1)

    def test_variants_and_collision_numbers_do_not_become_episode_numbers(self):
        for name in ('配乐_尾帧_字幕_007-2', '7-1', '字幕_7_02', '尾帧_7-2_配乐音效_03',
                     '音效_7_配乐_02_音效_04', '字幕_配乐_第 7 集', '尾帧_EP07', '第七集'):
            with self.subTest(name=name):
                self.assertEqual(episode_number(name), 7)
                self.assertEqual(timeline_episode(name), 7)

    def test_ambiguous_or_invalid_names_do_not_choose_a_folder(self):
        for name in (None, '', '花絮', '配乐_0', '2026-12-15_剪辑', '字幕_1-2-3',
                     '尾帧_第1集与第2集', '配乐_第1-3集', '配乐_2026-12-15', '尾帧_音效_'):
            with self.subTest(name=name):
                self.assertIsNone(episode_number(name))
                self.assertIsNone(timeline_episode(name))


if __name__ == '__main__':
    unittest.main()
