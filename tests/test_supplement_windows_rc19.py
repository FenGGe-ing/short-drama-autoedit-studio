"""Synthetic timeline metadata. This test file doubles as a readable path."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

_PATH = Path(__file__).resolve()
_MODULE = _PATH.parents[1] / "subtitle_kit/app/resolve_kit/core/supplement_windows.py"
_spec = importlib.util.spec_from_file_location("_rc19_supplement_windows", _MODULE)
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)


class SupplementWindows(unittest.TestCase):
    def setUp(self):
        self.timeline = dict(start_frame=90000, fps=25, duration=300)
        self.audio = dict(index=2, enabled=True, name="音频 2", clips=[])
        self.video = dict(index=1, enabled=True, name="视频 1", clips=[])
        self.source = dict(audio_tracks=[self.audio], video_tracks=[self.video])
        self.primary = []
        self.extra = []

    def add_a2(self, start, end, *, media="m", src=0, path=_PATH, video=None):
        info = dict(start=90000 + start, end=90000 + end, linked_count=1, enabled=True,
                    media_pool_id=media, file_path=str(path), name="原素材")
        self.audio["clips"].append(info)
        visual = info.copy()
        if video:
            visual.update(start=90000 + video[0], end=90000 + video[1])
        self.video["clips"].append(visual)
        self.extra.append(dict(start=start, end=end, media_id=media, track="A2", name="原素材",
                               speed=1.0, src_start_sec=src, file_path=str(path)))

    def cover(self, *intervals):
        self.primary = [dict(start=a, end=b, track="A1") for a, b in intervals]

    def result(self):
        args = (self.source, self.timeline, self.primary, self.extra)
        previous = deepcopy(args)
        windows = module.linked_windows(*args)
        self.assertEqual(previous, args)
        return windows

    def test_partial_cover_preserves_both_handles_and_combines_continuous_take(self):
        self.add_a2(52, 71, src=2.48)
        self.add_a2(40, 52, src=2)
        self.cover((66, 120), (20, 45), (0, 37), (24, 27))
        self.assertEqual(self.result(), [
            dict(start=40, end=71, clips=list(reversed(self.extra)), holes=[[45, 66]]),
        ])

    def test_nested_cover_multiple_holes_and_timeline_bounds(self):
        self.add_a2(-3, 301)
        self.cover((25, 30), (12, 20), (16, 28), (30, 40), (75, 98), (75, 95), (120, 180))
        self.assertEqual(self.result(), [
            dict(start=0, end=300, clips=self.extra, holes=[[0, 12], [40, 75], [98, 120], [180, 300]]),
        ])

    def test_l_cut_only_needs_partial_overlap_with_its_video(self):
        self.add_a2(25, 90, video=(29, 48))
        self.cover((0, 35), (73, 290))
        self.assertEqual(self.result(), [dict(start=25, end=90, clips=self.extra, holes=[[35, 73]])])

    def test_cut_to_new_take_or_different_pool_item_is_not_stitched(self):
        self.add_a2(10, 35)
        self.add_a2(35, 45, src=6)
        self.add_a2(45, 55, media="other", src=6.4)
        self.assertEqual([(w["start"], w["end"]) for w in self.result()], [(10, 35), (35, 45), (45, 55)])

    def test_pure_overlap_and_unlinked_or_different_sources_do_not_qualify(self):
        self.add_a2(18, 44)
        self.cover((0, 32), (30, 44))
        self.assertEqual(self.result(), [])
        self.cover()
        for record, change in (
            (self.audio, {"enabled": False}), (self.audio, {"muted": True}),
            (self.audio, {"name": "背景音乐"}), (self.audio, {"name": "SFX_2"}),
            (self.audio["clips"][0], {"enabled": False}), (self.audio["clips"][0], {"linked_count": 0}),
            (self.audio["clips"][0], {"name": "配乐 1"}), (self.video, {"enabled": False}),
            (self.video["clips"][0], {"enabled": False}), (self.video["clips"][0], {"linked_count": 0}),
            (self.video["clips"][0], {"media_pool_id": "other"}),
            (self.video["clips"][0], {"start": 90044, "end": 90060}),
            (self.extra[0], {"track": "A3"}), (self.extra[0], {"media_id": ""}),
        ):
            with self.subTest(change=change), patch.dict(record, change):
                self.assertEqual(self.result(), [])

    def test_missing_file_or_denied_access_is_skipped(self):
        self.add_a2(20, 72, path=_PATH.with_suffix(".missing"))
        self.assertEqual(self.result(), [])
        self.add_a2(77, 90)
        with patch.object(module.os, "access", return_value=False):
            self.assertEqual(self.result(), [])

    def test_repeated_input_is_not_mixed_twice(self):
        self.add_a2(20, 72)
        self.extra.append(self.extra[0].copy())
        self.assertEqual(self.result(), [
            dict(start=20, end=72, clips=[self.extra[0]], holes=[[20, 72]]),
        ])


if __name__ == "__main__":
    unittest.main()
