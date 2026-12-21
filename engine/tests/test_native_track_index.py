from collections import Counter
import unittest
from unittest.mock import Mock, patch

from native import clips


class TimelineItem:
    def __init__(self, timeline, start):
        self.timeline = timeline
        self.start = start

    def GetStart(self):
        self.timeline.calls['GetStart'] += 1
        return self.start


class Timeline:
    def __init__(self, start=90000):
        self.start = start
        self.tracks = {}
        self.calls = Counter()

    def GetStartFrame(self):
        self.calls['GetStartFrame'] += 1
        return self.start

    def GetItemListInTrack(self, kind, track):
        self.calls['GetItemListInTrack'] += 1
        return self.tracks.get((kind, track))

    def add(self, kind, track, at):
        item = TimelineItem(self, self.start + at)
        self.tracks.setdefault((kind, track), []).append(item)
        return dict(kind=kind, track=track, at=at), item


class NativeTrackIndexTests(unittest.TestCase):
    def test_reads_each_track_and_item_once_for_a_full_phase(self):
        timeline = Timeline()
        rows = [timeline.add(kind, 1, index * 20)[0]
                for kind, count in (('video', 160), ('audio', 80)) for index in range(count)]
        expected = [clips.addressed_item(timeline, row) for row in rows]
        self.assertEqual(timeline.calls['GetItemListInTrack'], 240)
        self.assertEqual(timeline.calls['GetStart'], 16120)
        timeline.calls.clear()

        items = clips.index_track_items(timeline, rows)

        self.assertEqual([items[clips.row_address(row)] for row in rows], expected)
        self.assertEqual(timeline.calls, dict(GetStartFrame=1, GetItemListInTrack=2, GetStart=240))

    def test_preserves_track_identity_and_first_item_order(self):
        timeline = Timeline()
        row, first = timeline.add('video', 1, 25)
        timeline.add('video', 1, 25)
        other_row, other = timeline.add('video', 2, 25)
        missing = dict(kind='audio', track=1, at=25)

        items = clips.index_track_items(timeline, [row, other_row, missing])

        self.assertIs(items[clips.row_address(row)], first)
        self.assertIs(items[clips.row_address(other_row)], other)
        self.assertNotIn(clips.row_address(missing), items)

    def test_reopened_timeline_builds_a_new_index_from_new_item_handles(self):
        old, reopened = Timeline(), Timeline()
        row, original = old.add('video', 1, 0)
        _, restored = reopened.add('video', 1, 0)

        self.assertIs(clips.index_track_items(old, [row])[clips.row_address(row)], original)
        self.assertIs(clips.index_track_items(reopened, [row])[clips.row_address(row)], restored)

    def test_append_still_queries_live_track_before_writing(self):
        timeline, pool, source, facts = Timeline(), Mock(), Mock(), {}
        row, existing = timeline.add('video', 1, 40)

        with patch.object(clips, 'validate') as validate:
            self.assertIs(clips.append(timeline, pool, source, row, facts), existing)
            validate.assert_called_once_with(existing, timeline, row, facts)

        pool.AppendToTimeline.assert_not_called()
        self.assertEqual(timeline.calls, dict(GetStartFrame=1, GetItemListInTrack=1, GetStart=1))


if __name__ == '__main__':
    unittest.main()
