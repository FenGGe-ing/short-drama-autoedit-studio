"""Offline marker placement against synthetic timeline snapshots."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from review_issues import build_issues, Locations


class ReviewLocationsTests(unittest.TestCase):
    def test_partial_clause_review_at_actual_continuation(self):
        path = 'D:/project/clip.mp4'
        plan = dict(segments=[dict(path=path,record_start_s=1,source_in_s=2,source_fps=25)])
        clip = dict(path=path,start=25,end=125,source_in=50,source_out_native=149)
        state = dict(duration=125,tracks=[dict(kind='video',index=1,items=[clip])])
        report = dict(subtitle_evidence={'unplaced':[dict(line=2,text='我会记住',
                      source=path,source_seconds=[3.,3.],reason='unplaced_remainder')]})
        with TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'planner_report.json').write_text(json.dumps(report),encoding='utf-8')
            mark, = build_issues(work,plan,{},state)
            self.assertEqual(mark['frame'],50)
            self.assertIn('我会记住',mark['note'])
            self.assertIn('开头已按原声位置显示',mark['note'])

    def test_exact_path_wins_over_duplicate_filenames_but_short_name_is_ambiguous(self):
        paths = ['D:/甲/take.mp4', 'D:/乙/take.mp4']
        segments = [dict(path=path, record_start_s=i * 2, source_in_s=0, source_fps=25)
                    for i, path in enumerate(paths)]
        items = [dict(path=path, start=i * 50, end=i * 50 + 50, source_in=900, source_out_native=949)
                 for i, path in enumerate(paths)]
        plan = dict(segments=segments)
        state = dict(duration=100, tracks=[dict(kind='video', index=1, items=items)])
        source = r'd:\乙\TAKE.MP4'
        report = dict(warnings=[source + ' 的画面选项重检后仍需复核'], subtitle_evidence={
            'script_differences': [dict(line=1, source=source, source_seconds=[.4, .6],
                                        script_text='接', asr_text='兼')]})
        with TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'planner_report.json').write_text(json.dumps(report), encoding='utf-8')
            issues = build_issues(work, plan, {}, state)
            self.assertEqual([(row['title'], row['frame']) for row in issues],
                             [('镜头选择待复核', 50), ('剧本与语音识别待核对', 60)])
            self.assertEqual(Locations(work, plan, state).source_frames('take.mp4', .4), [])

    def test_missing_full_path_cannot_redirect_to_another_folder(self):
        path = 'D:/乙/take.mp4'
        plan = dict(segments=[dict(path=path, record_start_s=2, source_in_s=0, source_fps=25)])
        item = dict(path=path, start=50, end=75, source_in=0, source_out_native=24)
        state = dict(tracks=[dict(kind='video', index=1, items=[item])])
        with TemporaryDirectory() as directory:
            loc = Locations(Path(directory), plan, state)
            self.assertEqual(loc.source_frames('D:/甲/take.mp4', .2), [])
            self.assertEqual(loc.source_frames('take.mp4', .2), [55])

    def test_audio_origin_follows_the_assigned_dialogue_track(self):
        plan = dict(dialogue_segments=[dict(path='B.mov', track=2, record_start_s=2,
                                            source_in_s=1, source_fps=25)])
        item = dict(path='B.mov', start=50, end=100, source_in=1025, source_out_native=1074)
        original = dict(tracks=[dict(kind='audio', index=2, items=[item])])
        moved = dict(tracks=[dict(kind='audio', index=1, items=[dict(item, start=70, end=120)])])
        with TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'resolve').mkdir()
            (work / 'resolve' / '原生时间线.json').write_text(json.dumps(original), encoding='utf-8')
            self.assertEqual(Locations(work, plan, moved).source_frames('B.mov', 1.4), [80])


if __name__ == '__main__':
    unittest.main()
