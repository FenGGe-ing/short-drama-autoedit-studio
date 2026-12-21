"""No project assets, literal dialogue matches, or model server needed."""
import base64
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import interior_edit as edit
import performance_edit as perf
from cut_decisions import timeline


def fixture(fps=25):
    scene = np.full((6*fps,1296), 128, dtype=np.uint8)
    scene[:2*fps,:864] = 58
    scene[2*fps:,:864] = 160
    scene[:2*fps,240:336] = 193
    scene[2*fps:,510:720] = 61
    # A change in the expression after the quiet start of the new angle.
    move = 2*fps + fps//2
    scene[move:move+6,120:357] = 210
    evidence = dict(_signature=base64.b64encode(zlib.compress(scene.tobytes())).decode(),
                    frame_count=len(scene), cuts=[dict(frame=2*fps,confidence=.99)], anomalies=[])
    words = [('快',.4,.7),('走',.72,1.6),('等',3.1,3.3),('我',3.4,3.85)]
    row = dict(path='unrelated.mov', n=len(scene), duration=6., fps=fps, units=words,
               picture_evidence=evidence, map=dict(enumerate(range(4))), untimed={}, visual={}, wav=None)
    scan = perf.Evidence(row)
    scan.levels = scan.peak, scan.rms = np.full(len(scene),-67.), np.full(len(scene),-80.)
    scan.reference = -14.
    lines = [dict(scene='站台',speaker=s,text=t) for s,t in [('甲','快走'),('乙','等我')]]
    left = dict(line=1,row=row,text='快走',a=.4,b=1.6,script_start=0,script_end=2)
    right = dict(line=2,row=row,text='等我',a=3.1,b=3.85,script_start=2,script_end=4)
    run = dict(row=row,sub=[left,right],lo=0,hi=6*fps,first_group=0,last_group=1)
    return scan,run,lines,move


class InternalCuts(unittest.TestCase):
    def split(self, scan, run, lines, job=None):
        report = dict(warnings=[])
        result = list(perf._split(run,scan,lines,report,job,Path('.')))
        json.dumps(report)
        return result,report

    def test_tighten_at_actual_cut_and_keep_onset_at_different_rates(self):
        for fps in (24,25,30,50):
            scan,run,lines,move = fixture(fps)
            parts,report = self.split(scan,run,lines)
            a,b = report['interior_decisions'][0]['removed_frames']
            self.assertEqual([(r['lo'],r['hi']) for r in parts],[(0,a),(b,6*fps)])
            self.assertLess(a,2*fps)
            self.assertTrue(2*fps < b < move)
            self.assertGreaterEqual(a/fps,run['sub'][0]['b'])
            self.assertFalse(scan.voice(a,b))
            with patch('subtitle_timeline.plan_cues',return_value=[{'line':1}]):
                cuts,_,clock = timeline(parts,report,lines=lines)
            self.assertEqual(round(cuts[1]['record_start_s']*25),cuts[0]['record_length_frames'])
            self.assertEqual(clock,sum(c['record_length_frames'] for c in cuts))
            self.assertLess(clock,150)
            edit.trace_selections([scan.row],cuts,cuts,[],report)
            receipt=report['source_selections'][scan.row['path']]
            self.assertEqual(receipt['unused'][0]['source_frames'],[a,b])
            self.assertEqual(receipt['picture'],receipt['dialogue'])

    def test_keep_timed_pause_flashback_or_unmatched_speech(self):
        for reason in ('pause','transition','speech','unknown','breath','local'):
            scan,run,lines,_ = fixture()
            if reason=='pause':
                lines[1]['action_before']='她凝视离开的列车，沉默良久。'
            elif reason=='transition':
                lines[1]['flashback']=True
            elif reason=='speech':
                scan.voices.append((51,54,'啊'))
            elif reason=='unknown':
                scan.levels=None
            elif reason=='breath':
                scan.peak[49:53]=-27.
            else:
                scan.grid=scan.grid.copy()
                scan.grid[52,130:138]=25
            with self.subTest(reason=reason):
                parts,report=self.split(scan,run,lines)
                self.assertEqual(parts,[run])
                self.assertFalse(report['interior_decisions'][0]['removed_frames'])

    def test_review_cannot_select_its_own_source_boundaries_or_cut_a_clue(self):
        job=dict(model_root='test',ffmpeg='test',model_profile={'label':'test'})
        for evidence,expected in [('clue',1),('idle',2),('unclear',1),('emotion',1)]:
            scan,run,lines,_=fixture()
            lines[1]['action_before']='镜头切到站牌。'
            verdict=dict(purpose=evidence,evidence='站牌已入画',join='continuous',
                         decision='remove',span=[0,150])
            with patch('interior_edit._review',return_value=verdict) as model:
                parts,report=self.split(scan,run,lines,job)
            model.assert_called_once()
            self.assertEqual(len(parts),expected)
            if expected==2:
                self.assertGreater(parts[0]['hi'],40)
                self.assertLess(parts[1]['lo'],63)
        with patch('interior_edit._review',side_effect=ValueError('incomplete')):
            self.assertEqual(self.split(scan,run,lines,job)[0],[run])

    def test_second_visit_does_not_reclaim_excluded_source_frames(self):
        scan,run,lines,_=fixture()
        run.update(lo=2,hi=110)
        later=dict(run,lo=120,hi=150,sub=[])
        with patch('performance_edit._scan',return_value=scan):
            parts=perf.refine_ranges([run,later],lines,dict(warnings=[]))
        self.assertEqual(len(parts),3)
        self.assertEqual((parts[0]['lo'],parts[1]['hi'],parts[2]['lo']),(2,110,120))

    def test_caption_merge_does_not_hide_a_word_aligned_gap(self):
        scan,run,lines,_=fixture()
        whole=dict(run['sub'][0],text='快走等我',b=3.85,script_end=4)
        with patch('cut_decisions.word_stops',return_value={2,4}):
            self.assertEqual([g['text'] for g in edit.word_groups([whole])],['快走','等我'])
            scan.row['map'].pop(2)
            self.assertEqual(list(edit.word_groups([whole])),[whole])

    def test_trim_only_the_frozen_ends_of_a_grounded_prop_action(self):
        scan,run,lines,_=fixture()
        scan.row.update(units=[], action_placement=dict(line=2,source_frames=[0,150]))
        scan.cuts=[]
        scan.voices=[]
        scan.grid=scan.grid.copy()
        scan.grid[:]=scan.grid[0]
        scan.motion[:]=0
        for i in range(45,96):
            scan.grid[i,120:300]=80+(i-45)*3
            scan.motion[i]=.025
        scan.grid[96:]=scan.grid[95]
        lines[1]['action_before']='她递出车票，收回手。'
        a,b=edit.action_handles(scan,run,lines)
        self.assertTrue(0<a<45 and 96<b<150)
        lines[1]['action_before']='在车票的日期上定格。'
        self.assertEqual(edit.action_handles(scan,run,lines),(0,150))


if __name__ == '__main__':
    unittest.main()
