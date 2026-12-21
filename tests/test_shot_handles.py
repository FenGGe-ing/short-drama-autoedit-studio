"""Native-frame comparisons before a dynamic handle may replace a tier."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.test_performance_edit import group, run, script, shot, source
from performance_edit import Evidence, refine_ranges
from shot_handles import compare_handles


def performance(speed=9, head=False, fps=25):
    frames=shot(62,6*fps)
    first,last=round(2*fps),round(3.6*fps)
    edge=first-round(.44*fps) if head else last+round(.56*fps)
    if speed:
        begin=edge-speed//2
        for i in range(speed):
            frames[begin+i:,200:305]=62+round(154*(i+1)/speed)
    row=source('current',frames,[('看',2,2.45),('好',2.5,3.6)],fps=fps)
    clip=run(row,group(row,2,2,3.6,'看好'))
    clip.update(lo=first-round(.44*fps),hi=last+round(.56*fps))
    scan=Evidence(row)
    scan.levels=scan.peak,scan.rms=np.full(len(frames),-72.),np.full(len(frames),-75.)
    scan.reference=-15.
    neighbor=source('other',shot(188,3*fps),[('来',.1,.5)],fps=fps)
    other=run(neighbor,group(neighbor,1 if head else 3,.1,.5,'来'))
    lines=script('出发','看好','请进')
    return scan,clip,lines,other if head else None,None if head else other


def compare(scan,run,lines,previous,following):
    return compare_handles(run,scan,lines,previous,following,(run['lo'],run['hi']))


class EdgeStudy(TestCase):
    def test_regular_pipeline_applies_only_a_validated_adjustment(self):
        scan,clip,lines,_,other=performance(9)
        old_hi=clip['hi']
        report=dict(warnings=[])
        with patch('performance_edit._scan',side_effect=[scan,None]):
            parts=refine_ranges([clip,other],lines,report)
        self.assertGreater(parts[0]['hi'],old_hi)
        [entry]=report['handle_comparisons']
        self.assertTrue(entry['applied'])
        self.assertEqual(entry['final_frames'],[parts[0]['lo'],parts[0]['hi']])
        self.assertEqual(entry['legacy_frames'][1],old_hi)

    def test_fast_slow_and_mixed_rate_preserve_both_ends(self):
        for fps in (24,25,30):
            for head in (True,False):
                for speed in (5,17,27):
                    with self.subTest(head=head,fps=fps,speed=speed):
                        sample=performance(speed,head,fps)
                        result=compare(*sample)
                        self.assertEqual(set(result['tiers']),{'tight','normal','hold'})
                        lo,hi=result['proposed_frames']
                        first,last=result['legacy_frames']
                        if head:
                            self.assertLess(lo,first-speed//2)
                            self.assertEqual(hi,last)
                        else:
                            self.assertGreater(hi,last+speed//2)
                            self.assertEqual(lo,first)

    def test_sustained_breath_or_decay_does_not_lose_last_syllable(self):
        for head in (True,False):
            sample=performance(0,head)
            scan,clip=sample[:2]
            anchor=clip['lo' if head else 'hi']
            scan.peak[anchor-6:anchor+6]=-24
            scan.rms[anchor-6:anchor+6]=-35
            lo,hi=compare(*sample)['proposed_frames']
            self.assertTrue(lo<anchor-6 if head else hi>anchor+6)

    def test_only_frozen_wait_can_be_shortened(self):
        for reason in ('idle','pause','gesture','breath','prop','unknown','hold','new_scene'):
            with self.subTest(reason=reason):
                sample=performance(0)
                scan,clip,lines,_,_=sample
                clip['hi']=129
                if reason=='pause':
                    lines[2]['action_before']='她停顿，想了想'
                elif reason=='gesture':
                    scan.grid=scan.grid.copy()
                    scan.grid[110:114,200:222]=120
                elif reason=='breath':
                    scan.peak[114]=-26
                elif reason=='prop':
                    scan.grid=scan.grid.copy()
                    scan.grid[121:124,310]=155
                elif reason=='unknown':
                    scan.levels=None
                elif reason=='hold':
                    clip['sub'][0]['protected_tail']=5.14
                elif reason=='new_scene':
                    lines[2]['scene']='门外'
                target=compare(*sample)['proposed_frames'][1]
                self.assertEqual(target,109 if reason=='idle' else 129)

    def test_second_take_repeats_same_action_or_has_no_evidence(self):
        for reason in ('same','repeat','missing','anomaly','voice','new_attack'):
            with self.subTest(reason=reason):
                sample=performance(9)
                scan,clip,_,_,following=sample
                if reason=='missing':
                    following['row'].pop('picture_evidence')
                elif reason=='anomaly':
                    scan.row['picture_evidence']['anomalies'].append(
                        dict(kind='motion_jump',in_frame=105,out_frame=107,confidence=.95))
                elif reason=='voice':
                    scan.voices.append((108,111,'嗯'))
                elif reason=='new_attack':
                    scan.peak[103:106]=-25
                    scan.rms[103:106]=-34
                    scan.peak[106:108]=-1
                    scan.rms[106:108]=-4
                else:
                    y=scan.grid[99:].copy()
                    if reason=='repeat':
                        y=np.concatenate((shot(193,6),y))
                    replacement=source('next',y)
                    following.update(row=replacement,hi=len(y))
                self.assertEqual(compare(*sample)['proposed_frames'][1],clip['hi'])
