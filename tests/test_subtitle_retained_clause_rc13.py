"""Only a unique, fully timed first clause may fill an empty display interval."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from local_evidence import clean
from subtitle_language.retained_clause import stage_clauses
from subtitle_timeline import finalize_display_cues


class RetainedClause(unittest.TestCase):
    def setUp(self):
        self.prefix = '所有的资料都已经准备好了'
        self.script = self.prefix+'，请大家过来签收。'
        text = '好'+self.prefix+'请'
        self.words = [[c,round(.84+.16*i,2),round(1+.16*i,2)] for i,c in enumerate(text)]
        self.marks = {1:2,1+len(self.prefix):3}
        self.row = dict(units=self.words)
        self.cache = {'x':(self.row,(self.marks,tuple(text)),[])}
        self.cut = dict(path='x',record_start_s=10.,source_in_s=.6,source_out_s=5.,
                        record_length_frames=110,has_audio=True)
        self.sections = [({},self.cut)]
        self.cues = [dict(source='x',line=3,start_s=10.,end_s=10.4,text='好'),
                     dict(source='x',line=4,start_s=13.,end_s=14.,text='请进')]
        self.record = dict(line=1,script_text=self.script,confidence='unplaced',spans=[])
        self.gap = dict(source='x',text=self.prefix+'请',source_seconds=[1.,self.words[-1][2]])
        self.widths = {}
        self.measurements = dict(binding=({},'font',12,12,self.widths))
        self.report = dict(dialogue_retained_unaligned=[self.gap],
            speech_evidence=dict(lines=[self.record]), subtitle_evidence=dict(unplaced=[]),
            subtitle_layout=dict(status='measured',max_bound_pixels=3),
            warnings=[f'第1句“{clean(self.script)}”缺少可定位的源声证据，未生成这部分字幕'])

    def prepare(self):
        with patch('subtitle_timeline._widths_for',side_effect=lambda names,*a:{
                t:dict(bound_pixels=len(t)) for t in names}):
            stage_clauses(self.cues,self.report,self.cache,self.sections,(),25,self.measurements)

    def test_bridge_shifts_display_but_not_source_or_evidence(self):
        untouched = deepcopy((self.cues,self.record,self.gap,self.words))
        self.prepare()
        self.assertEqual(untouched,(self.cues,self.record,self.gap,self.words))
        [edit] = self.report['subtitle_evidence']['display_corrections']['changes']
        for c in self.cues+edit['before']+edit['after']:
            for field in ('start_s','end_s'):
                c[field]=(round(c[field]*25)-15)/25
            for field in ('speech_start_frame','speech_end_frame'):
                if field in c:
                    c[field]-=15
        final=finalize_display_cues(self.cues,self.report)
        self.assertEqual(''.join(c['text'] for c in final[1:-1]),self.prefix)
        self.assertEqual(final[1]['source_seconds'][0],1.)
        self.assertEqual(final[1]['speech_start_frame'],245)
        self.assertEqual(final[1]['start_s'],9.8)
        self.assertFalse(self.report['warnings'])
        self.assertEqual(self.report['subtitle_evidence']['unplaced'][0]['text'],'请大家过来签收。')
        self.assertEqual(finalize_display_cues(final,self.report),final)

    def test_changed_right_edge_invalidates_edit(self):
        self.prepare()
        self.cues[1]['start_s']=11.
        self.assertEqual(finalize_display_cues(self.cues,self.report),self.cues)
        self.assertTrue(self.report['warnings'])

    def test_refuse_weak_ambiguous_unspoken_or_occupied(self):
        for case in ('short','occupied','unspoken','same_source_twice','other_source','repeat_script',
                     'no_start','no_end','zero','timing','clip','no_font','too_wide','selected','assigned',
                     'neighbor','duplicate_indices'):
            with self.subTest(case=case):
                self.setUp()
                if case=='short': self.record['script_text']='大家好，后面还有话'
                if case=='occupied': self.cues[0]['end_s']=11.
                if case=='unspoken': self.gap['text']='其他的未归属录音'
                if case=='same_source_twice': self.sections*=2
                if case=='other_source': self.cache['y']=self.cache['x']
                if case=='repeat_script': self.report['speech_evidence']['lines'].append(self.record)
                if case=='no_start': self.marks.clear()
                if case=='no_end': self.marks.pop(1+len(self.prefix))
                if case=='zero':
                    for w in self.words: w[2]=w[1]
                if case=='timing': self.words[3][1]=1.
                if case=='neighbor': self.words[0][2]=1.1
                if case=='duplicate_indices': self.words.extend(self.words[:])
                if case=='clip': self.cut['source_out_s']=2.
                if case=='no_font': self.measurements.clear()
                if case=='too_wide': self.measurements['binding']=({},'font',12,3,{})
                if case=='selected': self.record['spans']=[{}]
                if case=='assigned':
                    self.report['speech_evidence']['lines'].append(dict(
                        script_text='别人说的话',spans=[dict(source='x',words=[[2,3,1.16,1.32]])]))
                self.prepare()
                self.assertNotIn('display_corrections',self.report['subtitle_evidence'])
                self.assertTrue(self.report['warnings'])
