"""V1-only cutaways from real source-frame signatures and offline model doubles."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest
import numpy as np

from tests.test_performance_edit import group, shot, source, story
from shot_continuity import _stable_spans


def take(name, fps=25, *, angle=True):
    n=fps*4
    frames=np.concatenate([shot(45,n),shot(180 if angle else 45,2*fps)])
    turns=[(c,.8+i*.24,1+i*.24) for i,c in enumerate('合同呢')]
    row=source(name,frames,turns,[n],fps=fps,wav='sound.wav')
    pic=row['picture_evidence']
    pic['spans']=_stable_spans(row['n'],fps,pic['cuts'],[])
    row['map']={i:i for i in range(len(turns))}
    return row


def base(row,start=0):
    return dict(path=row['path'],source_in_s=0.,source_out_s=4.,source_fps=row['fps'],
                record_start_s=start,record_length_frames=100,has_audio=True,why='同期表演')


def turn(row,line=1,start=0):
    return (group(row,line,.8,1.48,'合同呢'),
            dict(line=line,scene='办公室',speaker='甲',text='合同呢？',action_before='',
                 record_start_s=start+.8,record_end_s=start+1.48))


def verdict(**changes):
    result=dict(original='safe',choice='detail',subject='object',cause='合同',
                axis='coherent',reference='object',lips='silent',reveal='known',timing='fits',visible_text='',
                entry='clear_cut',exit='clear_cut',note='桌面合同清晰，手的位置连续')
    result.update(changes)
    return result


class PictureSelection(unittest.TestCase):
    def setUp(self):
        self.row=take('main')
        self.cut=base(self.row)
        self.group,self.beat=turn(self.row)
        self.report=dict(warnings=[])

    def choices(self):
        return list(story.shot_candidates([self.cut],[self.row],[self.group],[self.beat],self.report))

    def test_same_card_new_angle_short_line_no_stage_direction_and_no_retiming(self):
        for fps in (24,25,30):
            row=take('main',fps)
            g,b=turn(row)
            original=base(row)
            [(_,parts,context,*_)]=story.shot_candidates([original],[row],[g],[b],{})
            [left],insert,[right]=parts
            self.assertGreaterEqual(insert['source_in_s'],4)
            self.assertIn('合同',context['heard'])
            self.assertGreaterEqual(insert['record_start_s'],1.24)
            self.assertEqual(left['record_length_frames'],round(insert['record_start_s']*25))
            self.assertEqual(round(right['record_start_s']*25),
                             left['record_length_frames']+insert['record_length_frames'])
            self.assertEqual(sum(x['record_length_frames'] for x in (left,insert,right)),100)
            self.assertLessEqual(abs(right['source_in_s']-right['record_start_s'])*25,1.000001)
            self.assertEqual(original,base(row))

    def test_both_rejection_ledgers_and_used_shots_exclude_removed_intervals(self):
        for key,event in [('interior_decisions',dict(removed_frames=[100,150])),
                          ('performance_choices',dict(kind='interior',before=[100,150])),
                          ('performance_choices',dict(kind='edges',before=[0,150],after=[0,100])),
                          ('performance_choices',dict(kind='exclude')),
                          ('picture_edge_choices',dict(before=[0,150],after=[0,100]))]:
            with self.subTest(key=key,event=event):
                self.report={key:[dict(event,source=self.row['path'])]}
                self.assertFalse(self.choices())
        self.report={'interior_decisions':[dict(source='main',removed_frames=[]),
                                           dict(source='main',removed_frames=[100,111])],
                     'performance_choices':[dict(source='main',kind='interior',before=[137,150])]}
        [(_,parts,*_)]=self.choices()
        self.assertGreaterEqual(round(parts[1]['source_in_s']*25),111)
        self.assertLessEqual(round(parts[1]['source_out_s']*25),137)
        occupied=dict(self.cut,source_in_s=4.,source_out_s=4.4,record_start_s=4.,record_length_frames=10)
        self.assertFalse(list(story.shot_candidates([self.cut,occupied],[self.row],[self.group],[self.beat],{})))

    def test_no_same_angle_repair_rejected_or_spoken_insert(self):
        for flags in [dict(local_dialogue_repairs=[{}]),dict(frame_clock_drift={'index':5}),
                      dict(unused_reason='场记'),dict(visual={'silent_use':'drop'})]:
            self.row.update(flags)
            self.assertFalse(self.choices())
            self.row.pop(next(iter(flags)))
        self.row['units'].append(('啊',4.3,5.7))
        self.assertFalse(self.choices())
        self.row=take('main',angle=False)
        self.group,self.beat=turn(self.row)
        self.assertFalse(self.choices())
        self.row=take('main')
        self.group,self.beat=turn(self.row)
        self.row['picture_evidence']['cuts']=[]
        self.assertFalse(self.choices())

    def test_neighbor_unused_angle_requires_same_scene_and_an_unbroken_turn(self):
        previous=take('previous')
        self.row['picture_evidence']['cuts']=[]
        g0,b0=turn(previous)
        g1,b1=turn(self.row,2,4)
        b0['record_end_s']=2.5
        b0['speaker']='乙'
        def choices():
            proposals=story.shot_candidates([base(previous),base(self.row,4)],[previous,self.row],
                                            [g0,g1],[b0,b1],{})
            return [entry for entry in proposals if entry[0]==1]
        [(_,parts,context,*_)]=choices()
        self.assertEqual(parts[1]['path'],'previous')
        self.assertEqual(context['previous_speaker'],'乙')
        b1['scene']='别处'
        self.assertFalse(choices())
        b1.update(scene='办公室',transition_before=True)
        self.assertFalse(choices())
        b1.pop('transition_before')
        with patch('performance_edit.covers_action',return_value=True):
            self.assertFalse(choices())
        previous['units'].append(('别',4.1,4.2))
        self.assertFalse(choices())

    def test_no_cover_of_next_line_or_return_over_a_new_angle(self):
        later=dict(self.beat,line=2,record_start_s=1.7,record_end_s=2.2)
        self.assertFalse(list(story.shot_candidates([self.cut],[self.row],[self.group],
                                                    [self.beat,later],self.report)))
        self.row['picture_evidence']['cuts'].insert(0,dict(frame=48,confidence=.95))
        self.assertFalse(self.choices())

    def test_unused_second_take_needs_the_same_spoken_line_and_must_not_be_superseded(self):
        alternate=take('other')
        self.row['picture_evidence']['cuts']=[]
        for row in (self.row,alternate):
            row['units'].insert(0,('看',.6,.76))
            row['map']={i:i for i in range(4)}
        g=group(self.row,1,.6,1.48,'看合同呢')
        b=dict(self.beat,record_start_s=.6,text='看合同呢')
        def proposals():
            return list(story.shot_candidates([self.cut],[self.row,alternate],[g],[b],self.report))
        self.assertEqual(len(proposals()),1)
        alternate['map']={0:0,1:1}
        self.assertFalse(proposals())
        alternate['map']={i:i for i in range(4)}
        self.report['dialogue_selection']=dict(revision_candidates=[
            dict(label='面部修复',original='other',selected_lines=[1])])
        self.assertFalse(proposals())

    def test_model_requires_audible_cause_and_clear_continuity(self):
        [(_,_,beat,*_)]=self.choices()
        self.assertTrue(story._grounded_picture(verdict(),beat))
        self.assertTrue(story._grounded_picture(verdict(choice='reaction',subject='listener'),beat))
        for change in (dict(cause='下句才说'),dict(cause=''),dict(subject='speaking_actor'),
                       dict(original='protect'),dict(choice='keep'),dict(entry='jump'),
                       dict(exit='uncertain'),dict(note='什么都没看到')):
            self.assertFalse(story._grounded_picture(verdict(**change),beat))

    def test_compose_preserves_voice_and_caches_by_source_and_context(self):
        from PIL import Image
        prompts=[]
        def request(route,payload):
            prompts.append(payload['messages'][0]['content'][0]['text'])
            return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(verdict())))])
        with TemporaryDirectory() as tmp, patch('local_evidence.model_identity',return_value='offline'), \
                patch.object(story,'open_story_model',return_value=request), \
                patch.object(story,'strip_frames',return_value=Image.new('RGB',(576,208))):
            job=dict(ffmpeg='offline',model_root=tmp)
            cuts=[self.cut]
            voice=deepcopy(cuts)
            def compose():
                return story.compose_picture(job,Path(tmp),[self.row],[self.group],cuts,[],[self.beat],self.report)
            first=compose()
            self.assertEqual(len(first),3)
            self.assertEqual(first,compose())
            self.assertEqual(cuts,voice)
            self.assertEqual(len(prompts),1)
            self.assertIn('截至切入已经听到',prompts[0])
            self.row['hash']='new-source'
            compose()
            self.beat['speaker']='乙'
            compose()
            self.assertEqual(len(prompts),3)
            self.report['interior_decisions']=[dict(source='main',removed_frames=[100,150])]
            self.assertEqual(compose(),cuts)
            self.assertEqual(len(prompts),3)
