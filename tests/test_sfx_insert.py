import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import sfx_insert as ins
from native.state import CancelledError


class InsertTests(unittest.TestCase):
    def setUp(self):
        self.spot=dict(id='F00150V',frame=150,native_frame=90150,kind='picture',family='ding',effect='clue_ding',
                       quote='照片',proof='照片特写',evidence='detail_insert',_support={})
        self.mark=dict(kind='picture',image=dict(start_frame=20),frame=150,cut=False)
        self.blocks=[dict(points={'F00150V':self.mark})]
        self.incoming=dict(frame=56,native_frame=90056,mean=38.,area=.46)
        self.outgoing=dict(frame=106,native_frame=90106,mean=31.,area=.42)

    def test_does_not_assume_a_flash_or_camera_motion_is_a_cut(self):
        frames=np.zeros((20,18,12,3),np.uint8)
        frames[6]=255
        self.assertFalse(ins._boundaries(frames))
        frames=np.repeat((np.arange(20)*9).astype(np.uint8),18*12*3).reshape(20,18,12,3)
        self.assertFalse(ins._boundaries(frames))
        frames[10:]=0
        self.assertEqual([x[0] for x in ins._boundaries(frames)],[10])

    def test_blind_recheck_rejects_exit_and_realigns_both_clocks(self):
        picture=Image.new('RGB',(144,216))
        responses=dict(A1='穿正装的女士',A2='手中的合影',B1='两人的合影',B2='女士面部特写')
        def request(route,data):
            self.assertNotIn('照片',json.dumps(data,ensure_ascii=False))
            self.assertNotIn('时间线',json.dumps(data,ensure_ascii=False))
            return dict(choices=[dict(message=dict(content=json.dumps(responses)))])
        result={}
        chosen=[self.spot]
        with patch.object(ins,'_find',return_value=[(c,picture,picture) for c in [self.incoming,self.outgoing]]):
            ins.verify_inserts({},request,self.blocks,chosen,result)
        self.assertEqual([(x['frame'],x['native_frame'],x['model_anchor_frame']) for x in chosen],[(56,90056,150)])
        self.assertEqual(result['insert_review'][0]['proposed_frame'],150)
        self.assertEqual(result['insert_review'][0]['confirmed_frame'],56)

    def test_no_jump_across_two_shots_without_exit_proof(self):
        first=dict(self.incoming,before='女子站立',after='两人的合影')
        self.assertIsNone(ins._decide(self.spot,[first]))
        self.assertIsNone(ins._decide(self.spot,[first,dict(self.outgoing,before='走廊',after='女士')]))
        self.assertIsNone(ins._decide(self.spot,[dict(first,frame=110,after='可能是照片')]))
        self.assertIsNone(ins._decide(self.spot,[dict(first,frame=110,before='一叠照片')]))
        self.assertIsNone(ins._decide(self.spot,[dict(first,frame=105),dict(first,frame=121)]))
        self.assertEqual(ins._decide(self.spot,[dict(first,frame=116)])['frame'],116)

    def test_decoding_problem_declines_only_the_ambiguous_insert(self):
        other=dict(self.spot,evidence='held_up')
        chosen=[self.spot,other]
        result={}
        with patch.object(ins,'_find',side_effect=OSError('failed')):
            ins.verify_inserts({},None,self.blocks,chosen,result)
        self.assertEqual(chosen,[other])
        self.assertEqual(result['rejected'][0]['frame'],150)
        self.assertEqual(result['insert_review'][0]['status'],'decode_failed')
        self.mark['cut']=True
        with patch.object(ins,'_find',side_effect=AssertionError):
            ins.verify_inserts({},None,self.blocks,[self.spot],{})

    def test_cancellation_is_not_an_optional_review_failure(self):
        with patch.object(ins,'_find',return_value=[(self.incoming,None,None)]), \
                patch.object(ins,'_subjects',side_effect=CancelledError('stop')):
            with self.assertRaises(CancelledError):
                ins.verify_inserts({},None,self.blocks,[self.spot],{})

    def test_malformed_batch_is_retried_only_for_its_own_pairs(self):
        chosen=[self.spot]
        result={}
        replies=[{'A1':'半份响应'},dict(A1='人物',A2='照片'),dict(A1='照片',A2='走廊')]
        pairs=[(r,None,None) for r in [self.incoming,self.outgoing]]
        with patch.object(ins,'_find',return_value=pairs),patch.object(ins,'_subjects',side_effect=replies) as ask:
            ins.verify_inserts({},None,self.blocks,chosen,result)
        self.assertEqual(ask.call_count,3)
        self.assertEqual(chosen[0]['frame'],56)
        self.assertEqual(result['insert_review'][0]['status'],'confirmed')

    def test_unavailable_subject_analysis_does_not_discard_later_independent_insert(self):
        other=dict(self.spot,id='F00250V',frame=250,native_frame=90250,_support={})
        self.blocks[0]['points'][other['id']]=dict(self.mark,frame=250)
        chosen=[self.spot,other]
        first=[(dict(self.incoming,frame=x),None,None) for x in (105,120,130)]
        second=[(dict(self.incoming,frame=234,native_frame=90234),None,None)]
        result={}
        with patch.object(ins,'_find',side_effect=[first,second]), \
             patch.object(ins,'_subjects',side_effect=[RuntimeError('missing'),dict(A1='空墙',A2='照片')]):
            ins.verify_inserts({},None,self.blocks,chosen,result)
        self.assertEqual([x['status'] for x in result['insert_review']],['analysis_failed','confirmed'])
        self.assertEqual([x['frame'] for x in chosen],[234])

    def test_unclear_no_cut_and_negative_result_are_distinct(self):
        for desc,state in [(None,'no_cut'),('看不清','unclear'),('走廊','not_confirmed')]:
            result={}
            pairs=[] if desc is None else [(dict(self.incoming,frame=123),None,None)]
            with patch.object(ins,'_find',return_value=pairs), \
                 patch.object(ins,'_subjects',return_value=dict(A1='玻璃窗',A2=desc)):
                ins.verify_inserts({},None,self.blocks,[self.spot],result)
            self.assertEqual(result['insert_review'][0]['status'],state)

    def test_mapping_uses_actual_source_rate_and_record_clock(self):
        raw=np.zeros((80,216,144,3),np.uint8)
        raw[30:]=120
        clip=dict(record_start_s=0.,path='media.mp4',
                  score_picture=dict(first=90000,end=90080,clock_first=90000,fps='25',source_rate='30',
                                     source_offset='0',source_first='0',source_end='3'))
        mark=dict(self.mark,image=dict(start_frame=0,end_frame=75,clip=clip),frame=45,native_frame=90045)
        def decode(argv,**kw):
            return raw[:int(argv[argv.index('-frames:v')+1])].tobytes()
        with patch.object(ins.subprocess,'check_output',side_effect=decode):
            pairs=ins._find({'ffmpeg':'ffmpeg'},mark)
        self.assertEqual([(c['frame'],c['native_frame']) for c,_,_ in pairs],[(25,90025)])
