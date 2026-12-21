"""Real frame/word arithmetic, bounded model doubles. No media or model access."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests.test_interior_edit import fixture
from tests.test_performance_edit import group, shot, source
from tests.test_story_cutaways import base, take, turn, verdict
import performance_edit as perf
import shot_review as review
import story_edit as story
from shot_continuity import _stable_spans


def picture_source(name,frames,units,cuts=()):
    row=source(name,frames,units,cuts,wav='offline.wav')
    pic=row['picture_evidence']
    pic['spans']=_stable_spans(len(frames),25,pic['cuts'],[])
    return row


def response(cause='合同',**updates):
    values=dict(choice='reaction',subject='listener',reference='match',cause=cause,
                note='对面听者由注视转为垂眼，闭口，视线和接回方向一致')
    return verdict(**dict(values,**updates))


def cue(row,beat,a,b):
    return dict(line=beat['line'],source=row['path'],source_seconds=[a,b],text=beat['text'],
                speech_start_frame=round(beat['record_start_s']*25),speech_end_frame=round(beat['record_end_s']*25))


def original(fps=25, *, movement=False,listener=False,hidden=False):
    first=take('first',fps)
    if movement or hidden:
        frames=np.concatenate([shot(45,100),shot(180,50)])
        if movement:
            for i in range(7):
                frames[109+i:,161:193]=180-10*i
        if hidden:
            frames[39:44,65:113]=163
        first=picture_source('first',frames,first['units'],[100])
    g,b=turn(first)
    rows,groups,cuts,cues,beats=[first],[g],[base(first)],[cue(first,b,.8,1.48)],[b]
    if listener:
        other=picture_source('listener',shot(95,100),[('哪',.16,.42),('份',.42,.76)])
        second=dict(b,line=2,speaker='乙（疑惑）',text='哪份',record_start_s=4.16,record_end_s=4.76)
        rows.append(other)
        groups.append(group(other,2,.16,.76,'哪份'))
        cuts.append(base(other,4))
        cues.append(cue(other,second,.16,.76))
        beats.append(second)
    return rows,groups,cuts,cues,beats


def split_scene(kind,early=False):
    x,y=shot(42,170),shot(184,170)
    if kind=='J':
        for i in range(6):
            x[(95 if early else 106)+i:,155:194]=52+i*10
    else:
        for i in range(6):
            y[31+i:,155:194]=174-i*10
    first=picture_source('first',x,[('等',1.2,1.5),('等',1.52,1.92),('你',3.1,3.42)])
    second=picture_source('second',y,[('别',2.04,2.16),('走',2.16,2.32),('啊',2.44,2.92)])
    groups=[group(first,1,1.2,3.42,'等等你'),group(second,2,2.04,2.92,'别走啊')]
    cuts=[dict(base(first),source_out_s=3.6,record_length_frames=90),
          dict(base(second,3.6),source_in_s=2.,source_out_s=5.6,record_length_frames=90)]
    beats=[dict(line=1,scene='海边',speaker='艺人',text='等等你',record_start_s=1.2,record_end_s=3.42),
           dict(line=2,scene='海边',speaker='记者',text='别走啊',record_start_s=3.64,record_end_s=4.52)]
    return [first,second],groups,cuts,[cue(first,beats[0],1.2,3.42),cue(second,beats[1],2.04,2.92)],beats


class ReviewTests(TestCase):
    def compose(self,inputs,replies,report=None,mode='balanced'):
        report=report or dict(warnings=[])
        original_tracks=deepcopy(inputs[2:4])
        with TemporaryDirectory() as tmp, patch('local_evidence.model_identity',return_value='offline'), \
                patch.object(story,'open_story_model',return_value=object()), \
                patch.object(story,'compare',side_effect=replies) as check:
            job=dict(ffmpeg='offline',model_root=tmp,analysis_mode=mode)
            picture=story.compose_picture(job,Path(tmp),*inputs,report)
            self.assertEqual(check.call_count,report['picture_model_checks'])
            self.assertEqual(original_tracks,inputs[2:4])
            json.dumps(report,ensure_ascii=False)
            self.assertEqual(sum(s['record_length_frames'] for s in inputs[2]),
                             sum(s['record_length_frames'] for s in picture))
        return picture,report

    def test_attested_prop_at_native_rates_and_moving_listener_in_other_scene(self):
        for fps in (24,25,30):
            shots,r=self.compose(original(fps),[verdict()])
            self.assertTrue(r['picture_edits'][0]['return_verified'])
            self.assertEqual(len(shots),3)
            self.assertLessEqual(abs((shots[2]['record_start_s']-shots[2]['source_in_s'])*25),1)
        case=original(movement=True,listener=True)
        for b in case[-1]:
            b['scene']='法庭'
        shots,r=self.compose(case,[response()])
        self.assertEqual(len(shots),4)
        edit=r['picture_edits'][0]
        self.assertEqual(edit['listener_reference']['path'],'listener')
        self.assertTrue(edit['movement']['response'])

    def test_last_word_can_trigger_a_detail_but_review_and_protected_pauses_win(self):
        for reason in ('clear','protected','uncertain','missing'):
            case=original()
            case[0][0]['units'].pop()
            case[1][0].update(text='合同',b=1.24,script_end=2)
            case[3][0].update(text='合同',source_seconds=[.8,1.24],speech_end_frame=31)
            case[4][0].update(text='合同',record_end_s=1.24)
            report=dict(warnings=[])
            if reason=='protected':
                case[1][0]['protected_tail']=2.5
            elif reason in ('uncertain','missing'):
                report['speech_evidence']=dict(lines=[dict(line=1,confidence='review' if reason=='uncertain' else 'unplaced')])
            shots,r=self.compose(case,[verdict()],report)
            if reason=='clear':
                self.assertEqual(len(shots),3)
                self.assertEqual(shots[1]['record_start_s'],1.24)
            else:
                self.assertEqual(shots,case[2])
                self.assertFalse(r['picture_model_checks'])

    def test_no_static_listener_unproved_reference_spoiler_or_lip_conflict(self):
        for changes,reply in [
            (dict(listener=True),response()),(dict(movement=True),response()),
            (dict(movement=True,listener=True),response(reference='different')),
            (dict(movement=True,listener=True),response(lips='speaking')),
            (dict(movement=True,listener=True),response(cause='哪份')),
            ({},verdict(note='合同已签，结果入画')),({},verdict(reveal='future')),
            ({},verdict(axis='uncertain')),({},verdict(note='合同的手机聊天界面',visible_text='合同')),
            ({},verdict(original='protect')),({},verdict(choice='keep')),
            (dict(hidden=True),verdict())]:
            with self.subTest(changes=changes,reply=reply):
                case=original(**changes)
                shots,r=self.compose(case,[reply])
                self.assertEqual(shots,case[2])
                self.assertFalse(r['picture_edits'])

    def test_confirmed_value_is_required_before_spending_a_slot_on_timing(self):
        for timing in ('enter_later','return_earlier'):
            shots,r=self.compose(original(),[verdict(timing=timing),verdict()])
            self.assertEqual(r['picture_model_checks'],2)
            self.assertEqual(len(shots),3)
            [first,second]=r['picture_candidates']
            self.assertFalse(first['accepted'])
            self.assertTrue(second['accepted'])
            self.assertLess(second['record_length_frames'],first['record_length_frames'])
            self.assertGreaterEqual(second['record_start_s'],first['record_start_s'])
            case=original()
            shots,r=self.compose(case,[verdict(timing=timing,reveal='uncertain')])
            self.assertEqual(r['picture_model_checks'],1)
            self.assertEqual(shots,case[2])
            shots,r=self.compose(case,[verdict(timing=timing),verdict(timing=timing)])
            self.assertEqual(shots,case[2])
            self.assertEqual(r['picture_model_checks'],2)

    def test_caption_mismatch_or_changed_neighbor_rolls_back(self):
        for error in ('utterance','adjacent','clock','donor','origin'):
            case=original(listener=True)
            if error=='utterance':
                case[3][0]['line']=99
            elif error=='clock':
                case[3][0]['source_seconds'][1]+=.11
            elif error=='adjacent':
                case[2][1]['record_start_s']+=.04
            elif error=='donor':
                case[3][0]['source']='unrelated'
            elif error=='origin':
                case[0][0]['untimed'][1]=1
            shots,r=self.compose(case,[verdict()])
            self.assertEqual(shots,case[2])
            self.assertFalse(r['picture_edits'])

    def test_j_and_l_keep_dialogue_and_remain_advisory(self):
        for kind,word in (('J','别走'),('L','等等')):
            case=split_scene(kind)
            shots,r=self.compose(case,[response(word)])
            self.assertEqual(shots,case[2])
            [suggestion]=r['picture_suggestions']
            self.assertEqual(suggestion['kind'],kind)
            self.assertFalse(suggestion['applied'])
            self.assertFalse(r['picture_edits'])
            lo,hi=suggestion['source_frames']
            if kind=='J':
                self.assertGreaterEqual(lo,93)
                self.assertEqual(suggestion['record_start_s'],3.6)
            else:
                self.assertLessEqual(hi,47)
                self.assertEqual(round(suggestion['record_start_s']*25)+suggestion['record_length_frames'],90)

    def test_no_early_reaction_rejected_handle_reuse_or_speaking_listener(self):
        for reason in ('early','bad','used','word','lips','direction','scene','action'):
            with self.subTest(reason=reason):
                case=split_scene('J',early=reason=='early')
                report=dict(warnings=[])
                if reason=='bad':
                    report.update(interior_decisions=[dict(source='first',removed_frames=[106,119])])
                elif reason=='used':
                    case[2].append(dict(base(case[0][0],7.2),source_in_s=4.2,source_out_s=5.,record_length_frames=20))
                elif reason=='word':
                    case[0][0]['units'].append(('啊',4.22,4.3))
                elif reason=='scene':
                    case[4][1]['scene']='卧室'
                elif reason=='action':
                    case[4][1]['action_before']='捡起手机'
                value=response('别走',lips='speaking' if reason=='lips' else 'silent',
                               axis='crossed' if reason=='direction' else 'coherent')
                shots,r=self.compose(case,[value],report)
                self.assertFalse(r['picture_suggestions'])
                self.assertEqual(shots,case[2])

    def test_picture_slots_do_not_spend_pause_quota_or_repeat_a_turn(self):
        candidates=[]
        inputs=([],[],[],[],[])
        for i in range(9):
            row=take('camera'+str(i))
            cut=base(row,i*4)
            g,b=turn(row,i+1,i*4)
            [item]=story.shot_candidates([cut],[row],[g],[b],{})
            if i==0:
                item[2]['heard']='好的'
            if i==1:
                item[2]['heard']='原来'
            if i==2:
                item[2]['line']=4
                b['line']=4
            candidates.append((i,*item[1:]))
            for seq,x in zip(inputs,(row,g,cut,cue(row,b,.8,1.48),b)):
                seq.append(x)
        for mode,limit in [('balanced',3),('thorough',7),('ultra',7)]:
            with patch.object(story,'shot_candidates',return_value=candidates):
                report=dict(warnings=[],interior_model_checks=2)
                replies=[verdict(choice='keep') for _ in range(limit)]
                _,r=self.compose(inputs,replies,report,mode)
            self.assertEqual((r['picture_model_checks'],r['interior_model_checks']),(limit,2))
            lines=[x['line'] for x in r['picture_candidates']]
            self.assertEqual(len(set(lines)),limit)
            self.assertNotIn(1,lines)
            self.assertNotIn(2,lines[:3])
            self.assertEqual(len(r['picture_budget_skipped']),9-limit)


class InteriorReviewTests(TestCase):
    def test_walk_advice_never_applies_and_protects_a_reveal_or_non_dialogue_sound(self):
        for change in ('walk','pause','object','sound','speech'):
            scan,run,lines,_=fixture()
            scan.grid=scan.grid.copy()
            scan.grid[50:75]=scan.grid[49]
            scan.grid[75:]=scan.grid[100]
            scan.cuts=[75]
            scan.motion[:]=0
            for i in range(10):
                scan.grid[65+i,180:450]=75+i*9
                scan.grid[75+i,180:450]=67+i*10
            scan.motion[65:75]=scan.motion[76:85]=.031
            run['sub'][1].update(a=4.9,b=5.45)
            scan.voices=scan.voices[:2]+[(123,136,'等我')]
            lines[1]['action_before']='她走过走廊'
            if change=='pause':
                lines[1]['action_before']+='，忽然愣住'
            elif change=='object':
                lines[1]['action_before']+='，捡起信封'
            elif change=='sound':
                scan.peak[70:78]=-18
            elif change=='speech':
                scan.voices.append((72,75,'嗯'))
            job=dict(model_root='offline',ffmpeg='offline',model_profile={'label':'offline'})
            report={'warnings':[]}
            with patch('interior_edit._review',return_value=dict(evidence='两侧方向相同，完整保留到达',
                        purpose='idle',decision='remove',join='continuous')) as request:
                parts=list(perf._split(run,scan,lines,report,job,Path('.')))
            self.assertEqual(parts,[run])
            self.assertFalse(report['interior_decisions'][0]['removed_frames'])
            if change=='walk':
                [suggestion]=report['interior_suggestions']
                self.assertEqual(suggestion['kind'],'walk')
                self.assertTrue(suggestion['recommended'])
                self.assertFalse(suggestion['applied'])
            else:
                request.assert_not_called()

    def test_review_order_across_sources_and_failure_counts_towards_cap(self):
        runs,lines,scans=[],[],{}
        for i in range(7):
            scan,run,pair,_=fixture()
            path='source'+str(i)
            scan.row['path']=path
            pair[1]['action_before']='镜头转到窗外' if i<5 else ('她看到钥匙' if i==5 else '她低头冷笑')
            for g in run['sub']:
                g['line']+=2*i
            runs.append(run)
            lines.extend(pair)
            scans[path]=scan
        for mode,limit in (('balanced',2),('thorough',5),('ultra',5)):
            report=dict(warnings=[],picture_model_checks=3)
            job=dict(model_root='offline',ffmpeg='offline',model_profile={'label':'offline'},analysis_mode=mode)
            def prop(scan,*args):
                if scan.row['path']=='source5':
                    yield [(39,44),(44,58),(58,70)],'她看到钥匙'
            with patch.object(perf,'_scan',side_effect=lambda row,*_:scans[row['path']]), \
                    patch.object(perf,'_object_candidates',side_effect=prop), \
                    patch.object(perf,'_choose_bridge',return_value=False) as bridge, \
                    patch('interior_edit._review',side_effect=ValueError('incomplete')) as look:
                parts=perf.refine_ranges(deepcopy(runs),lines,report,job=job,work=Path('.'))
            self.assertEqual(len(parts),len(runs))
            self.assertEqual(bridge.call_count,1)
            self.assertEqual(look.call_count+bridge.call_count,limit)
            self.assertEqual((report['interior_model_checks'],report['picture_model_checks']),(limit,3))
            reviewed=[p for p in report['interior_decisions'] if p.get('review_number',99)<=2]
            self.assertEqual([p['source'] for p in reviewed],['source5','source6'])
            self.assertEqual(sum(p.get('review_skipped')=='budget' for p in report['interior_decisions']),7-limit)

    def test_optional_smaller_omission_is_not_a_cut(self):
        for decision in ('keep','remove'):
            scan,run,lines,_=fixture()
            lines[1]['action_before']='她低头看车票'
            report={'warnings':[]}
            job=dict(model_root='offline',ffmpeg='offline',model_profile={'label':'offline'})
            with patch('interior_edit._review',return_value=dict(evidence='两侧动作连贯',purpose='idle',
                        decision=decision,advice='shorter',join='continuous')):
                parts=list(perf._split(run,scan,lines,report,job,Path('.')))
            self.assertEqual(parts,[run])
            [suggestion]=report['interior_suggestions']
            self.assertFalse(suggestion['applied'])
            self.assertEqual(suggestion['recommended'],decision=='keep')
            self.assertTrue(44<suggestion['source_frames'][0]<suggestion['source_frames'][1]<58)
            self.assertEqual(report['interior_decisions'][0]['removed_frames'],[])
