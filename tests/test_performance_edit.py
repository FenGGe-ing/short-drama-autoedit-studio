"""Native-frame, original sound and action coverage regressions, completely offline."""
import base64
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import cut_decisions as cd
import dialogue_selection as ds
import performance_edit as pe
import story_edit as story


def shot(y, frames):
    data=np.empty((frames,1296),dtype=np.uint8)
    data[:,:864]=y
    data[:,864:]=128
    return data


def source(name, frames, units=(), cuts=(), fps=25, wav=None):
    signature=base64.b64encode(zlib.compress(frames.tobytes())).decode()
    picture=dict(_signature=signature,frame_count=len(frames),source_fps=str(fps),_source_key=name,anomalies=[],
                 cuts=[dict(frame=i,confidence=.99) for i in cuts])
    return dict(path=name,n=len(frames),fps=fps,duration=len(frames)/fps,units=list(units),picture_evidence=picture,
                wav=wav,hash=name,visual={'start':'normal','end':'tight'},score=.0,map={},untimed={})


def group(row,n,a,b,text='说话'):
    return dict(row=row,line=n,a=a,b=b,text=text,script_start=(n-1)*len(text),script_end=n*len(text))


def script(*texts):
    return [dict(text=text,speaker='表演者',scene='屋内',action_before='') for text in texts]


def run(row,*groups):
    return dict(row=row,sub=list(groups),lo=0,hi=row['n'],first_group=0,last_group=len(groups)-1)


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.root=tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.report={'warnings':[]}

    def audio(self, blocks, seconds=8):
        path=Path(self.root.name)/'source.wav'
        x=np.zeros(round(seconds*16000))
        for a,b,hz in blocks:
            start,stop=round(a*16000),round(b*16000)
            x[start:stop]=.35*np.sin(2*np.pi*hz*np.arange(stop-start)/16000)
        sf.write(path,x,16000)
        return path

    def test_static_preroll_and_solid_colour_are_not_proof_of_action(self):
        original=source('main',shot(100,125))
        blank=source('leader',shot(0,60))
        self.assertTrue(pe.reject_unused(blank,[run(original)],self.report))
        blank['action_placement']={'line':1}
        self.assertFalse(pe.reject_unused(blank,[run(original)],self.report))

    def test_duplicate_must_match_a_moving_sequence_not_only_first_frame(self):
        frames=np.random.default_rng(118).integers(40,180,(180,1296),dtype=np.uint8)
        main=source('main',frames)
        used=run(main,group(main,1,.2,1.25),group(main,2,5,6.5))
        for data,expected in [(frames[40:95],True),(frames[40:95][::-1],False)]:
            with self.subTest(expected=expected):
                row=source('unlabelled',data)
                self.assertEqual(pe.reject_unused(row,[used],self.report),expected)

    def test_same_silent_action_only_collapses_on_the_same_script_beat(self):
        frames=np.random.default_rng(72).integers(0,190,(110,1296),dtype=np.uint8)
        first=source('first',frames)
        first['action_placement']=dict(line=2,source_frames=(25,90))
        for line,hit,expected in [(2,False,True),(3,False,False),(2,True,False)]:
            with self.subTest(line=line,hit=hit):
                card=source('second',frames[20:100],wav=self.audio([(.8,.9,380)]) if hit else None)
                card['action_placement']=dict(line=line,source_frames=(5,70))
                report=dict(warnings=[],action_placements=[dict(path=x['path'],**x['action_placement']) for x in (first,card)])
                self.assertEqual(pe.reject_unused(card,[run(first)],report),expected)
                self.assertEqual(len(report['action_placements']),1 if expected else 2)

    def test_dedupe_only_after_all_silent_inserts_have_split_the_take(self):
        lines=script('给你钥匙','快进来吧')
        lines[1]['action_before']='小李递给他钥匙，小张接过后打开房门。'
        frames=shot(80,225)
        for j in range(50):
            frames[70+j,200:550]=20+j*4
        units=[(c,a+i*.18,a+(i+1)*.18) for k,a in [(0,.3),(1,7)] for i,c in enumerate(lines[k]['text'])]
        a=source('A',frames,units,wav=self.audio([(.3,1.02,250),(7,7.72,250)],seconds=9))
        a['visual'].update(start='normal',end='normal')
        c=source('C',frames[70:120])
        d=source('D',np.random.default_rng(9).integers(70,120,(50,1296),dtype=np.uint8))
        for row in (c,d):
            row.update(action_placement=dict(line=2,source_frames=(0,50)),visual={'silent_use':'keep'})
        for rows in ([a,c,d],[a,d,c]):
            with self.subTest(rows=[r['path'] for r in rows]):
                report={'warnings':[]}
                groups=cd.decisions(rows,lines,report)
                result=cd.build_ranges(rows,groups,report,lines=lines)
                self.assertEqual(sum((r['row'] is a and r['lo']<=70 and r['hi']>=120) or
                                     (r['row'] is c and (r['lo'],r['hi'])==(0,50)) for r in result),1)
                self.assertEqual(sum(r['row'] is d and (r['lo'],r['hi'])==(0,50) for r in result),1)

    def test_silent_action_with_an_impact_is_not_blank(self):
        base=source('main',shot(125,120))
        row=source('unlabelled',shot(0,70),wav=self.audio([(.6,.8,350)]))
        self.assertFalse(pe.reject_unused(row,[run(base)],self.report))

    def test_repeated_motion_checks_every_frame_and_shot_boundary(self):
        frames=shot(70,340)
        for j in range(len(frames)):
            frames[j,200:570]=60+(j*6)%120
        main=source('main',frames)
        used=run(main,group(main,1,.2,1.25),group(main,2,10.2,13.2))
        for count,cut,drop in [(0,(),True),(1,(),False),(12,(),False),(0,(121,),False)]:
            with self.subTest(count=count,cut=cut):
                changed=frames[20:260].copy()
                changed[118:118+count,184:638]=240
                row=source('silent',changed,cuts=cut)
                row['visual']['silent_use']='keep'
                self.assertEqual(pe.reject_unused(row,[used],self.report),drop)

    def test_action_preroll_needs_motion_and_sound_on_both_angles(self):
        frames=shot(30,80)
        for j in range(13,20):
            frames[j,:450]=30+(j-13)*36
        frames[21:,:450]=170
        for blocks,want in [([(.6,.79,360),(.81,.92,500)],8),([(.81,.92,500)],20),
                            ([(.60,.76,360)],20)]:
            row=source('gesture',frames,cuts=(20,),wav=self.audio(blocks))
            self.assertEqual(pe.action_preroll(row,8,20,self.report),want)
            row['units']=[('说',.33,.68)]
            self.assertEqual(pe.action_preroll(row,8,20,self.report),20)

    def test_frame_cache_requires_exact_waveform_and_decoded_pixels(self):
        root=Path(self.root.name)
        job={'evidence_cache':str(root/'evidence')}
        row=source('cached',shot(45,140),wav=self.audio([(.6,1,480)]))
        base=pe.Evidence(row,job)
        with patch.object(pe,'_transitions',side_effect=AssertionError('unexpected recomputation')):
            row['units']=[('来',.6,1.)]
            hot=pe.Evidence(row,job)
            self.assertIsNotNone(hot.reference)
            np.testing.assert_array_equal(hot.motion,base.motion)
            np.testing.assert_array_equal(hot.rms,base.rms)
        with patch.object(pe,'_transitions',wraps=pe._transitions) as compute:
            next((root/'performance-frames-v1').glob('*.json')).write_text('{"data":0}')
            pe.Evidence(row,job)
            row['wav']=self.audio([(.65,1,380)])
            pe.Evidence(row,job)
            row['picture_evidence']=source('cached',shot(46,140))['picture_evidence']
            pe.Evidence(row,job)
            row['fps']=24
            pe.Evidence(row,job)
            self.assertEqual(compute.call_count,4)

    def test_slate_excluded_without_filename_cue(self):
        main=source('one',shot(31,125))
        units=[(c,i*.2,(i+1)*.2) for i,c in enumerate('这条不要重来')]
        row=source('two',shot(87,110),units)
        self.assertTrue(pe.reject_unused(row,[run(main)],self.report))
        self.assertEqual(self.report['performance_choices'][0]['kind'],'exclude')

    def test_ordinary_speech_starting_like_a_slate_survives_between_cards_and_turns(self):
        for speech in ['这条不要了换个颜色的','重新来过我们还会在一起吗','再来一条烤鱼',
                       '打板栗的时候你在干嘛','这条不要重来','打板第三场']:
            with self.subTest(speech=speech):
                # A dialogue pass publishes retained text into this task's
                # list. Each independent take needs its original script.
                lines=script('把衣服给我包起来','我去收银台结账','请您慢走')
                rows=[]
                for i,text in enumerate((lines[0]['text'],speech,lines[2]['text'])):
                    words=[(c,j*.16,j*.16+.12) for j,c in enumerate(text)]
                    frames=shot(30,125)
                    frames[10:30,150:500]=210
                    row=source(str(i),frames,words)
                    row['visual']['silent_use']='keep'
                    rows.append(row)
                report={'warnings':[]}
                groups=cd.decisions(rows,lines,report)
                result=cd.build_ranges(rows,groups,report,lines=lines)
                slate=speech in ('这条不要重来','打板第三场')
                self.assertEqual('1' in {x['row']['path'] for x in result},not slate)
                self.assertEqual(pe.redundant_line(rows[1]['units'],'买东西','我结账'),slate)

    def test_unknown_dialogue_inside_performance_survives(self):
        words=[(c,2+i*.2,2.2+i*.2) for i,c in enumerate('快点把门关上')]
        row=source('three',shot(120,175),words)
        left=group(row,1,.4,1,'回来')
        right=group(row,2,5,5.5,'别走')
        self.assertEqual(len(cd.build_ranges([row],[left,right],self.report,lines=script('回来','别走'))),1)
        self.assertFalse(self.report['trimmed_speech'])
        self.assertTrue(pe.redundant_line(words,'你快点把门关上吧','有人来了'))

    def test_keep_changes_of_expression_and_timed_reactions(self):
        still=shot(75,180)
        moving=still.copy()
        moving[62:82,180:270]=180
        for data,action,expected in [(still,'',2),(still,'她沉默片刻，望着他',1),(moving,'',1)]:
            row=source('response',data,[('你',.4,.8),('我',5.8,6.15)])
            lines=script('你','我')
            lines[1]['action_before']=action
            base=run(row,group(row,1,.4,.8,'你'),group(row,2,5.8,6.15,'我'))
            result=pe.refine_ranges([base],lines,self.report)
            self.assertEqual(len(result),expected)
            self.assertLessEqual(result[0]['lo'],10)
            self.assertGreaterEqual(result[-1]['hi'],154)

    def test_quiet_original_breath_is_not_cut_from_a_still(self):
        row=source('one',shot(110,170),wav=self.audio([(2.9,3.08,650)]))
        base=run(row,group(row,1,.4,.8),group(row,2,5.8,6.15))
        self.assertEqual(len(pe.refine_ranges([base],script('你','我'),self.report)),1)

    def test_incomplete_low_frequency_hit_moves_to_silence_only(self):
        following=source('two',shot(80,70))
        after=run(following,group(following,2,.1,1))
        for hz,end,expected in [(60,5,True),(800,5,False),(60,4.8,False)]:
            row=source('one',shot(90,125),[('好',3.6,4.2)],
                       wav=self.audio([(3.6,4.2,450),(4.4,end,hz)]))
            stop=pe._interrupted_hit(pe.Evidence(row),105,114,after)
            self.assertEqual(stop is not None,expected)
            if expected:
                self.assertGreaterEqual(stop,107)
                self.assertLessEqual(stop,110)
                row['units'].append(('啊',4.35,4.6))
                self.assertIsNone(pe._interrupted_hit(pe.Evidence(row),105,114,after))

    def test_carry_across_cameras_does_not_flash_the_next_face(self):
        row=source('A',np.concatenate([shot(44,100),shot(142,38)]),[('他',3.5,4)],(100,),fps=24)
        other=source('B',shot(180,100))
        left=run(row,group(row,1,3.5,4,'他'))
        left['hi']=102
        right=run(other,group(other,1,.1,2,'说'))
        result=pe.refine_ranges([left,right],script('他说'),self.report)
        self.assertEqual(result[0]['hi'],99)
        self.assertGreaterEqual(result[0]['hi']/24,4.08)
        left.update(hi=102)
        row['units'].append(('啊',4.12,4.25))
        self.assertEqual(pe.refine_ranges([left,right],script('他说'),self.report)[0]['hi'],102)

    def test_native_25fps_record_duration_covers_last_voiced_source_sample(self):
        with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'engine/resolve_components/scripts'),*sys.path]):
            from native import clips
        lines=script('她明天就要走了','我会永远记得你的名字')
        first=source('A',shot(90,50),[(c,.15+i*.21,.36+i*.21) for i,c in enumerate(lines[0]['text'])])
        last=source('B',shot(90,124),[(c,.96+i*.42,1.38+i*.42) for i,c in enumerate(lines[1]['text'])],
                    fps=24,wav=self.audio([(.96,5.16,350)]))
        last['visual']['start']='hold'
        rows=[first,last]
        groups=cd.decisions(rows,lines,self.report)
        runs=cd.build_ranges(rows,groups,self.report,lines=lines)
        cuts,cues,_=cd.timeline(runs,self.report,lines=lines)
        metadata={clips.file_key(s['path']):dict(start=0,out=s['n'],fps=s['fps']) for s in rows}
        actual=clips.add_rows(dict(segments=cuts,subtitles=cues),metadata)[0]
        self.assertAlmostEqual(cues[-1]['source_seconds'][-1],5.16)
        self.assertEqual([x['kind'] for x in self.report['performance_choices']],['edges','conform'])
        self.assertEqual([x['kind'] for x in actual[-2:]],['video','audio'])
        for entry in actual[-2:]:
            self.assertGreaterEqual(entry['in']/entry['source_fps']+entry['duration']/25,5.16)

    def test_no_safe_conform_reverts_the_optional_edit(self):
        last=source('X',shot(90,124),[('啊',.96,5.16)],fps=24,wav=self.audio([(0,5.16,390)]))
        original=run(last,group(last,1,.96,5.16,'啊'))
        with patch.object(pe,'_entry',return_value=(5,'test')):
            chosen=pe.refine_ranges([original],script('啊'),self.report)
        self.assertEqual((chosen[0]['lo'],chosen[0]['hi']),(0,124))
        self.assertFalse(self.report['performance_choices'])
        self.assertIn('末字',self.report['warnings'][-1])

    def test_hold_when_decoded_evidence_is_missing(self):
        row=source('one',shot(75,190))
        row.pop('picture_evidence')
        original=run(row,group(row,1,.4,.8),group(row,2,5.8,6.15))
        self.assertEqual(pe.refine_ranges([original],script('她','他'),self.report),[original])

    def test_departing_wide_shot_must_actually_recede_and_have_no_reveal(self):
        # Successive fifths of the final angle progressively clear the centre.
        data=shot(40,210)
        for j,height in enumerate((30,27,21,13,1)):
            start=110+j*20
            data[start+10:start+20,:height*24]=175
        row=source('leaving',data,[('走',3.2,4)],cuts=(110,))
        lines=script('走吧')
        scan=pe.Evidence(row)
        self.assertTrue(pe._receding_exit(scan,100,110,lines,1))
        last=run(row,group(row,1,3.2,4,'走吧'))
        self.assertEqual(pe._exit(last,None,scan,lines)[0],110)  # native 25 fps
        for note in ('他回头，忽然发现屋里还有人','在门口停顿后走出'):
            lines[0]['action_before']=note
            self.assertFalse(pe._receding_exit(scan,100,110,lines,1))
        lines[0].update(action_before='',action_after='桌上还放着一把钥匙。')
        self.assertFalse(pe._receding_exit(scan,100,110,lines,1))
        row['units'].append(('啊',6.0,6.3))
        self.assertFalse(pe._receding_exit(pe.Evidence(row),100,110,script('走吧'),1))
        reverse=source('arrival',np.vstack([data[:110],data[110:][::-1]]),cuts=(110,))
        self.assertFalse(pe._receding_exit(pe.Evidence(reverse),100,110,script('走吧'),1))

    def test_departure_never_hard_cuts_an_impact_across_the_last_angle(self):
        frames=shot(40,210)
        for j,height in enumerate((30,27,21,13,1)):
            frames[120+j*20:130+j*20,:height*24]=175
        lines=script('走吧')
        path=Path(self.root.name)/'impact.wav'
        x=np.arange(8000)/16000.
        audio=np.zeros(210*640)
        audio[68800:76800]=.71*np.sin(2*np.pi*163*x)*np.exp(-10*x)
        sf.write(path,audio,16000)
        for tail in ['hold','tight']:
            row=source('wide',frames,[('走',3.2,3.6),('吧',3.6,4.)],cuts=(110,),wav=path)
            row['visual'].update(start='hold',end=tail)
            report={'warnings':[]}
            groups=cd.decisions([row],lines,report)
            chosen=cd.build_ranges([row],groups,report,lines=lines)[0]
            self.assertTrue(pe._ringing(pe.Evidence(row),110))
            self.assertGreaterEqual(chosen['hi'],124)
            self.assertFalse(pe._ringing(pe.Evidence(row),chosen['hi']))
            self.assertLess(chosen['hi'],150)

    def test_chorus_first_positive_stamp_wins_over_end_cluster(self):
        lines=script('出发','冲！冲！冲！')
        lines[1]['speaker']='众人'
        before=ds.Candidate(0,1,0,2,0,1,.1,.8,True,True,2,2,1.,{0:0,1:1},{4:6,9:20})
        crowd=ds.Candidate(0,2,2,5,4,5,3.,3.2,True,True,2,2,1.,{2:4,3:5},{4:6,9:20})
        words=[('出',.1,.3),('发',.3,.8),('冲',1.6,1.9),('冲',3.,3.),
               ('冲',3.,3.1),('冲',3.1,3.2),('冲',3.2,3.2)]
        row=source('chant',shot(100,140),words)
        picks=[before,crowd]
        result=ds._recover_chorus([row],lines,picks)
        self.assertEqual(result[0]['source_seconds'],[1.6,3.2])
        self.assertEqual(picks[1].mapping,{2:2,3:4,4:5})
        self.assertEqual(before.untimed,{4:6,9:20})
        for change in (dict(speaker='独白'),dict(action_before='他举起奖杯。'),dict(scene='其他')):
            altered=[lines[0],dict(lines[1],**change)]
            self.assertFalse(ds._recover_chorus([row],altered,[before,crowd]))
        row['units'][3]=('停',2.8,2.9)
        self.assertFalse(ds._recover_chorus([row],lines,[before,crowd]))

    def test_crowd_cut_preserves_voice_and_inhale_without_moving_audio(self):
        data=shot(75,175)
        data[50:,:864]=110
        for i in range(72,101):
            data[i:,:864]=110+3*(i-71)
        words=[('来',1.2,1.6),('冲',3.8,4.2)]
        row=source('call',data,words,(50,),wav=self.audio([(1.2,1.6,600),(3.48,3.63,320),(3.8,4.2,440)]))
        base=run(row,group(row,1,1.2,1.6,'来'),group(row,2,3.8,4.2,'冲冲冲'))
        lines=script('来','冲冲冲')
        lines[1]['speaker']='全场'
        result=pe.refine_ranges([base],lines,self.report)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['hi'],50)
        self.assertTrue(68<=result[1]['lo']<86)
        for a,b in [(2.35,2.6),(2.7,2.8)]:
            row.update(wav=self.audio([(1.2,1.6,600),(a,b,440),(3.8,4.2,440)]))
            self.assertEqual(len(pe.refine_ranges([base],lines,self.report)),1)

    def test_restart_requires_a_real_noise_bed_and_a_quiet_return(self):
        row=source('restart',shot(60,150),[('甲',.9,1.6),('乙',2.8,3.4)],cuts=(55,))
        left=group(row,1,.9,1.6,'其实')
        right=group(row,2,2.8,3.4,'其实我')
        s=pe.Evidence(row)
        s.reference=-16
        s.rms=np.full(150,-61.)
        s.peak=s.rms+5
        self.assertIsNone(pe._restart_join(s,left,right,40,70,[55]))
        s.rms[55:68]=-46
        s.peak=s.rms+6
        self.assertEqual(pe._restart_join(s,left,right,40,70,[55])[:2],(55,70))
        s.peak[57]=-21
        self.assertIsNone(pe._restart_join(s,left,right,40,70,[55]))
        s.peak[57]=-40
        s.motion[59]=.3
        self.assertIsNone(pe._restart_join(s,left,right,40,70,[55]))

    def test_no_visual_overlay_over_primary_action(self):
        frames=shot(20,100)
        for i in range(11,38):
            frames[i,:360]=30+(i-11)*8
        row=source('moving',frames)
        base=dict(source_in_s=0,record_start_s=0)
        insert=dict(record_start_s=.4,record_length_frames=27)
        self.assertTrue(pe.covers_action(row,base,insert))
        self.assertFalse(pe.covers_action(source('still',shot(40,100)),base,insert))

    def test_unique_reply_can_be_spoken_later_within_the_same_take(self):
        lines=script('快坐下来吧','为什么','你先别问我','你先喝杯水','那我就坐下')
        order=(0,2,3,1,4)
        words=[]
        for i,idx in enumerate(order):
            words.extend((c,1.3*i+.16*j,1.3*i+.16*j+.11) for j,c in enumerate(lines[idx]['text']))
        row=source('one',shot(99,175),words,wav=Path(self.root.name)/'cached.wav')
        row.pop('picture_evidence')  # real planner aligns before the frame scan
        groups=cd.decisions([row],lines,self.report)
        self.assertEqual([g['line'] for g in groups],[x+1 for x in order])
        self.assertEqual(self.report['dialogue_selection']['anchored_responses'][0]['recognized'],'为什么')
        lines[1]['scene']='别处'
        groups=cd.decisions([row],lines,self.report)
        self.assertFalse(self.report['dialogue_selection']['anchored_responses'])

    def test_story_beats_follow_actual_speech_order(self):
        lines=script('回答','提问')
        cues=[dict(line=1,start_s=1.1,end_s=2),dict(line=2,start_s=0.,end_s=.95)]
        self.assertEqual([b['line'] for b in story.story_beats(lines,cues)],[2,1])

    def test_consecutive_unspoken_lines_do_not_create_phantom_candidates(self):
        first,last='今天是你的生日快乐','我会永远记得这一天'
        for texts,expected in [((first,'出去','关灯',last),{1,4}),
                               (('出去','关灯',first,last),{3,4}),
                               ((first,last,'出去','关灯'),{1,2}),
                               ((first,'出去','关灯','出门',last),{1,5})]:
            with self.subTest(texts=texts):
                words=[(c,i*.16,i*.16+.12) for i,c in enumerate(first+last)]
                row=source('actor',shot(99,125),words,wav=Path(self.root.name)/'cached.wav')
                row.pop('picture_evidence')
                report={'warnings':[]}
                groups=cd.decisions([row],script(*texts),report)
                self.assertEqual({g['line'] for g in groups},expected)
                self.assertFalse(report['dialogue_selection']['anchored_responses'])
                missing={x['line'] for x in report['dialogue_selection']['lines'] if x['gaps']}
                self.assertEqual(missing,set(range(1,len(texts)+1))-expected)

    def test_recovery_cannot_borrow_words_from_a_later_visit_to_a_take(self):
        lines=script('有事等下再谈，快回来','为什么呀','快回来我还有话要对你说')
        rows=[]
        for name,text in [('a','有事等下再谈快回来我还有话要对你说'),('b','为什么呀')]:
            words=[(c,i*.16,i*.16+.12) for i,c in enumerate(text)]
            row=source(name,shot(80,125),words,wav=Path(self.root.name)/'source.wav')
            row.pop('picture_evidence')
            rows.append(row)
        groups=cd.decisions(rows,lines,self.report)
        runs=cd.build_ranges(rows,groups,self.report,lines=lines)
        self.assertEqual([x['row']['path'] for x in runs],['a','b','a'])
        self.assertLessEqual(runs[0]['hi'],runs[-1]['lo'])
        self.assertEqual([g['text'] for g in groups],['有事等下再谈','为什么呀','快回来我还有话要对你说'])
        self.assertFalse(self.report['dialogue_selection']['anchored_responses'])

    def test_same_source_later_visit_must_still_have_a_legal_frame(self):
        lines=script('原来如此，好久不见','真的','你去哪里了')
        clauses=ds._script_lines(lines,cd.word_stops)
        def candidate(source,line,start,end,j,u,v):
            return ds.Candidate(source,line,start,end,j,j+end-start-1,u,v,True,True,3,3,1.,
                                dict(zip(range(start,end),range(j,j+end-start))),{})
        words=[(c,i*.16,i*.16+.12) for i,c in enumerate('原来如此好久不见你去哪里了')]
        words[7]=('见',1.12,1.253)
        words[8]=('你',1.254,1.4)
        row=source('A',shot(50,125),words,wav='audio.wav')
        selected=[candidate(0,1,0,4,0,0,.60),candidate(1,2,8,10,0,0,.4),
                  candidate(0,3,10,15,8,1.254,2.36)]
        self.assertFalse(ds._recover_turns([row,{}],lines,clauses,selected))
        self.assertEqual(len(selected),3)

    def test_no_model_call_for_remote_profile_or_no_candidate(self):
        row=source('test',shot(25,180))
        job={'model_profile':{'protocol':'openai'}}
        with patch('local_evidence.is_api',return_value=True), patch('story_edit.open_story_model') as opened:
            self.assertFalse(pe._choose_bridge(job,Path(self.root.name),pe.Evidence(row),[], '',self.report))
            opened.assert_not_called()

    def test_only_a_visible_contradiction_can_splice_an_object(self):
        observed=dict(a_object='画册',b_observed='平放',c_end_a='open',d_end_b='closed',e_start_c='open',
                      f_place='same',g_rest='resting')
        self.assertTrue(pe._incompatible(observed,'桌上的画册'))
        for change in [dict(d_end_b='open'),dict(e_start_c='unknown'),dict(c_end_a='closed'),
                       dict(g_rest='moving'),dict(f_place='different'),dict(a_object='书签')]:
            self.assertFalse(pe._incompatible({**observed,**change},'桌上的画册'))
        self.assertFalse(pe._incompatible({'z_choice':'omit'},'桌上的画册'))

    def test_silent_matching_uses_evidence_and_respects_ambiguity(self):
        verdict=dict(role='unsure',line=0,shot=0,end_shot=0,observed=['她拿起钥匙'])
        with patch('cut_decisions.word_stops',return_value={1,3,5}):
            action=story._observed_action(verdict,{2:'她拿起钥匙开门',7:'男生回头'})
            self.assertEqual((action['line'],action['shot'],action['end_shot']),(2,1,1))
            self.assertEqual(story._observed_action(verdict,{2:'拿钥匙',7:'又拿起钥匙'})['line'],0)
            self.assertEqual(story._observed_action(dict(verdict,role='reject'),{2:'拿钥匙'})['line'],0)

    def test_a_static_prop_cannot_take_a_verb_from_the_next_shot(self):
        observed=['门旁放着纸箱','男孩转身离开']
        script_actions={2:'王强跑去打开纸箱',7:'少年走出大门'}
        answer=dict(role='match',line=7,shot=2,end_shot=2,observed=observed)
        self.assertEqual(story._observed_action(answer,script_actions),answer)
        unsure=dict(role='unsure',line=0,shot=0,end_shot=0,observed=observed)
        with patch('cut_decisions.word_stops',return_value={2,4,6}):
            self.assertEqual(story._observed_action(unsure,script_actions),unsure)


if __name__=='__main__':
    unittest.main()
