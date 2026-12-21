"""Offline coverage of cross-source action, sound and dialogue boundaries."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from tests.test_performance_edit import cd, group, pe, run, script, shot, source, story
import performance_bridges as bridges


def moving(n, start=40):
    data=shot(100,n)
    for i in range(n):
        data[i,90:790]=start+int(i*100/max(1,n-1))+18*(i%3)
    return data


class PerformanceBridges(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.report={'warnings':[]}

    def waveform(self, name, seconds, blocks=(), crowd=False):
        data=np.zeros(int(16000*seconds))
        if crowd:
            data=np.random.default_rng(901).normal(0,.050,size=len(data))
        for a,b in blocks:
            start,stop=round(a*16000),round(b*16000)
            data[start:stop]=.37*np.sin(np.arange(stop-start)*2*np.pi*266/16000)
        path=self.root/name
        sf.write(path,data,16000)
        return path

    def introduction(self, crowd=True):
        lines=script('北部联队教练黄天海请上台领奖','谢谢大家的支持')
        lines[0]['speaker']='颁奖司仪'
        lines[1].update(speaker='黄天海',action_before='观众鼓掌，小方听到“北部联队”和“黄天海”，攥紧拳头。教练走上领奖台。')
        prefix='北部联队黄天海'
        a=lines[0]['text']
        b=lines[1]['text']
        au=[(c,.4+i*.2,.6+i*.2) for i,c in enumerate(a)]
        bu=[(prefix[0],0.,2.1)]+[(c,2.1+i*.25,2.35+i*.25) for i,c in enumerate(prefix[1:])]
        bu.extend((c,8.+i*.2,8.2+i*.2) for i,c in enumerate(b))
        left=source('gala.mp4',np.concatenate((shot(40,55),moving(95))),au,[55],
                    wav=self.waveform('host.wav',6,[(.4,au[-1][2])]))
        listener=shot(70,76)
        listener[23:43]=moving(20)
        listener[43:]=listener[42]
        frames=np.concatenate((moving(46),listener,moving(59),shot(84,119)))
        right=source('stage.mp4',frames,bu,[46,122,181],
                     wav=self.waveform('crowd.wav',12,[(1.95,3.61),(8.,9.4)],crowd))
        left['map']={i:i for i in range(len(a))}
        right['map']={len(a)+i:len(prefix)+i for i in range(len(b))}
        g=group(left,1,au[0][1],au[-1][2],a)
        h=dict(group(right,2,8.,9.4,b),script_start=len(a),script_end=len(a)+len(b))
        return lines,[run(left,g),run(right,h)]

    def test_cross_source_repeat_retains_both_reactions_and_resyncs_before_speech(self):
        lines,runs=self.introduction()
        # Use the real planner. Source spelling and phase after the edit
        # must survive both subtitle groupings and native source conversion.
        rows=[r['row'] for r in runs]
        groups=[r['sub'][0] for r in runs]
        anchors=[]
        audio,cues,n=cd.timeline(runs,self.report,lines=lines,editorial_cues=anchors)
        video=story.compose_picture({},self.root,rows,groups,audio,cues,[],self.report)
        self.assertEqual(len(audio),3,self.report.get('warnings'))
        self.assertEqual(len(video),4)
        self.assertLess(n,450)
        self.assertEqual(sum(r['record_length_frames'] for r in video),n)
        self.assertEqual(sum(r['record_length_frames'] for r in audio),n)
        self.assertLessEqual(audio[1]['source_out_s'],1.9)
        self.assertGreaterEqual(audio[2]['source_in_s'],3.75)
        self.assertLessEqual(video[2]['source_in_s'],69/25)
        self.assertGreaterEqual(video[2]['source_out_s'],89/25)
        self.assertEqual(video[-1]['source_in_s'],122/25)
        self.assertEqual(self.report['dialogue_retained_unaligned'],[])
        for stream in (cues,anchors):
            self.assertEqual(''.join(c['text'] for c in stream),''.join(l['text'] for l in lines))
            for c in stream:
                clip=audio[-1] if c['line']==2 else audio[0]
                self.assertLessEqual(c['source_seconds'][1],clip['source_out_s'])
                self.assertLessEqual(abs(c['speech_start_frame']/25-c['source_seconds'][0]
                                         -clip['record_start_s']+clip['source_in_s']),.041)
        self.assertAlmostEqual(video[-1]['record_start_s']-video[-1]['source_in_s'],
                               audio[-1]['record_start_s']-audio[-1]['source_in_s'])
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine/resolve_components/scripts'))
        try:
            from native import clips
            meta={clips.file_key(t['path']):dict(start=0,out=t['n'],fps=t['fps']) for t in rows}
            native=clips.add_rows(dict(segments=video,dialogue_segments=audio,subtitles=cues),meta)[0]
            for kind in ('audio','video'):
                self.assertEqual(sum(r['duration'] for r in native if r['kind']==kind),n)
        finally:
            sys.path.pop(0)

    def test_do_not_erase_intended_echo_different_scene_or_new_fact(self):
        lines,runs=self.introduction()
        for change in [{'action_before':lines[1]['action_before']+'全场又喊了一遍。'},
                       {'text':'北部联队黄天海请回答'},{'scene':'走廊'},{'flashback':True},
                       {'speaker':'颁奖司仪'},{'action_before':'全场掌声响起。黄天海走上台。'}]:
            self.assertIsNone(bridges._overlap(*runs,[lines[0],dict(lines[1],**change)]),change)
        runs[1]['row']['units'][3]=('甲',2.6,2.85)
        self.assertIsNone(bridges._overlap(*runs,lines))

    def test_first_attack_uses_only_quiet_frames_and_does_not_move_the_next_scene(self):
        a=pe.Evidence(source('announce',shot(75,300),fps=30,
                             wav=self.waveform('voice.wav',10,[(.5,3.6)])))
        b=pe.Evidence(source('audience',shot(85,300),fps=30,
                             wav=self.waveform('bed.wav',10,crowd=True)))
        b.motion[7]=.10
        b.rms[:4]=-43.
        b.peak[:4]=-32.
        b.rms[4]=-31.
        b.peak[4]=-15.
        out,first,resume=bridges._first_attack(a,b,0,102,114,66,156,3.6,4.7)
        self.assertGreaterEqual(first,1)
        self.assertLess(first,4)
        self.assertGreaterEqual(bridges.frame_count(a.row,out)/25,3.675)
        self.assertEqual(bridges.frame_count(a.row,out)+bridges.frame_count(b.row,66-first)
                         +bridges.frame_count(b.row,156-resume),150)
        b.peak[0],b.rms[0]=-13.,-20.
        self.assertEqual(bridges._first_attack(a,b,0,102,114,66,156,3.6,4.7),(114,0,156))

    def test_early_word_or_protected_stage_direction_vetoes_the_bridge(self):
        lines,runs=self.introduction()
        runs[0]['sub'][-1]['protected_tail']=5.7
        self.assertIsNone(bridges._overlap(*runs,lines))
        del runs[0]['sub'][-1]['protected_tail']
        runs[1]['row']['wav']=self.waveform('extra.wav',12,[(.6,.94),(1.95,3.61),(8.,9.4)],True)
        audio,_,n=cd.timeline(runs,self.report,lines=lines)
        self.assertEqual((len(audio),n),(2,450))
        self.assertNotIn('performance_bridges',self.report)

    def test_without_matching_applause_or_with_vfr_keep_the_original_cut(self):
        lines,runs=self.introduction(crowd=False)
        audio,cues,n=cd.timeline(runs,self.report,lines=lines)
        self.assertEqual((len(audio),n),(2,450))
        self.assertTrue(any('重复上一段' in x for x in self.report['warnings']))
        lines,runs=self.introduction()
        runs[1]['row']['frame_clock_drift']={'offset_ms':75}
        audio,cues,n=cd.timeline(runs,self.report,lines=lines)
        self.assertEqual((len(audio),n),(2,450))

    def test_retiming_never_overrides_a_real_end_or_an_unverified_zero_length(self):
        _,runs=self.introduction()
        left=runs[0]
        w=left['row']['units']
        c=[dict(line=1,source='gala.mp4',text=left['sub'][0]['text'],source_seconds=[.4,w[-1][2]])]
        left['sub'][0]['b']=4.9
        w[-1]=(w[-1][0],4.90,4.90)
        self.assertIsNone(bridges._word_end(left,left['row'],c,self.report))
        self.report['subtitle_evidence']=dict(realignment=[dict(status='realigned',source='gala.mp4',line=1,
            text=w[-1][0],before=[4.9,4.9],after=[3.,3.2])])
        self.assertAlmostEqual(bridges._word_end(left,left['row'],c,self.report),3.2)
        w[-1]=(w[-1][0],4.7,4.90)
        self.assertIsNone(bridges._word_end(left,left['row'],c,self.report))

    def test_display_revision_stays_on_its_own_original_voice(self):
        lines,runs=self.introduction()
        sections=[(r,dict(path=r['row']['path'],record_start_s=6*i,has_audio=True,
                         record_length_frames=r['hi'],source_in_s=0.,source_out_s=r['hi']/25,
                         source_fps=25.)) for i,r in enumerate(runs)]
        cues=[dict(line=1,source='gala.mp4',text=lines[0]['text'],start_s=.4,end_s=3.2,source_seconds=[.4,3.2]),
              dict(line=2,source='stage.mp4',text=lines[1]['text'],start_s=14.,end_s=15.4,
                   source_seconds=[8.,9.4],speech_start_frame=350,speech_end_frame=385)]
        change=dict(index=1,before=copy.deepcopy(cues[1:]),after=[dict(cues[1],text='修正')])
        self.report['subtitle_evidence']=dict(display_corrections=dict(status='pending',changes=[change],original_count=2))
        result=bridges.bridge_introductions(sections,lines,cues,None,self.report,{})
        self.assertIsNotNone(result)
        from subtitle_timeline import finalize_display_cues
        final=finalize_display_cues(cues,self.report)
        self.assertEqual(final[-1]['text'],'修正')
        self.assertEqual(final[-1]['source_seconds'],[8.,9.4])
        self.assertEqual(final[-1]['speech_start_frame'],350-(450-result[-1]))

    def test_protected_scene_handle_only_releases_a_quiet_established_return(self):
        lines=script('各位辛苦了','轮到我们了')
        lines[0]['action_after']='男生微笑，女生整理衣服。'
        lines[1]['scene']='另一个地方'
        for mode in ('quiet','impact','speech','new_angle','motion','arrival','script','explicit_hold'):
            with self.subTest(mode=mode):
                tail=moving(30) if mode=='motion' else shot(181 if mode=='new_angle' else 85,30)
                frames=np.concatenate((shot(85,52),moving(32),moving(43),moving(43),tail))
                path=self.waveform('end.wav',8,[(6.87,6.91)] if mode=='impact' else [])
                row=source('gathering',frames,[('了',2.,2.2)],cuts=[52,84,127,170],wav=path)
                row['visual']['end']='hold' if mode=='explicit_hold' else 'tight'
                if mode=='speech':
                    row['units'].append(('嗯',6.86,7.02))
                left=run(row,dict(group(row,1,2.,2.2),protected_tail=7.16))
                left['hi']=179
                nxt=source('next',shot(44,50))
                case=copy.deepcopy(lines)
                if mode=='script':
                    case[0]['action_after']+='切回全景，响起一声铃。'
                if mode=='arrival':
                    case[0]['action_after']+='门外突然出现神秘人物。'
                out,_=pe._exit(left,run(nxt,group(nxt,2,.15,1.5)),pe.Evidence(row),case)
                self.assertEqual(out,170 if mode=='quiet' else 179)
