"""Offline synthetic source/record-clock regressions for the edit audit."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tests.test_performance_edit import cd, group, pe, run, script, shot, source


class SourceContinuityAudit(unittest.TestCase):
    def test_untouched_mixed_rate_card_preserves_a_live_last_syllable(self):
        with TemporaryDirectory() as tmp:
            wav=Path(tmp)/'speech.wav'
            times=np.arange(83000)/16000
            start,stop=.65,5.16
            signal=(times>=start)*(times<stop)*.3*np.sin(2*np.pi*190*times)
            sf.write(wav,signal,16000)
            line='我会永远记得你的名字'
            step=(stop-start)/len(line)
            units=[(c,start+i*step,start+(i+1)*step) for i,c in enumerate(line)]
            row=source('scene.mp4',shot(65,124),units,fps=24,wav=wav)
            report={'warnings':[]}
            lines=script(line)
            groups=cd.decisions([row],lines,report)
            ranges=cd.build_ranges([row],groups,report,lines=lines)
            cuts,cues,clock=cd.timeline(ranges,report,lines=lines)
            scripts=Path(__file__).resolve().parents[1]/'engine/resolve_components/scripts'
            with patch.object(sys,'path',[str(scripts),*sys.path]):
                from native import clips
                metadata={clips.file_key(row['path']):dict(start=0,out=124,fps=24)}
                native=clips.add_rows(dict(segments=cuts,subtitles=cues),metadata)[0]
            self.assertEqual([(r['lo'],r['hi']) for r in ranges],[(4,124)])
            self.assertEqual(clock,125)
            self.assertEqual([r['kind'] for r in native],['video','audio'])
            for r in native:
                self.assertEqual(r['duration'],clock)
                self.assertGreaterEqual(r['in']/24+r['duration']/25,stop)
            self.assertAlmostEqual(cues[-1]['source_seconds'][1],stop)
            self.assertEqual([c['kind'] for c in report['performance_choices']],['conform'])

    def test_silent_tail_or_active_leadin_does_not_authorize_a_shift(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'voice.wav'
            times=np.arange(83000)/16000
            for stop in (5.05,5.16):
                # Same ASR interval. The first tail has faded, the second
                # has no safe spare frames before or after the utterance.
                sf.write(path,(times<stop)*.3*np.sin(2*np.pi*190*times),16000)
                row=source('camera',shot(65,124),[('啊',.65,5.16)],fps=24,wav=path)
                report={'warnings':[]}
                result=cd.build_ranges([row],[group(row,1,.65,5.16,'啊')],report,lines=script('啊'))
                self.assertEqual((result[0]['lo'],result[0]['hi']),(5,124))
                self.assertEqual(any('末字' in w for w in report['warnings']),stop==5.16)

    def test_unique_adlib_survives_both_sides_of_a_repeated_take(self):
        lines=script('我永远不会忘记这一天','你给我马上回家','这件事我一定会查清楚的')
        first,repeat,last=[s['text'] for s in lines]
        for phrase in ('你别走','等一下你听我说',''):
            for a,b in [(first+phrase+repeat,repeat+last),(first+repeat,repeat+phrase+last)]:
                rows=[source(name,shot(65,130),[(c,.26+i*.16,.38+i*.16) for i,c in enumerate(text)])
                      for name,text in [('A',a),('B',b)]]
                report={'warnings':[]}
                selected=cd.decisions(rows,lines,report)
                ranges=cd.build_ranges(rows,selected,report,lines=lines)
                heard=''.join(c for r in ranges for c,t,u in r['row']['units']
                              if r['lo']<=t*25+1e-6 and u*25<=r['hi']+1e-6)
                self.assertEqual(heard,first+phrase+repeat+last if a!=first+repeat else first+repeat+phrase+last)
                self.assertEqual([t['speech'] for t in report['trimmed_speech']],[repeat])
                self.assertEqual(''.join(t['text'] for t in report['dialogue_retained_unaligned']),phrase)

    def test_repeated_edge_does_not_reinsert_an_explicit_slate(self):
        repeated='马上回家'
        slate='这条不要重来'
        def units(text):
            return [(c,i*.16,.12+i*.16) for i,c in enumerate(text)]
        row=source('b',shot(65,100),units(slate+repeated))
        alt=source('a',shot(65,100),units(repeated))
        self.assertEqual(cd.repeat_at_edge(row,row['units'],[group(alt,2,0,.64,repeated)],False),row['units'])

    def test_shared_timestamp_keeps_the_unique_syllable_and_reports_the_conflict(self):
        lines=script('我永远不会忘记这一天','你给我马上回家','这件事我一定会查清楚的')
        first,repeat,last=[s['text'] for s in lines]
        unique=first+'你别走'
        rows=[source(name,shot(65,130),[(c,.26+i*.16,.38+i*.16) for i,c in enumerate(text)])
              for name,text in [('A',unique+repeat),('B',repeat+last)]]
        words=rows[0]['units']
        words[len(unique)]=(repeat[0],*words[len(unique)-1][1:])
        report={'warnings':[]}
        selected=cd.decisions(rows,lines,report)
        result=cd.build_ranges(rows,selected,report,lines=lines)
        self.assertGreaterEqual(result[0]['hi']/25,words[len(unique)-1][2])
        self.assertLess(result[0]['hi']/25,words[len(unique)+1][1])
        self.assertEqual(report['dialogue_edge_reviews'][0]['speech'],repeat)
        self.assertFalse(report['trimmed_speech'])

    def test_scripted_hold_flashback_and_local_change_survive_the_fast_path(self):
        for case in ('action_after','flashback','ellipsis','protected_tail','small_change','plain'):
            with self.subTest(case=case):
                frames=shot(50,180)
                if case=='small_change':
                    frames[56:63,211]=204
                row=source('scene',frames,[('你',.4,.8),('我',5.8,6.15)])
                lines=script('你','我')
                if case=='action_after':
                    lines[0]['action_after']='两人沉默对视，等着火车驶过。'
                if case=='flashback':
                    lines[1]['flashback']=True
                if case=='ellipsis':
                    lines[1]['text']='…我'
                base=run(row,group(row,1,.4,.8,'你'),group(row,2,5.8,6.15,'我'))
                if case=='protected_tail':
                    base['sub'][0]['protected_tail']=4.
                report={'warnings':[]}
                result=pe.refine_ranges([base],lines,report)
                self.assertEqual(len(result),2 if case=='plain' else 1)
                self.assertEqual(bool(report['interior_decisions'][0]['removed_frames']),case=='plain')

    def test_long_static_leadin_cannot_hide_a_duplicate_or_a_unique_action(self):
        frames=shot(66,260)
        for i in range(83,140):
            frames[i,180:400]=70+(i-83)*3
        frames[140:,180:400]=240
        main=source('main',frames)
        used=run(main,group(main,1,.4,8))
        for change,cut,drop in [(False,(),True),(True,(),False),(False,(27,),False)]:
            copy=frames[48:162].copy()
            if change:
                copy[54,541]=222
            alternate=source('other',copy,cuts=cut)
            self.assertEqual(pe.reject_unused(alternate,[used],dict(warnings=[])),drop)

    def test_unmatched_spoken_cards_do_not_repeat_unused_picture_analysis(self):
        first=source('spoken',shot(100,100),[('走',.3,.7)])
        last=source('reply',shot(180,100),[('好',.5,.9)])
        extra=[source('card'+str(i),shot(65,100),[('我',.7,.98),('呢',1,1.4)]) for i in range(5)]
        rows=[first,*extra,last]
        selected=[group(first,1,.3,.7,'走'),group(last,2,.5,.9,'好')]
        with patch.object(pe,'_scan',wraps=pe._scan) as scanned:
            result=cd.build_ranges(rows,selected,{'warnings':[]},lines=script('走','好'))
        self.assertEqual([r['row']['path'] for r in result],[x['path'] for x in rows])
        self.assertEqual([c.args[0]['path'] for c in scanned.call_args_list],['spoken','reply'])


if __name__ == '__main__':
    unittest.main()
