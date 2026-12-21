"""Offline coverage for selected speech, editorial context and final subtitles."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))

import cut_decisions as cd
import dialogue_variants as variants
from local_evidence import clean
from sound_spotting import _points
from speech_evidence import prosody_segments
from story_edit import story_beats
import subtitle_timeline as timeline
import subtitle_width


def words(text, at=.4, step=.16):
    return [[c, round(at+i*step, 4), round(at+(i+1)*step, 4)] for i,c in enumerate(clean(text))]


def joined(cues):
    return ''.join(c['text'] for c in cues)


class NewEditSpeech(unittest.TestCase):
    def edit(self, script, heard, *, units=None, raw=None, voices=None, actors=(), safe=None,
             mode='balanced', cuts=(), start=0, stop=500):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        (folder / 'asr_v1.json').write_text(json.dumps([{'text': heard if raw is None else raw}]), 'utf-8')
        row = dict(path='source.mp4', units=units or words(heard), duration=20., fps=25,
                   cache=folder, wav=True, visual={}, picture_evidence=dict(cuts=cuts))
        lines = [dict(text=text, scene='办公室', speaker=actors[i] if i < len(actors) else '发言人')
                 for i,text in enumerate(script)]
        original_rows, original_units = list(lines), deepcopy(row['units'])
        report = {'warnings': []}
        job = {'analysis_mode': mode}
        if safe:
            job['_selected_templates'] = {'drt':'layout-only'}
        def measure(texts, *_):
            return {s:dict(minimum_pixels=len(s), bound_pixels=len(s)) for s in texts}

        with patch.object(timeline, '_source_islands', return_value=voices or []), \
             patch.object(timeline.SourceAligner, 'align', side_effect=AssertionError('model not allowed')), \
             patch.object(subtitle_width, 'read_widths', side_effect=lambda _,t: ({},'font',20,safe,measure(t))), \
             patch.object(timeline, '_widths_for', side_effect=measure):
            groups = cd.decisions([row],lines,report,job=job)
            for group in groups:
                for token in group['speech_tokens']:
                    index = token['index']
                    self.assertEqual(token['source_seconds'],original_units[index][1:3])
                    self.assertLess(*token['source_seconds'])
            early = [dict(text=g['text'], line=g['line'], a=g['a'], b=g['b']) for g in groups]
            run = dict(row=row, sub=groups, lo=start, hi=stop)
            cd.describe_retained_speech([run],report)
            anchors = []
            _,display,frames = cd.timeline([run], report, lines=lines, job=job, editorial_cues=anchors)
            speech = cd._editorial_input(display, anchors, report)
            beats = story_beats(lines,speech)
            blocks = _points(lines,speech,[],frames)
            final = timeline.finalize_display_cues(display, report)
        self.assertEqual(original_units, row['units'])
        self.assertEqual(script, [line['text'] for line in original_rows])
        self.assertEqual(script, [line['script_text'] for line in report['speech_evidence']['lines']])
        self.assertIs(speech, anchors)
        # The caption transaction must not change the model's wording or
        # timestamps. Its committed text follows the matched screenplay.
        self.assertEqual(joined(speech),joined(display))
        self.assertEqual(speech,report['speech_evidence']['cues'])
        self.assertEqual(joined(speech),''.join(block['heard'] for block in blocks))
        self.assertEqual(clean(joined(speech)),clean(joined(beats)))
        self.assertTrue(all(c['speech_start_frame'] < c['speech_end_frame'] <= frames for c in speech))
        self.assertTrue(all(c['start_s'] < c['end_s'] for c in final))
        self.assertTrue(all(c['end_s'] <= d['start_s'] for c,d in zip(final,final[1:])))
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        return SimpleNamespace(early=early, speech=speech, final=final, lines=lines, groups=groups,
                               beats=beats, blocks=blocks, report=report,
                               state=report['speech_evidence'], evidence=report['subtitle_evidence'])

    def test_clip_relative_repeated_address_is_available_to_picture_and_both_sound_points(self):
        first = '请你先过来'
        last = '我可算找到你了'
        units = words(first) + words('吴总',1.68,.32) + words('吴总',2.56,.20) + words(last,3.36)
        result = self.edit([first,'伍总，'+last],first+'。吴总，吴总，'+last+'。',
                           actors=('伍春禾','秘书'), start=5, units=units,
                           voices=[(.40,1.2), (1.68,2.32), (2.56,2.96), (3.36,4.48)])
        self.assertEqual(result.early[1]['a'],1.68)
        self.assertEqual(result.early[1]['text'],'伍总伍总'+last)
        self.assertEqual([v['index'] for v in result.groups[1]['speech_tokens'][:4]],[5,6,7,8])
        total, segments = prosody_segments(result.groups[1])
        self.assertEqual(total,len('伍总伍总'+last))
        self.assertEqual([(t['text'], t['start']) for t in segments if t['text']=='伍'], [('伍',1.68),('伍',2.56)])
        self.assertEqual(segments[0]['script_index'],-1)
        self.assertEqual(segments[2]['script_index'],len(first))
        self.assertEqual([c['speech_start_frame'] for c in result.speech if c['text']=='伍总'], [37,59])
        self.assertEqual(result.beats[1]['record_start_s'],37/25)
        marks = result.blocks[1]['points']
        self.assertEqual([marks[k]['frame'] for k in ('L2S1','L2S2')],[37,59])
        self.assertEqual(result.state['events'][0]['kind'],'repeated_address')

    def test_no_duplicated_title_without_two_voice_regions(self):
        units = words('请你先过来') + words('吴总',1.68,.32) + words('吴总',2.56,.20) + words('我可算找到你了',3.36)
        result = self.edit(['请你先过来','伍总，我可算找到你了'],'请你先过来。吴总，吴总，我可算找到你了。',
                           actors=('伍春禾','秘书'),units=units,voices=[(.40,4.48)])
        self.assertEqual(joined(result.speech).count('伍总'),1)
        self.assertNotIn('repeated_address',[x['kind'] for x in result.state['events']])

    def test_unplaced_words_are_not_story_beats(self):
        a, b = '你先等我一下', '上进一小白脸'
        result = self.edit([a,'好自觉'+b],a+'。自觉'+b,units=words(a)+[['自',1.36,1.36],['觉',1.36,1.52]]+words(b,1.52))
        self.assertEqual(result.beats[-1]['text'], b)
        self.assertEqual(result.beats[-1]['record_start_s'],1.52)
        self.assertTrue(result.state['lines'][1]['gaps'])
        self.assertEqual(result.state['lines'][1]['confidence'],'review')
        self.assertIn('自觉',[v['raw'] for v in result.state['events'] if v['kind']=='unassigned'])

    def test_missing_single_word_and_chorus_only_have_review_intervals(self):
        for missing in ('你', '来来来'):
            with self.subTest(missing=missing):
                a,b='我把东西还给你','我会照顾好自己'
                result=self.edit([a,missing,b],a+'。'+b,units=words(a)+words(b,2.8),
                                 cuts=[dict(frame=52)],voices=[(1.95,2.30)])
                event=next(v for v in result.state['events'] if v['kind']=='missing_line')
                self.assertNotIn('source_seconds',event)
                self.assertEqual(event['candidate']['shot_frames'],[52])
                self.assertEqual(event['candidate']['voice_windows'],[[1.95,2.30]])
                self.assertEqual([b['line'] for b in result.beats],[1,3])
                self.assertEqual(joined(result.final),a+b)

    def test_adjacent_point_finishes_the_phrase_but_is_not_a_new_speech_anchor(self):
        for head, suffix, lag in [('他早就回来', '了', 0), ('我会照顾好自己', '的', .08),
                                  ('今天还过来', '吗', .24), ('她考上了研', '究生', 0)]:
            with self.subTest(text=head+suffix):
                units = words(head)
                end = units[-1][2]
                points = [round(end+lag+.08*i, 4) for i in range(len(suffix))]
                units.extend([[c, p, p] for c,p in zip(suffix,points)])
                full = head + suffix
                result = self.edit([full], full+'。', units=units, voices=[(.43,end+.17)])
                self.assertEqual(joined(result.final),full)
                self.assertEqual(''.join(g['text'] for g in result.early),full)
                self.assertTrue(result.final[-1]['text'].endswith(head[-1]+suffix))
                self.assertEqual(result.speech[-1]['source_seconds'][1], end)
                self.assertGreaterEqual(result.final[-1]['end_s'],end+.17)
                self.assertFalse(result.evidence['untimed'])
                self.assertEqual(result.evidence['attached_endings'][0]['raw_points_s'],points)
                self.assertEqual(sum(len(g['speech_tokens']) for g in result.groups),len(head))
                self.assertEqual(result.state['lines'][0]['confidence'],'review')
                self.assertEqual(result.state['lines'][0]['spans'][-1]['aligned'],head)

    def test_unverified_point_completes_the_caption_but_cannot_move_the_word_clock(self):
        head='他早就回来'
        end=words(head)[-1][2]
        for reason in ('silent','stale','split','far','clipped','missing','repeat','late_voice'):
            with self.subTest(reason=reason):
                p=round(end+(.32 if reason=='far' else .08),4)
                tail=head[-1] if reason=='repeat' else '了'
                units=words(head)+([] if reason=='missing' else [[tail,p,p]])
                raw={'stale':head+'的。','split':head+'，了。','missing':head+'。'}.get(reason,head+tail+'。')
                voices={'silent':[], 'late_voice':[(end+.05,end+.2)]}.get(reason,[(.4,end+.22)])
                result=self.edit([head+tail],raw,units=units,voices=voices,
                                 stop=round(p*25) if reason=='clipped' else 500)
                self.assertEqual(joined(result.speech),head)
                self.assertEqual(joined(result.final),head+tail)
                self.assertEqual(result.final[-1]['source_seconds'][1],end)
                self.assertEqual(result.final[-1]['speech_end_frame'],result.speech[-1]['speech_end_frame'])
                self.assertFalse(result.evidence.get('attached_endings'))

    def test_attached_word_does_not_cross_into_next_speaker(self):
        head='好像要下雨'
        end=words(head)[-1][2]
        units=words(head)+[['了',end,end]]+words('快进屋',end+.04)
        result=self.edit([head+'了','快进屋'],head+'了。快进屋。',units=units,voices=[(.4,end+.18)])
        self.assertEqual(joined(result.final),head+'了快进屋')
        self.assertLessEqual(result.final[0]['end_s'],end+.04+1e-6)

    def test_zero_time_crowd_echo_is_not_another_spoken_word(self):
        a,b='这顿饭我来结账','赶紧去下一家'
        units=words(a)+words('走',2.,.24)+[['走',2.24,2.24]]+[['走',4.,4.]]*10+words(b,4.48)
        result=self.edit([a,'走走走',b], a+'。走走走，走走走，走走走，走走走。'+b,
                         units=units, actors=('发言人','聚餐同学','路人'))
        self.assertEqual(joined(result.speech).count('走'),1)
        event=next(v for v in result.state['events'] if v['kind']=='dense_repeat')
        self.assertEqual(event['raw'],'走'*10)
        self.assertEqual(event['raw_seconds'],[4.,4.])
        self.assertNotIn('speech_start_frame',event)

    def test_true_second_call_and_separately_punctuated_response_survive(self):
        a,b='我把东西还给你','我会照顾好自己'
        for prior in (a,a[:-1]):
            with self.subTest(prior=prior):
                result=self.edit([a,'你',b], prior+'。你！'+b,units=words(prior)+words('你',2.)+words(b,2.8))
                self.assertEqual([c['line'] for c in result.beats],[1,2,3])
                self.assertEqual(result.beats[1]['record_start_s'],2.)

    def test_compressed_positive_repeat_is_one_event_with_its_original_duration(self):
        result=self.edit(['走走走'],'走走走',units=words('走走走',.40,.04),actors=('全体同学',))
        self.assertEqual(joined(result.speech),'走')
        self.assertEqual(result.speech[0]['source_seconds'],[.4,.52])
        self.assertEqual(result.state['events'][0]['raw'],'走走走')

    def test_independently_timed_repetitions_stay_intact(self):
        a,b='这顿饭我来结账','赶紧去下一家'
        result=self.edit([a,'好好好',b],a+'。好好好。'+b, actors=('发言人','聚餐同学','路人'))
        self.assertEqual(joined(result.speech).count('好'),3)
        self.assertNotIn('dense_repeat',[v['kind'] for v in result.state['events']])

    def test_shared_token_duration_does_not_collapse_digits(self):
        units=words('请你拨打') + [[c,1.2,1.32] for c in '111']
        result=self.edit(['请你拨打111'],'请你拨打111',units=units)
        self.assertEqual(joined(result.speech),'请你拨打111')
        total, segments = prosody_segments(result.groups[0])
        self.assertEqual((total,segments[-1]['text'],segments[-1]['chars']),(7,'111',3))

    def test_written_percentage_keeps_its_original_spoken_units_for_prosody(self):
        result=self.edit(['涨了60%'],'涨了百分之六十')
        total, segments = prosody_segments(result.groups[0])
        self.assertEqual(total,7)
        self.assertEqual(joined(segments),'涨了百分之六十')
        self.assertEqual(joined(result.speech),'涨了60%')

    def test_unknown_negation_is_not_borrowed_from_a_previous_sentence(self):
        result=self.edit(['同意这份协议'],'不。同意这份协议')
        self.assertEqual(joined(result.speech),'同意这份协议')
        self.assertEqual(result.early[0]['a'],.56)

    def test_unique_cast_context_but_never_overwrite_a_second_credited_name(self):
        target, raw='请你告诉余杏巧来找我','请你告诉于庆启来找我'
        result=self.edit([target],raw,actors=('余杏巧',))
        self.assertEqual(joined(result.speech),target)
        self.assertEqual(result.evidence['script_differences'][0]['asr_text'],'于庆启')
        self.assertEqual(result.state['lines'][0]['confidence'],'review')
        other=self.edit([target,'这样也可以'],raw+'。这样也可以',actors=('余杏巧','于庆启'))
        self.assertEqual(other.beats[0]['text'],raw)

    def test_song_alignment_cannot_rewrite_normal_speech(self):
        target,raw='开心的锣鼓敲出年年的喜庆','百姓的锣鼓讲述年年的喜庆'
        song=self.edit([target],raw,actors=('录音中的歌声',))
        ordinary=self.edit([target],raw)
        self.assertEqual(joined(song.speech),target)
        self.assertEqual(song.state['lines'][0]['confidence'],'review')
        self.assertEqual(joined(ordinary.speech),raw)

    def test_same_denominator_or_same_digits_do_not_authorize_another_occurrence(self):
        for script, heard, expected in (
            ('涨了60%','涨了百分之六十','涨了60%'),
            ('收益增长60.5％','收益增长百分之六十点五','收益增长60.5％'),
            ('涨了60%','涨了60','涨了60'),
            ('提高了60%','提高了60个百分点','提高了60个百分点'),
            ('收益增长60%','收益增长百分之七十','收益增长百分之七十'),
            ('上次涨了60%这次涨了20%','上次涨了百分之二十这次涨了百分之六十','上次涨了百分之二十这次涨了百分之六十'),
            ('原来涨了60%后来降了60%','原来涨了60后来降了百分之六十','原来涨了60后来降了60%'),
            ('增长了-6.25%','增长了+6.25%','增长了+6.25%'),
            ('这笔费用十五万八千元','这笔费用十五万八千元','这笔费用十五万八千元'),
            ('这笔费用十五万八千元','这笔费用十五万八千','这笔费用十五万八千'),
            ('这笔款项六十万元','这笔款项六十元','这笔款项六十元'),
            ('原来是十五万八千元','原来是十五万八千美元','原来是十五万八千美元'),
            ('这笔钱要付15.8万元','这笔钱要付15.08万元','这笔钱要付15.08万元'),
        ):
            with self.subTest(script=script,heard=heard):
                result=self.edit([script],heard)
                self.assertEqual(joined(result.early),expected)
                self.assertEqual(joined(result.speech),expected)
                self.assertEqual(joined(result.final),script)
                self.assertEqual(result.beats[0]['text'],expected)
                if expected != script:
                    self.assertEqual(result.state['lines'][0]['confidence'],'review')
                if expected.endswith('十五万八千元'):
                    self.assertTrue(any('十五万八千元' in cue['text'] for cue in result.speech))

    def test_sign_only_difference_is_visible_in_existing_review_channel(self):
        result=self.edit(['这个价格是-1.5万元'],'这个价格是+1.5万元')
        review=result.evidence['script_differences'][0]
        self.assertEqual((review['asr_text'],review['script_text']),('+1.5万元','-1.5万元'))
        self.assertEqual(review['status'],'review')

    def test_added_negative_keeps_both_versions_for_review(self):
        result=self.edit(['我同意这份协议'],'我不同意这份协议')
        review=result.evidence['script_differences'][0]
        self.assertEqual(review['extra_text'],'不')
        self.assertEqual((review['asr_text'],review['script_text']),('我不同意这份协议','我同意这份协议'))
        self.assertEqual(review['source_seconds'],[.56,.72])

    def test_stale_transcript_cannot_supply_symbol(self):
        result=self.edit(['这个项目涨了60%'],'这个项目涨了60',raw='其他项目涨了60%')
        self.assertEqual(joined(result.speech),'这个项目涨了60')
        self.assertEqual(result.evidence['quantities'][0]['status'],'review')

    def test_actual_wording_and_negation_take_precedence_with_review(self):
        for expected, actual in (('我愿意同你结婚','我不愿意同你结婚'),('同意这份协议','不同意这份协议'),
                                 ('这份协议我不同意','这份协议我同意'),('请把这份文件交给我','请把这份合同交给我'),
                                 ('今年收益增长60%','今年收益下降60%')):
            with self.subTest(actual=actual):
                result=self.edit([expected],actual)
                self.assertEqual(joined(result.early),actual)
                self.assertEqual(joined(result.speech),actual)
                self.assertEqual(joined(result.final),expected)
                self.assertEqual(result.state['lines'][0]['confidence'],'review')
                self.assertEqual(result.state['lines'][0]['spans'][0]['raw'],clean(actual))

    def test_width_and_analysis_mode_do_not_move_dialogue(self):
        script=['从今天起这些东西应该交给你自己管理']
        ordinary=self.edit(script,script[0])
        for mode in ('balanced','thorough','ultra'):
            with self.subTest(mode=mode):
                narrow=self.edit(script,script[0],safe=6,mode=mode)
                self.assertNotEqual(ordinary.final,narrow.final)
                self.assertEqual(ordinary.speech,narrow.speech)
                self.assertEqual(ordinary.beats,narrow.beats)
                self.assertEqual(ordinary.early,narrow.early)

    def test_script_comma_beats_a_one_character_spill_at_the_width_limit(self):
        a,b='再偷走下属写的初版废稿','跑来坑老同学三百万'
        result=self.edit([a+'，'+b+'。'],a.replace('初版废','出版费')+b,safe=11)
        self.assertEqual([c['text'] for c in result.final],[a,b])
        self.assertEqual(result.final[1]['start_s'],words(a+b)[len(a)][1])
        self.assertEqual(result.report['subtitle_layout']['status'],'measured')
        self.assertFalse(result.report['subtitle_layout']['issues'])

    def test_version_and_amount_reflow_preserves_spoken_clock_and_distinct_numbers(self):
        script='合同从一年一签，改成三年长约。请按V2.0版本的标准报价，金额四千五百万。'
        raw='合同从一年一千改成三年长约请按V二点零版本的标准报价金额四千五百万'
        ordinary=self.edit([script],raw)
        for safe in (11,8):
            with self.subTest(safe=safe):
                result=self.edit([script],raw,safe=safe)
                self.assertEqual(result.speech,ordinary.speech)
                self.assertEqual(joined(result.speech),raw)
                self.assertEqual(joined(result.final),script.replace('。','').replace('，',''))
                for term in ('一年一签','V2.0','四千五百万'):
                    self.assertTrue(any(term in c['text'] for c in result.final),result.final)
                self.assertTrue(all(len(c['text']) <= safe for c in result.final))
                self.assertTrue(any(d['script_text']=='2.0' and d['asr_text']=='二点零'
                                    for d in result.evidence['script_differences']))

    def test_internal_omission_reunites_fragments_without_captioning_a_missing_sentence(self):
        first, missing, last='你们把这份文件先拿过来','律师正在等你们','我们下午直接签字'
        actual=first.replace('这份','')+last
        result=self.edit(['。'.join((first,missing,last))+'。'],actual)
        self.assertEqual([c['text'] for c in result.final],[first,last])
        self.assertEqual(joined(result.speech),actual)
        self.assertEqual(result.final[0]['source_seconds'],[.4,words(actual)[len(first)-3][2]])
        self.assertTrue(any(missing in msg for msg in result.report['warnings']))
        self.assertFalse(any('这份' in msg and '未生成' in msg for msg in result.report['warnings']))
        self.assertTrue(any('这份' in d['script_text'] and d['status']=='review'
                            for d in result.evidence['script_differences']))

    def test_reliable_short_phrase_survives_zero_time_letter_and_natural_pause(self):
        for first,zero in [('第一',1),('不过',0)]:
            with self.subTest(first=first):
                text=first+'从明天起取消这项规定'
                units=words(text)
                units[zero][2 if zero else 1] = units[zero][1 if zero else 2]
                result=self.edit([first+'，从明天起，取消这项规定。'],text,units=units)
                self.assertEqual(joined(result.final),text)
                self.assertEqual(joined(result.speech),text)
                self.assertEqual(sum(len(g['speech_tokens']) for g in result.groups),len(text)-1)

    def test_short_clause_stays_together_until_measured_pause(self):
        a,b='听我说','你先休息'
        script=[a+'，'+b+'。']
        joined_take=self.edit(script,a+b)
        self.assertEqual([c['text'] for c in joined_take.final],[a+b])
        paused=self.edit(script,a+b,units=words(a)+words(b,1.84))
        self.assertEqual([c['text'] for c in paused.final],[a,b])
        self.assertLess(paused.final[0]['end_s'],paused.final[1]['start_s'])

    def test_reading_margin_respects_speaker_and_cut_and_preserves_the_word_clock(self):
        from subtitle_language.script_display import reading_margins

        def cue(start,end):
            return dict(start_s=start/25,end_s=end/25,
                        speech_start_frame=start,speech_end_frame=end)
        cut=dict(record_start_s=0,record_length_frames=68)
        entries=[(None,None,cut,None,None)]*3
        display=[[cue(0,14),cue(14,26)],[cue(26,37)],[cue(44,56),cue(56,68)]]
        reading_margins(entries,display,25,13)
        self.assertEqual([(round(c['start_s']*25),round(c['end_s']*25)) for g in display for c in g],
                         [(0,13),(13,26),(26,39),(43,56),(56,68)])
        self.assertEqual([(c['speech_start_frame'],c['speech_end_frame']) for g in display for c in g],
                         [(0,14),(14,26),(26,37),(44,56),(56,68)])

    def test_decimal_versions_do_not_borrow_the_sign_of_another_occurrence(self):
        result=self.edit(['确认升级到V2.0，下一版用V3.0。'],'确认升级到V二点零下一版用V三点零',safe=9)
        self.assertEqual([c['text'] for c in result.final],['确认升级到V2.0','下一版用V3.0'])
        self.assertEqual([(d['script_text'],d['asr_text']) for d in result.evidence['script_differences']],
                         [('2.0','二点零'),('3.0','三点零')])

    def test_conflicting_takes_cannot_be_selected_by_fluency(self):
        for first, second in (('我肯定会去取这份文件','我肯定不会去取这份文件'),
                              ('这个房子卖十五万元整','这个房子卖十五元整')):
            with self.subTest(second=second):
                pair=SimpleNamespace(line=1,script_span=(4,7),change=lambda i:(first,second)[i],
                    readings=[SimpleNamespace(text=text,candidate=SimpleNamespace(source=i))
                              for i,text in enumerate((first,second))])
                with patch.object(variants,'compare_readings',return_value=[pair]), \
                     patch.object(variants,'task_model',side_effect=AssertionError('no inference')):
                    changes,audit=variants.resolve_variants({'model_root':'unused'},Path('.'),
                        [{'path':'first'},{'path':'second'}],first,[],[],{})
                self.assertFalse(changes)
                self.assertEqual(audit[0]['choice'],'review')


if __name__ == '__main__':
    unittest.main()
