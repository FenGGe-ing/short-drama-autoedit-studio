"""Integration checks for script scope, matching and the actual music request."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'engine'), str(ROOT/'engine/resolve_components/scripts')]
import episode_context as context
import music_sections as music
import run_job
from engine.score_workspace import ScoreWorkspace
from engine import model_api
import 界面 as host


prior = ['我把仓库钥匙放在盒子里', '一会儿请你替我保管', '千万不要让任何人拿走']
now = ['那把仓库钥匙怎么会在这里', '我明明没有把东西交给他', '你跟我去办公室看看']
later = ['仓库钥匙是她自己拿走的', '后门监控都拍下来了', '你去找保安核实一下']
script = '\n'.join(f'第{n}集\n' + '\n'.join('阿成：'+line for line in group)
                   for n, group in enumerate([prior, now, later], 1))


def evidence(texts=now):
    return dict(lines=[dict(speaker='', text=s, scene='') for s in texts],
                cues=[dict(line=i+1, text=s, start_s=i, end_s=i+.8, evidence='caption_and_asr',
                           speech_start_frame=i*25, speech_end_frame=i*25+20,
                           timed_characters=[[c, i*25+k, i*25+k] for k,c in enumerate(s)])
                      for i, s in enumerate(texts)])


class EpisodeContextTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'分集.txt'
        self.path.write_text(script, encoding='utf-8')
        self.job = dict(_score_script=str(self.path), _score_script_sha256=context.script_stamp(self.path))
        self.sources = {'a': (1, prior), 'b': (2, []), 'c': (3, later)}

    def attach(self, actual=None):
        data = actual or evidence()
        report = {}
        scoped = context.attach_score_context(self.job, self.sources, 'b', data, report)
        self.assertNotIn('_score_neighbors', self.job)
        return scoped, report['score_script'], data

    def test_current_only_supplies_facts_and_time(self):
        scoped, report, data = self.attach()
        self.assertEqual('verified_neighbors', report['mode'])
        self.assertEqual(scoped['_script_scope'], ('1', '2', '3'))
        anchors = music._dialogue(data['lines'], data['cues'], [], 100)
        background = context.music_background(scoped, anchors)
        self.assertIn('钥匙', background['prior'][0]['text'])
        self.assertIn('foreshadow', background)
        payloads = []
        def send(route, payload):
            payloads.append(payload)
            return dict(choices=[dict(message=dict(content='{"first":{}}'))])
        music._request(send, [music._record(a) for a in anchors], 0, len(anchors), background=background)
        message = payloads[0]['messages'][0]['content']
        self.assertNotIn('监控', message)
        self.assertNotIn('她自己拿走', message)
        self.assertNotIn(str(self.path), message)
        fields = payloads[0]['response_format']['json_schema']['schema']['properties']
        self.assertEqual(fields['first']['properties']['e']['enum'], ['F00000/D'])
        self.assertEqual([c['speech_start_frame'] for c in data['cues']], [0,25,50])
        self.assertEqual([r['text'] for r in data['lines']], now)

    def test_missing_duplicate_modified_or_unselected_neighbors_are_excluded(self):
        self.sources.pop('c')
        self.sources['alt-a'] = self.sources['a']
        self.assertEqual(self.attach()[0]['_script_scope'], ('2',))
        self.sources.pop('alt-a')
        self.sources['a'] = (1, list(reversed(prior)))
        self.assertEqual(self.attach()[0]['_script_scope'], ('2',))
        self.path.write_text(script.replace('后门', '南门'), encoding='utf-8')
        job, report, data = self.attach()
        self.assertEqual('timeline_only', report['mode'])
        self.assertEqual({}, job['_score_neighbors'])
        self.assertEqual('', data['lines'][0]['speaker'])

    def test_caption_only_or_reedited_dialogue_is_not_current_proof(self):
        data = evidence()
        for cue in data['cues']:
            cue.update(evidence='caption_only', timed_characters=[])
        for case in (data, evidence(list(reversed(now))), evidence(now[:1]), evidence(prior)):
            job, report, _ = self.attach(case)
            self.assertEqual((), job['_script_scope'])
            self.assertEqual('timeline_only', report['mode'])

    def test_uncertain_script_number_and_multiple_subtitle_tracks(self):
        for name, expected in [('第十七集',17),('第 018 集_选段',18),('EP04',4),('17',17),
                               ('第1集与第2集',None),('2026-12-15_剪辑',None),('花絮',None)]:
            self.assertEqual(context.timeline_episode(name), expected)
        selected = Mock()
        selected.GetUniqueId.return_value = 'a'
        selected.GetName.return_value = '第1集'
        selected.GetTrackCount.return_value = 2
        selected.GetIsTrackEnabled.return_value = True
        selected.GetItemListInTrack.return_value = [Mock()]
        other = Mock()
        other.GetUniqueId.return_value = 'not_selected'
        with patch('score_timeline.timelines', return_value=[selected, other]):
            self.assertEqual(context.selected_timelines(Mock(), ['a'], '第2集'), {'a': (1, [])})
        other.GetName.assert_not_called()

    def test_prior_claim_needs_visible_dialogue_and_scope(self):
        scoped, _, data = self.attach()
        anchors = music._dialogue(data['lines'], data['cues'], [], 100)
        self.assertFalse(context.music_background(scoped, [music.Anchor(0,2)]))
        self.assertFalse(context.music_background(dict(scoped, _script_scope=('2',)), anchors))

    def test_partial_utterance_keeps_only_its_own_speaker_and_story_clue(self):
        texts=['那份合同还在柜子里','你去拿吧','我们先去吃饭好吗','开车记得绕过大桥']
        rows=[dict(speaker='店长',text='那份合同还在柜子里，你替我取出来。'),
              dict(speaker='同事',text=texts[2]),dict(speaker='司机',text=texts[3])]
        literal,actors=context._match(rows,texts)
        self.assertNotIn(0,literal)
        self.assertEqual(actors.get(0),'店长')
        self.assertNotIn(1,actors)
        job=dict(_score_episode=2,_script_scope=('1','2'),_score_neighbors={1:{
            0:dict(actor='同事',text='你怎么这么忙啊'),1:dict(actor='同事',text='我先回去了'),
            3:dict(actor='店长',text='昨天已经签了合同'),4:dict(actor='下属',text='请您收好')}})
        question=music.Anchor(0,25,basis='speech',text='你怎么这么认真',speaker='同事')
        unrelated=music.Anchor(25,50,basis='speech',text='合同已经过期了',speaker='司机')
        cue=music.Anchor(50,75,basis='speech',text=texts[0],speaker=actors[0])
        self.assertFalse(context.music_background(job,[question,unrelated]))
        self.assertIn('签了合同',context.music_background(job,[question,cue])['prior'][0]['text'])
        # A different utterance by the right speaker must not vouch for the wrong one.
        other=music.Anchor(75,100,basis='speech',text='你先过来',speaker=actors[0])
        self.assertFalse(context.music_background(job,[other,unrelated]))

    def test_duplicate_or_cross_line_fragments_do_not_inherit_speakers(self):
        rows=[dict(speaker=name,text=text) for name,text in zip(
            ('甲','乙','丙','丁'), ('外面已经天黑了','现在出发太晚了','家里还有人在等我','我需要赶上末班车'))]
        _,actors=context._match(rows,['外面已经天黑了现在出发太晚了',rows[2]['text'],rows[3]['text']])
        self.assertNotIn(0,actors)
        self.assertEqual(actors[1],'丙')
        same='我把书包忘了'
        rows[:2]=[dict(speaker=name,text=same+tail) for name,tail in [('甲','快走'),('乙','等我')]]
        _,actors=context._match(rows,[same,'快去',same,'等等',rows[2]['text'],rows[3]['text']])
        self.assertNotIn(0,actors)
        self.assertNotIn(2,actors)

    def test_new_edit_does_not_send_derived_voice_or_an_unselected_episode(self):
        lines = [dict(text=text, scene='办公室', speaker='甲', prosody={'status':'short'}) for text in now]
        groups = [dict(line=i+1,text=text) for i,text in enumerate(now)]
        external = dict(episode='2', _script_scope=('2',), model_profile={'provider':'model_api'})
        context.attach_edit_context(external, lines, groups, {1:lines,2:lines,3:lines})
        self.assertFalse(external['_score_neighbors'])
        self.assertFalse(external['_delivery'])
        self.assertNotIn('原声参考', external['_scene_context'][1])
        local = dict(episode='2', _script_scope=('1','2'))
        context.attach_edit_context(local, lines, groups, {1:lines,2:lines,3:lines})
        self.assertEqual([1], list(local['_score_neighbors']))
        self.assertIn('原声参考', local['_scene_context'][1])

    def test_sound_and_music_only_drop_incomplete_free_text(self):
        import sound_spotting as sound
        report = {}
        proposal = dict(id='A', r='这是上一句没有解释完的原因')
        dropped = dict(id='B', r='未'*sound.REASON_CHARS)
        full = dict(id='C', r='已'*(sound.REASON_CHARS-1)+'。')
        self.assertEqual(sound._complete_hits([proposal,dropped,full],report),[proposal,full])
        self.assertEqual(report['rejected'][0]['id'],'B')
        anchors = [music.Anchor(0,25, text='先说清楚'),music.Anchor(25,50, text='交给你了')]
        records = [dict(evidence={'F00000/D':'先说清楚'}),dict(evidence={'F00025/D':'交给你了'})]
        rows = [dict(e='F00000/D',k='neutral',i='soft',b='carry',r='续'*music.REASON_CHARS),
                dict(e='F00025/D',k='neutral',i='soft',b='carry',r='交接完成。')]
        accepted,rejected = music._ground(rows,records,anchors,0,2)
        self.assertEqual(rejected,['F00000/D'])
        self.assertEqual(list(accepted),[1])

    def test_human_review_shows_only_actionable_unapplied_alternatives(self):
        interior = dict(applied=False, recommended=True, lines=[3,4], kind='walk', source='a.mov',
                        source_in_s=1.1, source_out_s=2.2, reason='起身走到门口', evidence='两端姿势连贯')
        picture = dict(applied=False, source='b.mov', source_in_s=3., source_out_s=4., record_start_s=8.,
                       line=4, original_source='a.mov', original_in_s=5., original_out_s=6., reason='J-cut')
        data = dict(interior_suggestions=[interior,dict(interior,source='x.mov',recommended=False)],
                    picture_suggestions=[picture,dict(picture,source='x.mov',applied=True)])
        before = json.dumps(data)
        text = '\n'.join(run_job._edit_suggestions(data))
        for word in ('未应用','a.mov 1.100–2.200','两端姿势连贯','J-cut','b.mov 3.000','a.mov 5.000'):
            self.assertIn(word,text)
        self.assertNotIn('x.mov',text)
        self.assertEqual(json.dumps(data),before)
        self.assertEqual(run_job._edit_suggestions({}),[])

    def test_acoustic_summary_keeps_the_low_confidence_warning(self):
        line = dict(text=now[0], prosody=dict(
            status='ok', confidence='low', speech_rate_cps=4.1, pause_count=2, pause_total_s=.24,
            emphasis=dict(candidates=[dict(text='钥匙', cues=['energy','duration','pitch'],
                                         energy_delta_db=6., pitch_delta_st=3.)]),
            pitch=dict(available=True, median_hz=258)))
        job = dict(episode='2')
        context.attach_edit_context(job,[line],[dict(line=1,text=now[0])],None)
        self.assertIn('低可信',job['_delivery'][1])
        self.assertTrue(job['_scene_context'][1].endswith(job['_delivery'][1]))
        self.assertTrue(job['_delivery'][1].endswith('不单独据此定情绪或删剪。'))

    def test_script_opt_in_and_analysis_mode(self):
        workspace = ScoreWorkspace(self.path.parent)
        selection = dict(project_id='p',timeline_ids=['b'],script=str(self.path))
        self.assertEqual(workspace._selection(selection)['script_sha256'], self.job['_score_script_sha256'])
        self.assertNotIn('script', workspace._selection(dict(selection, include_music=False)))
        with self.assertRaisesRegex(ValueError, '超精细'):
            workspace._selection(dict(selection,analysis_mode='ultra'))
        with patch('engine.score_workspace.active_profile',return_value=dict(provider='model_api')):
            self.assertEqual('ultra', workspace._selection(dict(selection,analysis_mode='ultra'))['analysis_mode'])


class HostTests(unittest.TestCase):
    def test_inserted_speech_keeps_its_own_time_for_prosody(self):
        from dialogue_prosody import _analyze_group
        group = dict(script_start=0, script_end=2,
                     speech_tokens=[dict(text=c, source_seconds=[i*.25, (i+1)*.25],
                                         script_position=None if i<2 else i-2)
                                    for i,c in enumerate('店长店长')])
        result = _analyze_group({},group,None,None,None,'缺少原声')
        self.assertEqual((4,4),(result['script_chars'],result['timed_chars']))
        group['speech_tokens'] = []
        self.assertEqual(_analyze_group({},group,None,None,None,None)['timed_chars'],0)

    def test_blank_script_rows_do_not_shift_following_gaps(self):
        from speech_evidence import prepare_dialogue
        lines = [dict(text='……',speaker='甲'),dict(text='这边请',speaker='乙')]
        originals = list(lines)
        report = dict(dialogue_selection=dict(lines=[dict(line=2,gaps=['待复核'])]))
        prepare_dialogue(lines,originals,[],report,{})
        self.assertEqual([[],['待复核']],[r['gaps'] for r in report['speech_evidence']['lines']])

    def test_probe_does_not_save_or_echo_failure(self):
        bridge = host.DesktopApi()
        with patch.object(bridge,'_request_score',return_value={'busy':False}), \
             patch.object(model_api,'test_connection',side_effect=RuntimeError('SENTINEL')), \
             patch.object(model_api,'save') as save:
            reply = bridge.test_model_api({'apiKey':'SENTINEL'})
            self.assertNotIn('SENTINEL',str(reply))
            self.assertFalse(reply['ok'])
            self.assertFalse(bridge._testing_model)
            save.assert_not_called()

    def test_mode_and_model_detail(self):
        self.assertEqual(host.normalize_preferences({'analysis_mode':'ultra'})['analysis_mode'],'ultra')
        with patch.object(model_api,'active_profile',return_value=None):
            with self.assertRaisesRegex(ValueError,'超精细'):
                host.validated_settings({'analysis_mode':'ultra'})
        detail = host.episode_entry(0,dict(episode='9',state='failed',message='图片不支持',model_detail='请求档位 high'))
        self.assertEqual('请求档位 high',detail['modelDetail'])
        self.assertEqual('图片不支持', detail['detail'])

    def test_remote_errors_never_trigger_a_second_cpu_attempt(self):
        with TemporaryDirectory() as directory, patch('planner.plan',side_effect=RuntimeError('unsupported')) as plan:
            with self.assertRaisesRegex(RuntimeError,'unsupported'):
                run_job.prepare(dict(model_profile={'provider':'model_api'},_selected_templates={'tail_has_audio':False}),
                                Path(directory))
            plan.assert_called_once()


if __name__ == '__main__':
    unittest.main()

