"""Offline contracts for the opt-in whole-episode sound pass."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import sound_spotting as ss


CLIP=r'D:\素材\不得上传\sample.mov'


def line(text,speaker='店长'):
    return dict(text=text,speaker=speaker,scene='办公室')


def hit(key,**changes):
    item=dict(id=key,beat=key,cue='pressure_hit/hit',q='开除',proof='我现在就开除你',strength=2,r='当场开除员工。')
    return dict(item,**changes)


def evidence(lines):
    cues=[]
    units=[]
    for i,row in enumerate(lines,1):
        start=25+(i-1)*100
        text=row['text']
        end=start+len(text)*3
        chars=[(char,start+j*3,90000+start+j*3) for j,char in enumerate(text)]
        cues.append(dict(line=i,text=text,source=CLIP,speech_start_frame=start,speech_end_frame=end,
                         source_seconds=[start/25,end/25],timed_characters=chars))
        units.extend((char,at/25,(at+2)/25) for char,at,_ in chars)
    rows=[dict(path=CLIP,units=units)]
    dialogue=[dict(path=CLIP,source_in_s=0,source_out_s=500,record_start_s=0)]
    return cues,rows,dialogue


class EpisodeSoundTests(unittest.TestCase):
    def setUp(self):
        self.ae=Mock()
        self.ae.active.return_value=True
        self.enterContext(patch.multiple('api_episode',active=self.ae.active,ask=self.ae.ask,
                                         set_sound_context=self.ae.set_sound_context))
        self.enterContext(patch('sound_spotting._sound_session',side_effect=AssertionError('unexpected window')))
        self.enterContext(patch('sound_spotting.model_can_use_gpu',side_effect=AssertionError('unexpected GPU')))
        self.palette=self.enterContext(patch('sfx_guide.model_palette',return_value=[]))
        self.enterContext(patch('score_evidence.picture_time',side_effect=lambda c,t:(90000+t,t/25)))
        def frame(job,block,t):
            return Image.new('RGB',(144,216),(t%256,215 if t>=100 else 10,20))
        self.enterContext(patch('sound_spotting._frame_image',side_effect=frame))
        self.job=dict(model_root='offline',model_profile=dict(provider='model_api',label='offline'),
                      sfx_candidates=[{}],episode='3')
        self.report={}

    def plan(self,lines,picture=(),**options):
        cues,rows,dialogue=evidence(lines)
        return ss.plan_editorial(self.job,ROOT,lines,options.pop('cues',cues),picture,2000,self.report,
                                 rows=rows,dialogue=dialogue,**options)

    def request(self):
        self.ae.ask.assert_called_once()
        job,work,name,content,schema=self.ae.ask.call_args.args
        self.assertEqual(name,'episode_sound')
        prompt=content if isinstance(content,str) else content[0]['text']
        self.assertNotIn('不得上传',prompt)
        self.assertNotIn('source_seconds',prompt)
        self.assertNotIn('char_frames',prompt)
        self.assertNotIn('L1S',json.dumps(schema))
        return json.loads(prompt.splitlines()[-1]),schema,content

    def test_entire_episode_once_and_only_measured_quotes_survive(self):
        lines=[line('我现在就开除你')]+[line('普通问候'+str(i)) for i in range(1,15)]
        lines[1]['action_before']=CLIP
        self.job.update(_sound_script={3:lines})
        self.ae.ask.return_value=dict(hits=[hit('L1S1'),hit('L2S1'),hit('L3S1',beat='missing')],links=[])
        events=self.plan(lines)
        data,schema,_=self.request()
        self.assertEqual(len(data['speech']),15)
        self.assertEqual(data['speech'][-1][3],'普通问候14')
        self.assertEqual([(e['quote'],e['frame']) for e in events],[('开除',37)])
        receipt=self.report['editorial_sound_spots']
        self.assertEqual(receipt['density_40s'][1]['speech_candidates'],5)
        self.assertEqual(receipt['density_40s'][0]['accepted'],1)
        self.assertTrue(self.report['warnings'])
        self.assertEqual(self.ae.set_sound_context.call_args.args[1]['events'],[[37,'pressure_hit','hit',2]])

    def test_cross_episode_link_needs_selected_contiguous_peer_and_unchanged_performance(self):
        lines=[line('这个名额我让给你')]
        self.job.update(_sound_script={1:[line('越过空缺的名额不发')],3:lines,
                                       4:[line('名额原来是他让出来的','新人')],5:[line('未授权不能发')]},
                        _script_scope=('1','3','4'))
        link=dict(id='L1S1',q='我让给你',ep=4,peer='他让出来的',feel='伏笔')
        self.ae.ask.return_value=dict(hits=[],links=[link])
        events=self.plan(lines)
        data,_,_=self.request()
        self.assertEqual(list(data['neighbors']),['4'])
        self.assertEqual(events[0]['script_link']['other_episode'],4)
        self.assertTrue(self.report['editorial_sound_spots']['script_story']['timed'])
        self.assertFalse(self.plan([line('这个名额我让给你','其他人')]))
        self.assertEqual(self.report['editorial_sound_spots']['script_story']['changed_links'],1)
        self.job.pop('_script_scope')
        self.assertFalse(self.plan(lines))

    def test_standalone_one_call_covers_many_picture_sheets_and_uses_timed_frames(self):
        self.job.update(_score_workspace=True)
        self.palette.return_value=[dict(id='ding_a',family='ding',label='提示',uses=['clue_ding'],avoid='',shape='短')]
        picture=[dict(path=CLIP,start_frame=0,end_frame=710,source_shot_frames=[100])]
        self.ae.ask.return_value=dict(views=[dict(id='F00100V',seen='举起发光的星体，镜头收近')],
            hits=[hit('F00100V',cue='clue_ding/ding',basis='held_up',q='星体',proof='右图举起发光的星体',
                      r='信物首次出现。',asset_id='ding_a'),hit('L1S',basis='spoken',asset_id='')])
        events=self.plan([line('我现在就开除你')],picture)
        data,schema,content=self.request()
        self.assertGreater(len(content),2)
        self.assertEqual(data['sound_assets'],self.palette.return_value)
        self.assertNotIn('ding_a',json.dumps(schema))
        self.assertEqual([(e['frame'],e['native_frame']) for e in events],[(37,90037),(100,90100)])
        self.assertEqual(picture[0]['score_observations'][100],'举起发光的星体，镜头收近')

    def test_automatic_scene_change_uses_both_frames_and_keeps_filenames_local(self):
        lines=[line('下午好'),dict(line('到了'),scene='户外街道')]
        cues,_,_=evidence(lines)
        cues[1]['source']=r'D:\素材\不得上传\隐私片名.mov'
        picture=[dict(path=CLIP,start_frame=0,end_frame=100),
                 dict(path=cues[1]['source'],start_frame=100,end_frame=200)]
        self.ae.ask.return_value=dict(hits=[hit('L2V1',cue='visual_transition/whoosh',q='',
            proof='左图办公室，右图户外街道',r='切到街道。')])
        events=self.plan(lines,picture,cues=cues)
        data,_,content=self.request()
        self.assertEqual(data['scene_changes'],{'L2V1':['办公室','户外街道']})
        self.assertNotIn('隐私片名',str(content))
        self.assertEqual([e['frame'] for e in events],[100])
        context=self.ae.set_sound_context.call_args.args[1]
        self.assertEqual(context['scene_cuts'],[100])
        self.assertNotIn('隐私片名',str(context))

    def test_music_only_passes_verified_scene_change_but_no_sounds(self):
        self.job.update(_score_workspace=True,sfx_candidates=[])
        picture=[dict(path=CLIP,start_frame=0,end_frame=150,source_shot_frames=[100])]
        views=[dict(id='F00050V',seen='室内办公桌'),dict(id='F00100V',seen='户外街道')]
        self.ae.ask.return_value=dict(views=views,hits=[
            hit('F00100V',cue='visual_transition/whoosh',basis='place_change',q='',
                proof='左图室内办公室，右图户外街道',r='切换到街道。')])
        self.assertEqual(self.plan([],picture),[])
        self.assertEqual(self.ae.set_sound_context.call_args.args[1]['scene_cuts'],[100])
        views.pop(0)
        self.assertEqual(self.plan([],picture),[])
        self.assertEqual(self.ae.set_sound_context.call_args.args[1]['scene_cuts'],[])

    def test_caption_is_not_a_timed_word_and_quiet_is_not_a_failure(self):
        self.job.update(_score_workspace=True)
        cues=[dict(text='我现在就开除你',evidence='caption_only',start_s=0,end_s=3)]
        self.assertEqual(self.plan([],cues=cues),[])
        self.ae.ask.assert_not_called()
        self.assertFalse(self.report['editorial_sound_spots']['model_used'])
        self.ae.ask.return_value=dict(hits=[])
        self.assertEqual(self.plan([line('早上好')]),[])
        self.ae.ask.assert_called_once()
        self.assertFalse(self.report.get('warnings'))

    def test_no_silent_retries_or_unknown_response_as_silence(self):
        for result,error in [(RuntimeError('refused'),RuntimeError),({},ValueError)]:
            self.ae.ask.reset_mock()
            self.ae.ask.side_effect=[result]
            with self.assertRaises(error):
                self.plan([line('我现在就开除你')])
            self.ae.ask.assert_called_once()
            self.ae.set_sound_context.assert_not_called()

    def test_local_model_does_not_enter_api_branch(self):
        self.job['model_profile']={'label':'Qwen4'}
        def reply(route,body):
            return dict(choices=[dict(message=dict(content='{"hits":[]}'))])
        with (patch('sound_spotting.model_can_use_gpu',return_value=False),
              patch('sound_spotting._sound_session',return_value=reply) as legacy):
            self.assertEqual(self.plan([line('普通问好')]),[])
            legacy.assert_called_once()
        self.ae.active.assert_not_called()
        self.ae.ask.assert_not_called()


class OfflineSessionTests(unittest.TestCase):
    def test_real_session_schema_and_grounding_without_credentials_or_transport(self):
        import api_episode as ae
        lines=[line('我现在就开除你'),line('开除'),line('现在开除你')]
        cues,rows,dialogue=evidence(lines)
        rows[0]['units']=[u for u in rows[0]['units'] if not 5<=u[1]<6]
        report={}
        job=ae.begin(dict(model_profile=dict(provider='model_api'),model_root='offline',
                          episode='3',sfx_candidates=[{}]),ROOT,report)
        ae.set_brief(job,dict(turns=[dict(line=1,word='开除')]))
        payloads=[]
        def send(route,payload):
            payloads.append(payload)
            response=dict(hits=[hit('L1S1'),hit('L2S1',proof='开除'),hit('L3S1',proof='马上开除你')])
            return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(response)))])
        with (patch('sfx_guide.model_palette',return_value=[]),
              patch('local_evidence.task_model',return_value=nullcontext(send)),
              patch('sound_spotting.task_model',side_effect=AssertionError('legacy request'))):
            events=ss.plan_editorial(job,ROOT,lines,cues,[],400,report,rows=rows,dialogue=dialogue)
        self.assertEqual([e['id'] for e in events],['L1S1'])
        self.assertEqual(len(payloads),1)
        self.assertNotIn('max_tokens',payloads[0])
        self.assertEqual(report['api_episode']['rounds']['episode_sound']['status'],'ok')
        self.assertEqual(len(report['editorial_sound_spots']['rejected']),2)
        self.assertEqual(job['_api_episode'].sound['events'],[[37,'pressure_hit','hit',2]])


if __name__=='__main__':
    unittest.main()
