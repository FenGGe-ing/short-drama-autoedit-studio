"""Music follows story time, not file count or shot count."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from music_arrangement import continuous_windows, observed_picture
from music_sections import observe_timeline_scenes


def section(a,b,kind,number,scene='车站',power=1,**extra):
    return dict(start_frame=a,end_frame=b,scene=scene,score=power>0,kind=kind,score_kind=kind,
                intensity=power,trigger_line=number,reason='情境',carry=False,**extra)


def beat(n,a,b,scene='车站',action='',text=''):
    return dict(line=n,record_start_s=a/25,record_end_s=b/25,scene=scene,action_before=action,text=text)


def picture(a,b,*cuts):
    return dict(start_frame=a,end_frame=b,source_shot_frames=cuts,score_picture={'first':a})


def plan(parts,beats=(),images=(),markers=()):
    windows=continuous_windows(parts,[],32,markers,story_beats=beats,picture=images)
    assert windows[0]['start_frame']==0
    assert windows[-1]['end_frame']==parts[-1]['end_frame']+32
    assert all(a['end_frame']==b['start_frame'] for a,b in zip(windows,windows[1:]))
    return [(w['start_frame'],w['kind']) for w in windows]


class MusicSceneTurns(unittest.TestCase):
    def test_same_mood_four_locations_are_not_one_bed(self):
        parts=[section(n*400,n*400+400,'warmth',n+1,scene)
               for n,scene in enumerate(('厨房','车上','诊所','家里'))]
        self.assertEqual(plan(parts),[(0,'warmth'),(400,'warmth'),(800,'warmth'),(1200,'warmth')])

    def test_delayed_memory_and_return_use_the_new_picture(self):
        parts=[section(0,260,'argument',1,'屋里',3),section(260,480,'argument',2,'回忆',3),
               section(480,1000,'light',3,'回忆'),section(1000,1080,'neutral',4,'屋里',0),
               section(1080,1520,'argument',4,'屋里',3)]
        lines=[beat(1,40,240,'屋里'),beat(2,260,354,'回忆'),beat(3,480,600,'回忆','回忆。学生在跑道上接棒。'),
               beat(4,1080,1340,'屋里','回到现实，众人听着。')]
        pics=[picture(0,380,246),picture(380,1000),picture(1000,1520)]
        self.assertEqual(plan(parts,lines,pics,[dict(frame=260)]),[(0,'argument'),(380,'light'),(1000,'argument')])

    def test_long_same_location_turns_survive_the_strongest_beat(self):
        kinds=['argument','light','suspense','reveal','danger','melancholy']
        parts=[section(n*360,n*360+360,k,n+1,power=3 if k=='argument' else 1)
               for n,k in enumerate(kinds)]
        self.assertEqual(plan(parts,markers=[dict(frame=0)]),[(n*360,k) for n,k in enumerate(kinds)])

    def test_do_not_score_reverse_shots_or_a_passing_question_as_a_new_scene(self):
        parts=[section(0,430,'warmth',1),section(430,500,'suspense',2),section(500,890,'warmth',3)]
        beats=[beat(1,10,398),beat(2,430,456,text='回忆起来了吗？'),beat(3,510,640)]
        self.assertEqual(plan(parts,beats,[picture(0,405),picture(405,890,450,510)]),[(0,'warmth')])

    def test_visible_arrival_is_after_the_intervening_exchange(self):
        parts=[section(0,400,'light',1),section(400,1160,'suspense',2)]
        beats=[beat(1,30,385),beat(2,400,480,action='她给孩子倒水。院门突然打开。'),
               beat(3,490,515,text='谢谢'),beat(4,620,661,text='谁来了？')]
        self.assertEqual(plan(parts,beats,[picture(0,1160,335,453,555,605)]),
                         [(0,'light'),(555,'suspense')])

    def test_music_only_uses_verified_places_and_ignores_unknown_ids(self):
        images=[picture(0,330),picture(330,600),picture(600,980)]
        @contextmanager
        def model(*args):
            def request(route,payload):
                ids=payload['response_format']['json_schema']['schema']['properties']['changes']['items']['properties']['id']['enum']
                rows=[dict(id=ids[0],before='码头边的货船',after='有病床的病房'),
                      dict(id=ids[1],before='病房病人特写',after='病房门边家属背影'),
                      dict(id='F000421',before='教室',after='操场')]
                return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(dict(changes=rows))))])
            yield request
        def capture(job,pairs):
            for p in pairs.values():
                p.update(comparison=True,visual_change=dict(mean=54,area=.4))
            return 'sheet',set(pairs)
        job=dict(model_profile=dict(label='offline'),model_root='root')
        report={}
        with patch('sound_spotting._pictures',side_effect=capture),patch('music_sections.task_model',side_effect=model):
            observe_timeline_scenes(job,'.',images,report)
        self.assertEqual([x['frame'] for x in report['music_scene_cuts']],[330])
        self.assertEqual(plan([section(0,980,'suspense',1,scene='')],images=images),
                         [(0,'suspense'),(330,'suspense')])

    def test_motion_cut_is_not_a_place_change(self):
        clips=[dict(path='story',record_start_s=a/25,record_length_frames=300,source_fps=25,
                    source_in_s=a/25,source_out_s=(a+300)/25) for a in (0,300,600)]
        marks=[dict(effect='visual_transition',frame=f,evidence=ev)
               for f,ev in [(300,'motion_cut'),(600,'time_change')]]
        shots=observed_picture(clips,dict(editorial_sound_spots=dict(events=marks)))
        self.assertEqual([p['start_frame'] for p in shots if p.get('scene_change')],[600])

    def test_picture_rejection_cancels_legacy_vote_but_effect_spacing_does_not(self):
        clips=[dict(path='movie',record_start_s=a/25,record_length_frames=300,source_fps=25,
                    source_in_s=a/25,source_out_s=(a+300)/25) for a in (0,300,600)]
        votes=dict(verified_scene_cuts=[300,600],rejected=[
            dict(fx='visual_transition',frame=300,reason='前后实帧没有共同证实地点或时间变化'),
            dict(fx='visual_transition',frame=600,reason='与上个音效过近')])
        parts=[section(0,900,'warmth',1)]
        for spots in (votes,dict(votes,rejected_scene_cuts=[300],rejected=[])):
            shots=observed_picture(clips,dict(editorial_sound_spots=spots))
            self.assertEqual(plan(parts,images=shots),[(0,'warmth'),(600,'warmth')])

    def test_verified_change_inside_one_file_survives(self):
        clip=dict(path='movie',record_start_s=0,record_length_frames=900,source_fps=25,
                  source_in_s=4,source_out_s=40)
        evidence={'movie':dict(cuts=[dict(frame=i,confidence=.9) for i in (400,700)])}
        spots=dict(verified_scene_cuts=[600],rejected_scene_cuts=[300])
        shots=observed_picture([clip],dict(picture_source_evidence=evidence,editorial_sound_spots=spots))
        self.assertEqual(plan([section(0,900,'suspense',1)],images=shots),[(0,'suspense'),(600,'suspense')])

    def test_intensity_swell_preserves_shape_without_cutting_music(self):
        parts=[section(0,400,'suspense',1),section(400,800,'suspense',2,power=3)]
        [cue]=continuous_windows(parts,[],0)
        self.assertEqual(cue['arc'],'build')
        self.assertEqual([s['intensity'] for s in cue['section_shape']],[1,3])

    def test_long_close_up_and_reply_can_belong_to_one_incident(self):
        parts=[section(0,500,'light',1),
               section(500,825,'suspense',2,power=3,evidence_type='V'),
               section(825,950,'reveal',3,power=3,timing=dict(basis='speech'),evidence='啊'),
               section(950,1400,'light',4)]
        self.assertEqual(plan(parts),[(0,'light')])

    def test_disclosure_starts_new_cue_and_its_reaction_stays_with_it(self):
        parts=[section(0,500,'suspense',1),
               section(500,650,'reveal',2,timing=dict(basis='speech'),evidence='仓库里没有货'),
               section(650,780,'reveal',3,power=3,evidence_type='V'),
               section(780,940,'suspense',4,evidence_type='V')]
        self.assertEqual(plan(parts),[(0,'suspense'),(500,'reveal')])

    def test_carry_advice_yields_to_real_danger(self):
        advice=dict(decision_source='local_model',music_treatment='carry')
        parts=[section(0,450,'warmth',1),section(450,900,'suspense',2,power=3,**advice),
               section(900,1060,'danger',3,phase='present_risk',**advice)]
        decisions=[]
        windows=continuous_windows(parts,[],0,decisions=decisions)
        self.assertEqual([w['start_frame'] for w in windows],[0,900])
        self.assertEqual([d['frame'] for d in decisions],[450])


if __name__=='__main__':
    unittest.main()
