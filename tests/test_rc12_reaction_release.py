"""Independent moments and quiet replies in the score workspace."""
import unittest
from music_arrangement import _sustained_alarm
from editorial_audio import _light_reply


class ReactionTests(unittest.TestCase):
    def setUp(self):
        self.offer=dict(kind='speech',effect='key_line',strength=1,frame=20,line=1,actor='甲',
                        family='hit',quote='让我照顾你',proof='让我照顾你')
        self.reply=dict(self.offer,frame=115,line=3,actor='乙',quote='不求你挣钱',proof='爸不求你挣钱')
        self.before=dict(start_frame=0,kind='light')
        self.win=dict(start_frame=420,end_frame=1170,kind='suspense',section_indexes=[0,1])
        first=dict(start_frame=420,end_frame=600,score=True,kind='suspense',decision_source='local_model',
                   intensity=1,music_treatment='carry',timing=dict(basis='edited_picture_cut',picture_record_frames=[420,500]),
                   evidence_type='V',evidence='女子神情警觉')
        self.sections=[first,dict(first,start_frame=600,end_frame=1170,intensity=3,music_treatment='enter',
                           evidence_type='D',evidence='白先生',timing=dict(basis='speech',picture_record_frames=[590,650]))]
        self.obs=[dict(frame=420,text='女子神情警觉'),dict(frame=612,text='女子捂嘴'),dict(frame=820,text='她惊恐后退')]

    def confirmed(self,protected=()):
        return _sustained_alarm(self.before,self.win,self.sections,self.obs,protected)

    def test_soft_answer(self):
        self.assertIs(_light_reply(self.reply,[self.offer]),self.offer)

    def test_new_decision_and_unrelated_lines_are_retained(self):
        self.assertIsNone(_light_reply(dict(self.reply,proof='爸不求你挣钱，明天我们搬走'),[self.offer]))
        self.assertIsNone(_light_reply(self.reply,[dict(self.offer,proof='我做完了')]))
        self.assertIsNone(_light_reply(dict(self.reply,actor='甲'),[self.offer]))
        self.assertIsNone(_light_reply(dict(self.reply,strength=2),[self.offer]))

    def test_verified_distress(self):
        self.assertTrue(self.confirmed())

    def test_action_protection_and_short_span(self):
        self.assertFalse(self.confirmed([(565,750)]))
        self.win['end_frame']=690
        self.assertFalse(self.confirmed())

    def test_uncertain_body_signal(self):
        self.obs[1]['text']='疑似捂嘴'
        self.assertFalse(self.confirmed())

    def test_missing_later_reaction(self):
        self.obs.pop()
        self.assertFalse(self.confirmed())

    def test_no_api_override_or_intensity_change(self):
        self.sections[0]['decision_source']='api_model'
        self.assertFalse(self.confirmed())
        self.sections[0]['decision_source']='local_model'
        self.sections[1]['intensity']=1
        self.assertFalse(self.confirmed())
