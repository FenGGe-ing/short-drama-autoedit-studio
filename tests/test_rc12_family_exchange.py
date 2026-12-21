"""Follow-up evidence for a brief greeting, independent of the release examples."""
import unittest
from music_arrangement import _family_exchange


class FamilyExchangeTests(unittest.TestCase):
    def setUp(self):
        self.before = dict(start_frame=10,kind='argument')
        self.window = dict(start_frame=400,end_frame=1150,section_indexes=[0,1],kind='warmth')
        def speech(start,stop,dialogue,shot):
            return dict(kind='warmth',start_frame=start,end_frame=stop,evidence=dialogue,score=True,
                        intensity=1,decision_source='local_model',music_treatment='enter',evidence_type='D',
                        timing=dict(basis='speech',picture_record_frames=shot))
        self.sections = [speech(400,570,'爷爷！',[397,438]),speech(570,1150,'你最近身体还好吧',[525,660])]
        self.views = [dict(frame=400,text='女生走进厨房'),dict(frame=570,text='老人搂住女生'),
                      dict(frame=620,text='女孩抬起头微笑')]
        self.protected = []

    def accepted(self):
        return _family_exchange(self.before,self.window,self.sections,self.views,self.protected)

    def test_greeting_followed_by_relief(self):
        self.assertTrue(self.accepted())

    def test_hold_one_quick_reply(self):
        self.window['end_frame']=730
        self.assertFalse(self.accepted())

    def test_other_short_replies(self):
        for s in ('嗯','行','妈说','我爸','快跑'):
            with self.subTest(text=s):
                self.sections[0]['evidence']=s
                self.assertFalse(self.accepted())

    def test_greeting_alone_does_not_break_the_cue(self):
        self.window['section_indexes']=[0]
        self.assertFalse(self.accepted())

    def test_same_picture_or_unconfirmed_view(self):
        self.sections[1]['timing']['picture_record_frames']=[397,580]
        self.assertFalse(self.accepted())
        self.sections[1]['timing']['picture_record_frames']=[525,660]
        self.views.pop()
        self.assertFalse(self.accepted())

    def test_negative_or_hostile_evidence(self):
        for t in ('女生没有微笑','女生似乎微笑','对方冷笑','男子持刀微笑'):
            with self.subTest(t=t):
                self.views[-1]['text']=t
                self.assertFalse(self.accepted())

    def test_no_foreign_policy_or_carry_override(self):
        for update in (dict(decision_source='api_model'),dict(music_treatment='carry'),dict(score=False),
                       dict(evidence_type='V'),dict(intensity=3),dict(scene_change=True),dict(kind='light')):
            with self.subTest(change=update):
                old=self.sections[1]
                self.sections[1]=dict(old,**update)
                self.assertFalse(self.accepted())
                self.sections[1]=old

    def test_preserves_protected_actions(self):
        self.protected=[(995,1195)]
        self.assertFalse(self.accepted())

    def test_uncertain_care_is_not_an_observed_exchange(self):
        self.views[1]['text']='老人似乎想要拥抱女生'
        self.assertFalse(self.accepted())

    def test_same_family_of_moods_already_playing(self):
        self.before['kind']='light'
        self.assertFalse(self.accepted())
