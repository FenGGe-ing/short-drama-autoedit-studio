"""Synthetic contrasts for the optional closing dispatch rule. No model or host."""
import unittest
from tests.test_rc11_bgm_phrasing import arr, part, play, shots


def scene(line='码头突发火情，请救援队火速出发', end=1190):
    def view(a,b,text,shot,enter=False):
        return part(a,b,'suspense',2,evidence_type='V',evidence=text,
                    timing=dict(basis='edited_picture_cut' if a==shot[0] else 'edited_picture',
                                picture_record_frames=shot),music_treatment='enter' if enter else 'carry')
    rows=[part(0,410,'suspense',2,evidence='空地上只剩下一辆车'),
          part(410,920,'action',4,evidence='拦住追来的人',music_treatment='enter',carry=False),
          part(920,1000,'neutral',1,evidence='队员坐回椅子'),
          part(1000,1082,'suspense',2,evidence=line,music_treatment='enter',trigger_line=4,
               carry=False,timing=dict(basis='speech',picture_record_frames=[920,1030])),
          view(1082,1120,'队长惊讶地转过身',[1082,1120]),
          view(1120,1136,'队员冲出车库',[1120,end],True),
          view(1136,end,'一辆消防车驶离',[1120,end])]
    views=[dict(frame=at,text=words,comparison=True,visual_change=dict(mean=38,area=.35))
           for at,words in [(1030,'值班员握着电话说话'),(1082,'队长惊讶地转过身'),
                            (1120,'队员冲出车库'),(1136,'一辆消防车驶离')]]
    return rows,shots(0,410,920,1030,1082,1120,end),views


def entered(rows,pic,views,protected=()):
    w=arr.continuous_windows(rows,[],0,picture=arr.observed_picture(pic,{}),observations=views,
                             protected=protected)
    return [q['start_frame'] for q in w if q.get('turn_support',{}).get('departure_frame')]


class ClosingDispatch(unittest.TestCase):
    def test_distinct_crossfade_after_dispatch_both_entries(self):
        for page in (False,True):
            with self.subTest(standalone=page):
                rows,pic,views=scene()
                if not page:
                    for row in rows: row['decision_source']='api_model'
                m,audio=play(rows,page=page,picture=pic,observations=views)
                self.assertEqual([q['frame'] for q in m['song_changes']],[410,1000])
                self.assertEqual([q['score_kind'] for q in m['cues']],['suspense','action','suspense'])
                self.assertFalse(m['narrative_analysis']['music_windows'][-1]['hard_boundary'])
                self.assertEqual(m['narrative_analysis']['music_windows'][-1]['turn_support']['departure_frame'],1120)
                self.assertEqual(m['coverage']['uncovered_frames'],0)
                self.assertTrue(all(q['kind']=='crossfade' for q in m['transitions']))
                self.assertEqual(len({q['library_source'] for q in audio}),3)

    def test_dispatch_with_alternate_wording_and_out_of_order_views(self):
        for line in ('桥下出现未知险情，巡逻队赶紧过去','北站发出求救信息，立即支援',
                     '小队失联，马上出动','沿岸检测到异常信号，请巡逻艇迅速前往'):
            with self.subTest(line=line):
                rows,pic,views=scene(line)
                self.assertEqual(entered(rows,pic,views[::-1]),[1000])

    def test_non_dispatch_speech(self):
        for line in ('你好，例会改在楼下，麻烦马上过去','贵宾出现了，司机立即过去接人',
                     '码头发生火灾，已经有人在处理','如果仓库发生爆炸，你们立刻出动',
                     '没有发生事故，你们马上过去','救援演练开始，发出警报，全队马上出发',
                     '警报已经解除，立即出发','紧急消息是误报，取消警报，立即撤离',
                     '昨天发出警报，队员立即出动','发出警报了，我们需要立即出动吗？',
                     '码头突发火情，不必立即出发','准备开会，请马上过去','北站没发生火灾，巡逻队马上过去',
                     '警报是假设情境，巡逻队立即出发','上次大桥出现险情，救援组立刻出发'):
            with self.subTest(line=line):
                rows,pic,views=scene(line)
                rows[3]['reason']='事故警报，马上支援'
                self.assertEqual(entered(rows,pic,views),[])

    def test_visual_false_positives_and_safety(self):
        for case in ('no call','no movement','one frame','same frame','repeated','ambiguous','future',
                     'negated','wrong time','wrong shot','no actual cut','no speech','no intent','caption',
                     'no entry','fallback','unresolved','early','short','protect','no second shot','not ending',
                     'idle phone','static','weak delta','different movement','quiet prior','observation missing','contradiction'):
            with self.subTest(case=case):
                rows,pic,views=scene(end=1144 if case=='short' else 1190)
                protected=[]
                if case=='no call': views[0]['text']='值班员发呆'
                if case=='idle phone': views[0]['text']='桌面放着电话'
                if case=='static': views[2]['visual_change']['mean']=2
                if case=='weak delta': views[3]['visual_change']['area']=.01
                if case=='different movement': rows[5]['evidence']='车库门口有人站立'
                if case=='contradiction': rows[5]['evidence']='车库中队员并未冲出'
                if case=='quiet prior': rows[1]['intensity']=2
                if case=='observation missing': views=[]
                if case=='no movement': views[2]['text']='队员点头'
                if case=='one frame': views.pop()
                if case=='same frame': views[3]['frame']=1120
                if case=='repeated': views[-1]['text']=views[-2]['text']
                if case=='ambiguous': views[2]['text']='似乎有人冲出车库'
                if case=='future': views[2]['text']='队员准备冲出车库'
                if case=='negated': views[2]['text']='队员并未冲出车库'
                if case=='wrong time': views[0]['frame']=990
                if case=='wrong shot': rows[5]['timing']['picture_record_frames']=[1100,1190]
                if case=='no actual cut': pic=shots(0,410,920,1030,1082,1190)
                if case=='no speech': rows[3]['evidence_type']='V'
                if case=='no intent': rows[3]['music_treatment']='carry'
                if case=='caption': rows[3]['timing']['basis']='caption_context'
                if case=='no entry': rows[5]['music_treatment']='carry'
                if case=='fallback': rows[3]['decision_source']='fallback'
                if case=='unresolved': rows[2].update(kind='action',score_kind='action',intensity=4)
                if case=='early': rows[1]['start_frame']=rows[0]['end_frame']=800
                if case=='protect': protected=[(1152,1160)]
                if case=='no second shot': rows[4]['timing'].pop('picture_record_frames')
                if case=='not ending': rows.append(part(1190,1410,'action',4))
                self.assertEqual(entered(rows,pic,views,protected),[])

    def test_unusable_candidates_not_forced(self):
        rows,pic,views=scene()
        m,audio=play(rows,page=True,picture=pic,observations=views,songs=('a','b','c'),voices=('c',))
        self.assertNotIn('c.wav',[q['library_source'] for q in audio])
        self.assertLessEqual(m['song_count'],2)

    def test_neutral_conversation_keeps_action_to_the_end(self):
        for line in ('同事已经到会议室了，你们马上过去','警报已经解除，大家立即出发'):
            rows,pic,views=scene(line)
            m,_=play(rows,page=True,picture=pic,observations=views)
            self.assertEqual([q['frame'] for q in m['song_changes']],[410])
            self.assertEqual(m['cues'][-1]['score_kind'],'action')

    def test_strong_disclosure_keeps_its_existing_boundary(self):
        rows,pic,views=scene()
        for part in rows[3:]:
            part.update(kind='reveal',score_kind='reveal',intensity=3)
        m,_=play(rows,page=True,picture=pic,observations=views)
        self.assertEqual([q['frame'] for q in m['song_changes']],[410,1000])
        w=m['narrative_analysis']['music_windows'][-1]
        self.assertTrue(w['hard_boundary'])
        self.assertNotIn('departure_frame',w.get('turn_support',{}))
