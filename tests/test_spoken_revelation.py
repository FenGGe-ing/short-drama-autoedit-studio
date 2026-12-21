"""Only turn an already proposed, verbatim and timed disclosure into a shock hit."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from sound_spotting import _accept, _distinct_events


class SpokenRevelation(unittest.TestCase):
    def fixture(self,quote='六十万元',heard='本次亏损六十万元'):
        mark=dict(kind='speech',line=1,frame=50,end=120,source='clip',source_seconds=[0.,2.8],
                  words=quote,heard=heard,speaker='甲',actions='',scene='办公室',
                  char_frames=[(c,54+i*4) for i,c in enumerate(quote)])
        hit=dict(id='L1S1',beat='L1S1',fx='pressure_hit',family='hit',q=quote,proof=f'第一次公开“{quote}”',
                 r='当事人第一次知道结果',strength=2,asset_id='hit_essential')
        return mark,hit

    def accept(self,mark,hit):
        return _accept({'L1S1':mark},[hit],{},(),[],[dict(id='hit_essential',family='hit')])

    def test_fact_is_timed_to_verbatim_speech_once_and_preserves_model_provenance(self):
        for quote,heard in [('六十万元','本次亏损六十万元'),('亲生','你根本不是我亲生的')]:
            mark,hit=self.fixture(quote,heard)
            event,=self.accept(mark,hit)
            self.assertEqual((event['frame'],event['effect'],event['model_effect']),(54,'shock_line','pressure_hit'))
            self.assertEqual(event['asset_id'],'hit_essential')
            self.assertEqual(len(_distinct_events([event,dict(event)])),1)
            self.assertEqual(hit['fx'],'pressure_hit')

    def test_no_ordinary_prices_speculation_repeats_or_unmeasured_quotes(self):
        mark,hit=self.fixture()
        self.assertFalse(_accept({'L1S1':mark},[],{},()))
        for heard in ('报价六十万元','如果亏损六十万元','消费六十万元重复六十万元','如果你不交出来就亏损六十万元'):
            self.assertFalse(self.accept(dict(mark,heard=heard),hit))
        for proof in ('六十万元','六十万元再次公开','第一次公开一百万元','不是第一次公开六十万元'):
            self.assertFalse(self.accept(mark,dict(hit,proof=proof)))
        for frames in ([],[('六十万元',55)],[('六',55),('十',54),('万',60),('元',65)],
                       [('陆',55),('十',56),('万',60),('元',65)]):
            self.assertFalse(self.accept(dict(mark,char_frames=frames),hit))
        self.assertFalse(self.accept(mark,dict(hit,family='drum')))
        self.assertFalse(self.accept(*self.fixture('五十元','今天消费五十元')))

    def test_real_order_keeps_pressure_and_no_new_semantic_label(self):
        row,=self.accept(*self.fixture('开除','现在开除你'))
        self.assertEqual(row['effect'],'pressure_hit')
        self.assertNotIn('model_effect',row)


if __name__=='__main__':
    unittest.main()
