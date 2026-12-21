from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from picture_fixes import revise


class PictureFixTests(unittest.TestCase):
    def test_split_mixed_rate_source_without_drifting_record_clock(self):
        root=Path.cwd().resolve()
        original=str(root/'takes'/'one.mp4')
        replacement=str(root/'takes'/'two.mp4')
        rows=[dict(path=path,fps=Fraction(30),n=720) for path in (original,replacement)]
        cut=dict(path=original,source_in_s=0,source_out_s=24,record_start_s=63.84,
                 record_length_frames=600,why='同期画面',has_audio=True)
        fix=dict(reason='回忆画面',source=dict(path='takes/two.mp4',in_frame=0),
                 **{'from':dict(path='takes/one.mp4',in_frame=344,out_frame=378)})
        report={}
        result=revise([cut],rows,[fix],root,report)
        self.assertEqual([286,29,285],[item['record_length_frames'] for item in result])
        self.assertEqual([1596,1882,1911],[round(item['record_start_s']*25) for item in result])
        self.assertEqual([0,35],report['picture_fixes'][0]['replacement_frames'])
        self.assertFalse(result[1]['has_audio'])
        self.assertEqual(600,cut['record_length_frames'])


if __name__=='__main__':
    unittest.main()
