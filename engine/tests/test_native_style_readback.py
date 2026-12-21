from copy import deepcopy
from pathlib import Path
from shutil import copyfile
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from native.templates import style_id, verify_style


PROFILES = Path(__file__).resolve().parents[1] / 'resolve_components/assets/subtitle_profiles'
DOMESTIC = PROFILES / 'domestic_native_v002.drt'
OVERSEAS = PROFILES / 'overseas_native_v002.drt'
DOMESTIC_STYLE = '401fda64649aeb422be6d451da183474fe41bf53d6edd8322c1fdbf336a6f9b6'
OVERSEAS_STYLE = 'e1dabceea8e21565e41c61cc8777e4f55ebef982170f9dc44b45dcfeb62893cd'


class NativeStyleReadbackTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        with ZipFile(DOMESTIC) as source:
            self.member = next(name for name in source.namelist() if name.startswith('SeqContainer/'))
            self.sequence = source.read(self.member)

    def fixture(self, sequence):
        path = self.work / 'fixture.drt'
        with ZipFile(path, 'w') as archive:
            archive.writestr(self.member, sequence)
        return path

    def test_bundled_templates_keep_exact_distinct_styles(self):
        self.assertEqual(style_id(DOMESTIC, template=True), DOMESTIC_STYLE)
        self.assertEqual(style_id(OVERSEAS, template=True), OVERSEAS_STYLE)

    def test_reads_populated_sequence_with_resolve_literal_tag_names(self):
        item = (b'<Items><Element><ListMgt::LmVersionTable DbId="test">'
                b'<ListMgt::LmVersion/><Resolve:UnboundName/>'
                b'</ListMgt::LmVersionTable></Element></Items>')
        variant = self.fixture(self.sequence.replace(b'<Items/>', item, 1))

        self.assertEqual(style_id(variant), DOMESTIC_STYLE)
        with self.assertRaisesRegex(ValueError, '应为空模板'):
            style_id(variant, template=True)

    def test_only_the_first_native_subtitle_entry_can_supply_style(self):
        sequence = ElementTree.fromstring(self.sequence)
        tracks = sequence.find('SubtitleTrackVec')
        first = tracks[0]
        tracks.append(deepcopy(first))
        first.remove(first.find('Sm2TiTrack'))
        variant = self.fixture(ElementTree.tostring(sequence))

        with self.assertRaisesRegex(ValueError, '第一条原生字幕轨'):
            style_id(variant)

    def test_wrong_first_track_type_is_rejected_even_with_matching_style(self):
        sequence = ElementTree.fromstring(self.sequence)
        sequence.find('./SubtitleTrackVec/Element/Sm2TiTrack/Type').text = '0'

        with self.assertRaisesRegex(ValueError, '第一条原生字幕轨'):
            style_id(self.fixture(ElementTree.tostring(sequence)))

    def test_malformed_subtitle_markup_is_rejected(self):
        variant = self.fixture(self.sequence.replace(b'</SubtitleTrackVec>', b'</VideoTrackVec>'))

        with self.assertRaisesRegex(ValueError, 'mismatched tag'):
            style_id(variant)

    def test_incomplete_qbytearray_is_rejected(self):
        sequence = ElementTree.fromstring(self.sequence)
        field = sequence.find('./SubtitleTrackVec/Element/Sm2TiTrack/FieldsBlob')
        blob = bytes.fromhex(field.text)
        key = 'EffectFiltersBA'.encode('utf-16-be')
        size_offset = blob.index(key) + len(key) + 5
        field.text = (blob[:size_offset] + struct.pack('>I', len(blob)+1) + blob[size_offset+4:]).hex()

        with self.assertRaisesRegex(ValueError, '样式数据不完整'):
            style_id(self.fixture(ElementTree.tostring(sequence)))

    def test_missing_style_data_is_rejected(self):
        sequence = ElementTree.fromstring(self.sequence)
        sequence.find('./SubtitleTrackVec/Element/Sm2TiTrack/FieldsBlob').text = None

        with self.assertRaisesRegex(ValueError, '缺少唯一可继承的原生字幕样式'):
            style_id(self.fixture(ElementTree.tostring(sequence)))

    def exported(self, source, result=True):
        def export(path, export_type, subtype):
            self.assertEqual((export_type, subtype), ('DRT', 'none'))
            copyfile(source, path)
            return result

        return SimpleNamespace(EXPORT_DRT='DRT', EXPORT_NONE='none'), SimpleNamespace(Export=export)

    def test_successful_verification_cleans_up_drt(self):
        app, timeline = self.exported(DOMESTIC)

        self.assertEqual(verify_style(app, timeline, DOMESTIC_STYLE, self.work), DOMESTIC_STYLE)
        self.assertEqual(list(self.work.glob('style_*')), [])

    def test_mismatching_style_retains_export(self):
        app, timeline = self.exported(OVERSEAS)

        with self.assertRaisesRegex(RuntimeError, '样式不同') as ctx:
            verify_style(app, timeline, DOMESTIC_STYLE, self.work)
        path, = self.work.glob('style_*/style.drt')
        self.assertIn(str(path), str(ctx.exception))
        self.assertEqual(path.read_bytes(), OVERSEAS.read_bytes())

    def test_unparseable_export_is_retained(self):
        source = self.fixture(b'<broken')
        app, timeline = self.exported(source)

        with self.assertRaisesRegex(ValueError, '读取字幕模板样式失败') as ctx:
            verify_style(app, timeline, DOMESTIC_STYLE, self.work)
        path, = self.work.glob('style_*/style.drt')
        self.assertIn(str(path), str(ctx.exception))
        self.assertEqual(path.read_bytes(), source.read_bytes())

    def test_partial_export_is_retained_when_resolve_reports_failure(self):
        source = self.fixture(b'<broken')
        app, timeline = self.exported(source, result=False)

        with self.assertRaisesRegex(RuntimeError, '无法从达芬奇读回') as ctx:
            verify_style(app, timeline, DOMESTIC_STYLE, self.work)
        path, = self.work.glob('style_*/style.drt')
        self.assertIn(str(path), str(ctx.exception))
        self.assertEqual(path.read_bytes(), source.read_bytes())


if __name__ == '__main__':
    unittest.main()
