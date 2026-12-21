import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engine'))
from run_job import configure_libraries


class MarkdownSoundLibraryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def add_file(self, relative, content=''):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def test_total_library_entry_points_select_the_role_and_keep_tags(self):
        score = self.add_file('01_音乐/紧张/弦乐.mp4')
        hit = self.add_file('02_音效/鼓－霸气.wav')
        voice = self.add_file('03_配音音色/旁白.mp3')
        hidden = self.add_file('01_音乐/旧文件.mp3')
        self.add_file('音乐/默认曲.mp3')
        readme = self.add_file('README.md', '- `data/audio_index.sqlite`')
        agents = self.add_file('AGENTS.md', '[分类总览](data/catalog_summary.md)')
        summary = self.add_file('data/catalog_summary.md', '# 分类与统计')
        database = summary.with_name('audio_index.sqlite')
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute('CREATE TABLE assets (rel_path TEXT, kind TEXT, playable INT, available INT, '
                               'category TEXT, subcategory TEXT, moods TEXT, styles TEXT, sfx_types TEXT)')
            connection.executemany('INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', [
                (str(score.relative_to(self.root)), 'bgm', 1, 1, '紧张', '', '对抗', '管弦', ''),
                (str(hit.relative_to(self.root)), 'sfx', 1, 1, '打击', '', '', '', '出场重音'),
                (str(voice.relative_to(self.root)), 'voice', 1, 1, '', '', '', '', ''),
                (str(hidden.relative_to(self.root)), 'bgm', 1, 0, '', '', '', '', ''),
                ('缺失.wav', 'bgm', 1, 1, '', '', '', '', ''),
            ])
        original = database.read_bytes()
        for document in (readme, agents, summary):
            with self.subTest(document=document.name):
                job = dict(sound_root=str(self.root), music_file=str(document), sfx_file=str(document))
                configure_libraries(job)
                self.assertNotIn('music_file', job)
                self.assertNotIn('sfx_file', job)
                self.assertEqual([dict(path=str(score), category='紧张 对抗 管弦')], job['music_candidates'])
                self.assertEqual([dict(path=str(hit), category='打击 出场重音')], job['sfx_candidates'])
        self.assertEqual(original, database.read_bytes())

    def test_markdown_links_resolve_local_paths_and_keep_single_audio_selection(self):
        score = self.add_file('弦乐.mp3')
        hit = self.add_file('效果/提示音 (1).wav')
        water = self.add_file('效果/水滴.flac')
        self.add_file('效果/用法示例.mp3')
        document = self.add_file('效果/自选.MD', '\n'.join([
            '[伏笔叮](<提示音%20(1).wav>)',
            '[重复项](./提示音 (1).wav "提示音")',
            '- `水滴.flac`',
            '[缺失](缺失.mp3)',
            '[网址](https://example.test/音效.mp3)',
            '```md', '[示例](用法示例.mp3)', '```',
        ]))
        job = dict(sound_root=str(self.root), music_file=str(score), sfx_file=str(document))
        configure_libraries(job)
        self.assertEqual(str(score), job['music_file'])
        self.assertEqual([dict(path=str(hit), category='效果 伏笔叮'), dict(path=str(water), category='效果')],
                         job['sfx_candidates'])

    def test_missing_database_is_an_input_error(self):
        document = self.add_file('README.md', '- `data/audio_index.sqlite`')
        job = dict(sound_root=str(self.root), music_file=str(document))
        with self.assertRaisesRegex(ValueError, 'audio_index.sqlite'):
            configure_libraries(job)
        self.assertFalse((self.root/'data/audio_index.sqlite').exists())

    def test_blank_sfx_resolves_canonical_assets_from_the_default_index(self):
        from sfx_guide import VARIANTS, model_palette

        wanted = {'hit_dreamy3', 'whoosh_regular', 'ding_dream', 'drum_arrival'}
        variants = []
        rows = []
        for variant in VARIANTS:
            if variant['id'] not in wanted:
                continue
            file = self.add_file('总库/02_音效/'+variant['label'], variant['id'])
            digest = sha256(file.read_bytes()).hexdigest()
            variants.append(dict(variant, sha256=digest))
            rows.append((str(file.relative_to(self.root/'总库')), file.name, digest, variant['family']))
        database = self.root/'总库/data/audio_index.sqlite'
        database.parent.mkdir()
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute('CREATE TABLE assets (rel_path TEXT, filename TEXT, sha256 TEXT, category TEXT, '
                               'kind TEXT, playable INT, available INT, subcategory TEXT, sfx_types TEXT)')
            connection.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, 'sfx', 1, 1, '', '')", rows)
        song = self.add_file('便携/sounds/音乐/默认曲.mp3')
        job = dict(sound_root=str(song.parents[1]))
        with patch('sound_library.DEFAULT_SFX_CATALOG', database), patch('sfx_guide.VARIANTS', variants):
            configure_libraries(job)
            palette = model_palette(job)
        self.assertEqual(str(database), job['_sfx_index'])
        self.assertEqual([str(song)], [row['path'] for row in job['music_candidates']])
        self.assertEqual(wanted, {entry['id'] for entry in palette})
        self.assertIn('clue_ding', next(entry['uses'] for entry in palette if entry['id'] == 'ding_dream'))

    def test_explicit_sources_do_not_probe_the_default_sfx_library(self):
        hit = self.add_file('自选/撞击.wav')
        document = self.add_file('自选.md', '[撞击](自选/撞击.wav)')
        for selection in (hit, hit.parent, document):
            with self.subTest(selection=selection), patch('sound_library.default_sfx_candidates',
                                                          side_effect=AssertionError('查找了默认总库')):
                job = dict(sound_root=str(self.root), sfx_file=str(selection))
                configure_libraries(job, include_music=False)
                chosen = [job['sfx_file']] if job.get('sfx_file') else [row['path'] for row in job['sfx_candidates']]
                self.assertEqual([str(hit)], chosen)

    def test_missing_or_invalid_default_index_uses_bundled_effects(self):
        bundled = self.add_file('音效/悬疑/低频鼓.mp3')
        invalid = self.add_file('旧总库/data/audio_index.sqlite', 'invalid SQLite')
        for database in (self.root/'没有总库/data/audio_index.sqlite', invalid):
            with self.subTest(database=database), patch('sound_library.DEFAULT_SFX_CATALOG', database):
                job = dict(sound_root=str(self.root), _sfx_index='stale')
                configure_libraries(job, include_music=False)
                self.assertEqual([str(bundled)], [row['path'] for row in job['sfx_candidates']])
                self.assertNotIn('_sfx_index', job)
