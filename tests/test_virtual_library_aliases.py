"""Exercise the v1 published view with synthetic files, no live user library."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / 'engine')]
from engine import library_selection, sound_library, virtual_library as lib


class VerifiedAliases(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.home / '素材'
        self.root.mkdir()
        with lib.store.writer(self.home) as db, db:
            db.execute('UPDATE settings SET enabled=1')

    def put(self, label, data=b'original', category='', *, canonical=None, role='sfx', online=True):
        root = self.root if online else self.home / '离线'
        path = root / label
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = sha256(data).hexdigest()
        with lib.store.writer(self.home) as db, db:
            db.execute("INSERT OR IGNORE INTO roots(path,role,online) VALUES (?,'auto',?)",
                       (str(root), int(online)))
            db.execute('INSERT INTO published VALUES (?,?,?,?,?,?,?,?)',
                       (str(path), str(root), lib.scan.file_stamp(path, root), digest,
                        canonical or digest, role, 'manual', category))
        return path

    def test_numbered_copy_cannot_hide_the_named_original_or_double_its_weight(self):
        self.put('A/001.wav')
        named = self.put('Z/反转重音.wav', category='重音')
        rows = library_selection.local_candidates(self.home, 'sfx')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['path'], str(named))
        self.assertEqual(sound_library.bind_palette(rows)['hit'], [named])

    def test_actual_container_hash_and_neutral_history_survive_a_rewrap(self):
        canonical = sha256(b'original').hexdigest()
        history = '历史分类提示：打击与重音'
        self.put('A/001.wav', category=history)
        chosen = self.put('Z/低频鼓.wav', b'other container', history, canonical=canonical)
        [row] = lib.get_candidates(self.home, 'sfx')
        self.assertEqual(row, dict(path=str(chosen), category=history+' 出场鼓',
                                  sha256=sha256(chosen.read_bytes()).hexdigest(),
                                  canonical_sha256=canonical))
        self.assertEqual(sound_library.bind_palette([row])['drum'], [chosen])

    def test_compatible_alias_supplies_narrow_action_but_never_a_private_name(self):
        keep = self.put('A/001.wav', category='门声')
        self.put('B/个人项目/敲门/002.wav', category='门声')
        [row] = lib.get_candidates(self.home, 'sfx')
        self.assertEqual((row['path'], row['category']), (str(keep), '门声 敲门'))
        self.put('C/关门/003.wav', category='门声')
        [row] = lib.get_candidates(self.home, 'sfx')
        self.assertEqual(row['category'], '门声')

    def test_history_alone_is_weak_until_a_specific_local_name_exists(self):
        history = '历史分类提示：打击与重音'
        self.put('A/001.wav', category=history)
        [before] = lib.get_candidates(self.home, 'sfx')
        self.assertFalse(any(sound_library.bind_palette([before]).values()))
        chosen = self.put('B/重击_012.wav', category=history)
        [after] = lib.get_candidates(self.home, 'sfx')
        self.assertEqual(after['category'], history+' 重音')
        self.assertEqual(sound_library.bind_palette([after])['hit'], [chosen])

    def test_stale_missing_and_offline_aliases_cannot_supply_hints(self):
        keep = self.put('A/001.wav')
        self.put('B/反转重音.wav', category='重音').write_bytes(b'changed after scan')
        self.put('C/反转重音.wav', category='重音').unlink()
        self.put('D/反转重音.wav', category='重音', online=False)
        [row] = lib.get_candidates(self.home, 'sfx')
        self.assertEqual((row['path'], row['category']), (str(keep), ''))

    def test_matching_names_do_not_merge_distinct_recordings(self):
        a = self.put('A/001.wav', b'first', '重音')
        b = self.put('B/001.wav', b'other', '转场')
        rows = library_selection.local_candidates(self.home, 'sfx')
        self.assertEqual({r['path']:r['category'] for r in rows}, {str(a):'重音', str(b):'转场'})

    def test_only_exact_music_folders_fill_blanks_and_never_override_history(self):
        self.put('A/001.wav', role='music')
        a = self.put('Z/01_亲情/001.wav', role='music')
        b = self.put('项目_悬疑/悲伤.wav', b'title', role='music')
        history = '历史分类提示：温情·浪漫'
        c = self.put('悬疑/001.wav', b'ref', history, role='music')
        rows = lib.get_candidates(self.home, 'music')
        self.assertEqual({r['path']:r['category'] for r in rows},
                         {str(a):'亲情', str(b):'', str(c):history})
        with lib.store.reader(self.home) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM published WHERE category=''").fetchone()[0], 3)


if __name__ == '__main__':
    unittest.main()
