"""Bounded catalog-use discovery must remain a hint, never a recording proof."""
from contextlib import closing
import gzip
import importlib.util
import json
from pathlib import Path
import os
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import sound_library as lib
spec=importlib.util.spec_from_file_location('build_sfx_usage_reference',ROOT/'benchmarks'/'build_sfx_usage_reference.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)


class CatalogExpansion(unittest.TestCase):
    def setUp(self):
        self.temp=self.enterContext(TemporaryDirectory(dir=os.environ.get('PALETTE_TEST_TMP')))
        self.root=Path(self.temp);(self.root/'data').mkdir()
        self.db=self.root/'data'/'audio_index.sqlite'
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('CREATE TABLE assets(filename,rel_path,kind,available,playable,category,subcategory,sfx_types,sha256,duration_sec)')

    def asset(self,name,category,subcategory,uses,*,sha=None,duration=1.0,available=1,playable=1):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'synthetic')
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('INSERT INTO assets VALUES(?,?,?,?,?,?,?,?,?,?)',
                (path.name,name,'sfx',available,playable,category,subcategory,uses,sha,duration))
        return path

    def test_specific_catalog_uses_expand_even_when_fixed_file_exists(self):
        fixed=self.asset('Trailer Hit 06.wav','','','',sha='0'*64)
        hit=self.asset('a/001.wav','打击与重音','重低频与冲击','重音打击',sha='1'*64)
        sweep=self.asset('b/002.wav','转场与动势','挥动与掠过','转场',sha='2'*64)
        combo=self.asset('c/003.wav','转场与动势','挥动与掠过','转场 重音打击',sha='3'*64)
        self.asset('d/爆炸.wav','打击与重音','重低频与冲击','重音打击',sha='4'*64)
        self.asset('e/剑声.wav','打击与重音','重低频与冲击','重音打击 打戏武器',sha='5'*64)
        self.asset('f/004.wav','实物与日常拟音','其他','重音打击',sha='6'*64)
        self.asset('g/005.wav','打击与重音','重低频与冲击','重音打击',sha='7'*64,duration=12)
        self.asset('h/灵光一闪.wav','打击与重音','重低频与冲击','重音打击',sha='8'*64)
        self.asset('i/006.wav','打击与重音','重低频与冲击','重音打击',sha='9'*64,available=0)
        rows=lib.indexed_palette(self.db)
        paths={Path(row['path']) for row in rows}
        self.assertTrue({fixed,hit,sweep,combo} <= paths)
        self.assertTrue(all('爆炸' not in str(p) and '剑声' not in str(p) and '灵光一闪' not in str(p) for p in paths))
        bound=lib.bind_palette(rows)
        self.assertIn(hit,bound['hit']);self.assertIn(sweep,bound['whoosh']);self.assertIn(combo,bound['whoosh_hit'])
        row=next(r for r in rows if r['path']==str(hit))
        self.assertEqual(lib.palette_hint(row,'hit'),'catalog_use_hint')
        # No catalog metadata can make a contradictory/unsafe name a sound identity.
        forged=dict(row,path=str(self.root/'h/灵光一闪.wav'))
        self.assertIsNone(lib.palette_hint(forged,'hit'))

    def test_shortlist_is_bounded_and_weak_general_tags_do_not_bind(self):
        for i in range(90):
            self.asset(f'hit/{i:03}.wav','打击与重音','重低频与冲击','重音打击',sha=f'{i:064x}')
        rows=lib.indexed_palette(self.db)
        hinted=[row for row in rows if '_catalog_use' in row and lib.palette_hint(row,'hit')]
        self.assertLessEqual(len(hinted),lib._CATALOG_USE_LIMIT)
        self.assertGreater(len(hinted),1)
        weak={'path':str(self.root/'hit/001.wav'),'category':'历史分类提示：打击与重音'}
        self.assertFalse(any(lib.bind_palette([weak]).values()))

    def test_cache_reused_then_invalidated_by_catalog_change(self):
        first=self.asset('a/001.wav','打击与重音','重低频与冲击','重音打击',sha='1'*64)
        job={'evidence_cache':str(self.root/'cache'/'source-v1')}
        rows=lib.indexed_palette(self.db,job)
        with patch.object(lib.sqlite3,'connect',side_effect=AssertionError('cache was not used')):
            self.assertEqual(rows,lib.indexed_palette(self.db,job))
        second=self.asset('a/002.wav','打击与重音','重低频与冲击','重音打击',sha='2'*64)
        paths={Path(r['path']) for r in lib.indexed_palette(self.db,job)}
        self.assertTrue({first,second} <= paths)

    def test_legacy_catalog_without_optional_columns(self):
        legacy=self.root/'legacy.sqlite'
        with closing(sqlite3.connect(legacy)) as db, db:
            db.execute('CREATE TABLE assets(filename,rel_path,kind,available,playable)')
            db.execute('INSERT INTO assets VALUES(?,?,?,1,1)',('Trailer Hit 06.wav','Trailer Hit 06.wav','sfx'))
        asset=self.root/'Trailer Hit 06.wav';asset.write_bytes(b'synthetic')
        rows=lib.indexed_palette(legacy)
        self.assertIn(asset,{Path(r['path']) for r in rows})

    def test_virtual_reference_requires_registered_hash_pair_and_rejects_conflicts(self):
        path=self.root/'001.wav';path.write_bytes(b'synthetic')
        actual='a'*64;canonical='b'*64
        row={'path':str(path),'category':'历史分类提示：打击与重音',
             'sha256':actual,'canonical_sha256':canonical}
        registry={os.path.normcase(str(path)):(actual,canonical)}
        with patch.object(lib,'_reference_uses',return_value={canonical:'hit'}):
            self.assertFalse(any(lib.bind_palette([row]).values()))
            self.assertEqual(lib.bind_palette([row],registered=registry)['hit'],[path])
            self.assertEqual(lib.palette_hint(row,'hit',registered=registry),'reference_use_hint')
            self.assertFalse(any(lib.bind_palette([row],registered={}).values()))
            self.assertFalse(any(lib.bind_palette([row],registered={os.path.normcase(str(path)):(actual,'c'*64)}).values()))
        with patch.object(lib,'_reference_uses',return_value={actual:'whoosh',canonical:'hit'}):
            self.assertFalse(any(lib.bind_palette([row],registered=registry).values()))
        conflict=dict(row,category='提示音')
        with patch.object(lib,'_reference_uses',return_value={canonical:'hit'}):
            self.assertFalse(any(lib.bind_palette([conflict],registered=registry).values()))

    def test_missing_or_corrupt_reference_keeps_virtual_defaults(self):
        path=self.root/'001.wav';path.write_bytes(b'synthetic')
        actual='a'*64;row={'path':str(path),'category':'历史分类提示：打击与重音',
                          'sha256':actual,'canonical_sha256':actual}
        registry={os.path.normcase(str(path)):(actual,actual)}
        target=self.root/'missing.gz'
        try:
            with patch.object(lib,'_REFERENCE_USE_PATH',target):
                lib._reference_uses.cache_clear()
                self.assertFalse(any(lib.bind_palette([row],registered=registry).values()))
                target.write_bytes(b'bad gzip');lib._reference_uses.cache_clear()
                self.assertFalse(any(lib.bind_palette([row],registered=registry).values()))
        finally:
            lib._reference_uses.cache_clear()

    def test_reference_binding_stops_file_checks_after_shortlist(self):
        rows=[];registry={};uses={}
        for i in range(5377):
            digest=f'{i:064x}';path=str(self.root/f'{i:05}.wav')
            rows.append({'path':path,'category':'','sha256':digest,'canonical_sha256':digest})
            registry[os.path.normcase(path)]=(digest,digest)
            if i<100:uses[digest]='hit'
        checked=[]
        def exists(path):checked.append(path);return True
        with patch.object(lib,'_reference_uses',return_value=uses),patch.object(Path,'is_file',exists):
            self.assertEqual(len(lib.bind_palette(rows,registered=registry)['hit']),12)
        self.assertEqual(len(checked),12)

    def test_reference_generator_is_deterministic_and_path_free(self):
        self.asset('secret-001.wav','打击与重音','重低频与冲击','重音打击',sha='a'*64)
        self.asset('爆炸.wav','打击与重音','重低频与冲击','重音打击',sha='b'*64)
        self.asset('secret-002.wav','转场与动势','挥动与掠过','转场',sha='c'*64)
        first=self.root/'first.gz';second=self.root/'second.gz'
        stats=builder.build(self.db,first);self.assertEqual(stats,builder.build(self.db,second))
        self.assertEqual(first.read_bytes(),second.read_bytes())
        raw=gzip.decompress(first.read_bytes()).decode('utf-8')
        for private in ('secret','爆炸','wav','filename','rel_path'):
            self.assertNotIn(private,raw)
        payload=json.loads(raw)
        self.assertEqual(payload,{'schema_version':1,'uses':{'a'*64:'hit','c'*64:'whoosh'}})

if __name__=='__main__':unittest.main()
