"""Resolve local audio files, directories and Markdown catalogs."""
from contextlib import closing
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import unicodedata
import zlib
from urllib.parse import unquote


EXTENSIONS = {'.wav', '.wave', '.mp3', '.m4a', '.aac', '.aif', '.aiff', '.flac', '.ogg', '.wma'}
INDEX_EXTENSIONS = EXTENSIONS | {'.mp4'}
# The local audio index serves both music and effects.
DEFAULT_SFX_CATALOG = Path(__file__).resolve().parents[1] / 'sounds' / 'data' / 'audio_index.sqlite'
MARKDOWN_REFERENCE = re.compile(
    r'\[(?P<label>[^\]\r\n]+)\]\(\s*(?:<(?P<wrapped>[^>\r\n]+)>|'
    r'(?P<target>(?:\([^()\r\n]*\)|[^()\r\n])+?))(?:\s+"[^"\r\n]*")?\s*\)'
    r'|`(?P<literal>[^`\r\n]+)`'
)
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')

# Ordered by the intended strength (1–3). The local catalog owns every file.
PALETTE = {
    'drum': ('鼓－霸气.wav',),
    'hit': ('Trailer Hit 06.wav', '68 Dreamy Hit 4.mp3', 'Trailer Hit 24.wav'),
    'whoosh': ('唰1 (fcp2).wav', '08 Shaker Whoosh.wav', '常规woosh14 (fcp2).wav', '空气whoosh 快速4.aac'),
    'whoosh_hit': ('故障whoosh重击带回响拖尾.aac',),
    'ding': ('梦幻叮.mp3',),
    'drop': ('16 Note Hit B.wav',),
}
FAMILY_PATTERNS = {
    'drum': r'鼓.{0,5}霸气|霸气.{0,5}鼓|出场鼓|低频鼓|dramatic.?drum',
    'hit': r'trailer.?hit|dreamy.?hit|dramatic.?hit|impact.?hit|沉重打击|震撼结尾|重低频冲击|反转重音|鼓.{0,2}定音',
    'whoosh': r'who+sh|woo+sh|wooh|唰|扫风|掠过|短音效转场',
    'whoosh_hit': r'(?:who+sh|woo+sh|wooh|扫风|掠过).{0,12}(?:hit|impact|重击|冲击)|(?:hit|impact|重击|冲击).{0,12}(?:who+sh|woo+sh|wooh|扫风)',
    'ding': r'梦幻.{0,3}叮|灵光一闪|警觉叮|magic.{0,4}chime',
    'drop': r'恍惚|心理下沉|inner.?drop',
}
EXCLUDE_ACCENT = re.compile(r'笑声|搞笑|卡通|循环|长环境|loop|comedy', re.I)
# These are classification *hints*, not proof of a recording or its use.
# Historic broad categories and ordinary Foley actions must not be promoted
# into an editorial cue merely because they contain a similar word.
_HINT_FAMILIES = {
    '重音': 'hit', '重击': 'hit', '冲击': 'hit', '冲击声': 'hit', '撞击': 'hit', '反转重音': 'hit',
    '转场': 'whoosh', '扫风': 'whoosh', '轻扫风': 'whoosh',
    '提示音': 'ding', '梦幻叮': 'ding', '线索叮': 'ding', '心理下沉': 'drop',
    '出场鼓': 'drum', '低频鼓': 'drum', '扫风重击': 'whoosh_hit',
}
_HINT_EXCLUDE = re.compile(
    r'笑声|搞笑|卡通|循环|长环境|环境声|环境音|环境与铺底|背景音乐|人声|对白|语音|说话|旁白|歌声|歌曲|'
    r'脚步|开门|关门|敲门|门声|门铃|拍桌|爆炸|爆破|枪声|警报|警笛|闹钟|'
    r'翻纸|纸张|翻书|翻页|摔门|撞门|关窗|扫帚|扫地|打扫|动物|狗叫|犬吠|鸟叫|火焰|燃烧|落水|水滴|滴水|雨滴|雨声|'
    r'撞车|兵器|武器|刀剑|挥刀|挥剑|刀砍|砍刀|刀刺|耳光|拳脚|拳击|踢腿|掌声|雷声|鼓掌|枪炮|实物与日常拟音|'
    r'人体与群体|消息提示|短信|电话铃|手机铃|按键|成片|woohoo|flame|burning|sweep(?:ing)?.?floor|water.?drop|'
    r'(?<![a-z])(?:broom|dog|bark|animal|door|gun|fire|page|paper|sword|knife|punch|weapon|kick|foley|thunder|rain)(?![a-z])|'
    r'\b(?:loop|comedy|ambient|ambience|speech|dialogue|vocal|narration|foley|footsteps?|door|explosion|siren|alarm)\b', re.I)

# Catalog metadata narrows lookup only. It is not an audio fingerprint or a
# guarantee of suitability: editorial_audio still measures every non-curated
# candidate and verifies its source before using it.
_CATALOG_USE_RULES = {
    'hit': ('打击与重音', '重低频与冲击', ('重音打击', '重音打击 恐怖悬疑')),
    'whoosh': ('转场与动势', '挥动与掠过', ('转场',)),
    'whoosh_hit': ('转场与动势', '挥动与掠过', ('转场 重音打击', '重音打击 转场')),
}
_CATALOG_USE_LIMIT = 8
_CATALOG_QUERY_LIMIT = 64
_REFERENCE_USE_PATH = Path(__file__).with_name('sfx_usage_reference_v1.json.gz')
_REFERENCE_USE_MAX_BYTES = 4 * 1024 * 1024
_VALID_REFERENCE_HASH = re.compile(r'[0-9a-f]{64}\Z')
# Physical Foley is not a generic dramatic accent merely because an index
# assigns it an impact/transition tag. Keep this filter as a rejection hint.
_CATALOG_FOLEY_EXCLUDE = re.compile(
    r'脚步|开门|关门|敲门|门铃|拍桌|爆炸|爆破|枪|枪弹|枪炮|武器|挥刀|挥剑|刀剑|'
    r'人声|对白|语音|说话|旁白|歌声|歌曲|笑声|搞笑|卡通|循环|长环境|'
    r'\b(?:foley|footsteps?|door|explosion|gun|gunshot|weapon|sword|vocal|speech|dialogue|loop|comedy)\b', re.I)


def _catalog_use_family(candidate):
    """Return only a narrow, explicitly sourced catalog-use hint."""
    use = candidate.get('_catalog_use')
    if not isinstance(use, dict):
        return None
    category,subcategory,effects = (use.get(key) for key in ('category','subcategory','sfx_types'))
    if not all(isinstance(value,str) for value in (category,subcategory,effects)):
        return None
    for family,(wanted_category,wanted_subcategory,wanted_effects) in _CATALOG_USE_RULES.items():
        if category==wanted_category and subcategory==wanted_subcategory and effects.strip() in wanted_effects:
            return family
    return None


@lru_cache(maxsize=1)
def _reference_uses():
    """Optional path-free hash→use hints; malformed data is ignored wholesale."""
    try:
        with gzip.open(_REFERENCE_USE_PATH,'rb') as stream:
            raw=stream.read(_REFERENCE_USE_MAX_BYTES+1)
        if len(raw)>_REFERENCE_USE_MAX_BYTES:
            return {}
        payload=json.loads(raw.decode('utf-8'))
        if not isinstance(payload,dict) or set(payload)!={'schema_version','uses'} or type(payload['schema_version']) is not int or payload['schema_version']!=1:
            return {}
        uses=payload['uses']
        if not isinstance(uses,dict) or any(not isinstance(key,str) or not _VALID_REFERENCE_HASH.fullmatch(key)
                                            or value not in _CATALOG_USE_RULES for key,value in uses.items()):
            return {}
        return uses
    except (OSError,EOFError,ValueError,TypeError,UnicodeError,RecursionError,zlib.error):
        return {}


def _reference_use_family(candidate,registered,uses):
    """A reference use is only a hint for an already registered local identity."""
    if not isinstance(registered,dict) or not isinstance(uses,dict):
        return None
    path=candidate.get('path')
    actual,canonical=candidate.get('sha256'),candidate.get('canonical_sha256')
    if not isinstance(path,(str,os.PathLike)) or not path:
        return None
    if not all(isinstance(value,str) and _VALID_REFERENCE_HASH.fullmatch(value) for value in (actual,canonical)):
        return None
    if registered.get(os.path.normcase(str(path))) != (actual,canonical):
        return None
    direct,aliased=uses.get(actual),uses.get(canonical)
    if direct and aliased and direct!=aliased:
        return None
    return direct or aliased


def normalized_name(name):
    return unicodedata.normalize('NFKC', name).casefold()


def _hint_tokens(text):
    # The virtual library publishes individual safe words separated by spaces.
    # Do not mine arbitrary compound album/folder names for a matching substring.
    return [item for item in re.split(r'[\s_\-]+', normalized_name(str(text or ''))) if item]


def _palette_match(candidate, *, registered=None, uses=None):
    if not isinstance(candidate, dict) or not isinstance(candidate.get('path'), (str, os.PathLike)) or not candidate['path']:
        return None, None
    path = Path(candidate['path'])
    if path.suffix.casefold() not in INDEX_EXTENSIONS:
        return None, None
    category = candidate.get('category') if isinstance(candidate.get('category'), str) else ''
    if _HINT_EXCLUDE.search(' '.join((path.stem, path.parent.name, category))):
        return None, None
    from sfx_hearing import lookup
    enrolled, sound = lookup(candidate, registered)
    if enrolled and not sound:
        return None, None
    name = normalized_name(path.name)
    named = {key for key, names in PALETTE.items() if name in map(normalized_name, names)}
    named.update(key for key, pattern in FAMILY_PATTERNS.items()
                 if re.search(pattern, path.stem, re.I))
    if 'whoosh_hit' in named:
        named.difference_update(('whoosh', 'hit'))
    if EXCLUDE_ACCENT.search(path.stem) and not named:
        return None, None

    stem_families = {_HINT_FAMILIES[t] for t in _hint_tokens(path.stem) if t in _HINT_FAMILIES}
    category_families = {_HINT_FAMILIES[t] for t in _hint_tokens(category) if t in _HINT_FAMILIES}
    directory_families = {_HINT_FAMILIES[t] for t in _hint_tokens(path.parent.name) if t in _HINT_FAMILIES}
    hinted = stem_families | category_families | directory_families
    if sound:
        # A registered recording can survive a move or a meaningless filename.
        # An explicit conflicting role, however, still needs human review.
        if (named and named != {sound.family}) or (hinted and hinted != {sound.family}):
            return None, None
        return sound.family, 'clap_audio_v1'
    catalog_family = _catalog_use_family(candidate)
    reference_family = _reference_use_family(candidate,registered,uses)
    if catalog_family and reference_family and catalog_family!=reference_family:
        return None, None
    use_family = catalog_family or reference_family
    if use_family and _CATALOG_FOLEY_EXCLUDE.search(' '.join((path.stem,path.parent.name,category))):
        return None, None
    if use_family == 'whoosh_hit':
        # A narrow composite catalog tag can refine a generic sweep/hit hint;
        # the waveform must still independently establish both components.
        if named and named <= {'whoosh','hit','whoosh_hit'}:
            named = {'whoosh_hit'}
        hinted.difference_update(('whoosh','hit'))
    if use_family:
        hinted.add(use_family)
    # Fine labels take precedence only over their own compatible broad labels.
    if 'whoosh_hit' in hinted:
        hinted.difference_update(('whoosh', 'hit'))
    if 'drum' in hinted:
        hinted.discard('hit')
    if 'drop' in hinted:
        hinted.discard('ding')
    if named == {'whoosh_hit'} and hinted and hinted <= {'whoosh', 'hit', 'whoosh_hit'}:
        hinted = {'whoosh_hit'}
    if named == {'drum'} and hinted == {'hit'}:
        hinted = {'drum'}
    if named == {'drop'} and hinted == {'ding'}:
        hinted = {'drop'}
    if named and hinted and named != hinted:
        return None, None
    families = named or hinted
    if len(families) != 1:
        return None, None
    family = next(iter(families))
    if name in map(normalized_name, PALETTE[family]):
        return family, 'preferred_filename'
    if named or family in stem_families:
        return family, 'filename_hint'
    if catalog_family == family:
        return family, 'catalog_use_hint'
    if reference_family == family:
        return family, 'reference_use_hint'
    if family in category_families:
        return family, 'category_hint'
    return family, 'directory_hint'


def palette_hint(candidate, family, *, registered=None):
    """Return a narrow hint's origin; acoustic checks and identity still apply."""
    matched, source = _palette_match(candidate,registered=registered,
                                     uses=_reference_uses() if registered is not None else None)
    return source if matched == family else None


def bind_palette(candidates, *, registered=None, curated=(), batch_offset=None):
    """Bind a bounded shortlist; hints alone never establish asset identity."""
    from sfx_hearing import lookup
    candidates=[row for row in candidates if isinstance(row,dict) and row.get('path')]
    orders = {family:{normalized_name(name):i for i,name in enumerate(preferred)}
              for family,preferred in PALETTE.items()}
    ranked = {family:[] for family in PALETTE}
    measured = {family:[] for family in PALETTE}
    uses=_reference_uses() if registered is not None else None
    for row in candidates:
        family,source = _palette_match(row,registered=registered,uses=uses)
        if not family:
            continue
        path = Path(row['path'])
        if source == 'clap_audio_v1':
            measured[family].append((lookup(row, registered)[1], row['sha256'], path))
            continue
        name = normalized_name(path.name)
        order = orders[family]
        rank = order[name] if name in order else len(order) + {
            'filename_hint':0, 'category_hint':1, 'directory_hint':2,
            'catalog_use_hint':3, 'reference_use_hint':3}.get(source,4)
        ranked[family].append((rank,str(path).casefold(),path))
    # Keep verified variants in the normal shortlist, even if an alias
    # carries a different filename. Extra audition slots in later timelines
    # sample the rest of the same family instead of more preferred copies.
    fixed={family:[] for family in PALETTE}
    for asset in curated:
        fixed[asset['family']].insert(0,asset['path'])
    result={}
    for family,rows in ranked.items():
        found=list(dict.fromkeys(fixed[family]))[:12]
        seen=set(found)
        # Reserve room for all three strengths. Different file hashes may
        # still represent identical audio with different headers.
        if measured[family]:
            choices = [sorted(measured[family], key=lambda x:(x[0].rank(k),x[1])) for k in (1,2,3)]
            signatures = {item for item, _, path in measured[family] if path in seen}
            for group in zip(*choices):
                for sound, _, path in group:
                    if len(found)>=16:
                        break
                    if sound not in signatures and path not in seen and path.is_file():
                        found.append(path)
                        seen.add(path)
                        signatures.add(sound)
                if len(found)>=16:
                    break
        rows.sort()
        for _,_,path in rows:
            if len(found)>=12:
                break
            if path not in seen and path.is_file():
                found.append(path);seen.add(path)
        if batch_offset is not None and len(found)==12 and not measured[family]:
            def identity(path):
                # Only a scheduling hint. Selected files must still pass
                # provenance, waveform and mix checks in render_editorial.
                pair=(registered or {}).get(os.path.normcase(str(path)))
                if isinstance(pair,tuple) and len(pair)==2 and isinstance(pair[1],str) and _VALID_REFERENCE_HASH.fullmatch(pair[1]):
                    return pair[1]
                return str(path).casefold()
            existing={identity(path) for path in found}
            more={}
            for _,_,path in rows:
                key=identity(path)
                if key not in existing:
                    more.setdefault(key,path)
            if more:
                # Hash order avoids consecutive variants in one named pack.
                # Bound the additional probes even for missing/offline files.
                keys=sorted(more)
                start=(batch_offset*4)%len(keys)
                for key in (keys[start:]+keys[:start])[:8]:
                    if more[key].is_file():
                        found.append(more[key])
                        if len(found)>=16:
                            break
        result[family]=found
    return result


def preferred_assets(bindings, family, strength):
    names = PALETTE[family]
    nominal = names[min(strength, len(names))-1]
    return sorted(bindings.get(family, ()), key=lambda path: normalized_name(path.name) != normalized_name(nominal))


def _index_root(database):
    return database.parent.parent if database.parent.name.casefold() == 'data' else database.parent


def _index_rows(database, rows):
    root = _index_root(database)
    for relative, category, subcategory, effects in rows:
        path = Path(relative)
        if path.anchor or '..' in path.parts or path.suffix.lower() not in INDEX_EXTENSIONS:
            continue
        asset = root / path
        if asset.is_file():
            yield dict(path=str(asset), category=' '.join(dict.fromkeys(filter(None, (category,subcategory,effects)))))


@lru_cache(maxsize=100)
def _typed_rows(filename, size, mtime, wal_size, wal_mtime, pattern):
    """Read a few filename matches for a missing accent family or a requested Foley action."""
    database = Path(filename)
    regex = re.compile(pattern, re.I)
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True)) as connection:
        columns={column[1] for column in connection.execute('PRAGMA table_info(assets)')}
        if not {'filename','rel_path'} <= columns:
            return ()
        connection.create_function('matches_name', 1, lambda name: bool(regex.search(name or '')))
        fields=','.join(name if name in columns else "''" for name in ('category','subcategory','sfx_types'))
        query = ('SELECT rel_path,'+fields+' FROM assets WHERE kind=\'sfx\' '
                 'AND available=1 AND playable=1 AND matches_name(filename) ORDER BY rel_path LIMIT 16')
        rows=[]
        for values in connection.execute(query):
            for row in _index_rows(database,[values]):
                row['_catalog_use']=dict(category=values[1],subcategory=values[2],sfx_types=values[3])
                rows.append(row)
        return tuple(rows)


def catalog_family(database, pattern):
    path = Path(database).resolve()
    info = path.stat()
    wal = path.with_name(path.name+'-wal')
    try:
        wal_info=wal.stat()
    except FileNotFoundError:
        wal_info=None
    return list(_typed_rows(str(path), info.st_size, info.st_mtime_ns,
                            wal_info.st_size if wal_info else None,
                            wal_info.st_mtime_ns if wal_info else None, pattern))


def indexed_palette(database, job=None):
    from local_evidence import asset_identity,cache_path,cached_json,save
    from sfx_guide import VARIANTS
    from sfx_favorites import collection

    approved = collection()['favorites']
    lookup = (*VARIANTS, *approved)
    cache=None
    if job and job.get('evidence_cache'):
        wal=database.with_name(database.name+'-wal')
        identity=[asset_identity(database),asset_identity(wal) if wal.is_file() else None,PALETTE,FAMILY_PATTERNS,
                  _CATALOG_USE_RULES,_CATALOG_USE_LIMIT,_CATALOG_QUERY_LIMIT,_CATALOG_FOLEY_EXCLUDE.pattern,
                  [(item['label'],item['sha256']) for item in lookup]]
        cache=cache_path(job,'editorial-sfx-catalog-v3',identity)
        saved=cached_json(cache)
        root=_index_root(database).resolve()
        if (isinstance(saved,list) and saved and all(isinstance(row,dict) and isinstance(row.get('path'),str)
                and Path(row['path']).is_relative_to(root) and Path(row['path']).is_file() for row in saved)):
            return saved
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as connection:
        columns={column[1] for column in connection.execute('PRAGMA table_info(assets)')}
        if 'filename' not in columns:
            return None
        legacy_names = [name for family in PALETTE.values() for name in family]+[r['label'] for r in VARIANTS]
        names = list(dict.fromkeys(legacy_names+[r['label'] for r in approved]))
        filters=['filename COLLATE NOCASE IN ('+','.join('?' for _ in names)+')']
        params=names.copy()
        if 'sha256' in columns:
            hashes=[item['sha256'] for item in lookup]
            filters.append('sha256 IN ('+','.join('?' for _ in hashes)+')')
            params.extend(hashes)
        col=lambda name: name if name in columns else "''"
        where="kind='sfx' AND ("+' OR '.join(filters)+')'
        if 'sha256' in columns:
            clips = [a['sha256'] for a in approved if a['kind']=='bgm']
            if clips:
                where+=" OR (kind='bgm' AND sha256 IN ("+','.join('?' for _ in clips)+'))'
                params.extend(clips)
        query=("SELECT rel_path,"+','.join(col(name) for name in ('category','subcategory','sfx_types'))+','+('sha256' if 'sha256' in columns else 'NULL')+
               " FROM assets WHERE available=1 AND playable=1 AND ("+where+') ORDER BY rel_path')
        rows=[dict(row,sha256=values[4]) for values in connection.execute(query,params)
              for row in _index_rows(database,[values[:4]])]
        if 'sha256' not in columns:
            # Older indexes have names only. Avoid introducing namesakes
            # during discovery. The production pass checks the full digest.
            legacy={normalized_name(name) for name in legacy_names}
            sizes={r['bytes'] for r in approved}
            def plausible(path):
                try:
                    return normalized_name(path.name) in legacy or path.stat().st_size in sizes
                except OSError:
                    return False
            rows=[r for r in rows if plausible(Path(r['path']))]
        if not rows and not connection.execute("SELECT 1 FROM assets WHERE kind='sfx' AND playable=1 AND available=1 LIMIT 1").fetchone():
            raise ValueError(f'音效索引中没有可用条目。\n{database}')
        # Query only three exact, narrow metadata combinations and a bounded
        # number of rows. Never decode the catalog here, and never promote a
        # broad category by itself to a sound identity.
        if {'category','subcategory','sfx_types'} <= columns:
            known_paths={row['path'] for row in rows}
            for family,(category,subcategory,effects) in _CATALOG_USE_RULES.items():
                fields=['rel_path','category','subcategory','sfx_types',
                        'sha256' if 'sha256' in columns else 'NULL']
                where=("kind='sfx' AND available=1 AND playable=1 AND category=? AND subcategory=? "
                       +"AND TRIM(sfx_types) IN ("+','.join('?' for _ in effects)+')')
                if 'duration_sec' in columns:
                    where+=' AND (duration_sec IS NULL OR (duration_sec>=0.12 AND duration_sec<=6.0))'
                order='sha256,rel_path' if 'sha256' in columns else 'rel_path'
                query='SELECT '+','.join(fields)+' FROM assets WHERE '+where+' ORDER BY '+order+' LIMIT ?'
                found=0
                for values in connection.execute(query,(category,subcategory,*effects,_CATALOG_QUERY_LIMIT)):
                    for row in _index_rows(database,[values[:4]]):
                        if row['path'] in known_paths:
                            continue
                        row.update(sha256=values[4],_catalog_use=dict(category=values[1],subcategory=values[2],sfx_types=values[3]))
                        if _palette_match(row)[0]!=family:
                            continue
                        rows.append(row)
                        known_paths.add(row['path'])
                        found+=1
                        if found>=_CATALOG_USE_LIMIT:
                            break
                    if found>=_CATALOG_USE_LIMIT:
                        break
    present = {normalized_name(Path(row['path']).name) for row in rows}
    for family, names in PALETTE.items():
        if not present.intersection(map(normalized_name, names)):
            suitable=(row for row in catalog_family(database,FAMILY_PATTERNS[family])
                      if _palette_match(row)[0]==family)
            rows.extend(list(suitable)[:3])
    rows=list({row['path']: row for row in rows}.values())
    if cache:
        save(cache,rows)
    return rows


def library(root, *, allow_empty=False):
    def fail(error):
        raise error
    files = []
    for current, folders, names in os.walk(root, onerror=fail):
        folders[:] = sorted(folder for folder in folders if not (
            getattr((Path(current)/folder).lstat(),'st_file_attributes',0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))
        for name in sorted(names):
            path = Path(current)/name
            if path.suffix.lower() in EXTENSIONS and path.is_file():
                files.append({'path':str(path),'category':str(Path(root.name)/path.relative_to(root).parent)})
    if not files and not allow_empty:
        raise ValueError(f'指定的声音库没有可用音频文件：{root}')
    return files


def markdown_references(source):
    fence = None
    for line in source.read_text(encoding='utf-8-sig').splitlines():
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = None
            continue
        if marker:
            fence = marker[1]
            continue
        for match in MARKDOWN_REFERENCE.finditer(line):
            target = unquote((match['wrapped'] or match['target'] or match['literal']).strip())
            if not target or target.startswith(('//', '\\\\', '#')) or '\x00' in target:
                continue
            path = Path(target)
            if not path.is_absolute() and (path.anchor or re.match(r'^[a-z][a-z0-9+.-]*:', target, re.I)):
                continue
            yield source.parent / path, match['label'] or ''


def indexed_candidates(database, role):
    root = _index_root(database)
    kind = 'bgm' if role == 'music' else 'sfx'
    scanned = {}

    def exists(path):
        # One directory listing provides file attributes for all its catalog rows.
        parent = path.parent
        if parent not in scanned:
            try:
                with os.scandir(parent) as children:
                    names = {child.name for child in children if child.is_file()}
                scanned[parent] = names, {os.path.normcase(name) for name in names}
            except (FileNotFoundError,NotADirectoryError):
                scanned[parent] = set(),set()
            except OSError:
                scanned[parent] = None
        listing = scanned[parent]
        if listing is None:
            return path.is_file()
        names, normalized = listing
        # Delegate case-mismatched entries to the filesystem, including NTFS
        # directories that have case sensitivity enabled.
        return path.name in names or (os.path.normcase(path.name) in normalized and path.is_file())

    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as connection:
            # Older catalogs can lack some tags. Eligibility flags remain mandatory.
            columns = {row[1] for row in connection.execute('PRAGMA table_info(assets)')}
            tags = ('category', 'subcategory') + (('moods', 'styles') if role == 'music' else ('sfx_types',))
            fields = ','.join(['rel_path', *(tag for tag in tags if tag in columns)])
            rows = connection.execute(
                f'SELECT {fields} FROM assets '
                'WHERE kind=? AND playable=1 AND available=1 ORDER BY rel_path', (kind,))
            candidates = []
            for relative, *values in rows:
                if not isinstance(relative, str) or '\x00' in relative:
                    continue
                path = Path(relative)
                if path.anchor or '..' in path.parts or path.suffix.lower() not in INDEX_EXTENSIONS:
                    continue
                asset = root/path
                if exists(asset):
                    labels = dict.fromkeys(tag for tag in values if isinstance(tag, str) and tag)
                    candidates.append(dict(path=str(asset), category=' '.join(labels)))
    except sqlite3.Error as error:
        raise ValueError(f'无法读取总库的 SQLite 索引，请检查索引文件是否存在且可读。\n{database}\n{error}') from error
    return candidates


def catalog_library(database, role, *, job=None):
    if role == 'sfx' and job is not None:
        try:
            fixed = indexed_palette(database, job)
        except (OSError, sqlite3.Error) as error:
            raise ValueError(f'无法读取音效 SQLite 索引。\n{database}\n{error}') from error
        if fixed is not None:
            if fixed:
                job['_sfx_index'] = str(database.resolve())
            return fixed
    return indexed_candidates(database, role)


def default_music_candidates(root):
    try:
        if DEFAULT_SFX_CATALOG.is_file():
            candidates = catalog_library(DEFAULT_SFX_CATALOG, 'music')
            if candidates:
                print(f'默认音乐总库已找到 {len(candidates)} 首可用音乐', flush=True)
                return candidates
            print('默认音乐总库没有可用条目，将尝试随包音乐。', flush=True)
    except (OSError, ValueError) as error:
        print(f'默认音乐总库暂不可用，将尝试随包音乐 · {error}', flush=True)

    bundled = root/'音乐'
    try:
        candidates = library(bundled, allow_empty=True) if bundled.is_dir() else []
    except OSError as error:
        print(f'无法读取随包音乐 · {error}', flush=True)
        return []
    if candidates:
        print(f'随包音乐目录已找到 {len(candidates)} 首可用音乐', flush=True)
    return candidates


def default_sfx_candidates(root, job, *, app_dir=None):
    if __package__:
        from .sfx_favorites import bundled as favorites
    else:
        from sfx_favorites import bundled as favorites
    rows = favorites(app_dir if app_dir is not None else Path(root).parent)
    if rows:
        print(f'随包精选音效已核实 {len(rows)} 条', flush=True)
        return rows
    try:
        if DEFAULT_SFX_CATALOG.is_file():
            candidates = catalog_library(DEFAULT_SFX_CATALOG, 'sfx', job=job)
            if candidates:
                print(f'默认音效总库已找到 {len(candidates)} 个常用候选', flush=True)
                return candidates
    except (OSError, ValueError) as error:
        print(f'默认音效总库暂不可用，将尝试随包音效 · {error}', flush=True)

    bundled = (('悬疑', '音效/悬疑/低频鼓.mp3'), ('强调', '音效/悬疑/鼓－定音.wav'),
               ('轻转场', '音效/轻音/短音效转场.mp3'))
    return [dict(category=label, path=str(root/name)) for label, name in bundled if (root/name).is_file()]


def apply_virtual_library(job, app_dir, role):
    """Return None when disabled, False for an empty role, True for verified local candidates."""
    if __package__:
        from .library_selection import local_candidates
    else:
        from library_selection import local_candidates

    candidates = local_candidates(app_dir, role)
    if candidates is None:
        return None
    if __package__:
        from .sfx_favorites import bundled, collection, virtual_extras
    else:
        from sfx_favorites import bundled, collection, virtual_extras
    if role == 'music' and candidates:
        # A mixed root can include the whole workbench. No packaged effect
        # (including a heartbeat originally catalogued as music) is a BGM.
        if (Path(app_dir) / 'sounds' / '精选音效').is_dir():
            effects = {row['sha256'] for row in collection()['favorites']}
            candidates = [row for row in candidates if row['sha256'] not in effects]
    if role == 'sfx':
        candidates = [*candidates, *virtual_extras(app_dir, candidates)]
    if not candidates:
        return False
    if role == 'sfx':
        # Keep the active library first, fill missing favorites by exact content.
        # Populate the same path binding used at both Resolve write boundaries.
        present = {row['sha256'] for row in candidates}
        extra = [row for row in bundled(app_dir) if row['sha256'] not in present]
        if extra:
            print(f'从工作台补入 {len(extra)} 条随包精选音效', flush=True)
            candidates.extend(extra)
    # Explicit files have higher priority inside the music and effects pickers.
    # Remove only the runtime override. The stored settings remain available.
    job.pop(role + '_file', None)
    job[role + '_candidates'] = candidates
    job.setdefault('_virtual_audio', {})[role] = {
        os.path.normcase(row['path']): (row['sha256'], row['canonical_sha256']) for row in candidates
    }
    label = '音乐' if role == 'music' else '音效'
    print(f'虚拟素材库已找到 {len(candidates)} 个可用{label}文件', flush=True)
    return True


def markdown_library(source, role, *, job=None):
    try:
        references = list(markdown_references(source))
    except (OSError, UnicodeError) as error:
        raise ValueError(f'无法读取 UTF-8 Markdown 素材索引。\n{source}\n{error}') from error
    # The library entry documents link to the database or its adjacent summary.
    database = next((path for path, _ in references if path.name.casefold() == 'audio_index.sqlite'), None)
    if database is None:
        summary = source if source.name.casefold() == 'catalog_summary.md' else next(
            (path for path, _ in references
             if path.name.casefold() == 'catalog_summary.md' and path.parent.name.casefold() == 'data'), None)
        if summary is not None:
            database = summary.with_name('audio_index.sqlite')
    if database is not None:
        candidates = catalog_library(database, role, job=job)
    else:
        files = {}
        for path, label in references:
            if path.suffix.lower() in INDEX_EXTENSIONS and path.is_file():
                files.setdefault(path.resolve(), ' '.join(filter(None, (path.parent.name, label))))
        candidates = [dict(path=str(path), category=label) for path, label in files.items()]
    name = '音乐' if role == 'music' else '音效'
    if not candidates:
        raise ValueError(f'Markdown 索引中没有找到可用的{name}文件。请检查素材路径。\n{source}')
    print(f'{name}索引 {source.name}，已读取 {len(candidates)} 条可用素材', flush=True)
    return candidates


def apply_libraries(job, *, roles=('music', 'sfx')):
    for role in roles:
        key=role+'_file'
        if not job.get(key):
            continue
        try:
            source=Path(job[key]).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as error:
            label = '音乐' if role == 'music' else '音效'
            raise ValueError(f'手动指定的{label}素材不存在或不可读取。\n{job[key]}') from error
        if role=='sfx':
            job.pop('_sfx_index',None)
        if source.is_dir():
            job[role+'_candidates']=library(source, allow_empty=role=='music')
            job.pop(key)
        elif source.is_file() and source.suffix.lower() == '.md':
            job[role+'_candidates']=markdown_library(source, role, job=job)
            job.pop(key)
        elif role == 'music' and source.is_file() and source.suffix.lower() == '.sqlite':
            job['music_candidates'] = catalog_library(source, role)
            job.pop(key)
        elif not source.is_file() or source.suffix.lower() not in EXTENSIONS:
            raise ValueError('指定的音频文件、素材目录或 Markdown 索引不可用。\n'+str(source))
        else:
            job[key]=str(source)
