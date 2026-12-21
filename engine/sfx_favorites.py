"""Approved source intervals, shared by new edits and standalone scoring."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import re
import stat

_INDEX = Path(__file__).with_name('sfx_favorites_v1.json')
_DIGEST = 'a91c90b8016b00faa3c6316eb8be9764e65820e0f216cd5de20f1059348d38e8'
_USES = {
    'hit': ('key_line pressure_hit shock_line reaction_turn', '普通应答、喜讯、重复陈述'),
    'drum': ('entrance', '普通出入和重复切脸'),
    'whoosh': ('reaction_turn visual_transition', '没有注意力转移的普通反打'),
    'whoosh_hit': ('reaction_turn visual_transition', '轻微变化或没有扫势的对白'),
    'ding': ('clue_ding', '没有新信息的物品和日常动作'),
    'drop': ('inner_drop reaction_turn', '日常停顿、实物拟音和喜讯'),
}


@lru_cache(maxsize=1)
def collection():
    # Do not accept an exported web page / user-provided JSON as runtime policy.
    data = _INDEX.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError('精选音效清单校验失败，请重新覆盖完整更新文件。')
    return json.loads(data)


def bundled(app_dir):
    """Discover approved recordings under this copy, independent of the user's index."""
    if __package__:
        from .virtual_library_scan import normalize_root, hash_file
    else:
        from virtual_library_scan import normalize_root, hash_file
    folder = Path(app_dir) / 'sounds' / '精选音效'
    try:
        if not folder.is_dir():
            return []
        paths = sorted(normalize_root(folder).iterdir())
    except (ValueError, OSError):
        return []
    approved = collection()['favorites']
    sizes = {a['bytes'] for a in approved}
    found = {}
    for path in paths:
        try:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_size not in sizes or
                    getattr(info, 'st_file_attributes', 0) & (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_OFFLINE)):
                continue
            found.setdefault((hash_file(path), path.suffix.lower()), path)
        except (OSError, ValueError):
            continue
    rows = []
    for asset in approved:
        sha = asset['sha256']
        path = found.get((sha, Path(asset['label']).suffix.lower()))
        if path:
            rows.append(dict(path=str(path), category=asset['group'], sha256=sha, canonical_sha256=sha))
    return rows


def _virtual_missing(app_dir, existing):
    """Read only approved hashes in active roots. Never reclassify the music library."""
    if __package__:
        from .virtual_library_store import reader
        from .virtual_library_scan import file_stamp, hash_file
    else:
        from virtual_library_store import reader
        from virtual_library_scan import file_stamp, hash_file
    wanted = {r['sha256']:r for r in collection()['favorites']}
    for row in existing:
        wanted.pop(row.get('sha256'), None)
    if not wanted:
        return []
    with reader(app_dir) as db:
        if db is None or not db.execute('SELECT enabled FROM settings').fetchone()[0]:
            return []
        params = ','.join('?' for _ in wanted)
        rows = list(db.execute(
            'SELECT p.path,p.root,p.sha,p.canonical,p.kind FROM published p '
            'JOIN roots r ON p.root=r.path WHERE r.online=1 AND p.sha IN ('+params+') ORDER BY p.path',
            tuple(wanted)))
    result = []
    for name, root, digest, canonical, role in rows:
        asset = wanted.get(digest)
        if not asset or role != ('music' if asset['kind']=='bgm' else 'sfx'):
            continue
        path = Path(name)
        try:
            # A stale change stamp is never evidence of identity. Re-read the
            # actual bytes under the same path and reparse-point checks as a scan.
            before = file_stamp(path, Path(root))
            if hash_file(path) != digest or file_stamp(path, Path(root)) != before:
                continue
        except (OSError, ValueError):
            continue
        result.append(dict(path=name,sha256=digest,canonical_sha256=canonical,category=asset['group']))
        del wanted[digest]
    return result


def virtual_extras(app_dir, existing):
    import sqlite3
    try:
        return _virtual_missing(app_dir, existing)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'未能核实额外的精选音效，保留其余已登记的素材。{error}', flush=True)
        return []


def _verified(job, approved):
    from library_selection import verify_sha256
    from sound_library import normalized_name

    names = {normalized_name(a['label']):a for a in approved.values()}
    sizes = {a['bytes'] for a in approved.values() if 'bytes' in a}
    registered = (job.get('_virtual_audio') or {}).get('sfx')
    single = job.get('sfx_file')
    rows = [dict(path=single)] if single else job.get('sfx_candidates') or ()
    checked, seen, conflicts = {}, {}, set()
    for row in rows:
        if not isinstance(row,dict) or not row.get('path'):
            continue
        path = Path(row['path'])
        signature = tuple(row.get(key) for key in ('sha256','canonical_sha256','category'))
        if seen.setdefault(path,signature) != signature:
            conflicts.add(path)
    claimed = set()
    for path, (digest,canonical,category) in seen.items():
        if path in conflicts:
            continue
        if registered is not None and (not digest or
                registered.get(os.path.normcase(str(path))) != (digest,canonical)):
            continue
        # A filename, virtual alias or approximate fingerprint is insufficient
        # for a short excerpt. Its timing refers to this exact recording.
        hint = approved.get(digest) if digest else names.get(normalized_name(path.name))
        try:
            if not hint and not digest and sizes and path.stat().st_size in sizes:
                from virtual_library_scan import hash_file
                hint = approved.get(hash_file(path))
            if not hint or hint['sha256'] in claimed:
                continue
            source = path.resolve(strict=True)
            actual = verify_sha256(source, hint['sha256'], checked=checked)
        except (ValueError, OSError):
            continue
        claimed.add(actual)
        yield dict(path=str(path),category=category or hint['group'],sha256=actual,
                   canonical_sha256=canonical if registered is not None else actual)


def for_planning(job, report):
    """Scope the design pass only. Keep existing-track detection and BGM sources intact."""
    catalog = collection()
    approved = {r['sha256']:r for r in catalog['favorites']}
    candidates = list(_verified(job, approved))
    scoped = dict(job, sfx_candidates=candidates, _favorite_sfx=True)
    scoped.pop('_sfx_index', None)
    explicit = scoped.pop('sfx_file', None)
    if explicit and candidates:
        scoped['sfx_file'] = candidates[0]['path']
    report['favorite_sfx'] = dict(collection=catalog['collection'], total=len(approved),
        available=len(candidates), numbers=sorted(approved[c['sha256']]['number'] for c in candidates))
    print(f'精选剧情音效 · 当前来源已核实 {len(candidates)} / {len(approved)} 条', flush=True)
    if not candidates:
        report.setdefault('warnings', []).append('当前音效来源没有可核实的精选片段，本次不添加剧情音效。')
    return scoped


def assets(job):
    rows = {r['sha256']:r for r in job['sfx_candidates']}
    for item in collection()['favorites']:
        row = rows.get(item['sha256'])
        if row is None:
            continue
        uses, avoid = _USES[item['family']]
        if item['intent']=='joy':
            uses, avoid = 'shock_line key_line reaction_turn', '威胁、坏消息和未证实的收获'
        yield dict(item, path=Path(row['path']), uses=uses.split(), avoid=avoid,
                   seconds=(item['out_ms']-item['in_ms'])/1000,
                   source_sha256=item['sha256'], canonical_sha256=row['canonical_sha256'],
                   identity_proof='sha256')


def representatives(bound):
    """Show a compact set to the model. All matching clips remain available for metering."""
    examples = {}
    for row in bound:
        examples.setdefault((row['family'], row['intent']), row)
    return examples.values()


def _speech_colors(spot, strength):
    """Short, single-onset sounds that can also punctuate a spoken turn.

    Use the current words and their established role. A threat in an adjacent
    sentence or a future payoff mentioned in the explanation is not this beat.
    """
    from sfx_guide import financial_cost
    link = spot.get('script_link') or {}
    feeling = link.get('feeling')
    words = spot.get('quote') or spot.get('words') or ''
    # A planted line must not announce its eventual consequences.
    if link.get('relation')=='setup':
        return ()
    if spot.get('final_disclosure'):
        return ('hit_clean','drum_knock','hit_compact')
    if financial_cost(spot):
        return ('hit_compact','hit_sink','hit_clean')
    if strength<=2 and re.search(r'开除|免职|停职|解雇|拘留|逮捕|报[案警]|移送|交.{0,3}警方|撤职|取消|罢免|查封|冻结|判刑',words):
        return ('drum_down','drum_knock','hit_clean')
    if strength<=2 and (feeling=='释怀' or re.search(r'脱离危险|体征平稳|成功了|救回来了|平安了|康复了',words)):
        return ('ding_glint','ding_chime')
    if strength<=2 and re.search(r'发.{0,4}(?:分红|奖金)|双倍月薪|获得.{0,4}奖|晋升为',words) and not re.search(r'没|不|取消|如果|要是|假如|难道|能否',words):
        return ('ding_chime','ding_glint')
    if strength<=2 and (feeling in ('心疼','愧疚','自责') or
            feeling=='心寒' and link.get('relation')=='payoff'):
        return ('drop_bead','drop_ripple','hit_sink')
    if strength==2 and re.search(r'晕倒|病危|昏迷|抢救|毁了|背叛|丧命|去世|身亡',words):
        return ('hit_sink','hit_clean')
    if strength==1 and re.search(r'并非|不是我|从未|根本没有|对不上|算错|看错|认错人',words):
        return ('drum_knock','hit_compact','hit_clean')
    if strength<=2 and re.search(r'只认|信任你|只相信|只跟.{1,4}合作|交给你负责',words):
        return ('ding_glint','hit_compact')
    if strength==2 and spot['effect']=='pressure_hit':
        return ('drum_down','hit_clean','hit_compact')
    return ()


def rank(bound, family, spot, strength):
    from sfx_guide import adverse_claim, confirmed_joy, financial_cost
    text = ' '.join(str(spot.get(k) or '') for k in ('reason','proof','quote','focus_word'))
    selected = spot.get('asset_id')
    joy = confirmed_joy(spot) and not (financial_cost(spot) or adverse_claim(spot))
    memory = bool(re.search(r'回忆|回想|闪回|记忆|惊醒|想起', text))
    fear = bool(re.search(r'害怕|紧张|惊恐|心跳|心慌|恐惧|惊惧|惊吓|心悸', text))
    doubt = bool(re.search(r'怀疑|疑惑|可疑|不安|破绽|疑点|蹊跷|悬念|危险', text))
    physical = spot.get('corroboration') == 'visible_activation'
    kind = spot['effect']
    colors = (_speech_colors(spot, strength) if family=='hit' and spot.get('kind')=='speech'
              and not (joy or physical) else ())
    preferred = {
        'drum':'force' if strength==3 else 'firm',
        'hit':'joy' if joy else 'turn' if physical else
              'short' if financial_cost(spot) or strength==1 else 'force' if strength==3 else 'turn',
        'whoosh':'glance' if kind=='reaction_turn' else 'shift',
        'whoosh_hit':'force' if strength==3 else 'shift',
        'ding':'memory' if memory else 'mystery' if doubt else 'clue',
        'drop':'memory' if memory else 'pulse' if fear else 'suspense' if doubt else
               'freeze' if strength==3 else 'sink',
    }[family]
    choices = []
    for item in bound:
        if item['id'] in colors:
            choices.append(((-1,colors.index(item['id']),False),item))
            continue
        if colors and all(t.startswith('ding_') for t in colors):
            # If a quiet release is unavailable, a heavy impact would
            # reverse its meaning. Leave that beat to the score.
            continue
        if item['family'] != family or kind not in item['uses']:
            continue
        intent = item['intent']
        if family == 'hit' and ((intent=='joy') != joy or physical and intent=='short'):
            continue
        if ((intent=='memory' and not memory) or (intent=='pulse' and not fear)
                or (intent=='freeze' and strength<3) or (intent=='force' and strength<2)):
            continue
        if item['id']=='hit_title' and not (0 <= spot.get('frame',100)<50
                                            or re.search(r'黑场|开场|片头',text)):
            continue
        if item['strength']==3 and (strength==1 or family=='hit' and kind=='key_line'):
            continue
        # Keep variations for close repeats. Rank editorial intent before gain.
        penalty = (int(intent!=preferred) + abs(item['strength']-strength),
                   item['id']!=selected, bool(spot.get('kind')=='speech' and item['peak_ms']-item['in_ms']>800))
        choices.append((penalty, item))
    return [item for _,item in sorted(choices,key=lambda p:p[0])]


def frames(asset):
    """Round both edges inward on the 25 fps source clock."""
    first, stop = (asset['in_ms']+39)//40, asset['out_ms']//40
    # One-frame trims can snap back to source start in Resolve.
    return (2 if first==1 else first), stop


def verify_output(job, tracks):
    allowed = {r['path'].resolve():r for r in assets(job)}
    for track in tracks:
        if track.get('role') != 'sfx':
            continue
        item = allowed.get(Path(track['path']).resolve())
        version = track.get('sfx_source_version') or {}
        if (not item or version.get('sha256') != item['sha256']
                or track.get('sfx_reference') != 'original'):
            raise ValueError('音效原件未通过精选清单核对，已停止写入。')
        first, stop = frames(item)
        a, b = track['source_in_s'], track['source_out_s']
        if not (first/25 <= a < b <= stop/25 and
                abs((b-a)*25-track['record_length_frames']) < 1e-6):
            raise ValueError('音效超出已试听区间，已停止写入。')
        track['sfx_audition'] = dict(collection=collection()['collection'], number=item['number'],
                                     source_ms=[item['in_ms'],item['out_ms']])
