"""Local CLAP retrieval for registered *recordings*. No inference service or model at runtime."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import zlib

INDEX = Path(__file__).with_name('sfx_hearing_v1.json.gz')
DIGEST = 'c740af744809a8c507243cd0bbded15c958871e41c6ca88caa59315f0a62fe4a'


@dataclass(frozen=True)
class Sound:
    family: str
    reference: int
    similarity: int
    rise: int
    crest: int
    bass: int
    centroid: int
    length: int

    def evidence(self):
        return dict(method='clap_audio_v1', family=self.family, reference=self.reference,
                    cosine=self.similarity/1000, rise_ms=self.rise, crest_ms=self.crest,
                    bass_fraction=self.bass/1000, centroid_hz=self.centroid, duration_ms=self.length)

    def rank(self, strength=2):
        """Choose within the intended dynamics, before the live mix check."""
        if self.family == 'hit':
            target_bass = (800, 835, 940)[max(0, min(2, strength-1))]
            distance = abs(target_bass-self.bass) * .34
            distance += max(0, self.crest-300)*.15 + max(0, self.rise-110)*.40
        else:
            target_rise = (130, 250, 450)[max(0, min(2, strength-1))]
            distance = abs(target_rise-self.rise) * .35
            distance += max(0, self.bass-900)*.28
        return distance - self.similarity, self.length


@lru_cache(maxsize=1)
def index():
    """Null rows are known exclusions. An unknown local library still works."""
    try:
        with INDEX.open('rb') as stream:
            data = stream.read(1024*1024+1)
        if hashlib.sha256(data).hexdigest() != DIGEST:
            return {}
        payload = json.loads(gzip.decompress(data))
        if payload['version'] != 1 or not isinstance(payload['assets'],dict):
            return {}
        result = {}
        for key, row in payload['assets'].items():
            if not re.fullmatch('[0-9a-f]{64}', key):
                return {}
            if row is None:
                result[key] = None
            elif (isinstance(row,list) and len(row)==8 and row[0] in ('hit','whoosh') and
                  all(type(v) is int and v>=0 for v in row[1:]) and row[2]<=1000 and
                  row[5]<=1000 and row[7]<=6000):
                result[key] = Sound(*row)
            else:
                return {}
        return result
    except (OSError, EOFError, ValueError, KeyError, TypeError, RecursionError, zlib.error):
        return {}


def lookup(candidate, registered):
    """Return (in inventory, measured fit). Never trust an unbound alias."""
    actual = candidate.get('sha256')
    if not isinstance(actual, str) or len(actual) != 64:
        return False, None
    alias = candidate.get('canonical_sha256')
    if registered is not None and registered.get(os.path.normcase(str(candidate['path']))) != (actual, alias):
        return False, None
    data = index()
    if actual in data:
        return True, data[actual]
    if registered is not None and isinstance(alias, str) and alias in data:
        return True, data[alias]
    return False, None


def local_pool(candidates, registered):
    """Collect permitted hash-bound designs without opening the media."""
    from sound_library import _palette_match
    pool = {'hit': {}, 'whoosh': {}}
    for row in candidates:
        if not isinstance(row,dict) or not row.get('path'):
            continue
        _, sound = lookup(row, registered)
        if not sound:
            continue
        family, _ = _palette_match(row, registered=registered)
        if family == sound.family:
            pool[family][Path(row['path'])] = sound
    return pool


def scene_options(bank, spot, strength, before, after, avoid=(), limit=6):
    """Choose tone and rise within the room available around this beat."""
    by_character = {}
    seen = {bank[p] for p in avoid if p in bank}
    soft = strength==1 or spot.get('effect') in ('inner_drop','key_line')
    for path, sound in bank.items():
        if sound in seen or path in avoid:
            continue
        if sound.family=='whoosh':
            if sound.rise > before*40+60 or sound.crest < 70:
                continue
            quick = before < 12 or spot.get('effect')=='reaction_turn'
            weight = 1 if quick else strength
            extra = max(0,sound.crest-before*40)*.18
        else:
            weight = 1 if soft else strength
            # Short metal stabs can resemble a neutral impact to CLAP. A
            # small spoken turn needs a subdued tail as well as a fast onset.
            if soft and (sound.length>2700 or sound.centroid>500 or sound.rise>120):
                continue
            extra = (max(0,sound.crest-240)*.32+max(0,sound.length-1300)*.11) if soft else 0.
        score, duration = sound.rank(weight)
        extra += max(0,duration-sound.crest-after*40)*.021
        rank = (score+extra, duration, str(path).casefold())
        if sound not in by_character or rank < by_character[sound][0]:
            by_character[sound] = rank, path
    selected=[]
    for _,path in sorted(by_character.values()):
        if path.is_file():
            selected.append(path)
            if len(selected)>=limit:
                break
    return selected


def representatives(candidates, registered, reserved):
    """Offer a few distinct alternatives to the LLM, verified before the prompt.

    The rest remain available during placement. Do not put an entire catalog,
    machine-local filenames or untrusted free text in the model context.
    """
    if registered is None:
        return []
    from library_selection import verify_sha256
    from sound_library import _palette_match

    pools = {}
    for row in candidates:
        if not isinstance(row,dict) or not row.get('path'):
            continue
        _, sound = lookup(row, registered)
        if not sound or row['sha256'] in reserved or row.get('canonical_sha256') in reserved:
            continue
        family, _ = _palette_match(row, registered=registered)
        if family != sound.family:
            continue
        if family == 'hit':
            if sound.bass > 955 or sound.crest > 470 or sound.rise > 170:
                continue
            slot = 'hit_body'
        elif sound.rise >= 310 and sound.crest >= 525:
            slot = 'whoosh_rise'
        else:
            continue
        pools.setdefault(slot, []).append((sound, row))
    result = []
    for slot, choices in sorted(pools.items()):
        sweep = slot == 'whoosh_rise'
        choices.sort(key=lambda pair: (pair[0].rank(3 if sweep else 2), pair[1]['sha256']))
        for sound, row in choices[:4]:
            path = Path(row['path'])
            try:
                digest = verify_sha256(path, row['sha256'], checked={})
            except (OSError, ValueError):
                continue
            bass = '低频厚' if sound.bass>=850 else '低音带中频'
            shape = f'{bass}，约 {sound.rise} 毫秒升起。'
            shape += '扫势渐强，顶点贴视角改变' if sweep else '撞击有分量，贴紧迫的局势转变'
            result.append(dict(id=slot, path=path, sha256=digest, source_sha256=digest,
                               canonical_sha256=row['canonical_sha256'], identity_proof='clap_audio_v1',
                               label='渐强扫风' if sweep else '短促重击', family=sound.family,
                               uses=['reaction_turn','visual_transition'] if sweep else ['shock_line','pressure_hit'],
                               avoid='普通切脸、平静对话、具体动作拟音', shape=shape,
                               seconds=1.45, catalog_id=None, measured_candidate=True))
            break
    return result
