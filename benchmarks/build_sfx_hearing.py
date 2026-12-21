"""Build the portable, path-free shortlist from measured sound, with no network.

Run with a local inventory JSON, directory of measured blocks keyed by SHA-256,
the reference NPZ (ids and repeatpad embeddings) and the destination .json.gz.
The references are excerpts, not the full-length recordings in the inventory.
No audio samples, captions, embeddings or absolute paths enter the output.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np

# Reference IDs belong to the 43 human-reviewed, anonymised clips. Other
# recordings in that set are hard negatives for these two design functions.
EXEMPLARS = {'hit': (3, 4, 9, 14, 15, 16, 38, 42), 'whoosh': (0, 2, 19, 20, 24)}
GROUPS = {'hit': ('打击与重音', '重低频与冲击'), 'whoosh': ('转场与动势', '挥动与掠过')}
AVOID = re.compile(
    r'兵器|刀|剑|枪|挥拳|衣|开门|关门|踢|脚步|撞车|爆炸|器械|耳光|车|卡通|搞笑|鼓掌|风铃|人声|'
    r'火焰|着火|燃烧|扫地|动物|狗叫|雨声|鸟叫|字幕|片尾|片头|循环|提示音|雷声|魔法|掌声|液体|'
    r'slap|metal|punch|sword|blood|knife|blade|bullet|kick|cartoon|gun|door|crash|vocal|'
    r'thunder|machine|drill|motor|clothes|explosion|glass|fire|tiger|monster|dragon|robot|scream|'
    r'重物|击中|锤|开场|预告片|甩|驶过|挥棒|金粉|科幻|摩擦|水下|号角|鼓|'
    r'flame|cape|drum|moto|fly|howl|heartbeat|laser|wood|foley|smash|mecha|water|alarm|siren|whistle|train|electri|sci.?fi|reverse', re.I)
HASH = re.compile('[0-9a-f]{64}')

# The nearest reference identifies a sound family. The anonymous listening
# pass also checked whether one perceived attack could carry a spoken beat.
# Reject only the reviewed recordings and matched copies, never a filename.
REVIEWED_OUT = frozenset((
    '43a1f4224711b06f7770312d28bb9a09cfa173e28d700eb761a054d556ad8d73',  # 多次可辨回弹
    '4bd0612ae8f94ccd51e9013bf8ceadf3694709d78827ff9d492863acf285e791',  # 多次可辨回弹
    '678573a181e28f3035759242ed245485cc20d667c14396d85e9f78da324588e5',  # 多次可辨回弹
    '71f89955dd0207f8090a7aafe74047ef1609f63a844de9c8988a948a37bb9ce0',  # 多次可辨回弹
    'c719ca03fd1599b147c3e91a94f10796b5cc8f571003f3caa43807d6162ceb6f',  # 多次可辨回弹
    'd75beb8e7852611acde6538b71cef5cf2e8163b15c1336dc1f3b29121cfeac16',  # 多次可辨回弹
    'e14bc14e565deb2ae1d03384d768cbcd1d7677caf66ec2708c3d18b290c9fb33',  # 多次可辨回弹
    'f8f1ae842e2aba4bef192909345c2796c9679477d6b9075c3e847f56dcfe41e7',  # 多次可辨回弹
    '1f34b2fd8c5d0cafc40b2f07a09cb83382c381c41032914b98bc559c33defe9d',  # 金属鸣响突出
    '2df2d1975fb215e13e9f51e9f3bdba87b9ce3e1ce915f7a845025a70cee4db22',  # 金属鸣响突出
    '42ead8a0cb59c6eb7c223d91b3965c0d9f445c593d1431678014b96d4cf224cc',  # 金属鸣响突出
    '50c50e7dd4f909a0aa1a3376e330ecab28169360b15406a16aef57247427b302',  # 金属鸣响突出
    '62e90f9e8e1f7d778a024ae6c1278fa1485890080f4ebf77827e618dde811c47',  # 金属鸣响突出
    'a0ad319aa62ad8260c02bd10057dc5dc5af2bc84ad25892e537c80dd641420c6',  # 金属鸣响突出
    'a67051e4356a591e1bee550f20749b0c101c45388c09c58f19c2636bc94aba10',  # 金属鸣响突出
    'ed5ce102bcbc8d95e6225fc489bd324b9a7a6d471e60833180f6d92c9e5599f3',  # 金属鸣响突出
    'f8f0afed248c29228e9b29ba7f01777ba1fb509b452ea2540418e518f8203411',  # 金属鸣响突出
    '21f6ead9c2d00640156107a3c620dd01e4ee90ad90c0f812e0d365ca82ce0cda',  # 拟音感或带额外冲撞
    '2eb9c553959dea78141e3195ff55d54c9cad40627b4b0929aa36f04c40fa31ef',  # 拟音感或带额外冲撞
    '624de0c40d471a958e2c5628521d7c00fb9c04e9bcabfe190dd3ac8df4a3b1fd',  # 拟音感或带额外冲撞
    '831b5de76f5e042a9c33961599935df07f548405e2e0b05a2ab587e3baa595ad',  # 拟音感或带额外冲撞
    '9b413ec02776bbe3043b9c1637a79a8d999c2dc041bbb55d8ae87fe8f0f33917',  # 拟音感或带额外冲撞
    'a83c66af34356a70301352eb0c198d32f6e437aec818f6eff7d5fafe46f0928e',  # 拟音感或带额外冲撞
    'af9a43449c8c178532b402877b529cd3a15e2952aa54fdf169d7a585ef7a76b9',  # 拟音感或带额外冲撞
    'cc8bc4a1a8afa77cd7302486445b30d0632999a63e4b4237d3e22eed5eafedb3',  # 拟音感或带额外冲撞
))


def read(p):
    return json.loads(p.read_bytes())


def tag(row, block, similarities, ids):
    if row['sha256'] in REVIEWED_OUT:
        return None
    category = row['cat']
    duration = category.get('duration_sec') or 0.
    name = Path(row['path']).stem
    stats = block['stats']
    if stats.get('status') != 'ok' or not .15 <= duration <= 6 or AVOID.search(name):
        return None
    m = stats['measurements']
    peak = m['rms_peak_time_s']
    rise = m['rise_10_90_ms']
    bass = m['low_energy_fraction']
    hz = m['spectral_centroid_hz']
    if None in (peak, rise, bass, hz) or peak > 1.55 or hz > 6000:
        return None
    first = ids[int(np.argmax(similarities))]
    family = next((k for k, group in EXEMPLARS.items() if first in group), None)
    if family is None:
        return None
    if (category.get('category'), category.get('subcategory')) != GROUPS[family]:
        return None
    best = max(similarities)
    other = max(s for s, i in zip(similarities, ids) if i not in EXEMPLARS[family])
    # Distinctive sweep shape is required even for a file called "whoosh".
    # The native worker independently decodes, verifies and measures it again.
    if family == 'whoosh':
        if best < .70 or best - other < .065 or rise < 45 or peak < .11:
            return None
        if re.search(r'重击|撞击|打击|impact|[^a-z]hit\b', name, re.I):
            return None
    elif best < .68 or best - other < .055 or peak > .78 or rise > 300 or bass < .12:
        return None
    elif re.search(r'wh?oo+sh|swoosh|扫风|掠过|转场|唰', name, re.I):
        return None
    # Quantized values describe the source prefix, not the timeline excerpt.
    return [family, first, int(round(best*1000)), int(round(rise)), int(round(peak*1000)),
            int(round(bass*1000)), int(round(hz)), int(round(duration*1000))]


def build(rows, blocks, references):
    table = {}
    ids = list(map(int, references['ids']))
    assert len(set(ids)) == len(ids) == 43
    assert all(set(group).issubset(ids) for group in EXEMPLARS.values())
    vectors = references['repeatpad']
    assert vectors.shape == (len(ids), 512) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=-1), 1., atol=1.e-4)
    for row in rows:
        digest = row['sha256']
        assert HASH.fullmatch(digest) and digest not in table
        table[digest] = None
        path = blocks / (digest + '.json')
        if not path.exists():
            continue
        block = read(path)
        assert block['sha256'] == digest
        embedding = np.asarray(block['vector'], dtype=np.float64)
        assert embedding.shape == (512,) and abs(np.linalg.norm(embedding) - 1) < 1.e-4
        table[digest] = tag(row, block, vectors @ embedding, ids)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inventory', 'blocks', 'references', 'destination'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with np.load(args.references, allow_pickle=False) as refs:
        table = build(read(args.inventory), args.blocks, refs)
    body = json.dumps(dict(version=1, assets=table), sort_keys=True, separators=(',', ':')).encode('ascii')
    assert args.destination.name.endswith('.json.gz')
    args.destination.write_bytes(gzip.compress(body, mtime=0))
    print(len(table), Counter(v[0] if v else 'withheld' for v in table.values()), args.destination.stat().st_size)
