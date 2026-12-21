"""Sound identities and timing choices drawn from finished Resolve timelines."""
import os
from pathlib import Path
import re


def _variant(asset_id, catalog_id, filename, sha256, family, uses, shape, avoid, seconds):
    return dict(id=asset_id, catalog_id=catalog_id, label=filename, sha256=sha256, family=family,
                uses=uses.split(), shape=shape, avoid=avoid, seconds=seconds)


# SHA-256 identifies the recording across catalog aliases and moved folders.
# The short IDs are used in Qwen responses and in the native verification receipt.
# Seconds are fallback pacing hints for sustained material without a clear decay.
VARIANTS = (
    _variant('hit_dreamy3',28147,'67 Dreamy Hit 3.mp3','32f3b7c3e4541ad6df753dede7188f09eed5e8c450f702369fa4966b18edbbd9',
             'hit','shock_line key_line reaction_turn','清亮的金属单响带细回声，只贴已证实的好消息或得奖反应',
             '威胁、决心、坏消息、尚不知喜忧的揭晓',1.12),
    _variant('hit_essential',27968,'10 Essential Hit 10.mp3','b392edaaf5efcb5758b865659af99a153f3b8970b499254134f06d6410e1b2a8',
             'hit','key_line pressure_hit shock_line','干脆的单击，落在实际转变的字音',
             '拖在下句对白上，或拿连续敲击凑力度',1.00),
    _variant('hit_trailer24',374,'Trailer Hit 24.wav','c585d4748102c60b359321fd7e33186e0b7fc117510a99965051bfa0a16c2f74',
             'hit','pressure_hit shock_line reaction_turn','重低频和较长衰减，给真正改变局势的重拍',
             '轻微反应、共鸣、紧接的关键对白',1.50),
    _variant('drum_arrival',154,'鼓－霸气.wav','d8a237c056f80ee48f13ee91d456ce42467035f2672ab666dfaa10a4df0ecc73',
             'drum','entrance','先有短预卷，主鼓落在威胁人物真正露面或现场注意力切换',
             '普通登场、回切到已在场人物、靠片名猜反派',1.20),
    _variant('drum_mass',29661,'LBGJ Big drum.wav','f9c536ced0b364833e5017892aab925e59492f428db2a14bd1a4ec82e853f9b6',
             'drum','entrance','更直接的低鼓，适合没有长预卷的压场现身',
             '平常脚步、仅切换机位',1.20),
    _variant('ding_dream',29811,'梦幻叮.mp3','a145abf499c34da375c6aecf1d2a61a3ed787b5934a7eaf5f35421a4be1a265e',
             'ding','clue_ding','清亮窄峰，贴道具第一次可认出意义或用途改变',
             '每次出现同个道具、没有新信息的手部动作',.92),
    _variant('whoosh_short',27413,'唰1 (fcp2).wav','716f1e83da871e11eb7f75af8b417d8fd0ca4954ca5bd9782ab86105630f50ca',
             'whoosh','visual_transition reaction_turn','短掠过，扫势顶点贴明显位移的抵达帧',
             '普通对话切脸、没有可见动势',1.00),
    _variant('whoosh_regular',27423,'常规woosh14 (fcp2).wav','d1f3b8b015a14d591f074cda7ebe35c84e1c59fe36933cfeefcc5d71b2258ffa',
             'whoosh','visual_transition reaction_turn','较长扫势，给观众确实跨过时空、朝向或注意力变化',
             '代替台词重击，或盖下一个词',1.45),
    _variant('whoosh_draw',27870,'01 Air Dock.mp3','c851bb428ce8c1e1a9ce31d697cd91b0dc672abc4c870d81bf834db2330c4d58',
             'whoosh','reaction_turn visual_transition inner_drop','较低的空气动势，用在注意力向内收紧、带预卷的转折',
             '没有铺垫空间的短对话切点',2.60),
    _variant('drop_note',977,'16 Note Hit B.wav','364ecf528f327aad9cb44b2763d281503b6a2c417a3386b515d76ce8d3813966',
             'drop','inner_drop reaction_turn','低音像一粒音符落下，带空旷的余响，给人物内心突然一沉',
             '普通停顿、喜讯、具体物件动作',1.32),
    _variant('hit_knock',985,'24 Clap Hit A.wav','c546777ac2fb587062ad60aea12d12682f8ef227404fc1f4b000027560a47344',
             'hit','key_line reaction_turn pressure_hit','短而实的一记低叩，有清楚的起音，贴戳破、鄙夷或反问落定后的空隙',
             '庆祝、打人或敲门动作、需要铺开的长势',1.05),
    _variant('hit_impact',360,'Trailer Hit 10.wav','e1aa28ef724d9c0864fd62d7cc2d8ef356baacd2713ee9a2ae21e32c8dfae43a',
             'hit','pressure_hit shock_line','沉重的低频撞击后留出空间感，留给局势翻转或重大威胁',
             '轻微惊讶、对白连着说、日常物件碰撞',1.60),
    _variant('whoosh_snap',27709,'空气whoosh 快速4.aac','9d362987ad223a632d1196abab5b27eef5422f2d27ece1e65e5824b4a0ae84f6',
             'whoosh','reaction_turn visual_transition','短、紧、迅速收住，贴视线或注意力骤然转移的抵达点',
             '例行切脸、没有认知变化的动作',.64),
    _variant('combo_glitch',27728,'故障whoosh重击带回响拖尾.aac','1696dd97a12faef076f56e65adc1bf88af90646dcbce307e58f5159971178128',
             'whoosh_hit','reaction_turn visual_transition','库内备选，必须同时有可辨认的扫势和扫后第二拍',
             '单个台词字、静止反打、已压住的人重复挣扎',1.50),
    # These options are for the script-pair pass. The visual model's compact
    # palette and its cached judgments stay independent of dialogue voicing.
    _variant('hit_shadow',28028,'19 Undertone Hit 1.mp3','0e840a08f8d4d96971630b0a0ce28b5730ce3ba1dd51967a082cf0db93fbc55c',
             'hit','narrative','短促偏暗的叩击，适合被忽略的选择和反讽','强烈动作和喜讯',1.08),
    _variant('hit_clean',27992,'Sinematic - Hits and Impacts - Absolute Clean_01.wav',
             '913de19b556eb447ed8b8a523212122bb79b2dc1e9cd72bbdc2eea13af8734d9',
             'hit','narrative','有短预卷的低音，贴认知反转和情绪骤变','温暖回应或柔和闲谈',1.28),
    _variant('hit_deep',159,'CSDS BOOM Deep End.wav','41af9c44f5b1218d9e18679524c094414b855c6144195bf962fcea6ce4c71364',
             'hit','narrative','直接下沉的单次低音，给揭穿代价或立场逆转','日常解释和重复信息',1.36),
    # Library-only alternatives. They must be present in the selected source
    # and pass the same digest, waveform, spacing and mix checks as the first pick.
    _variant('hit_compact',27974,'17 Essential Hit 17.mp3','1be0d5e36cc4118726e46c29e4b47d8012dab1cb626f3bf45de837489663a6b3',
             'hit','reserve','低频单击，主要能量消退较快，适合报账或立场改变','喜讯和轻松回应',1.15),
    _variant('ding_clear',2104,'清脆叮.wav','4e3462e28a70b15a2e9746c8406143612eea5a9b442ec6640c81d226e9a57cba',
             'ding','reserve','短起音的清亮提示，给另一件已确认的新线索','反复展示或失败提示',1.1),
)


def bound_assets(job):
    """Bind verified recordings, including locally verified virtual-library equivalents."""
    if job.get('_favorite_sfx'):
        from sfx_favorites import assets
        return list(assets(job))
    from library_selection import verify_sha256
    from sound_library import normalized_name

    rows=[dict(path=job['sfx_file'])] if job.get('sfx_file') else job.get('sfx_candidates',())
    by_name={normalized_name(row['label']):row for row in VARIANTS}
    by_digest={row['sha256']:row for row in VARIANTS}
    bound={}
    registered=(job.get('_virtual_audio') or {}).get('sfx')
    checked={}
    for candidate in rows:
        if not isinstance(candidate,dict) or not candidate.get('path'):
            continue
        path=Path(candidate['path'])
        actual=candidate.get('sha256')
        canonical=candidate.get('canonical_sha256')
        if registered is not None:
            pair=registered.get(os.path.normcase(str(path)))
            if pair != (actual, canonical):
                continue
            hinted=by_digest.get(actual) or by_digest.get(canonical)
        else:
            # A name is only a lookup hint: full bytes must match the known
            # recording.  An unregistered claimed canonical ID is never proof.
            hinted=by_digest.get(actual) or by_name.get(normalized_name(path.name))
        if not hinted or hinted['id'] in bound:
            continue
        try:
            if registered is None:
                digest=verify_sha256(path.resolve(), hinted['sha256'], checked=checked)
                proof='sha256'
            else:
                digest=verify_sha256(path, actual, checked=checked)
                proof='sha256' if actual==hinted['sha256'] else 'verified_canonical'
        except (OSError,ValueError):
            continue
        bound[hinted['id']]=dict(hinted,path=path,source_sha256=digest,
                                 canonical_sha256=hinted['sha256'],identity_proof=proof)
    from sfx_hearing import representatives
    return ([bound[row['id']] for row in VARIANTS if row['id'] in bound]
            + representatives(rows, registered, set(by_digest)))


def model_palette(job):
    bound = bound_assets(job)
    if job.get('_favorite_sfx'):
        from sfx_favorites import representatives
        bound = representatives(bound)
    return [{key:row[key] for key in ('id','family','label','uses','shape','avoid')}
            for row in bound if not {'narrative','reserve'}.intersection(row['uses'])]


def adverse_claim(spot):
    """A charge against a person, or a charge shifted onto someone else."""
    text=spot.get('proof','')+spot.get('reason','')
    return bool(re.search(r'指控|污蔑|诬陷|栽赃|羞辱|欺骗|背叛|冒领|勒索|逼债|抵债|'
                          r'被.{0,4}(?:骗|坑|耍|害|出卖|抛弃)|'
                          r'(?:挂|记|算|扣|赖).{0,6}(?:账|帐|名下)|替.{0,4}(?:还债|背锅|顶罪)',text))


def financial_cost(spot):
    """A spoken price or cost needs a different tone from an award or windfall."""
    if spot.get('total_observation'):
        return True
    proof=spot.get('proof','')
    price=(re.search(r'[几多0-9零一二两三四五六七八九十百千]+[万亿](?:元|块|人民币)?$',spot.get('quote','')) and
           re.search(r'价格|消费|要价|标价|花费|价值|成本',proof+spot.get('reason','')))
    return bool(price or re.search(r'消费(?:总额|金额)|一共消费|合计金额|应付金额|欠[款债]|账单|负债|被罚|损失|亏损|破产',proof))


def confirmed_joy(spot):
    link=spot.get('script_link') or {}
    return bool(spot.get('award_response') or
                link.get('feeling')=='意外之喜' and link.get('bright_confirmed') is True)


def ranked_assets(bound, family, spot):
    role=spot['effect']
    selected=spot.get('asset_id')
    if family=='hit' and spot.get('corroboration')=='visible_activation':
        # A growing field of light can motivate a rise or swell. A dry knock
        # would invent a physical contact the picture did not establish.
        order=['hit_clean','hit_shadow','hit_body','hit_deep','hit_trailer24']
        options={row['id']:row for row in bound if row['family']==family}
        return [options[key] for key in order if key in options]
    if family=='hit' and financial_cost(spot):
        order=['hit_compact','hit_essential','hit_knock','hit_shadow','hit_clean','hit_trailer24','hit_dreamy3']
        options={row['id']:row for row in bound if row['family']==family}
        return [options[key] for key in order if key in options]
    if family=='hit' and not spot.get('script_link') and adverse_claim(spot):
        order=['hit_essential','hit_knock','hit_shadow','hit_clean','hit_deep','hit_trailer24','hit_impact']
        options={row['id']:row for row in bound if row['family']==family}
        if any(key in options for key in order):
            return [options[key] for key in order if key in options]
    if spot.get('script_link') and family=='hit':
        # A bell implies a reward. A sustained trailer hit implies danger.
        # Neither is a neutral substitute for a short, uncomfortable turn.
        warm=selected=='hit_dreamy3' and confirmed_joy(spot)
        if selected=='hit_dreamy3' and not warm:
            selected='hit_knock'
        order=[selected] if warm else list(dict.fromkeys([selected,'hit_knock','hit_shadow','hit_essential','hit_clean','hit_deep']))
        options={row['id']:row for row in bound if row['family']==family}
        return [options[key] for key in order if key in options]
    if spot.get('identity_correction'):
        selected='hit_essential'
    elif spot.get('award_response'):
        selected='hit_dreamy3'
    suitable=[row for row in bound if row['family']==family and role in row['uses']]
    return sorted(suitable,key=lambda row:row['id']!=selected)


def replacement_assets(bound,family,spot):
    """Same-purpose reserves only. Never turn an ordinary beat into a new cue."""
    from sfx_rhythm import worth_retrying

    if not worth_retrying(spot):
        return []
    order=[]
    if family=='ding' and spot['effect']=='clue_ding':
        order=['ding_clear']
    elif family=='hit' and not confirmed_joy(spot):
        order=['hit_compact','hit_knock','hit_shadow','hit_clean','hit_essential']
    options={row['id']:row for row in bound if row['family']==family}
    return [options[key] for key in order if key in options]


def unsuitable_tone(asset,spot,perception=None):
    """A bright, bell-like impact can imply success in an otherwise hostile exchange."""
    if (spot.get('corroboration')=='visible_activation' and asset
            and asset.get('id') in ('hit_knock','hit_compact','hit_essential')):
        return '渐亮没有证实实物接触，避免敲击式音色'
    if asset and asset.get('id')=='hit_impact' and (spot.get('strength',1)<2 or
            (spot.get('kind')=='speech' and spot.get('strength',1)<3) or
            spot.get('effect') not in ('shock_line','pressure_hit')):
        return '力度过大，保留给强烈的威胁或局势骤变'
    bright=asset and asset.get('id')=='hit_dreamy3'
    if not bright and not (perception and spot.get('family')=='hit' and
                           perception['brightness']>.8 and perception['low_fraction']<.10):
        return ''
    if spot.get('effect')=='pressure_hit' or spot.get('identity_correction') or adverse_claim(spot):
        return '当面施压改用干脆或低沉的击声，避开明亮的提示尾音'
    if financial_cost(spot) or re.search(r'受骗|受辱',spot.get('proof','')):
        return '报账或损失时优先用低频单击，避开易被误听为成功提示的音色'
    if bright and not confirmed_joy(spot):
        return '对白没有证实喜讯，避免给出奖励式提示'
    return ''


def placement_density(seconds, placed, *, model=None, decisions=None):
    """Describe actual placement without making each 40-second window a quota."""
    from collections import Counter

    placed=list(placed)
    windows=[]
    for number,start in enumerate(range(0,round(seconds*1000),40000)):
        a,b=start/1000,min(seconds,start/1000+40)
        actual=[event for event in placed if a<=event['second']<b]
        window=dict(first_s=a,last_s=round(b,3),seconds=round(b-a,3),written=len(actual),events=actual)
        if model is not None and decisions is not None:
            accepted=sum(a<=row['frame']/25<b for row in model)
            statuses=Counter(row['status'] for row in decisions if a<=row['record_frame']/25<b)
            reasons=Counter(row.get('reason','') for row in decisions
                            if a<=row['record_frame']/25<b and row['status']=='skipped')
            window.update(model_selected=accepted,by_status=dict(statuses),filtered_reasons=dict(reasons))
        windows.append(window)
    counts=Counter(event['asset_id'] for event in placed if event.get('asset_id'))
    return dict(seconds=round(seconds,3),window_seconds=40,written=len(placed),
                reused={asset:count for asset,count in counts.items() if count>1},windows=windows)


def timeline_placement(work, effects, seconds):
    """Report editable clip properties without claiming an output peak measurement."""
    from native.state import write

    events=[]
    accents=[]
    for row,spec in effects:
        first=row['at']
        events.append(dict(track_index=row['track'],record_frames=[first,first+row['duration']],
                           timeline_fps=float(row.get('timeline_fps',25)),path=str(row['path']),
                           clip_gain_db=row.get('gain_db'),sfx_peak_profile=spec['sfx_peak_profile']))
        if spec.get('sfx_editorial'):
            accents.append(dict(second=spec['attack_frame']/25,kind=spec['event_type'],
                                asset_id=spec.get('asset_id'),filename=Path(spec.get('library_source',row['path'])).name))
    write(Path(work)/'音效落点核对.json',dict(status='timeline_only',rendered=False,events=events,
                                           accent_density=placement_density(seconds,accents)))
