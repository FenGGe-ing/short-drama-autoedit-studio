"""Transfer an independently scored draft to a verified native DRT copy."""
from copy import deepcopy
import math

from native import clips, volume_keys
from native.state import CancelledError, check
from score_timeline import (UnsafeScoreEdit, compare_copy, fingerprint, inspect, project_timeline,
                            rate, verify_preserved)


def compact_for_copy(app, pool, specs, facts, state, *, verified_clock):
    """Only a fresh, measured body ramp may request the two-draft operation."""
    from music_envelope import compact_music

    check(not any('gain_envelope' in spec for spec in specs), '独立配乐仅可合并本次生成的音量段')
    compact = compact_music(specs)
    targets = [s for s in compact if 'gain_envelope' in s]
    if not targets:
        return specs, ''
    if (not verified_clock or rate(state['fps']) != 25
            or any(facts[clips.file_key(s['path'])].get('fps') != 25 for s in targets)):
        return specs, '未核实原曲和时间线均为 25 帧，保留配乐分段及对白避让'
    if not volume_keys.supported(app, pool):
        return specs, '当前达芬奇未核实音量关键帧支持，保留配乐分段及对白避让'
    return compact, ''


def _catalog(project):
    """Bind each timeline to its own pool item. Never use a display name as identity."""
    found = {}
    for i in range(1, project.GetTimelineCount()+1):
        timeline = project.GetTimelineByIndex(i)
        uid = check(timeline and timeline.GetUniqueId(), '无法核对工程时间线身份')
        media = timeline.GetMediaPoolItem()
        media_uid = check(media and media.GetUniqueId(), '无法核对时间线的媒体池身份')
        check(uid not in found, '工程中有重复时间线身份')
        found[uid] = (media_uid, timeline.GetName())
    check(len({item[0] for item in found.values()}) == len(found), '时间线的媒体池身份出现冲突')
    return found


def _items(state):
    return (item for track in state['tracks'] for item in track['items'])


def added_rows(state, editor, rows):
    """Identify newly appended rows by their original IDs *and* exact addresses."""
    by_address = {clips.row_address(row): row for row in rows}
    check(len(by_address) == len(rows) == len(editor.added), '新增音频没有唯一的轨位和起点')
    result = {}
    for item in _items(state):
        uid = item['uid']
        if uid in editor.added:
            check(editor.written.get(uid) == item, '新增音频在核对时发生变化')
            key = (item['kind'], item['track'], item['start'] - state['start_frame'])
            row = check(by_address.pop(key, None), '新增音频的实际位置已改变')
            check(item['end']-item['start'] == row['duration'], '新增音频长度已改变')
            if 'sfx_item_uid' in row:
                check(row['sfx_item_uid'] == uid, '音效原文件的剪点身份已改变')
            result[uid] = row
    check(not by_address and set(result) == editor.added, '未完整核对本次新增的音频')
    return result


def _match_copy(before, after, added):
    """Prove a bijection without learning protected attributes from the candidate."""
    adjusted = deepcopy(after)
    mapping = {}
    addresses = set()
    for old, new in zip(_items(before), _items(adjusted), strict=True):
        uid = old['uid']
        address = tuple(old.get(k) for k in ('kind', 'track', 'start', 'end', 'text', 'path'))
        check(address not in addresses, '配乐副本有无法唯一核对的重合剪点')
        addresses.add(address)
        mapping[uid] = new['uid']
        row = added.get(uid)
        if row is None or 'gain_envelope' not in row:
            continue
        # DRT can round the SDK scalar or set the volume-enable flag. Only the
        # newly automated clips get this tolerance. The DRT verifier separately
        # checks every point and the untouched native audio filters.
        for item in (old, new):
            gain = item['gain']
            check(type(gain) in (int, float) and math.isfinite(gain)
                  and abs(gain-row['gain_db']) < .02, '配乐曲线的首档音量与计划不符')
            props = item['properties']
            if 'AudioVolume' in props:
                check(not isinstance(props['AudioVolume'], bool)
                      and abs(float(props['AudioVolume'])-row['gain_db']) < .02,
                      '配乐曲线的音量属性与计划不符')
        if 'AudioVolumeEnabled' in new['properties'] or 'AudioVolumeEnabled' in old['properties']:
            check(new['properties'].get('AudioVolumeEnabled') is True, '配乐音量在导入后被禁用')
        new['gain'] = old['gain']
        for key in ('AudioVolume', 'AudioVolumeEnabled'):
            new['properties'].pop(key, None)
            if key in old['properties']:
                new['properties'][key] = old['properties'][key]
    compare_copy(before, adjusted)
    check(len(mapping) == len(addresses) == len(set(mapping.values()))
          and all(uid and other and (uid == other or other not in mapping)
                  for uid, other in mapping.items()), '配乐副本的剪点身份无法一一对应')
    return mapping


def _rebind(editor, mapping, candidate):
    """Project the original preservation baseline into B's ID space."""
    check(not editor.removed.intersection(mapping.values()), '已移除的片段身份被复用')
    baseline = deepcopy(editor.baseline)
    for item in _items(baseline):
        if item['uid'] not in editor.removed:
            item['uid'] = mapping[item['uid']]
    added = {mapping[key] for key in editor.added}
    isolation = {mapping[key]: values for key, values in editor.isolation.items()}
    verify_preserved(baseline, candidate, editor.removed, added, isolation, editor.enabled, editor.created)
    written = {r['uid']: deepcopy(r) for r in _items(candidate) if r['uid'] in added}
    return dict(baseline=baseline, added=added, written=written, isolation=isolation,
                _baseline_ids={r['uid'] for r in _items(baseline)}, draft_fingerprint=fingerprint(baseline))


def check_retirement(project, draft, uid, media_uid, name):
    volume_keys.check_unused(project, draft)
    check(draft.GetUniqueId() == uid and draft.GetMediaPoolItem().GetUniqueId() == media_uid
          and draft.GetName() == name, '回收前配乐副本的身份发生变化')


def replace_for_copy(editor, app, manager, project, source, draft, bins, rows, facts, select):
    """Validate B while A is intact. Never let the one-draft rollback guess an owner."""
    pool = project.GetMediaPool()
    old_id = editor.draft_id
    swap = {}

    def guard():
        editor.cancel()
        active = project_timeline(manager, editor.project_id)
        if active.IsRenderingInProgress():
            raise UnsafeScoreEdit('达芬奇正在渲染，已暂停配乐副本切换')

    def selected(uid):
        guard()
        active = project.GetCurrentTimeline()
        check(active and active.GetUniqueId() == uid, '配乐曲线核对期间时间线已切换')

    def prepared(candidate):
        uid = candidate.GetUniqueId()
        check(uid and uid not in catalog, '曲线副本不是本次新建的时间线')
        editor.curve_transfer.update(candidate_uid=uid)
        editor.register('curve_imported')

    def validate(candidate):
        uid = candidate.GetUniqueId()
        selected(uid)
        check(uid == editor.curve_transfer['candidate_uid'] and not swap, '配乐曲线副本登记不符')
        media_id = candidate.GetMediaPoolItem().GetUniqueId()
        expected = {**catalog, uid: (media_id, candidate.GetName())}
        check(_catalog(project) == expected, '导入配乐曲线时工程中的时间线身份发生变化')
        state, items = inspect(project, candidate)
        mapping = _match_copy(initial, state, added)
        changes = _rebind(editor, mapping, state)
        for old, row in added.items():
            target = items[mapping[old]]
            clips.validate(target, candidate, row, facts[clips.file_key(row['path'])])
        selected(uid)
        swap.update(uid=uid, media_id=media_id, catalog=expected, mapping=mapping,
                    changes=changes, fingerprint=fingerprint(state))

    # Once import starts, an error can leave 0, 1 or 2 drafts. An ordinary
    # error handler must never reclaim a timeline from stale single-copy state.
    editor.curve_pending = True
    try:
        selected(old_id)
        catalog = _catalog(project)
        check(old_id != editor.source_id and draft.GetUniqueId() == old_id
              and catalog[old_id] == (bins.draft_item_id, editor.draft_name)
              and source.GetUniqueId() == editor.source_id, '配乐草稿或源时间线身份不符')
        initial, _ = inspect(project, draft)
        verify_preserved(editor.baseline, initial, editor.removed, editor.added, editor.isolation,
                         editor.enabled, editor.created)
        added = added_rows(initial, editor, rows)
        prior = fingerprint(initial)
        editor.curve_transfer = dict(scratch_uid=old_id, scratch_media_uid=bins.draft_item_id,
                                     scratch_fingerprint=prior)
        editor.register('curve_importing')
        candidate, receipt = volume_keys.replace_draft(app, project, draft, rows, editor.work, guard,
                                                        validate, prepared=prepared)
        uid = swap['uid']
        selected(uid)
        check(candidate.GetUniqueId() == uid and candidate.GetMediaPoolItem().GetUniqueId() == swap['media_id']
              and type(receipt.get('clips')) is int and type(receipt.get('keyframes')) is int
              and receipt['clips'] == sum('gain_envelope' in r for r in rows)
              and receipt['keyframes'] == sum(len(volume_keys.key_points(r)) for r in rows if 'gain_envelope' in r),
              '配乐曲线回读凭据不完整')
        editor.curve_transfer.update(candidate_media_uid=swap['media_id'],
                                     candidate_fingerprint=swap['fingerprint'], **receipt)
        editor.register('curve_verified')
        editor.verify_source(manager, project, source, uid, '写入配乐曲线期间源时间线发生变化')
        selected(editor.source_id)
        select(project, draft, editor.source_id, '无法复核旧配乐草稿', manager=manager)
        selected(old_id)
        check(fingerprint(inspect(project, draft)[0]) == prior, '旧配乐草稿在曲线导入期间发生变化')
        select(project, candidate, old_id, '无法返回已核对的配乐曲线副本', manager=manager)
        selected(uid)
        check(fingerprint(inspect(project, candidate)[0]) == swap['fingerprint'],
              '已核对的配乐曲线副本又发生变化')
        check(_catalog(project) == swap['catalog'], '回收草稿前工程时间线身份发生变化')
        check_retirement(project, draft, old_id, bins.draft_item_id, editor.draft_name)
        selected(uid)
        check(pool.DeleteTimelines([draft]), '无法回收本次配乐草稿')
        selected(uid)
        check(_catalog(project) == {k: v for k, v in swap['catalog'].items() if k != old_id},
              '回收配乐草稿后的时间线清单不符')
        # Only the proved B may now be archived, renamed and saved. Retain
        # the verified audio folder and original-source media identities.
        for name, value in swap['changes'].items():
            setattr(editor, name, value)
        editor.draft_id, editor.draft_name = uid, candidate.GetName()
        bins.draft_item_id = swap['media_id']
        for old, row in added.items():
            if 'sfx_item_uid' in row:
                row['sfx_item_uid'] = swap['mapping'][old]
            if 'library_identity' in row:
                row['library_identity'] = dict(row['library_identity'], timeline_uid=uid)
        editor.curve_transfer['scratch_retired'] = True
        editor.curve_rows = rows
        editor.register('curve_adopted')
        editor.curve_pending = False
        return candidate, receipt
    except (UnsafeScoreEdit, CancelledError):
        raise
    except Exception as error:
        raise UnsafeScoreEdit(f'无法安全切换配乐曲线副本，已保留现场 · {error}') from error
