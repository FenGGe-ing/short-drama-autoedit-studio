"""Turn planned music ramps into editable keys before building the rest of an episode."""
from . import clips, finished_bin, source_bins, volume_keys
from .state import check, check_cancel
if __package__ == 'native':
    from music_envelope import compact_music
else:
    from ..music_envelope import compact_music


def plan_for_write(app, pool, plan, facts, selected, skipped):
    """Do this after gain/SFX decisions. Keep the signed plan and any retry intact."""
    unchanged = (plan, selected, skipped)
    if plan.get('music_volume_keys') != 1:
        return *unchanged, None
    original = plan['audio']
    folded = compact_music(original)
    keyed = [r for r in folded if 'gain_envelope' in r]
    if not keyed:
        return *unchanged, None
    if not volume_keys.supported(app, pool):
        return *unchanged, '本机达芬奇未核实音量关键帧格式，保留配乐交叉淡化。'
    if any(facts[clips.file_key(r['path'])]['fps'] != 25 for r in keyed):
        return *unchanged, '配乐源时钟与 25 帧不一致，保留配乐交叉淡化。'

    # Some effects were evaluated on an isolated A1. They are addressed by
    # indices in the full interleaved list, including any skipped effects.
    def others(rows):
        return {i: row for i, row in enumerate(rows) if row.get('role') != 'music'}
    prior, current = others(original), others(folded)
    check(list(prior.values()) == list(current.values()), '合并配乐时音效记录发生改变')
    index = dict(zip(prior, current))
    check(set(selected or ()) | set(skipped) <= set(index), '音效选择编号与合并前配乐计划不符')
    mapped = None if selected is None else {index[i]: row for i,row in selected.items()}
    return dict(plan, audio=folded), mapped, {index[i] for i in skipped}, None


def install_episode(app, project, draft, rows, work, job, folder, sources, facts):
    """Only the new episode's own keyed music is present on the staging DRT.

    Preserve the episode bin and media IDs. The rest of the timeline (including
    subtitles, linked pictures, dialogue, effects and tail) is added afterwards.
    """
    from subtitle_proofread import snapshot as draft_state

    keyed = [row for row in rows if 'gain_envelope' in row]
    check(keyed, '配乐草稿不含音量曲线')
    guard = job.get('_native_guard', lambda: None)
    register = job['_native_register']
    uid = draft.GetUniqueId()
    episode = draft.GetName()
    pool = project.GetMediaPool()
    def on(timeline_id):
        guard()
        volume_keys._selected(project, timeline_id)
    def active():
        on(uid)
        check_cancel(job, work)
    active()
    finished_bin.verify(pool, draft, job['_finished_bin'])
    source_bins.require_selected(pool, folder)
    for row in keyed:
        source = clips.file_key(row['path'])
        check(not clips.addressed_item(draft, row), '配乐草稿已有其他声音')
        clips.append(draft, pool, sources[source], row, facts[source], guard=active)
    active()
    before = draft_state(draft)
    before_media = set(source_bins.members(folder))
    original_item = draft.GetMediaPoolItem().GetUniqueId()
    def validate(candidate):
        on(candidate.GetUniqueId())
        check(draft_state(candidate) == before, '音量曲线副本的音轨、片段或时间线属性不符')
        check(set(source_bins.members(folder)) == before_media | {candidate.GetMediaPoolItem().GetUniqueId()},
              '导入配乐曲线创建了额外素材或改变了分集媒体夹')
        for row in keyed:
            item = check(clips.addressed_item(candidate, row), '关键帧副本缺少原配乐')
            path = clips.file_key(row['path'])
            check(item.GetMediaPoolItem().GetUniqueId() == sources[path].GetUniqueId(),
                  '配乐曲线不再引用本集原件')
            clips.validate(item, candidate, row, facts[path])

    def prepared(candidate):
        register('music_candidate', candidate)
    candidate, receipt = volume_keys.replace_draft(
        app, project, draft, keyed, work, guard, validate, prepared=prepared)
    new = candidate.GetUniqueId()
    on(new)
    check_cancel(job, work)
    finish = finished_bin.place(pool, candidate, folder, lambda: on(new),
                                job.get('_protected_media_uids', ()))
    check(finish['media_uid'] != original_item, '曲线副本和原草稿媒体身份相同')
    on(new)
    check(project.SetCurrentTimeline(draft), '无法核实待撤回的本次配乐草稿')
    active()
    finished_bin.verify(pool, draft, job['_finished_bin'])
    check(draft.GetName() == episode and draft.GetMediaPoolItem().GetUniqueId() == original_item
          and draft_state(draft) == before, '配乐草稿已改变，已保留两条时间线')
    active()
    check(project.SetCurrentTimeline(candidate), '无法选择已通过核对的配乐副本')
    on(new)
    check_cancel(job, work)
    finished_bin.verify(pool, candidate, finish)
    volume_keys.check_unused(project, draft)
    on(new)
    check(pool.DeleteTimelines([draft]), '无法回收本次临时配乐草稿，已保留现场')
    on(new)
    ids = volume_keys._catalog(project)
    check(uid not in ids and new in ids, '无法确认临时配乐草稿已撤回')
    check(candidate.SetName(episode) and candidate.GetName() == episode, '无法命名配乐分集副本')
    job['_finished_bin'] = finish
    register('music_commit', candidate)
    on(new)
    # These proofs belong to media read on the final timeline. Refresh the
    # scope of the identity cache without permitting a different media UID.
    for row in rows:
        if 'library_identity' in row:
            proof = row['library_identity']
            check(proof['timeline_uid'] in (uid, new), '虚拟库配乐凭据不属于本次时间线')
            proof['timeline_uid'] = new
    source_bins.require_selected(pool, folder)
    return candidate, receipt
