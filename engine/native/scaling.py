"""Apply the requested media-pool multiplier and verify it on each saved timeline."""
from pathlib import Path

from .state import check


def new_report(job):
    enabled = job.get('super_scale_enabled', True)
    multiplier = job.get('super_scale_multiplier', 2)
    if type(enabled) is not bool or type(multiplier) is not int or multiplier not in (2, 3, 4):
        raise ValueError('480 素材超级缩放开关须为布尔值，倍数须为 2、3 或 4。')
    return dict(enabled=enabled, multiplier=multiplier, sources=[])


def native_value(value):
    # Some Resolve bridges return numeric properties as decimal strings.
    return int(value.strip()) if isinstance(value, str) and value.strip().isdecimal() else value


def apply(report, path, clip, role):
    from super_scale import apply_default_480p_super_scale

    target = report['multiplier'] if report['enabled'] else 1
    result = apply_default_480p_super_scale(clip, multiplier=target)
    report['sources'].append(dict(
        path=str(path), role=role, resolution=result['native_resolution'],
        eligible=result['classification']['eligible'],
        initial=native_value(result['before']['Super Scale']),
        applied=native_value(result['after']['Super Scale'])))


def verify(timeline, report, stage):
    rows = {Path(row['path']).resolve(): row for row in report['sources']}
    observed = set()
    seen_clips = set()
    # Generated timelines place the camera clips and derived hold on V1;
    # the template overlay on V2 keeps its own settings.
    for item in timeline.GetItemListInTrack('video', 1) or []:
        clip = check(item.GetMediaPoolItem(), '核对超级缩放时未找到原素材')
        uid = check(clip.GetUniqueId(), '核对超级缩放时无法识别素材')
        if uid in seen_clips:
            continue
        seen_clips.add(uid)
        props = clip.GetClipProperty()
        path = Path(check(props.get('File Path'), '核对超级缩放时未读取到素材路径')).resolve()
        check(path in rows, f'超级缩放核对发现计划外的素材：{path}')
        row = rows[path]
        actual = native_value(props.get('Super Scale'))
        check(row['resolution'] == props.get('Resolution') and actual == row['applied'],
              f'素材超级缩放回读不符：{path.name}，预期 {row["applied"]}，实际 {actual}')
        row[stage] = actual
        observed.add(path)
    check(observed == rows.keys(), '核对超级缩放时部分素材未出现在分集时间线上')
