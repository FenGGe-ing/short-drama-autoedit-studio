"""Keep a newly imported timeline in the root output bin, apart from its sources."""
from .state import check


NAME = '成片'


def find(root):
    folders = [f for f in root.GetSubFolderList() or [] if f.GetName() == NAME]
    check(len(folders) <= 1, '根目录有多个「成片」媒体夹，无法唯一定位，请先整理。')
    return folders[0] if folders else None


def _items(folder):
    return [check(clip.GetUniqueId(), '未能核对媒体池条目身份') for clip in folder.GetClipList() or []]


def _pool_item(timeline):
    item = check(timeline.GetMediaPoolItem(), '新时间线缺少对应的媒体池条目')
    return item, check(item.GetUniqueId(), '新时间线的媒体池条目缺少身份')


def verify(pool, timeline, expected=None):
    """After a DRP round trip use only the imported project's own object IDs."""
    target = check(find(pool.GetRootFolder()), '根目录未找到「成片」媒体夹')
    folder_uid = check(target.GetUniqueId(), '无法确认「成片」媒体夹身份')
    _, media_uid = _pool_item(timeline)
    if expected is not None:
        check(expected == dict(folder_uid=folder_uid, media_uid=media_uid),
              '「成片」媒体夹或时间线媒体条目已改变，已停止操作')
    check(_items(target).count(media_uid) == 1, '无法确认分集时间线位于根目录「成片」媒体夹')


def place(pool, timeline, source, guard, protected=()):
    """Move only the registered timeline, then restore the episode import destination."""
    guard()
    root = pool.GetRootFolder()
    target = find(root)
    item, media_uid = _pool_item(timeline)
    check(media_uid not in protected, '拒绝移动已有媒体池条目')
    source_uid = check(source.GetUniqueId(), '分集媒体夹缺少身份')
    before = _items(source)
    check(before.count(media_uid) == 1, '新建时间线不在本次分集媒体夹，已停止移动')
    if target is None:
        guard()
        target = check(pool.AddSubFolder(root, NAME), '无法在根目录创建「成片」媒体夹')
    target_uid = check(target.GetUniqueId(), '无法确认「成片」媒体夹身份')
    actual = check(find(pool.GetRootFolder()), '无法回读根目录「成片」媒体夹')
    check(target_uid != source_uid and actual.GetUniqueId() == target_uid, '成片目标媒体夹身份冲突')
    previous = _items(actual)
    check(media_uid not in previous, '「成片」内已存在相同身份的条目，已停止移动')
    guard()
    check(pool.MoveClips([item], actual), '无法将新时间线移入「成片」媒体夹')
    guard()
    receipt = dict(folder_uid=target_uid, media_uid=media_uid)
    verify(pool, timeline, receipt)
    before.remove(media_uid)
    check(sorted(_items(source)) == sorted(before) and set(previous).issubset(_items(actual)),
          '移动时间线后分集素材或已有成片条目发生变化')
    # Some SDK operations select the destination. Keep imports in the original bin.
    guard()
    check(pool.SetCurrentFolder(source), '无法恢复分集媒体夹，已停止导入素材')
    current = pool.GetCurrentFolder()
    check(current and current.GetUniqueId() == source_uid, '当前媒体夹已切换，已停止导入素材')
    return receipt
