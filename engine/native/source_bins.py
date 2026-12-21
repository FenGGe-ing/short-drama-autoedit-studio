"""Resolve media-pool placement for a single generated episode."""
from .state import check


def find(root, episode):
    children = root.GetSubFolderList()
    check(children is not None, '无法读取主媒体夹')
    matches = [item for item in children if item.GetName() == episode]
    check(len(matches) <= 1, f'根目录有多个「{episode}」媒体夹，请先整理。')
    return matches[0] if matches else None


def require_selected(pool, folder):
    current = pool.GetCurrentFolder()
    uid = check(folder.GetUniqueId(), '当前媒体夹缺少身份')
    check(current and current.GetUniqueId() == uid, '当前媒体夹已切换，已停止导入素材')


def select(pool, folder):
    check(pool.SetCurrentFolder(folder), '无法选中媒体夹「'+folder.GetName()+'」')
    require_selected(pool, folder)


def prepare(pool, episode, register, guard):
    root = pool.GetRootFolder()
    folder = find(root, episode)
    if folder is None:
        guard()
        folder = check(pool.AddSubFolder(root, episode), '无法创建分集媒体夹')
        actual = find(pool.GetRootFolder(), episode)
        check(actual and actual.GetUniqueId() == folder.GetUniqueId(), '创建分集媒体夹后回读不符')
        # Only a newly-created folder may be registered for append rollback.
        register('folder', folder)
    guard()
    select(pool, folder)
    return folder


def members(folder):
    items = folder.GetClipList()
    check(items is not None, '无法读取媒体夹「'+folder.GetName()+'」的素材')
    return {check(item.GetUniqueId(), '无法核对媒体池素材身份'): item for item in items}


def verify(pool, receipt):
    root = pool.GetRootFolder()
    folder = find(root, receipt['episode'])
    check(folder and folder.GetUniqueId() == receipt['folder_uid'], '无法回读原分集媒体夹')
    check(set(receipt['media_uids']) <= members(folder).keys(), '分集媒体夹内缺少本集所用素材')
    check(receipt['tail_uid'] in members(root), '主媒体夹内缺少尾帧视频或原声')


def verify_locations(state, tail, shared, local):
    """Check the actual clip IDs already returned by the native timeline snapshot."""
    from .clips import file_key
    tail_key = file_key(tail)
    for track in state['tracks']:
        if track['kind'] in ('video','audio'):
            for row in track['items']:
                path = check(row.get('path'), '回读素材缺少路径')
                expected = shared if file_key(path) == tail_key else local
                check(row.get('clip_uid') in expected, '时间线使用的素材不在指定媒体夹：'+path)


def verify_reimport(pool, state, tail):
    """DRP import can assign new pool IDs. Check against the reimported items."""
    root = pool.GetRootFolder()
    folder = check(find(root, state['timeline']), '回导工程没有对应分集媒体夹')
    verify_locations(state, tail, members(root), members(folder))
