"""Media-pool placement for the independent score editor's own output only."""
from episode_bin import episode_number
from native.state import check
from score_timeline import UnsafeScoreEdit


RESULT_BIN = '配乐音效'


def _uid(item):
    value = item and item.GetUniqueId()
    check(isinstance(value, str) and value.strip(), '无法确认配乐音效媒体池条目身份')
    return value


def _child(parent, name):
    folders = parent.GetSubFolderList()
    check(folders is not None, f'无法读取「{name}」所在的媒体夹')
    matches = [item for item in folders if item.GetName() == name]
    check(len(matches) <= 1, f'存在多个同名的「{name}」媒体夹，无法唯一确认存放位置')
    return matches[0] if matches else None


def _members(folder):
    return {_uid(item) for item in folder.GetClipList() or []}


class ScoreBins:
    """Keep copies in the output bin and scope audio reuse to this episode."""
    def __init__(self, pool, source, draft, guard):
        self.pool = pool
        self.guard = guard
        self.root = check(pool.GetRootFolder(), '无法读取媒体池根目录')
        self.destination = _child(self.root, RESULT_BIN)
        episode = episode_number(source.GetName())
        self.audio_name = str(episode) if episode is not None else None
        self.audio = None
        self.audio_ids = set()
        self.draft_item_id = _uid(draft.GetMediaPoolItem())
        check(self.draft_item_id != _uid(source.GetMediaPoolItem()), '配乐副本与原时间线的媒体池身份相同')

    def _ensure(self, parent, name, existing):
        folder = _child(parent, name)
        if existing is None and folder is None:
            self.guard()
            existing = check(self.pool.AddSubFolder(parent, name), f'无法创建「{name}」媒体夹')
            folder = _child(parent, name)
        if existing is not None and (not folder or _uid(folder) != _uid(existing)):
            raise UnsafeScoreEdit(f'「{name}」媒体夹位置发生变化，已暂停写入')
        return folder

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.pool.GetCurrentFolder()

    def _restore_folder(self, previous, selected):
        self.guard(permit_cancel=False)
        current = _uid(self.pool.GetCurrentFolder())
        # Only undo a selection made by this operation. A different folder
        # may have been chosen by the editor while the SDK was busy.
        if current == _uid(selected) and current != _uid(previous):
            if not self.pool.SetCurrentFolder(previous) or _uid(self.pool.GetCurrentFolder()) != _uid(previous):
                raise UnsafeScoreEdit('无法恢复原先选中的媒体夹')

    def import_sources(self, paths, job, library=None, *, optional=None):
        from native.timeline import import_sources

        if not paths:
            check(not library, '虚拟库原件缺少导入路径')
            return {}, {}
        check(self.audio_name, '无法确认所选时间线的集数，请核对名称后再导入配乐音效')
        self.guard()
        previous = check(self.pool.GetCurrentFolder(), '无法确认当前媒体夹')
        self.audio = self._ensure(self.root, self.audio_name, self.audio)
        try:
            self.guard()
            current = _uid(self.pool.GetCurrentFolder())
            if current != _uid(self.audio):
                if current != _uid(previous):
                    raise UnsafeScoreEdit('导入音频前已切换媒体夹，已暂停写入')
                check(self.pool.SetCurrentFolder(self.audio), f'无法选中「{self.audio_name}」分集媒体夹')
            check(_uid(self.pool.GetCurrentFolder()) == _uid(self.audio), '未选中目标分集媒体夹')
            sources, facts = import_sources(self, paths, dict(job, _native_guard=self.guard),
                                            reuse=paths, library=library, folder=self.audio, optional=optional)
            self.guard()
            # Verify reused items as well as new imports. Neither is moved.
            self.audio_ids.update(_uid(item) for item in sources.values())
            self._verify_audio()
            return sources, facts
        finally:
            self._restore_folder(previous, self.audio)

    def _verify_audio(self):
        if self.audio is not None:
            audio = _child(self.pool.GetRootFolder(), self.audio_name)
            check(audio and _uid(audio) == _uid(self.audio) and
                  self.audio_ids <= _members(audio),
                  f'未能在「{self.audio_name}」分集媒体夹内确认本次配乐音效素材')

    def ImportMedia(self, paths):
        self.guard()
        if _uid(self.pool.GetCurrentFolder()) != _uid(self.audio):
            raise UnsafeScoreEdit('导入音频时已切换媒体夹，已暂停写入')
        self.guard()
        imported = self.pool.ImportMedia(paths) or []
        # Empty results are classified by the caller for each individual source.
        if imported:
            check(len(imported) == len(paths), '达芬奇未能逐一导入配乐音效素材')
        return imported

    def archive(self, draft):
        self.guard()
        item = draft.GetMediaPoolItem()
        check(_uid(item) == self.draft_item_id, '配乐音效副本的媒体池身份发生变化')
        previous = check(self.pool.GetCurrentFolder(), '无法确认归档前选中的媒体夹')
        self.destination = self._ensure(self.root, RESULT_BIN, self.destination)
        if self.draft_item_id not in _members(self.destination):
            self.guard()
            try:
                check(self.pool.MoveClips([item], self.destination), '无法将副本移入「配乐音效」媒体夹')
            finally:
                self._restore_folder(previous, self.destination)
        self.verify(draft)

    def verify(self, draft):
        self.guard(permit_cancel=False)
        folder = _child(self.pool.GetRootFolder(), RESULT_BIN)
        check(folder and _uid(folder) == _uid(self.destination) and
              _uid(draft.GetMediaPoolItem()) == self.draft_item_id and self.draft_item_id in _members(folder),
              '未能在「配乐音效」媒体夹内确认本次副本')
        self._verify_audio()
