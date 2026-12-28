"""Lightweight, per-worker Resolve directory. Never cache an SDK object or a write permission."""

import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import uuid
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


_OUTPUT = re.compile(r"^(?:字幕|尾帧|配乐音效|配乐|音效|旧)_")
_STALE = "达芬奇工程或所选时间线已变化，请刷新时间线后重选。"


def _identity(item):
    identity = item.GetUniqueId() if item else None
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("无法核实达芬奇对象的唯一标识，请刷新时间线。")
    return identity


def _name(item):
    name = item.GetName()
    if not isinstance(name, str) or not name:
        raise ValueError("无法读取达芬奇中的名称，请刷新时间线。")
    return name


def _count(item, label):
    if item is None or isinstance(item, bool) or int(item) < 0:
        raise ValueError(f"无法核实{label}，请刷新时间线。")
    return int(item)


def _frame_rate(timeline):
    value = float(timeline.GetSetting("timelineFrameRate") or 0)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("无法核实所选时间线的帧率，请刷新时间线。")
    return value


def _drt_enabled(path, count, names):
    """Read only the selected timeline's track headers. DRT files may contain multiple sequences."""
    with ZipFile(path) as archive:
        sequences = [part for part in archive.infolist() if re.fullmatch(r"SeqContainer/[^/]+\.xml", part.filename)]
        if len(sequences) != 1 or sequences[0].file_size > 64 * 1024 * 1024:
            raise ValueError("时间线结构不明确。")
        body = archive.read(sequences[0])
    # The surrounding document can contain Resolve's non-XML names, e.g. ListMgt::LmVersionTable.
    if not re.search(rb'DbAppVer="21\.1\.', body[:512]) or body.count(b"<AudioTrackVec>") != 1:
        raise ValueError("无法确认时间线格式。")
    _, _, tail = body.partition(b"<AudioTrackVec>")
    vector, delimiter, _ = tail.partition(b"</AudioTrackVec>")
    if not delimiter:
        raise ValueError("音轨信息不完整。")
    vector = re.sub(rb"<Items>.*?</Items>", b"<Items/>", vector, flags=re.S)
    nodes = ET.fromstring(b"<tracks>" + vector + b"</tracks>").findall("./Element/Sm2TiTrack")
    if len(nodes) != count:
        raise ValueError("音轨数量不同。")
    enabled = []
    for node, name in zip(nodes, names):
        label = node.findtext("UserDefinedName")
        raw = node.findtext("Flags", "")
        # 21.1 round trips: 0x01 locks a track, 0x02 disables it. 0x100 can
        # also be present on an enabled music track. Never infer unknown flags.
        if (node.findtext("Type") != "1" or len(node.findall("Flags")) != 1
                or (label and label != name) or not re.fullmatch(r"[0-9]{1,3}", raw)
                or int(raw) & ~0x103):
            raise ValueError("音轨名称或状态不一致。")
        enabled.append(not (int(raw) & 2))
    return enabled


def _inactive_enabled(timeline, app, count, names):
    # In Resolve 21.1 GetIsTrackEnabled returns False for every track unless the
    # timeline is active. Exporting an in-memory timeline does not change the playhead.
    try:
        with TemporaryDirectory(prefix="autoedit-tracks-") as folder:
            path = Path(folder) / "tracks.drt"
            if not timeline.Export(str(path), app.EXPORT_DRT):
                raise ValueError("无法读取时间线快照。")
            return _drt_enabled(path, count, names)
    except (BadZipFile, OSError, RuntimeError, ValueError, ET.ParseError) as error:
        raise ValueError("无法确认未打开时间线的音轨状态。请在达芬奇打开对应时间线并刷新，或选择自动识别。") from error


def _audio_tracks(timeline, project, app):
    tracks = []
    count = _count(timeline.GetTrackCount("audio"), "音轨数量")
    active = project.GetCurrentTimeline()
    inactive = app is not None and (not active or _identity(active) != _identity(timeline))
    names = [timeline.GetTrackName("audio", i) or "" for i in range(1, count + 1)]
    states = _inactive_enabled(timeline, app, count, names) if count and inactive else None
    for index in range(1, count + 1):
        enabled = states[index - 1] if states is not None else timeline.GetIsTrackEnabled("audio", index)
        items = timeline.GetItemListInTrack("audio", index)
        if enabled is None or items is None:
            raise ValueError(f"无法读取 A{index} 音轨，请刷新时间线。")
        tracks.append({"index": index, "name": names[index - 1],
                       "enabled": bool(enabled), "clip_count": len(items)})
    if app is not None and not inactive:
        current = project.GetCurrentTimeline()
        if not current or _identity(current) != _identity(timeline):
            raise ValueError(_STALE)
    return tracks


class TimelineCatalog:
    """Calls are serialized by the workspace. The directory is only a display and lookup hint."""

    def __init__(self, guess_episode):
        self.guess_episode = guess_episode
        self.clear()

    def clear(self):
        self.project_id = self.project_name = self.revision = None
        self.rows = {}
        self.details = {}

    def _row(self, project, index):
        timeline = project.GetTimelineByIndex(index)
        identity = _identity(timeline)
        name = _name(timeline)
        episode = self.guess_episode(name)
        return {"id": identity, "index": index, "name": name, "episode": episode,
                "episode_guess": episode, "kit_output": bool(_OUTPUT.match(name)),
                "fps": None, "audio_tracks": [], "details_loaded": False}

    def _read_rows(self, project, count, append):
        # Most successful jobs append copies. Verify the boundary and all new IDs.
        # A moved item can never authorize a write, even if the size did not change.
        rows = {}
        if append and self.rows:
            last = next(reversed(self.rows.values()))
            if self._row(project, last["index"]) == last:
                rows = self.rows.copy()
        for index in range(len(rows) + 1, count + 1):
            row = self._row(project, index)
            if row["id"] in rows:
                if append:
                    return self._read_rows(project, count, False)
                raise ValueError("时间线标识重复，无法可靠定位，请刷新时间线。")
            rows[row["id"]] = row
        return rows

    def overview(self, project, *, refresh=False):
        try:
            identity, name = _identity(project), _name(project)
            count = _count(project.GetTimelineCount(), "时间线数量")
            current = project.GetCurrentTimeline()
            active_id = _identity(current) if current else None
            active_name = _name(current) if current else None
            same = not refresh and self.project_id == identity and self.project_name == name
            active_changed = current and self.rows.get(active_id, {}).get("name") != active_name
            if not same or len(self.rows) != count or active_changed:
                rows = self._read_rows(project, count, same and count > len(self.rows))
                if (count != _count(project.GetTimelineCount(), "时间线数量")
                        or _identity(project) != identity
                        or (current and rows.get(active_id, {}).get("name") != active_name)):
                    raise ValueError(_STALE)
                self.project_id, self.project_name = identity, name
                self.revision = uuid.uuid4().hex
                self.rows, self.details = rows, {}
            return self._result(active_id, [self.details.get(k, row) for k, row in self.rows.items()])
        except Exception:
            self.clear()
            raise

    def _result(self, active_id, rows):
        return {"project_id": self.project_id, "project_name": self.project_name,
                "current_timeline": active_id, "catalog_revision": self.revision, "timelines": rows}

    def _check(self, project, request):
        identities = request.get("timelines")
        if (not isinstance(identities, list) or not 1 <= len(identities) <= 250
                or any(not isinstance(key, str) or not key for key in identities)
                or len(set(identities)) != len(identities)):
            raise ValueError("请选择 1 至 250 条不同的时间线。")
        if (not self.revision or request.get("project_id") != self.project_id
                or _identity(project) != self.project_id
                or (request.get("catalog_revision") is not None
                    and request["catalog_revision"] != self.revision)
                or len(self.rows) != _count(project.GetTimelineCount(), "时间线数量")):
            raise ValueError(_STALE)
        names = request.get("timeline_names")
        if (any(key not in self.rows for key in identities)
                or names is not None and (not isinstance(names, dict) or any(
                    names.get(key) != self.rows[key]["name"] for key in identities))):
            raise ValueError(_STALE)
        return identities

    def selection(self, project, request, *, display=False, audio=False, app=None):
        """Display can reuse details. Submission always re-reads selected IDs, names and FPS."""
        if not self.revision and not request.get("catalog_revision") and not display:
            # A legacy caller can submit directly, without first requesting an overview.
            self.overview(project)
        identities = self._check(project, request)
        result, updates = [], {}
        for identity in identities:
            if display and identity in self.details:
                result.append(self.details[identity])
                continue
            row = self.rows[identity]
            item = project.GetTimelineByIndex(row["index"])
            if not item or _identity(item) != identity or _name(item) != row["name"]:
                self.clear()
                raise ValueError(_STALE)
            fresh = dict(row, fps=_frame_rate(item))
            if display or audio:
                tracks = _audio_tracks(item, project, app)
                if _identity(item) != identity or _name(item) != row["name"]:
                    raise ValueError(_STALE)
                fresh.update(audio_tracks=tracks, audio_track_count=len(tracks), details_loaded=True)
                updates[identity] = fresh
            result.append(fresh)
        self.details.update(updates)
        return self._result(None, result)
