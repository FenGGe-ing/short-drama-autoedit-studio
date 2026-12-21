"""Write Chinese review findings as frame-relative Resolve timeline markers."""
import json
from collections import Counter, defaultdict
from copy import deepcopy
from math import isfinite

if __package__ == 'native':
    from resolve_components.scripts import safe_markers
else:
    from ..resolve_components.scripts import safe_markers
from .state import CancelledError, check


NO_MARKER_SPACE = '时间线没有空余位置放置复核标记，已有标记已保留'
MARKER_INVENTORY_CHANGED = '复核标记写入期间，时间线标记出现未预期的变化'
AUDIO_REVIEW_MESSAGE = '已保存，音频需复核'


def _free_frame(anchor, duration, reserved):
    if anchor not in reserved:
        return anchor
    for offset in range(1, duration):
        for frame in (anchor + offset, anchor - offset):
            if 0 <= frame < duration and frame not in reserved:
                return frame
    return None


def plan(timeline, issues):
    """Prepare all placements before writing anything, including collision checks."""
    return _plan(int(timeline.GetEndFrame() - timeline.GetStartFrame()),
                 safe_markers.read_markers(timeline), issues)


def _plan(duration, inventory, issues, *, warnings=None):
    groups = defaultdict(set)
    for issue in issues:
        frame, title, note = issue['frame'], issue['title'], issue['note']
        check(type(frame) is int and 0 <= frame < duration, '复核问题位置超出当前时间线')
        check(isinstance(title, str) and title.strip() and isinstance(note, str) and note.strip(),
              '复核标记缺少问题标题或说明')
        groups[frame].add((title.strip(), note.strip()))
    reserved = set(inventory)
    # Displaced markers may not take the exact frame of a later finding.
    anchors = set(groups)
    occurrences = Counter()
    rows = []
    added = 0
    for anchor, findings in sorted(groups.items()):
        details = sorted(findings)
        signature = json.dumps(details, ensure_ascii=False, separators=(',', ':'))
        occurrences[signature] += 1
        custom = safe_markers.token_for('toolbox-review-v1', f'{occurrences[signature]}:{signature}')
        matches = [frame for frame, marker in inventory.items() if marker.get('customData') == custom]
        check(len(matches) <= 1, '同一复核标记在时间线上出现了多次，请核对已有标记')
        frame = matches[0] if matches else _free_frame(anchor, duration, reserved | (anchors - {anchor}))
        if frame is None:
            check(warnings is not None, NO_MARKER_SPACE)
            if NO_MARKER_SPACE not in warnings:
                warnings.append(NO_MARKER_SPACE)
            continue
        reserved.add(frame)
        if len(details) == 1:
            title, note = details[0]
        else:
            title = f'同一位置有{len(details)}项问题'
            note = '\n'.join(f'{i}. {name}。{message}' for i, (name, message) in enumerate(details, 1))
        if frame != anchor:
            direction = '前' if anchor < frame else '后'
            note += f'\n问题位置在本标记{direction} {abs(frame-anchor)} 帧。'
        row = dict(frame=frame, anchor_frame=anchor, issue_count=len(details), color='Yellow',
                   name='待复核 · '+title, note=note, duration=1, customData=custom)
        if matches:
            check(safe_markers.marker_payload(inventory[frame]) == safe_markers.marker_payload(row),
                  '已有复核标记被修改，已保留。请检查时间线上的「'+row['name']+'」')
        else:
            added += 1
        rows.append(row)
    return dict(issue_count=sum(len(items) for items in groups.values()), marker_count=len(rows),
                added_count=added, markers=rows, reopened=False, reimported=False)


def apply(timeline, issues):
    """Add missing markers only; retrying reuses already written, unchanged markers."""
    receipt = plan(timeline, issues)
    added = 0
    for row in receipt['markers']:
        frame = row['frame']
        expected = safe_markers.marker_payload(row)
        actual = safe_markers.read_markers(timeline).get(frame)
        if actual is not None:
            check(safe_markers.marker_payload(actual) == expected,
                  '标记位置刚被占用，已保留现有标记，请重新核对')
            continue
        # Keep the precomputed location and note consistent even if the user
        # adds a marker between the plan and this native write.
        check(timeline.AddMarker(frame, row['color'], row['name'], row['note'], row['duration'], row['customData']),
              '达芬奇复核标记写入或位置核对失败：'+row['name'])
        actual = safe_markers.read_markers(timeline).get(frame)
        check(actual and safe_markers.marker_payload(actual) == expected,
              '达芬奇复核标记写入或位置核对失败：'+row['name'])
        added += 1
    receipt['added_count'] = added
    return receipt


def apply_audio_review(timeline, issues, guard, *, on_added=None):
    """Add auxiliary marks with exact readback of the full existing inventory."""
    from .isolated_audio import IsolatedAudioRecoveryError

    def timeline_key():
        return timeline.GetUniqueId(), timeline.GetStartFrame(), timeline.GetEndFrame()

    guard()
    identity = timeline_key()
    check(identity[0], '无法核实复核标记的时间线身份')

    def read_inventory():
        check(timeline_key() == identity, '复核标记的时间线身份或起止帧已变化')
        inventory = timeline.GetMarkers()
        check(isinstance(inventory, dict) and all(type(frame) in (int, float) and isfinite(frame)
              and isinstance(mark, dict) for frame, mark in inventory.items()),
              '无法核实时间线现有标记')
        result = deepcopy(inventory)
        check(timeline_key() == identity, '复核标记的时间线身份或起止帧已变化')
        return result

    original = read_inventory()
    warnings = []
    receipt = _plan(int(identity[2] - identity[1]), original, issues, warnings=warnings)
    expected = original.copy()
    verified = []
    added = 0
    for row in receipt['markers']:
        frame = row['frame']
        if frame in original:
            verified.append(row)
            continue
        guard()
        check(read_inventory() == expected, MARKER_INVENTORY_CHANGED)
        guard()
        refusal = ''
        try:
            add = getattr(timeline, 'AddMarker', None)
            if callable(add):
                add(frame, row['color'], row['name'], row['note'], row['duration'], row['customData'])
        except (CancelledError, IsolatedAudioRecoveryError):
            raise
        except Exception as error:
            refusal = str(error)
        current = read_inventory()
        actual = current.get(frame)
        if actual is not None:
            check(safe_markers.marker_payload(actual) == safe_markers.marker_payload(row),
                  '达芬奇复核标记写入或位置核对失败：'+row['name'])
            expected[frame] = actual
            check(current == expected, MARKER_INVENTORY_CHANGED)
            # Record the confirmed addition before the next cancellation check.
            if on_added is not None:
                on_added(frame, deepcopy(actual))
            verified.append(row)
            added += 1
        else:
            check(current == expected, MARKER_INVENTORY_CHANGED)
            warning = '达芬奇未能写入音频复核标记：'+row['name']
            warnings.append(f'{warning} · {refusal}' if refusal else warning)
        guard()
    guard()
    check(read_inventory() == expected, MARKER_INVENTORY_CHANGED)
    guard()
    return dict(receipt, marker_count=len(verified), added_count=added, markers=verified, warnings=warnings)


def verify(timeline, receipt, stage):
    """Check actual native marker contents and placement after persistence."""
    check(stage in ('reopened','reimported'), '复核标记核验阶段无效')
    inventory = safe_markers.read_markers(timeline)
    tokens = Counter(row.get('customData') for row in inventory.values())
    for row in receipt['markers']:
        actual = inventory.get(row['frame'])
        check(tokens[row['customData']] == 1 and actual and
              safe_markers.marker_payload(actual) == safe_markers.marker_payload(row),
              '重开或回导后无法核对复核标记：'+row['name'])
    receipt[stage] = True
    return receipt
