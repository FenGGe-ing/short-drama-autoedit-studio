"""Protect evidenced actions beside dialogue before an episode is cut."""
from pathlib import Path
import re


def substantial_action(text):
    return len(re.findall(r'[\u3400-\u9fff]', text or '')) >= 6


def handles_before(group):
    """Find the quiet lead-in after speech already outside this script group."""
    row = group['row']
    heard = [end for _, _, end in row['units'] if end < group['a'] - .12]
    return max(0, (max(heard) + .12) if heard else 0, group['a'] - 8)


def handles_after(group):
    row = group['row']
    heard = [start for _, start, _ in row['units'] if start > group['b'] + .12]
    return min(row['duration'], (min(heard) - .12) if heard else row['duration'], group['b'] + 6)


def protect_scene_handles(rows, groups, lines, report):
    """Keep a quiet action window only at a scripted scene/shot boundary."""
    report['protected_scene_handles'] = records = []
    for index, group in enumerate(groups):
        line = lines[group['line'] - 1]
        previous = groups[index - 1] if index else None
        following = groups[index + 1] if index + 1 < len(groups) else None
        source_change = previous is None or previous['row'] is not group['row']
        previous_scene = lines[previous['line'] - 1].get('scene') if previous else None
        scene_entry = previous is None or previous_scene != line.get('scene') or line.get('transition_before')
        # A new turn inside the same scene can still need its approach before
        # the close-up. This label is used only when the source has an embedded cut.
        action = line.get('action_before', '')
        if source_change and not scene_entry and re.search('起身|站起|走来|走过来|走进|走出|冲进|冲出|跑来|跑过来|推门|进门|退开|扑来', action):
            group['entry_action'] = action
        if source_change and scene_entry and substantial_action(line.get('action_before')):
            start = handles_before(group)
            if group['a'] - start >= 1:
                group['protected_head'] = start
                records.append(dict(line=group['line'], edge='入点', source=Path(group['row']['path']).name,
                                    seconds=[round(start, 3), round(group['a'], 3)], action=line['action_before']))
        if (following is None or following['row'] is not group['row']) and substantial_action(line.get('action_after')):
            stop = handles_after(group)
            if stop - group['b'] >= 1:
                group['protected_tail'] = stop
                records.append(dict(line=group['line'], edge='出点', source=Path(group['row']['path']).name,
                                    seconds=[round(group['b'], 3), round(stop, 3)], action=line['action_after']))
