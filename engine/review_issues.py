"""Locate initial-cut review findings on the current, possibly edited Resolve timeline."""
import json
import math
from pathlib import Path
import re


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _key(path):
    return str(path or '').replace('\\', '/').casefold()


def _basename(path):
    return _key(path).rsplit('/', 1)[-1]


def _matching_path(filename, paths):
    # A removed take must not redirect a full-path note to a different folder.
    # Older reports that contain just a name still need an unambiguous lookup.
    key = _key(filename)
    if '/' in key:
        return key if key in paths else None
    matches = {path for path in paths if path and _basename(path) == key}
    return next(iter(matches)) if len(matches) == 1 else None


def _items(state, kind):
    return [item for track in state.get('tracks', []) if track['kind'] == kind and track.get('enabled', True)
            for item in track['items'] if item.get('enabled', True)]


class Locations:
    def __init__(self, work, plan, state):
        self.cues = plan.get('subtitles', [])
        self.subs = _items(state, 'subtitle')
        self.audio = _items(state, 'audio')
        self.video = _items(state, 'video')
        self.fps = float(state.get('fps') or plan.get('fps') or 25)
        self.original_fps = float(plan.get('fps') or 25)
        self.segments = plan.get('segments', [])
        # Native source frames may start at a nonzero media timecode. Recover that
        # origin from the verified original clip and its source-relative plan.
        saved = work/'resolve'/'原生时间线.json'
        baseline = _read(saved) if saved.is_file() else state
        self.origins = {}
        for kind, segments in [('video', self.segments), ('audio', plan.get('dialogue_segments', []))]:
            by_start = {(t['index'], item['start']): item for t in baseline.get('tracks', [])
                        if t['kind'] == kind for item in t['items']}
            for seg in segments:
                first = round(seg['record_start_s'] * self.original_fps)
                path = _key(seg['path'])
                track = seg.get('track', 1)
                item = next((clip for f in (first,first-1,first+1)
                             if (clip := by_start.get((track, f))) and _key(clip.get('path')) == path), None)
                if item and item.get('source_in') is not None:
                    origin = item['source_in'] - math.floor(seg['source_in_s'] * seg['source_fps'] + .5)
                    self.origins.setdefault(path, set()).add((origin, seg['source_fps']))

    def source_frames(self, filename, seconds):
        # A matching video and its linked original sound normally yield one frame.
        # Source audio remains authoritative if an editor has moved it independently.
        path = _matching_path(filename, self.origins)
        if path is None or len(self.origins[path]) != 1:
            return []
        origin, rate = next(iter(self.origins[path]))
        physical = origin + math.floor(seconds * rate + .5)
        for items in (self.audio, self.video):
            frames = set()
            for item in items:
                if _key(item.get('path')) != path:
                    continue
                lo, hi = item.get('source_in'), item.get('source_out_native')
                if lo is None or hi is None or not lo <= physical <= hi:
                    continue
                duration = item['end'] - item['start']
                if abs(duration - (hi - lo + 1) * self.fps / rate) > 1.01:
                    continue  # altered playback cannot be located from source endpoints alone
                offset = round((physical - lo) * self.fps / rate)
                frames.add(item['start'] + min(duration - 1, offset))
            if frames:
                return sorted(frames)
        return []

    def current_sub(self, cue):
        options = [s for s in self.subs if s['name'] == cue['text']]
        if len(options) == 1 and sum(c['text'] == cue['text'] for c in self.cues) == 1:
            return options[0]
        if options and cue.get('source_seconds'):
            frames = self.source_frames(cue.get('source'), cue['source_seconds'][0])
            nearby = [s for s in options if any(s['start'] - 1 <= f < s['end'] + 1 for f in frames)]
            if len(nearby) == 1:
                return nearby[0]
        return None

    def neighbour(self, line):
        # Prefer the last caption of the previous line or the first of the next.
        # The note always names this as a reference, never an unheard dialogue cue.
        def order(cue):
            n = int(cue['line'])
            return (abs(n - line), n > line, -cue['start_s'] if n <= line else cue['start_s'])
        for cue in sorted((c for c in self.cues if c.get('line')), key=order):
            match = self.current_sub(cue)
            if match is not None:
                return match['start'], f'标在可定位的第{cue["line"]}句字幕「{match["name"]}」附近。'
        return 0, '无法定位到当前剪辑，标在本集开头。'

    def caption(self, row):
        same = [cue for cue in self.cues if cue['text'] == row['text']
                and ('line' not in row or cue.get('line') == row['line'])]
        if len(same) > 1 and 'start_s' in row:
            same = [cue for cue in same if abs(cue['start_s'] - row['start_s']) < .001]
        if len(same) == 1:
            match = self.current_sub(same[0])
            if match:
                return match['start'], ''
        frame, hint = self.neighbour(int(row.get('line', 0)))
        return frame, '当前时间线中未能唯一定位这条原字幕。' + hint


def _general_warning(message):
    # Diagnostic exception strings are retained in the report on disk. Timeline
    # notes describe the editing issue, without Python errors or engine jargon.
    for prefix, note in (
        ('本地视觉观察未完成', '部分镜头未完成画面分析，请检查镜头顺序和对白前后的反应时长。'),
        ('字幕字形宽度待复核', '未能计算当前模板的字幕宽度，请检查字幕是否贴边或超出画面。'),
        ('原字幕词组边界待复核', '未能核对相邻字幕的断句，请检查人名与词组是否被拆开。'),
        ('字幕字宽估计', '初剪的字幕宽度估计需要核对，请检查字幕边距。'),
    ):
        if message.startswith(prefix):
            return note
    if '的画面选项重检后仍需复核' in message:
        return '请检查素材「' + message.split(' 的画面选项')[0] + '」的动作和对白前后留量。'
    if not re.search(r'[\u3400-\u9fff]', message):
        return '自动剪辑遇到一项未分类的问题，请核对本集剪辑及制作记录。'
    return message


def build_issues(work, plan, font, native_state):
    """Return timeline-relative frames. Multiple findings may share a frame."""
    work = Path(work)
    report = _read(work/'planner_report.json')
    loc = Locations(work, plan, native_state)
    result = []
    seen = set()
    length = int(native_state['duration'])

    def add(frame, title, note):
        frame = max(0, min(int(frame), length - 1))
        identity = frame, title, note
        if identity not in seen:
            seen.add(identity)
            result.append(dict(frame=frame, title=title, note=note))

    layout = report.get('subtitle_layout') or {}
    widths = [i for i in layout.get('issues', []) if i.get('status') in ('near_edge', 'no_verified_split')]
    boundaries = [i for i in layout.get('existing_boundaries', []) if i.get('status') == 'pending']
    for row in widths:
        frame, hint = loc.caption(row)
        wide = row['status'] == 'no_verified_split'
        title = '字幕可能超出画面' if wide else '字幕接近画面边缘'
        detail = '请检查是否超出画布，并按实际发声位置拆行。' if wide else '请查看字幕左右两端是否留有足够边距。'
        add(frame, title, f'初剪字幕「{row["text"]}」。{detail}{hint}')
    for row in boundaries:
        previous = next((cue for cue in loc.cues if cue.get('line') == row['line'] and
                         abs(cue['end_s'] - row['boundary_s']) < .001), None)
        before = loc.current_sub(previous) if previous else None
        if before:
            frame, hint = before['end'] - 1, ''
        else:
            frame, hint = loc.neighbour(row['line'])
        add(frame, '字幕断词', f'第{row["line"]}句的「{row["term"]}」跨两条初剪字幕，请核对断句。{hint}')

    evidence = report.get('subtitle_evidence')
    if evidence:
        def subtitle_location(row, times=None):
            seconds = times or row.get('source_seconds')
            if seconds and row.get('source'):
                positions = loc.source_frames(row['source'], seconds[0])
                if len(positions) == 1:
                    return positions[0], ''
            return loc.neighbour(row['line'])

        takes = evidence.get('take_differences', [])
        for row in evidence.get('script_differences', []):
            if not row['script_text']:
                continue  # Actual spoken additions are already captioned.
            seconds = row.get('source_seconds')
            if seconds and any(take['line'] == row['line'] and take['source'] == row['source']
                               and seconds[0] <= take['source_seconds'][1] and seconds[1] >= take['source_seconds'][0]
                               for take in takes):
                continue
            frame, hint = subtitle_location(row)
            expected = row['script_text']
            heard = row['asr_text']
            detail = (f'剧本为「{expected}」，选用原声识别为「{heard}」。' if heard
                      else f'选用原声里暂未定位到剧本中的「{expected}」。')
            add(frame, '剧本与语音识别待核对', f'请回听第{row["line"]}句。{detail}{hint}')
        for row in takes:
            frame, hint = subtitle_location(row)
            add(frame, '同一镜头的拍法读音待核对', f'请回听第{row["line"]}句的原声。选用拍法识别为「{row["asr_text"]}」，'
                f'另一拍识别为「{row["alternate_text"]}」。{hint}')
        for row in evidence.get('untimed', []) + evidence.get('unplaced', []):
            frame, hint = subtitle_location(row)
            if row.get('reason') == 'unplaced_remainder':
                add(frame, '后半句归属待核对',
                    f'第{row["line"]}句开头已按原声位置显示。请从这里回听「{row["text"]}」，'
                    f'核对是否漏念或与下一句连读。未能确认的部分未上字幕。{hint}')
                continue
            add(frame, '字幕发声位置待核对', f'第{row["line"]}句「{row.get("text", "")}」暂缺可用的字幕时码。{hint}')
        for row in evidence.get('realignment', []):
            if row['status'] != 'realigned':
                frame, hint = subtitle_location(row, row.get('before'))
                add(frame, '字幕尾音待回听', f'第{row["line"]}句尾音的发声位置待确认。{hint}')

    missing = False
    warnings = list(dict.fromkeys([*report.get('warnings', []), *plan.get('warnings', [])]))
    for msg in warnings:
        if (msg in ('音效素材未配置', '音乐库没有可用配乐，本集保留原声。')
                or msg.endswith(('与已选对白重复，已排除备选', '与另一份已读取素材内容完全相同，已排除副本'))):
            continue
        if (widths and msg.startswith('字幕字宽估计')) or (boundaries and msg.startswith('原字幕分开了姓名或词组')):
            continue
        if evidence and msg.startswith('字幕发现剧本与所选原声的差异'):
            continue
        spoken = re.fullmatch(r'第(\d+)句 (.+) ([\d.]+)秒[：:]剧本“(.*?)”，识别对照“(.*?)”', msg)
        if spoken:
            if evidence:
                continue
            line, file, seconds, script, heard = spoken.groups()
            frames = loc.source_frames(file, float(seconds))
            hint = ''
            if not frames:
                frame, hint = loc.caption(dict(line=int(line), text=script))
                frames = [frame]
                hint = '原声片段的位置无法唯一确定。' + (hint or '标在对应字幕处。')
            for frame in frames:
                add(frame, '剧本与语音识别不一致',
                    f'请回听第{line}句。剧本为「{script}」，语音识别为「{heard}」。源素材 {file}，{seconds} 秒。{hint}')
            continue
        gap = re.fullmatch(r'第(\d+)句“(.*?)”(缺少可定位的源声证据.*|音证不足.*|没有正时长的声学边界.*)', msg)
        if gap:
            line, text, _ = gap.groups()
            frame, hint = loc.neighbour(int(line))
            add(frame, '对白字幕缺少原声定位', f'初剪未能定位第{line}句「{text}」的发声区间，未生成这部分字幕。请回听核对。{hint}')
            missing = True
            continue
        unshown = re.fullmatch(r'“(.+)”在时间线上无独立显示时长，需核对', msg)
        if unshown:
            add(0, '字幕显示时间不足', '本集初剪中「'+unshown[1]+'」缺少单独的字幕显示时间。具体位置待确认，标在本集开头。')
            missing = True
            continue
        source = re.match(r'^(.+?\.(?:mp4|mov|m4v|mxf|avi|mkv))\s+', msg, re.I)
        if source:
            path = _matching_path(source[1], {_key(i.get('path')) for i in loc.video})
            frame = min((i['start'] for i in loc.video if _key(i.get('path')) == path), default=0)
            hint = '标在这份素材的剪辑片段起点。' if path else '当前时间线中未能定位该素材，标在本集开头。'
            add(frame, '镜头选择待复核', _general_warning(msg) + '。' + hint)
            continue
        add(0, '整集待复核', _general_warning(msg))
    if not evidence and not missing and 'script_characters' in report:
        total = report['script_characters']
        saved = sum(len(s['name']) for s in loc.subs)
        if saved < total:
            add(0, '整集对白字幕覆盖不足', f'剧本对白共{total}字，当前启用的字幕共{saved}字。缺少逐句定位，请对照剧本核对。')
    if isinstance(font, dict) and font.get('warning'):
        note = ('请核对模板要求的字体是否已安装，以及字幕在本机的显示效果。'
                if font.get('status') == 'blocked_font_dependency' else font['warning'])
        add(0, '整集字幕字体待复核', note)
    return sorted(result, key=lambda r: r['frame'])
