"""Proofread current native captions into an independently verified DRT copy.

Never rebuild picture/audio or write a source caption. Unknown DRT structures and
ambiguous dialogue matches fail closed to a timed SRT and an explicit report.
"""
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import uuid
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZipFile

from native.state import check, write
from planner import get_dialogue


def normal(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text)
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def _check_in_spelling(raw, text):
    """Keep the automatic captioner's approved check-in spelling during a second pass."""
    if '报道' not in text:
        return text
    from subtitle_language.script_spelling import SpellingReference
    reference = normal(SpellingReference.from_lines((raw,)).text)
    # The two normalizers can differ on symbols. Never move the matching offsets.
    if len(reference) == len(text) and all(a == b or (a, b) == ('道', '到')
                                          for a, b in zip(text, reference)):
        return reference
    return text


_QUANTITY = re.compile(
    r'(?:百分之|千分之|万分之)?[+−-]?\d+(?:[.:/]\d+|,\d{3})*(?:[%‰‱]|[十百千万亿]+)?'
    r'|(?:百分之|千分之|万分之)[零〇一二两三四五六七八九十百千万亿点]+'
    r'|[零〇一二两三四五六七八九十百千万亿点]+(?:元|块钱?|万|亿)')
_NUMBER_HINT = re.compile(r'\d|分之|[元块万亿]')
_NEGATIONS = frozenset(('不', '没', '未', '别', '勿', '没有', '不要', '禁止'))


def _quantities(raw):
    """Retain decimal points, percent signs and scale at their normalized script offsets."""
    if not _NUMBER_HINT.search(raw):
        return ()
    value = unicodedata.normalize('NFKC', raw)
    tokens = []
    cursor = end = 0
    for match in _QUANTITY.finditer(value):
        start = end + len(normal(value[cursor:match.start()]))
        end = start + len(normal(match[0]))
        tokens.append((start, end, match[0]))
        cursor = match.end()
    return tokens


def _quantity_mismatch(cue, span):
    line, start, end = span
    if not line['quantities'] and not _NUMBER_HINT.search(cue['text']):
        return False
    return ([token for _, _, token in _quantities(cue['text'])] !=
            [token for a, b, token in line['quantities'] if a < end and b > start])


def _conflicting_spans(assignments):
    """Reject both sides of a crossing or reused interval, independent of cue iteration order."""
    ordered = [(i, line['offset'] + a, line['offset'] + b)
               for i, (line, a, b) in sorted(assignments.items())]
    conflicts = set()
    previous_end = 0
    for index, start, end in ordered:
        if start < previous_end:
            conflicts.add(index)
        previous_end = max(previous_end, end)
    next_start = float('inf')
    for index, start, end in reversed(ordered):
        if end > next_start:
            conflicts.add(index)
        next_start = min(next_start, start)
    return conflicts


def _distance(a, b, maximum):
    if abs(len(a)-len(b)) > maximum:
        return maximum+1
    if maximum == 1:
        # Most cues allow only one edit. After the first mismatch the rest
        # must agree exactly, with at most one skipped character.
        if len(a) > len(b):
            a, b = b, a
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return 1 if a[i + int(len(a) == len(b)):] == b[i+1:] else 2
        return len(b) - len(a)
    row = list(range(len(b)+1))
    for i, char in enumerate(a, 1):
        new = [i]+[maximum+1]*len(b)
        for j in range(max(1, i-maximum), min(len(b), i+maximum)+1):
            new[j] = min(row[j]+1, new[j-1]+1, row[j-1]+(char != b[j-1]))
        if min(new) > maximum:
            return maximum+1
        row = new
    return row[-1]


def _occurrences(text, needle):
    at = text.find(needle)
    while at >= 0:
        yield at
        at = text.find(needle, at+1)


def _render_correction(raw, wanted):
    """Keep existing punctuation/line breaks; change only matched content chars."""
    indices, chars = [], []
    for i, char in enumerate(raw):
        value = normal(char)
        if len(value) > 1:
            raise ValueError('字幕含兼容连字，需人工复核')
        if value:
            indices.append(i)
            chars.append(value)
    old = ''.join(chars)
    edits = []
    for tag, a, b, c, d in SequenceMatcher(None, old, wanted, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        # At a cue boundary, missing words may be an intentional dialogue cut.
        if tag in ('insert', 'delete') and (a == 0 or b == len(old)):
            raise ValueError('字幕边界增删可能属于人工删戏，需复核')
        start = indices[a] if a < len(indices) else len(raw)
        end = indices[b-1]+1 if b > a else start
        if b > a and any(not normal(char) for char in raw[start:end]):
            raise ValueError('修改跨越人工断行或标点，需复核')
        edits.append((start, end, wanted[c:d]))
    result = raw
    for start, end, value in reversed(edits):
        result = result[:start]+value+result[end:]
    check(normal(result) == wanted, '校对文字回算不一致')
    return result


def align_captions(cues, dialogue):
    """Conservative substring alignment, bounded by unique neighbouring anchors.

    A caption can cover part of a dialogue; absent script lines are never filled.
    Repeated matches are left alone unless surrounding exact captions establish
    one unique source interval. Short, unsupported guesses never become writes.
    """
    lines = []
    offset = 0
    for index, row in enumerate(dialogue):
        text = normal(row['text'])
        lines.append(dict(text=text, offset=offset, speaker=row.get('speaker', ''), index=index,
                          quantities=_quantities(row['text']), check_in=_check_in_spelling(row['text'], text)))
        offset += len(text)+1
    texts = [normal(row['text']) for row in cues]
    exact = []
    # Only protect an existing 报到. Never introduce a new edit to a verbatim script match.
    keys = ['check_in' if '报到' in text else 'text' for text in texts]
    for text, key in zip(texts, keys):
        # Skip the Python occurrence iterator for the many unrelated dialogue lines.
        exact.append([(line, pos, pos+len(text)) for line in lines if text and text in line[key]
                      for pos in _occurrences(line[key], text)])
    unique = {i: spans[0] for i, spans in enumerate(exact) if cues[i]['enabled'] and len(spans) == 1}
    unsafe_numbers = {i for i, span in unique.items() if _quantity_mismatch(cues[i], span)}
    anchors = {i: span for i, span in unique.items() if len(texts[i]) >= 5 and i not in unsafe_numbers}
    changes, issues, mapped = [], [], set()
    proposed = {}

    def review(i, span, code, message):
        line, start, end = span
        issues.append(dict(code=code, cue_index=i, start=cues[i]['start'], end=cues[i]['end'],
                           text=cues[i]['text'], message=message, speaker=line['speaker'],
                           script_line=line['index'] + 1, script_text=dialogue[line['index']]['text'],
                           script_range=[start, end]))

    def review_quantity(i, span):
        review(i, span, 'numeric_mismatch', '字幕与剧本的数值或单位写法不同，保留原文，请回听核对')

    for i, cue in enumerate(cues):
        if not cue['enabled']:
            continue
        text = texts[i]
        if i in unsafe_numbers:
            review_quantity(i, unique[i])
            continue
        if exact[i]:
            if len(exact[i]) == 1:
                mapped.add(exact[i][0][0]['index'])
            continue
        if len(text) < 4 or len(text) > 120:
            issues.append(dict(code='uncertain_short_caption', cue_index=i, start=cue['start'],
                               text=cue['text'], message='短句或超长字幕无法可靠对应剧本，保留原文'))
            continue
        left = next((anchors[j] for j in range(i-1, max(-1, i-9), -1) if j in anchors), None)
        right = next((anchors[j] for j in range(i+1, min(len(cues), i+9)) if j in anchors), None)
        lo = left[0]['offset']+left[2] if left else 0
        hi = right[0]['offset']+right[1] if right else offset
        if lo > hi:
            issues.append(dict(code='reordered_dialogue', cue_index=i, start=cue['start'], text=cue['text'],
                               message='前后台词顺序与剧本不同，保留人工剪辑并待复核'))
            continue
        maximum = 2 if len(text) >= 16 else 1
        candidates = []
        for line in lines:
            reference = line[keys[i]]
            if line['offset']+len(reference) < lo or line['offset'] > hi:
                continue
            starts = set()
            for at in range(len(text)-1):
                pair = text[at:at+2]
                if pair not in reference:
                    continue
                for pos in _occurrences(reference, pair):
                    starts.update(range(max(0, pos-at-maximum), min(len(reference), pos-at+maximum+1)))
            for start in starts:
                if line['offset']+start < lo:
                    continue
                for length in range(max(1,len(text)-maximum), len(text)+maximum+1):
                    end = start+length
                    if end > len(reference) or line['offset']+end > hi:
                        continue
                    wanted = reference[start:end]
                    distance = _distance(text,wanted,maximum)
                    if distance > maximum or 1-distance/max(len(text),len(wanted)) < .8:
                        continue
                    try:
                        corrected = _render_correction(cue['text'],wanted)
                    except (ValueError, RuntimeError):
                        continue
                    candidates.append((distance, line['index'], start, end, corrected))
        candidates.sort()
        if candidates:
            best = candidates[0][0]
            winners = [row for row in candidates if row[0] == best]
        else:
            winners = []
        if len(winners) != 1 or (len(text) < 5 and not (left and right)):
            issues.append(dict(code='ambiguous_or_missing_dialogue', cue_index=i, start=cue['start'],
                               text=cue['text'], candidates=len(winners),
                               message='剧本对应不唯一或差异过大，保留原文；不会补回可能已删掉的台词'))
            continue
        distance, line_index, start, end, corrected = winners[0]
        line = lines[line_index]
        span = (line, start, end)
        if _quantity_mismatch(cue, span):
            review_quantity(i, span)
            continue
        wanted = line[keys[i]][start:end]
        if any(text[a:b] in _NEGATIONS or wanted[c:d] in _NEGATIONS
               for tag, a, b, c, d in SequenceMatcher(None, text, wanted, autojunk=False).get_opcodes()
               if tag != 'equal'):
            review(i, span, 'negation_mismatch', '校对可能改变台词的肯定或否定含义，保留原文，请回听核对')
            continue
        proposed[i] = span, distance, corrected

    # Four-character exact captions cannot anchor a fuzzy search on their own,
    # but their occupied script interval must not be reused by another caption.
    assigned = {i: span for i, span in unique.items() if len(texts[i]) >= 4 and i not in unsafe_numbers}
    assigned.update((i, row[0]) for i, row in proposed.items())
    conflicts = _conflicting_spans(assigned) if proposed else set()
    for i, (span, distance, corrected) in proposed.items():
        if i in conflicts:
            review(i, span, 'conflicting_dialogue', '多条字幕对应的剧本范围重叠或顺序冲突，保留原文，请核对剪辑顺序')
            continue
        line, start, end = span
        cue = cues[i]
        line_index = line['index']
        mapped.add(line_index)
        changes.append(dict(cue_index=i, before=cue['text'], after=corrected, start=cue['start'], end=cue['end'],
                            script_line=line_index+1, speaker=lines[line_index]['speaker'],
                            script_text=dialogue[line_index]['text'], script_range=[start,end], edit_distance=distance))
    issues.sort(key=lambda issue: issue['cue_index'])
    return dict(changes=changes, issues=issues, unmapped_script_lines=[i+1 for i in range(len(lines)) if i not in mapped])


def _call(obj, name, *args, default=None):
    method = getattr(obj, name, None)
    if not callable(method):
        return default
    return method(*args)


def snapshot(timeline):
    settings = _call(timeline,'GetSetting') or _call(timeline,'GetSettings') or {}
    # Resolve resolves an empty cache directory to the configured path on first
    # reopen. This storage location is not a timeline edit or render parameter.
    settings={k:v for k,v in settings.items() if k!='perfCacheClipsLocation'}
    result = dict(start_frame=timeline.GetStartFrame(), end_frame=timeline.GetEndFrame(),
                  settings=settings, markers=_call(timeline,'GetMarkers',default={}), tracks=[])
    for kind in ('video','audio','subtitle'):
        for track in range(1, timeline.GetTrackCount(kind)+1):
            enabled = timeline.GetIsTrackEnabled(kind,track)
            locked = timeline.GetIsTrackLocked(kind,track)
            check(isinstance(enabled,bool) and isinstance(locked,bool), '无法读取轨道启用或锁定状态')
            rows = []
            for item in timeline.GetItemListInTrack(kind,track) or []:
                row = dict(text=item.GetName(), start=item.GetStart(), end=item.GetEnd(),
                           enabled=item.GetClipEnabled(), properties=_call(item,'GetProperties',default={}),
                           markers=_call(item,'GetMarkers',default={}), color=_call(item,'GetClipColor'),
                           flags=_call(item,'GetFlagList',default=[]))
                check(isinstance(row['enabled'],bool), '无法读取片段启用状态')
                if kind != 'subtitle':
                    media = item.GetMediaPoolItem()
                    row.update(path=media.GetClipProperty('File Path') if media else None,
                               source_in=item.GetSourceStartFrame(), source_out=item.GetSourceEndFrame(),
                               fusion_count=_call(item,'GetFusionCompCount',default=0),
                               fusion_names=_call(item,'GetFusionCompNameList',default=[]))
                rows.append(row)
            rows.sort(key=lambda r:(r['start'],r['end'],r['text']))
            result['tracks'].append(dict(kind=kind,index=track,name=timeline.GetTrackName(kind,track),
                                         enabled=enabled,locked=locked,items=rows))
    return result


def live_snapshot(project,timeline):
    # Resolve reports false track state / partial audio properties for inactive
    # timelines. Activate for readback; caller restores the original UI context.
    current=project.GetCurrentTimeline()
    if not current or current.GetUniqueId()!=timeline.GetUniqueId():
        check(project.SetCurrentTimeline(timeline),'无法选中待校对时间线')
    return snapshot(timeline)


def _track(state, index):
    return next(row for row in state['tracks'] if row['kind']=='subtitle' and row['index']==index)


def _cue_key(row):
    return (normal_newlines(row['text']),int(row['start']),int(row['end']-row['start']))


def normal_newlines(text):
    return text.replace('\r\n','\n').replace('\u2028','\n')


def _drt_tracks(data):
    vectors = list(re.finditer(rb'<SubtitleTrackVec\b[^>]*>.*?</SubtitleTrackVec>',data,re.S))
    check(len(vectors)==1,'无法唯一读取 DRT 字幕轨结构')
    vector = vectors[0]
    return [(vector.start()+m.start(), m.group()) for m in re.finditer(rb'<Sm2TiTrack\b[^>]*>.*?</Sm2TiTrack>',vector.group(),re.S)]


def _drt_cues(track):
    rows = []
    for match in re.finditer(rb'<Sm2TiGenerator\b[^>]*>.*?</Sm2TiGenerator>',track,re.S):
        root = ET.fromstring(match.group())
        check(root.findtext('PrettyType')=='Subtitle','不支持该类字幕生成器')
        name = root.findtext('Name') or ''
        start = int(root.findtext('Start'))
        duration = int(root.findtext('Duration'))
        rows.append((match.start(),match.group(),(normal_newlines(name),start,duration)))
    # Refuse unsupported caption objects, rather than silently dropping them.
    root = ET.fromstring(track)
    check(len(root.findall('./Items/Element'))==len(rows),'字幕轨含未识别的对象，已停止自动写回')
    return rows


def _locate_sequence(archive, track_index, cues):
    expected = Counter(_cue_key(row) for row in cues)
    candidates = []
    for info in archive.infolist():
        if not info.filename.startswith('SeqContainer/') or not info.filename.endswith('.xml'):
            continue
        data = archive.read(info)
        if b'<SubtitleTrackVec>' not in data:
            continue
        tracks = _drt_tracks(data)
        if len(tracks) >= track_index and Counter(row[2] for row in _drt_cues(tracks[track_index-1][1]))==expected:
            candidates.append((info.filename,data,tracks))
    check(len(candidates)==1,'导出文件无法唯一对应当前字幕轨，已保留 SRT 供人工导入')
    return candidates[0]


def rewrite_drt(source, destination, track_index, cues, changes):
    """Patch only identified caption Name character bytes; all other bytes stay."""
    with ZipFile(source) as archive:
        name,data,tracks = _locate_sequence(archive,track_index,cues)
        base,track = tracks[track_index-1]
        rows = _drt_cues(track)
        replacements = []
        for change in changes:
            key = _cue_key(cues[change['cue_index']])
            matching = [row for row in rows if row[2]==key]
            check(len(matching)==1,'同位置重复字幕无法唯一写回')
            at,block,_ = matching[0]
            names = list(re.finditer(rb'<Name>(.*?)</Name>',block,re.S))
            check(len(names)==1,'字幕正文不是受支持的简单文字格式')
            field = names[0]
            replacements.append((base+at+field.start(1),base+at+field.end(1),escape(change['after']).encode('utf-8')))
        changed = data
        for first,last,value in sorted(replacements,reverse=True):
            changed = changed[:first]+value+changed[last:]
        check(changed!=data,'没有可写入的字幕变化')
        with ZipFile(destination,'w') as output:
            for info in archive.infolist():
                output.writestr(info,changed if info.filename==name else archive.read(info))
    with ZipFile(source) as before, ZipFile(destination) as after:
        check(before.namelist()==after.namelist(),'DRT 文件成员发生变化')
        for member in before.namelist():
            if member!=name:
                check(before.read(member)==after.read(member),'DRT 非字幕数据发生变化')
    return name


def subtitle_style(archive_path, track_index, cues):
    """Keep all caption fields (including style blobs) except text and DB IDs."""
    with ZipFile(archive_path) as archive:
        _,_,tracks = _locate_sequence(archive,track_index,cues)
        track = ET.fromstring(tracks[track_index-1][1])
        for element in track.iter():
            element.attrib.pop('DbId',None)
        for element in list(track):
            if element.tag in ('Sequence','SubType'):
                track.remove(element)
        for caption in track.findall('./Items/Element/Sm2TiGenerator'):
            caption.find('Name').text = ''
        return ET.tostring(track,encoding='utf-8')


def _rate(value):
    text = str(value).split()[0]
    known={'23.976':Fraction(24000,1001),'29.97':Fraction(30000,1001),'59.94':Fraction(60000,1001)}
    value=known.get(text,Fraction(text))
    check(value>0,'时间线帧率无效')
    return value


def srt_time(frame, rate):
    value = Fraction(str(frame))*1000/rate
    milliseconds = (value.numerator*2+value.denominator)//(2*value.denominator)
    hours, remainder = divmod(milliseconds,3600000)
    minutes, remainder = divmod(remainder,60000)
    seconds, milliseconds = divmod(remainder,1000)
    return f'{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}'


def write_srt(path,cues,state):
    rate=_rate(state['settings'].get('timelineFrameRate'))
    origin=state['start_frame']
    lines=[]
    for cue in cues:
        if not cue['enabled']:
            continue
        check(cue['start']>=origin and cue['end']>cue['start'],'字幕时码无效')
        lines.append(f"{len(lines)+1}\n{srt_time(cue['start']-origin,rate)} --> {srt_time(cue['end']-origin,rate)}\n{normal_newlines(cue['text'])}")
    path.write_text('\n\n'.join(lines)+'\n',encoding='utf-8-sig')


def _expected_state(before,track_index,changes):
    import copy
    result=copy.deepcopy(before)
    rows=_track(result,track_index)['items']
    for change in changes:
        rows[change['cue_index']]['text']=change['after']
    rows.sort(key=lambda r:(r['start'],r['end'],r['text']))
    return result


def _assert_current(manager,project):
    current=manager.GetCurrentProject()
    check(current and current.GetUniqueId()==project.GetUniqueId(),'工程已切换，校对已停止')


def proofread(manager,project,targets,request,directory,notify):
    """Called inside the existing Resolve lock and current-project context.

    targets are (real script episode, Timeline); UI must supply explicit episode
    mappings, never inventory's fallback selection indices. No project switches.
    """
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    script=Path(request.get('script',''))
    check(script.is_absolute() and script.is_file() and script.suffix.lower() in ('.txt','.docx'),'请选择有效的 TXT 或 DOCX 剧本')
    check(request.get('source')=='current','字幕校对仅处理当前已打开工程')
    check(not project.IsRenderingInProgress(),'当前工程正在渲染，请稍后校对')
    _assert_current(manager,project)
    script_hash=hashlib.sha256(script.read_bytes()).hexdigest()
    report=dict(schema_version=1,script=str(script),script_sha256=script_hash,project_uid=project.GetUniqueId(),
                status='complete',changed_count=0,corrected_count=0,issues=[],episodes=[],files=[],report=str(directory/'字幕校对报告.json'))
    selections=request.get('subtitle_tracks') or {}
    check(isinstance(selections,dict),'字幕轨选择无效')
    pool=project.GetMediaPool()
    for position,(episode,timeline) in enumerate(targets):
        notify('running',5+int(position/max(1,len(targets))*85),f'第{episode}集 · 正在对照当前字幕与剧本')
        row=dict(episode=str(episode),source_timeline=timeline.GetName(),source_timeline_uid=timeline.GetUniqueId(),
                 changed_count=0,corrected_count=0,status='complete',issues=[])
        report['episodes'].append(row)
        copied=None
        try:
            check(re.fullmatch(r'[1-9]\d*',str(episode)),'真实剧本集号无效')
            _,dialogue=get_dialogue(script,str(episode),require_heading=True)
            before=live_snapshot(project,timeline)
            available=[tr for tr in before['tracks'] if tr['kind']=='subtitle' and tr['enabled']
                       and any(cue['enabled'] for cue in tr['items'])]
            selected=selections.get(timeline.GetUniqueId())
            if selected is not None:
                check(type(selected) is int and selected>0,'字幕轨号无效')
                available=[tr for tr in available if tr['index']==selected]
            check(len(available)==1,'请选择一条已启用且含有启用片段的原生字幕轨；Text+ 和烧录字幕需单独处理')
            selected=available[0]
            index=selected['index']
            cues=selected['items']
            check(all(float(c['start']).is_integer() and float(c['end']).is_integer() for c in cues),'字幕含非整数帧时码，已停止自动校对')
            aligned=align_captions(cues,dialogue)
            row.update(track=index,changes=aligned['changes'],issues=aligned['issues'],unmapped_script_lines=aligned['unmapped_script_lines'])
            expected=_expected_state(before,index,aligned['changes'])
            out=directory/('第'+str(episode)+'集_'+uuid.uuid4().hex[:8])
            out.mkdir()
            write(out/'原时间线状态.json',before)
            srt=out/'校对字幕.srt'
            write_srt(srt,_track(expected,index)['items'],before)
            row['srt']=str(srt)
            report['files'].append(str(srt))
            row['corrected_count']=len(aligned['changes'])
            report['corrected_count']+=row['corrected_count']
            instructions=out/'字幕导入说明.txt'
            instructions.write_text('已生成校对字幕 SRT，原时间线和原字幕保留。\n'
                '如未生成修正版时间线：先复制原时间线；将 SRT 导入媒体池，再放到新字幕轨。\n'
                'SRT 时码相对当前时间线起点，导入后须核对第一条和最后一条字幕的位置；保留原轨，仅关闭原轨显示。\n'
                'SRT 不包含原字幕样式，请按原轨设置格式。停用片段不包含在 SRT 内。\n'
                f"原时间线起始帧：{before['start_frame']}；帧率：{before['settings'].get('timelineFrameRate')}。\n"
                '不会补回剧本中可能已经被人工剪掉的对白；不确定项见校对报告。\n',encoding='utf-8-sig')
            if not aligned['changes']:
                row['message']='未发现可安全自动修改的文字；原时间线保留'
            else:
                _assert_current(manager,project)
                check(live_snapshot(project,timeline)==before,'校对期间原时间线已改变，请重新读取后再试')
                original=out/'原时间线.drt'
                corrected=out/'校对副本.drt'
                # SDK exposes numeric constants as float on some Resolve versions.
                export_type=request.get('_export_drt')
                check(type(export_type) in (int,float),'缺少达芬奇 DRT 导出能力')
                check(timeline.Export(str(original),export_type),'无法备份原时间线')
                rewrite_drt(original,corrected,index,cues,aligned['changes'])
                style_before=subtitle_style(original,index,cues)
                _assert_current(manager,project)
                check(live_snapshot(project,timeline)==before,'原时间线在导出期间改变，已停止导入')
                copied=pool.ImportTimelineFromFile(str(corrected))
                check(copied and copied.GetUniqueId()!=timeline.GetUniqueId(),'无法导入独立校对时间线')
                new_name=timeline.GetName()+' · 字幕校对 '+uuid.uuid4().hex[:6]
                check(copied.SetName(new_name) and copied.GetName()==new_name,'无法命名独立校对时间线')
                # DRT import materializes inherited project settings as custom
                # settings. Restore the source's inheritance mode on this copy.
                if str(before['settings'].get('useCustomSettings','0'))!='1':
                    setter=getattr(copied,'SetSetting',None) or getattr(copied,'SetSettings',None)
                    check(callable(setter) and setter('useCustomSettings','0'),'无法保留时间线设置继承方式')
                after=live_snapshot(project,copied)
                write(out/'副本读回状态.json',after)
                write(out/'预期校对状态.json',expected)
                # Import preserves editing state; any observable drift rejects the copy.
                check(after==expected,'校对副本的画面、音轨、字幕时码或人工状态读回不一致')
                readback=out/'副本读回.drt'
                check(copied.Export(str(readback),export_type),'无法导出校对副本供样式复核')
                check(subtitle_style(readback,index,_track(after,index)['items'])==style_before,'字幕样式或字幕轨状态发生变化')
                _assert_current(manager,project)
                source_after=live_snapshot(project,timeline)
                write(out/'原时间线最终读回.json',source_after)
                check(source_after==before,'原时间线在校对期间改变，未保存校对结果')
                check(hashlib.sha256(script.read_bytes()).hexdigest()==script_hash,'剧本在校对期间改变，请重新校对')
                check(manager.SaveProject(),'校对副本尚未保存，请在达芬奇保存后复核')
                check(live_snapshot(project,copied)==expected and live_snapshot(project,timeline)==before,'保存后的时间线读回不一致')
                row.update(timeline=new_name,timeline_uid=copied.GetUniqueId(),changed_count=len(aligned['changes']),
                           message='已保存独立校对时间线，原时间线保留；字幕时码与轨道状态已读回验证')
                report['changed_count']+=row['changed_count']
                copied=None  # Verified copy now belongs to the result, not cleanup.
            if row['issues']:
                row['status']='partial'
        except Exception as exc:
            if copied is not None:
                try:
                    _assert_current(manager,project)
                    check(copied.GetUniqueId()!=timeline.GetUniqueId(),'拒绝移除原时间线')
                    check(pool.DeleteTimelines([copied]),'无法移除未通过校验的独立副本')
                except Exception as cleanup:
                    row['issues'].append(dict(code='copy_cleanup_pending',message=str(cleanup)))
            row['status']='partial'
            row['issues'].append(dict(code='native_copy_unavailable',message=str(exc)))
            row['message']='未自动写入；已生成的 SRT 与报告保留，原时间线未修改'
        for issue in row['issues']:
            report['issues'].append(dict(episode=str(episode),**issue))
        if row['status']!='complete':
            report['status']='partial'
        write(directory/'字幕校对报告.json',report)
    report['message']=f"已生成 {sum(bool(r.get('timeline_uid')) for r in report['episodes'])} 条独立校对时间线，自动校正 {report['changed_count']} 条字幕。"
    if report['issues']:
        report['message']+=' 不确定项保留原文，详见校对报告。'
    write(directory/'字幕校对报告.json',report)
    return report
