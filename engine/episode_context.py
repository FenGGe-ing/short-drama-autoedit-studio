"""Script context for one job. Only the current timeline can supply an edit point."""
from collections import Counter
from difflib import SequenceMatcher
import hashlib
from pathlib import Path
import re
import unicodedata
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile


def _normal(text):
    # Retain signs, decimals and percent. A changed number must not become a match.
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', '', text)
    return ''.join(re.findall(r'[\u3400-\u9fff0-9a-z.%+\-]', text))


def _actor(row):
    return re.split('[（(]', row.get('speaker') or '')[0].strip()[:20]


def _brief(row):
    return dict(actor=_actor(row), text=row.get('text', '')[:100])


def script_stamp(path):
    """Pin the selected draft at submission, including same-name replacements."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timeline_episode(name):
    """Use an unambiguous episode label only as a lookup, never as proof."""
    if __package__:
        from .episode_bin import episode_number
    else:
        from episode_bin import episode_number
    return episode_number(name)


def selected_timelines(project, selected, source_name):
    """Read only selected IDs, without switching Resolve timelines or using caller-supplied names."""
    from score_timeline import timelines
    current = timeline_episode(source_name)
    if not current:
        return {}
    allowed = set(selected)
    labels = {}
    for tl in timelines(project):
        uid = tl.GetUniqueId()
        if uid not in allowed:
            continue
        name = tl.GetName()
        episode = timeline_episode(name)
        if episode is None or abs(episode - current) > 2:
            continue
        if episode == current:
            labels[uid] = (episode, [])  # This cut is checked against actual speech in attach_score_context.
            continue
        captions = []
        try:
            for track in range(1, tl.GetTrackCount('subtitle') + 1):
                if not tl.GetIsTrackEnabled('subtitle', track):
                    continue
                cues = [c for c in (tl.GetItemListInTrack('subtitle', track) or []) if c.GetClipEnabled()]
                if cues:
                    captions.append([c.GetName() for c in sorted(cues, key=lambda c: c.GetStart())])
        except (AttributeError, TypeError, RuntimeError, ValueError, OSError):
            # An unreadable second track or inactive timeline is not a verified source.
            captions = []
        labels[uid] = (episode, captions[0] if len(captions) == 1 else [])
    return labels


def _match(rows, texts, *, bindings=None, allow_partial=False):
    """Check ordered dialogue; optionally match a well-anchored excerpt of this episode."""
    expected = [_normal(row['text']) for row in rows]
    parts = [_normal(text) if isinstance(text, str) else '' for text in texts]
    script = ''.join(expected)
    heard = ''.join(parts)
    if min(len(script), len(heard)) < 10:
        return None
    # A timeline may contain only an excerpt. Locate it by at least two
    # distinct, complete lines that occur exactly once on both sides. These
    # anchors choose one contiguous script window; they do not prove other
    # lines or let an unrelated neighboring episode supply edit points.
    first = 0
    portion = script
    partial = allow_partial and len(heard) < .80 * len(script)
    if partial:
        anchors = []
        offset = 0
        for text in expected:
            at = heard.find(text) if len(text) >= 4 else -1
            if (at >= 0 and at == heard.rfind(text) and
                    script.find(text) == offset == script.rfind(text)):
                anchors.append((offset, at, len(text)))
            offset += len(text)
        if (len(anchors) < 2 or sum(item[2] for item in anchors) < 12 or
                [item[1] for item in anchors] != sorted(item[1] for item in anchors)):
            return None
        left, right = anchors[0], anchors[-1]
        first = max(0, left[0] - left[1])
        last = min(len(script), right[0] + right[2] + len(heard) - right[1] - right[2])
        portion = script[first:last]
    # A recap / radically different cut must not inherit episode context.
    if min(len(portion), len(heard)) < .58 * max(len(portion), len(heard)):
        return None
    blocks = [(a + first, b, n) for a, b, n in
              SequenceMatcher(None, portion, heard, autojunk=False).get_matching_blocks()]
    matched = sum(n for _, _, n in blocks if n >= 2)
    if matched < (.75 if partial else .64) * max(len(portion), len(heard)):
        return None
    # Keep only dialogue quoted on this cut. Never infer a missing payment,
    # negation or speaker from a loosely matching script.
    positions = {}
    literal_rows = {}
    bounds = []
    offset = 0
    distinct, repeated, anchors = set(), set(), []
    for index, text in enumerate(expected):
        end = offset + len(text)
        bounds.append((offset, end))
        at = heard.find(text)
        if script.find(text) != script.rfind(text) or at != heard.rfind(text):
            repeated.add(index)
        elif len(text) >= 4 and at >= 0:
            anchors.append(at)
        for a, b, length in blocks:
            if a <= offset < end <= a + length:
                pos = b + offset - a
                literal_rows[index] = _brief(rows[index])
                if index not in repeated and len(text) >= 4:
                    distinct.add(text)
                positions.update((k, index) for k in range(pos, pos + len(text)))
                break
        offset = end
    if len(distinct) < 2 or sum(map(len, distinct)) < 10:
        return None
    # Also reject reordered unique dialogue that a longest-subsequence match would skip.
    if anchors != sorted(anchors):
        return None
    actors = {}
    offset = 0
    for index, text in enumerate(parts):
        end = offset + len(text)
        where = positions.get(offset)
        if where is not None and text and positions.get(end-1) == where:
            if where not in repeated:
                actors[index] = literal_rows[where]['actor']
            if bindings is not None and expected[where] in distinct:
                bindings.setdefault(where, []).append(index)
        elif len(text) >= 6 and script.count(text) == heard.count(text) == 1:
            # A long line can span several speech cues. If one cue is exact
            # and unique inside a single script line, a difference in a later
            # cue must not erase its speaker. Do not promote the whole line.
            for a, b, length in blocks:
                if b <= offset < end <= b + length:
                    pos = a + offset - b
                    for row_index, (lo, hi) in enumerate(bounds):
                        if lo <= pos and pos + len(text) <= hi:
                            actors[index] = _actor(rows[row_index])
                            break
                    break
        offset = end
    return literal_rows, actors


def _scene_labels(rows, episode):
    """Keep only the scene identity. Headings may include names, notes or paths."""
    labels = []
    previous = ''
    number = ordinal = 0
    for row in rows:
        heading = unicodedata.normalize('NFKC', row.get('scene') or '').strip()
        if heading == previous:
            labels.append(labels[-1] if labels else '')
            continue
        previous = heading
        value = heading.removeprefix('场景:').strip()
        match = re.fullmatch(r'(\d{1,5})\s*-\s*(\d{1,5})(?!\d).*', value)
        if match:
            if int(match[1]) != episode or int(match[2]) <= number:
                return None  # A different episode or conflicting / reordered headers.
            number = int(match[2])
        elif not (heading.startswith('场景:') and value):
            return None
        # A script code like "1-2" would also identify otherwise unverified
        # silent clips by filename in sound_spotting._scene_changes.
        ordinal += 1
        labels.append(f'场{ordinal}')
    return labels


_TRANSITION = re.compile(r'^(?:【|\[)?\s*(闪回结束|回到现实|回到现在|闪出|闪回)(?=[】\]：:，、\s]|$)')


def _scene_speech(cue, line):
    """Require the retained words and their timeline frames, not a display timestamp."""
    if cue.get('evidence') not in ('asr', 'caption_and_asr'):
        return False
    start, end = cue['speech_start_frame'], cue['speech_end_frame']
    words = cue['timed_characters']
    if not all(isinstance(w, (tuple, list)) and len(w) >= 2 and isinstance(w[0], str)
               and type(w[1]) is int and start <= w[1] < end for w in words):
        return False
    text = _normal(cue['text'])
    return (text == _normal(line.get('text') or '') == _normal(''.join(w[0] for w in words))
            and words[0][1] == start and all(a[1] <= b[1] for a, b in zip(words, words[1:])))


def _score_scenes(script, episode, bindings, spoken, evidence, info):
    """Annotate verified speech, never invent a time or copy stage directions."""
    lines, cues = evidence['lines'], evidence['cues']
    labels = _scene_labels(script, episode)
    info.update(scene_lines=0, scene_count=0, transition_count=0)
    # score_evidence._spoken emits exactly one line per timeline cue. A shared
    # line could move an entrance to the start of another speaker or a caption.
    if (not labels or len(lines) != len(cues)
            or any(type(c.get('line')) is not int or c['line'] != n for n, c in enumerate(cues, 1))
            or any(line.get('scene') or line.get('transition_before') for line in lines)):
        return
    last = -1
    for cue in spoken:
        start, end = cue.get('speech_start_frame'), cue.get('speech_end_frame')
        if not (type(start) is int and type(end) is int and last < start < end <= evidence.get('frames', end)):
            return
        last = start

    previous_line = previous_end = 0
    for row, indices in bindings.items():
        parts = [spoken[i] for i in indices]
        first, final = parts[0]['line'], parts[-1]['line']
        # A unique utterance may have several subtitle breaks. Never promote
        # a partial quote, a caption-only gap or a cue straddling two rows.
        if (final - first + 1 != len(parts)
                or ''.join(_normal(c['text']) for c in parts) != _normal(script[row]['text'])
                or any(not _scene_speech(c, lines[c['line']-1]) for c in parts)
                or any(_actor(line) and _actor(line) != _actor(script[row]) for line in lines[first-1:final])):
            continue
        scene = labels[row]
        adjacent = first == previous_line + 1 and previous_end <= parts[0]['speech_start_frame']
        previous_line, previous_end = final, max(c['speech_end_frame'] for c in parts)
        transition = _TRANSITION.match((script[row].get('transition_before') or '').strip())
        # Re-entering the same label after a blank would look like a new
        # scene downstream. Resume only at a verified, actual scene entrance.
        continuation = first > 1 and scene and lines[first-2].get('scene') == scene
        entrance = row > 0 and labels[row-1] != scene
        if not (continuation or adjacent and (first == 1 or entrance or transition)):
            continue
        if scene:
            for line in lines[first-1:final]:
                line['scene'] = scene
            info['scene_lines'] += len(parts)
        if transition and adjacent:
            lines[first-1]['transition_before'] = transition[1]
            info['transition_count'] += 1
    info['scene_count'] = len({line['scene'] for line in lines if line.get('scene')})


def attach_score_context(job, selected, source_id, evidence, report):
    """Construct temporary per-timeline context. Never add script words to the actual cue list."""
    info = report['score_script'] = dict(mode='timeline_only', neighbors=[])
    enriched = dict(job, _script_scope=(), _score_neighbors={})
    if not job.get('_score_script'):
        info['reason'] = '未指定可核对的分集剧本，仅按时间线判断'
        return enriched
    episode = selected.get(source_id, (None,))[0]
    counts = Counter(n for n, _ in selected.values())
    if not episode:
        info['reason'] = '当前时间线未被选中或集号无法识别，仅按时间线判断'
        return enriched
    path = Path(job['_score_script'])
    from planner import get_dialogue
    try:
        if script_stamp(path) != job.get('_score_script_sha256'):
            info['reason'] = '剧本版本已变，仅按时间线判断'
            return enriched
        by_episode = {n: captions for n, captions in selected.values() if counts[n] == 1}
        nearby = {}
        # The current timeline is identified by source_id and checked using
        # its own actual speech. Other cuts of this episode are not neighbors.
        # A duplicated adjacent episode remains ambiguous and cannot be used.
        scope = set(by_episode) | {episode}
        _, script = get_dialogue(path, episode, True, neighbors=nearby, scope=tuple(map(str, scope)))
        if script_stamp(path) != job['_score_script_sha256']:
            info['reason'] = '读取时剧本已变化，仅按时间线判断'
            return enriched
    except (OSError, ValueError, KeyError, ParseError, BadZipFile):
        info['reason'] = '分集剧本无法核对，仅按时间线判断'
        return enriched
    spoken = [c for c in evidence['cues'] if c.get('timed_characters') and
              c.get('evidence') in ('asr', 'caption_and_asr')]
    bindings = {}
    matches = _match(script, [cue.get('text', '') for cue in spoken], bindings=bindings, allow_partial=True)
    if matches is None:
        info['reason'] = '当前时间线的实录对白与剧本版本或顺序不符'
        return enriched
    current, actors = matches
    info.update(episode=episode, verified_lines=len(current), script_sha256=job['_score_script_sha256'])
    for i, actor in actors.items():
        n = spoken[i].get('line')
        if (actor and type(n) is int and 1 <= n <= len(evidence['lines'])
                and not evidence['lines'][n-1].get('speaker')):
            evidence['lines'][n-1]['speaker'] = actor
    _score_scenes(script, episode, bindings, spoken, evidence, info)
    # A gap or mismatched episode stops the chain on that side.
    for delta in (-1, 1):
        for step in (1, 2):
            other = episode + step * delta
            if other not in nearby:
                break
            verified = _match(nearby[other], by_episode[other])
            if not verified:
                break
            enriched['_score_neighbors'][other] = verified[0]
            info['neighbors'].append(dict(episode=other, verified_lines=len(verified[0])))
    enriched['_score_episode'] = episode
    enriched['_script_scope'] = tuple(str(n) for n in sorted([episode, *enriched['_score_neighbors']]))
    if info['neighbors']:
        info['mode'] = 'verified_neighbors'
    else:
        info.update(mode='current_episode', reason='没有可核对的相邻集，沿用本集实录对白')
    return enriched


def attach_edit_context(job, lines, groups, story):
    """Keep the current scene bounded and distinct from neighboring background."""
    from model_api import is_api
    from dialogue_prosody import summary
    local = not is_api(job.get('model_profile'))
    spoken = {}
    for group in groups:
        n = group['line']
        spoken[n] = spoken.get(n, '') + group['text']
    snippets = {}
    delivery = {}
    for n, text in spoken.items():
        line = lines[n-1]
        if local and line.get('prosody'):
            hint = summary(line)
            if hint:
                # summary() already bounds the number of cues. Cutting by character
                # count can remove the confidence warning or split a measurement.
                delivery[n] = hint
        action = line.get('action_before', '')[-55:]
        snippets[n] = f'{_actor(line)}〈{action}〉{text[:70]}' if action else f'{_actor(line)} {text[:70]}'
    scenes = {}
    for n in snippets:
        around = [snippets[k] for k in range(n-1, n+2) if k in snippets and
                  lines[k-1].get('scene') == lines[n-1].get('scene')]
        note = '。'.join(around)[:255]
        if n in delivery:
            note += '。本句原声参考 ' + delivery[n]
        scenes[n] = note
    job['_scene_context'] = scenes
    job['_delivery'] = delivery
    ep = str(job.get('episode', ''))
    if ep.isdecimal() and story:
        allowed = set(job.get('_script_scope', (ep,)))
        job['_score_episode'] = int(ep)
        job['_score_neighbors'] = {other: {i: _brief(row) for i, row in enumerate(rows)}
                                    for other, rows in story.items() if str(other) in allowed and str(other) != ep}


def _clues(text):
    # Reuse the offline subtitle dictionary. Repeated pronouns and sentence
    # fragments split across word boundaries do not establish a story link.
    from subtitle_language.chinese_lexicon import tag_words
    from sound_spotting import PROP_NAME
    text = _normal(text)
    return {text[w.start:w.end] for w in tag_words(text)
            if w.end - w.start >= 2 and (w.tag.startswith('n') or w.tag in ('vn','eng','i')
                                        or PROP_NAME.fullmatch(text[w.start:w.end]))}


def music_background(job, anchors):
    """Return only related lines for this window. No foreign frame IDs or evidence keys."""
    notes = {}
    deliveries = job.get('_delivery', {})
    speech = [a for a in anchors if a.basis == 'speech' and a.text]
    if deliveries:
        summary = [{'spoken': a.text[:24], 'voice': deliveries[a.line]} for a in speech if a.line in deliveries]
        if summary:
            notes['delivery'] = summary[:6]
    neighbors = job.get('_score_neighbors', {})
    if not neighbors or not speech:
        return notes
    episode = job['_score_episode']
    allowed = set(job.get('_script_scope', ()))
    current = [(_clues(a.text), _actor({'speaker': a.speaker})) for a in speech]
    for ep, rows in sorted(neighbors.items(), key=lambda pair: abs(pair[0] - episode)):
        if str(ep) not in allowed or ep == episode:
            continue
        terms = {i: _clues(row['text']) for i, row in rows.items()}
        frequency = Counter(word for group in terms.values() for word in group)
        links = []
        for i, row in rows.items():
            for words, actor in current:
                # Bind actor and clue to the same utterance. A speaker elsewhere
                # in this model window is not evidence for the current phrase.
                shared = {w for w in words & terms[i] if frequency[w] == 1}
                same_actor = bool(actor and actor == row['actor'])
                if not shared or (not same_actor and sum(map(len, shared)) < 3):
                    continue
                links.append((sum(map(len, shared))+int(same_actor), i, sorted(shared)[:3]))
        if not links:
            continue
        score, focus, shared = max(links, key=lambda item: (item[0], -item[1]))
        if any(value == score and other != focus for value,other,_ in links):
            continue  # Tied story references are ambiguous. Stay in this episode.
        if ep < episode and 'prior' not in notes:
            # Supply a short setup plus the immediate answer, not a complete episode.
            notes['prior'] = [rows[k] for k in (focus, focus+1) if k in rows]
        elif ep > episode and 'foreshadow' not in notes:
            # The current phrase has a later echo. Do not reveal the later event.
            notes['foreshadow'] = shared
        if 'prior' in notes and 'foreshadow' in notes:
            break
    return notes

