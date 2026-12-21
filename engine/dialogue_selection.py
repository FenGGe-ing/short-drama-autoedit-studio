"""Choose continuous, source-timed performances before laying out subtitles."""
from collections import defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import math
from pathlib import Path
import re

from dialogue_variants import resolve_variants
from local_evidence import clean


PHRASE_BREAK = re.compile(r"[，,。.!！?？、;；：:…]+")
BEAM_WIDTH = 32
MIN_SIDE = 3
SHORT_LINE_MAX_CHARS = 8
EPSILON = 1e-6
MAX_POINT_GAP = 1.2
TAKE_NUMBER = re.compile(r"^\s*(\d+(?:[-－_]\d+){2,})(.*)$")
REVISION_LABEL = re.compile(r"脸改|改脸|修脸|脸部修正|面部修正|年龄(?:调整|修正|修复)|修正年龄|"
                            r"^(?:改\d+|修订\d*|修正版\d*|修正\d*)$")


def _card_alignments(units, script, limit):
    """Align a whole take and retain plausible offsets for repeated script text."""
    heard = "".join(unit[0] for unit in units)
    if not heard or not script:
        return [({}, 0.0)]
    width = len(script) + 1
    directions = []
    previous = [0] * width
    for i, a in enumerate(heard, 1):
        current = [-3 * i] + [0] * (width - 1)
        trace = bytearray(width)
        for j, b in enumerate(script, 1):
            diag = previous[j - 1] + (5 if a == b else -2)
            left = current[j - 1] - 3
            up = previous[j] - 3
            val = max(diag, left, up)
            current[j] = val
            trace[j] = 0 if val == diag else (1 if val == left else 2)
        directions.append(trace)
        previous = current

    endings = sorted(range(width), key=previous.__getitem__, reverse=True)
    minimum = previous[endings[0]] - max(3, len(heard) // 5)
    results = []
    for end in endings:
        if previous[end] < minimum:
            break
        i, j = len(heard), end
        mapping = {}
        while i and j:
            step = directions[i - 1][j]
            if step == 0:
                mapping[j - 1] = i - 1
                i -= 1
                j -= 1
            elif step == 1:
                j -= 1
            else:
                i -= 1
        if any(sum(other.get(k) == v for k, v in mapping.items()) >= .72 * len(mapping)
               for other, _ in results):
            continue
        score = sum(heard[v] == script[k] for k, v in mapping.items()) / len(heard)
        results.append((mapping, score))
        if len(results) == limit:
            break
    return results


def match_card(units, script):
    return _card_alignments(units, script, 1)[0]


def _keep_clause_end(row, lines, alignments):
    """Do not steal the last word of a fully heard clause for a missing short reply."""
    possible = [(a, b) for a, b in zip(lines, lines[1:])
                if 1 <= len(b.text) <= 2 and len(a.text) >= len(b.text)+3 and a.text.endswith(b.text)]
    if not possible:
        return
    from subtitle_timeline import _source_transcription
    marks, letters = _source_transcription(row)
    if not marks or not letters:
        return
    words = row['units']
    for mapping, _ in alignments:
        for prior, reply in possible:
            n = len(reply.text)
            index = mapping.get(reply.start)
            if index is None or index+n > len(words) or index+n not in marks:
                continue
            start = index+n-len(prior.text)
            if (start < 0 or (start and start not in marks)
                    or any(p in marks for p in range(start+1, index+n))
                    or any(k in mapping for k in range(prior.end-n, prior.end))
                    or any(mapping.get(prior.start+k) != start+k for k in range(len(prior.text)-n))
                    or any(mapping.get(reply.start+k) != index+k for k in range(n))
                    or ''.join(letters[start:index+n]).lower() != prior.text
                    or ''.join(letters[index+n:index+n+n]).lower() == reply.text
                    or any(u[1] >= u[2] for u in words[index-1:index+n])
                    or any(not -EPSILON <= words[i][1]-words[i-1][2] <= .12+EPSILON
                           for i in range(index,index+n))):
                continue
            for k in range(n):
                mapping[prior.end-n+k] = mapping.pop(reply.start+k)


@dataclass(frozen=True, slots=True)
class ScriptLine:
    number: int
    start: int
    end: int
    text: str
    stops: tuple
    punctuation: frozenset


@dataclass(frozen=True, slots=True)
class Candidate:
    source: int
    line: int
    start: int
    end: int
    first: int
    last: int
    start_s: float
    end_s: float
    head_clear: bool
    tail_clear: bool
    head_exact: int
    tail_exact: int
    value: float
    mapping: dict
    untimed: dict


@dataclass(slots=True)
class PathState:
    score: float
    last: Candidate | None
    used: tuple
    previous: "PathState | None" = None


def _script_lines(lines, word_stops):
    names = {re.split(r"[（(]", line.get("speaker", ""))[0].strip() for line in lines}
    names = {clean(name) for name in names if len(clean(name)) >= 2}
    result = []
    start = 0
    for number, line in enumerate(lines, 1):
        text = clean(line["text"])
        if not text:
            continue
        position = 0
        punctuation = {0}
        for part in PHRASE_BREAK.split(line["text"]):
            position += len(clean(part))
            punctuation.add(position)
        protected = set()
        for name in sorted(names):
            for occurrence in re.finditer(re.escape(name), text):
                protected.update(range(occurrence.start() + 1, occurrence.end()))
        breaks = ({0, len(text)} | word_stops(text) | punctuation) - protected
        result.append(ScriptLine(number, start, start + len(text), text,
                                 tuple(start + stop for stop in sorted(breaks)),
                                 frozenset(start + stop for stop in punctuation - protected)))
        start += len(text)
    return result


def _sound_edges(units, duration):
    """Keep only positive spans and detect boundaries inside one acoustic token."""
    valid = {}
    for idx, unit in enumerate(units):
        a, b = unit[1:3]
        if 0 <= a < min(b, duration) and b <= duration + .0001:
            valid[idx] = (a, min(b, duration))
    indices = list(valid)
    heads = set()
    tails = set()
    if indices:
        heads.add(indices[0])
        tails.add(indices[-1])
    for left, right in zip(indices, indices[1:]):
        if valid[left][1] <= valid[right][0] + EPSILON:
            tails.add(left)
            heads.add(right)
    return valid, heads, tails


def _prefix_run(exact, start, end, backward=False):
    indices = range(end - 1, start - 1, -1) if backward else range(start, end)
    count = 0
    for position in indices:
        if position not in exact:
            break
        count += 1
    return count


def _near_anchor(position, direction, mapping, untimed, units):
    """A recognized zero-length character may share a neighbouring real boundary."""
    anchor = mapping.get(position)
    if anchor is not None:
        return position
    edge = untimed.get(position)
    if edge is not None:
        for distance in (1, 2):
            nearby = position + direction * distance
            anchor = mapping.get(nearby)
            if anchor is not None:
                endpoint = units[anchor][1 if direction > 0 else 2]
                if abs(edge - anchor) <= distance and abs(units[edge][1] - endpoint) <= MAX_POINT_GAP + EPSILON:
                    return nearby
            if nearby not in untimed:
                break
    return None


def observed_boundary(position, direction, mapping, untimed, units):
    anchor = _near_anchor(position, direction, mapping, untimed, units)
    if anchor is None:
        return None
    endpoint = units[mapping[anchor]][1 if direction > 0 else 2]
    if position in untimed:
        point = units[untimed[position]][1]
        endpoint = min(point, endpoint) if direction > 0 else max(point, endpoint)
    return endpoint


def _candidates(source, row, script, lines, alignment, score, sound, equivalent=()):
    units = row["units"]
    valid, heads, tails = sound
    mapping = {pos: idx for pos, idx in alignment.items() if idx in valid}
    if not mapping:
        return
    exact = {pos for pos, idx in mapping.items() if units[idx][0] == script[pos]}
    if equivalent:
        exact.update(pos for pos in equivalent if pos in mapping)
        score = len(exact)/len(units)
    if score < .30:
        return
    untimed = {pos: idx for pos, idx in alignment.items() if idx not in valid
               and units[idx][0] == script[pos] and 0 <= units[idx][1] == units[idx][2] <= row["duration"]}
    first, last = min(alignment), max(alignment)
    for line in lines:
        if last < line.start or first >= line.end:
            continue
        # Lexical stops may recover the audible part of a line. Limit interior
        # cuts to edges with actual speech on the corresponding side.
        starts = [(p, _near_anchor(p, 1, mapping, untimed, units)) for p in line.stops
                  if p in exact or p in line.punctuation]
        ends = [(p, _near_anchor(p - 1, -1, mapping, untimed, units)) for p in line.stops
                if p - 1 in exact or p in line.punctuation]
        for start, first_timed in starts:
            for end, last_timed in ends:
                size = end - start
                whole = start == line.start and end == line.end
                if (size <= 0 or first_timed is None or last_timed is None or first_timed > last_timed
                        or (size < MIN_SIDE and not whole)):
                    continue
                positions = [p for p in range(start, end) if p in mapping]
                hits = sum(p in exact for p in positions)
                recognized_untimed = sum(p in untimed for p in range(start, end))
                if (len(positions) + recognized_untimed < math.ceil(size * .70)
                        or hits + recognized_untimed < min(size, max(MIN_SIDE, math.ceil(size * .54)))
                        or hits < max(1, math.ceil(size * .48))):
                    continue
                first_unit, last_unit = mapping[first_timed], mapping[last_timed]
                start_s = observed_boundary(start, 1, mapping, untimed, units)
                end_s = min(row["duration"], observed_boundary(end - 1, -1, mapping, untimed, units))
                if end_s - start_s < .04 - EPSILON:
                    continue
                breaks = [(mapping[left], mapping[right]) for left, right in zip(positions, positions[1:])]
                if any(valid[a][0] > valid[b][0] + EPSILON or valid[a][1] > valid[b][1] + EPSILON
                       or (b - a >= 6 and valid[b][0] - valid[a][1] >= 2) for a, b in breaks):
                    continue
                head_exact = _prefix_run(exact, first_timed, last_timed + 1)
                tail_exact = _prefix_run(exact, first_timed, last_timed + 1, backward=True)
                if (start not in line.punctuation and (head_exact < 2 or first_unit not in heads)
                        or end not in line.punctuation and (tail_exact < 2 or last_unit not in tails)):
                    continue
                value = 2 * hits + .3 * (len(positions) - hits) - .24 * (size - len(positions) - recognized_untimed)
                value += (1.3 if whole else 0) + .22 * score - .38
                yield Candidate(source, line.number, start, end, first_unit, last_unit, start_s, end_s,
                                first_unit in heads, last_unit in tails, head_exact, tail_exact, value,
                                mapping, untimed)


def _separate(previous, candidate, fps):
    first = math.ceil(previous.end_s * fps - 1e-7)
    last = math.floor(candidate.start_s * fps + 1e-7)
    return first <= last


def _advance(state, candidate, fps):
    previous = state.last
    prior_use = state.used[candidate.source]
    same = previous is not None and previous.source == candidate.source
    if prior_use is not None:
        if candidate.first <= prior_use.last or candidate.start_s < prior_use.start_s - EPSILON:
            return None
        if candidate.end_s < prior_use.end_s - EPSILON:
            return None
        if not same and not _separate(prior_use, candidate, fps):
            return None
    if same:
        # Exact timestamps may be shared by characters of the same source word.
        # Keep those candidates in one physical cut. A change of source requires
        # independently audible boundaries on both sides below.
        if candidate.start_s < previous.end_s - EPSILON and candidate.first != previous.last + 1:
            return None
        return .26 if candidate.start == previous.end else 0.0
    if not candidate.head_clear or (previous and not previous.tail_clear):
        return None
    if previous is None:
        return 0.0
    if previous.line == candidate.line:
        if (previous.end - previous.start < MIN_SIDE or candidate.end - candidate.start < MIN_SIDE
                or previous.tail_exact < 2 or candidate.head_exact < 2):
            return None
        return -5.5
    return -3.9


def _state_rank(state):
    return state.score, -(state.last.end if state.last else 0)


def _revision_preferences(rows, script):
    """A clearly marked correction earns preference when both cards perform the same text."""
    families = defaultdict(list)
    for source, row in enumerate(rows):
        identifier = TAKE_NUMBER.fullmatch(Path(row["path"]).stem)
        if not identifier:
            continue
        label = identifier[2].strip(" -－_（）()【】")
        take = tuple(int(part) for part in re.split("[-－_]", identifier[1]))
        text = "".join(unit[0] for unit in row["units"])
        positions = {pos for pos, idx in row["map"].items()
                     if row["units"][idx][0] == script[pos] and row["units"][idx][1] < row["units"][idx][2]}
        families[take].append((source, label, text, positions))

    preferred = defaultdict(set)
    evidence = []
    for take, members in families.items():
        corrections = [member for member in members if REVISION_LABEL.search(member[1])]
        originals = [member for member in members if not REVISION_LABEL.search(member[1])]
        for source, label, text, positions in corrections:
            for original, _, previous, original_positions in originals:
                shared = positions & original_positions
                if (len(text) < 3 or len(previous) < 3 or len(shared) < min(5, len(text), len(previous))
                        or len(shared) < .82 * max(len(positions), len(original_positions))):
                    continue
                similarity = SequenceMatcher(None, text, previous, autojunk=False).ratio()
                if similarity < .88:
                    continue
                preferred[source].update(shared)
                rows[source]["related_takes"].add(rows[original]["path"])
                rows[original]["related_takes"].add(rows[source]["path"])
                evidence.append((source, dict(original=rows[original]["path"], revised=rows[source]["path"],
                                              take="-".join(str(part) for part in take), label=label,
                                              recognized_similarity=round(similarity, 3),
                                              common_timed_matches=len(shared))))
    return preferred, evidence


def _protect_short_lines(script, lines, rows, options):
    """Give uniquely timed short complete lines enough weight to survive two cuts."""
    protected = []
    for line in lines:
        size = line.end - line.start
        if not MIN_SIDE <= size <= SHORT_LINE_MAX_CHARS:
            continue
        candidates = options.get(line.start, [])
        anchored = []
        for i, c in enumerate(candidates):
            if c.end != line.end or not c.head_clear or not c.tail_clear or c.end_s - c.start_s < .30:
                continue
            positions = range(c.start, c.end)
            if any(p not in c.mapping for p in positions):
                continue
            units = rows[c.source]["units"]
            if sum(script[p] == units[c.mapping[p]][0] for p in positions) >= max(3, math.ceil(.75 * size)):
                anchored.append((i, c.source))
        sources = {source for _, source in anchored}
        if len(sources) == 1:
            for i, _ in anchored:
                candidates[i] = replace(candidates[i], value=candidates[i].value + .65)
            protected.append((line.number, rows[next(iter(sources))]["path"]))
    return protected


def _choose(rows, options, length):
    pending = defaultdict(dict)
    unused = (None,) * len(rows)
    pending[0][(),unused] = PathState(0.0,None,unused)
    stops = sorted({0, length, *options, *(c.end for items in options.values() for c in items)})
    fps = [float(row["fps"]) for row in rows]
    for i, position in enumerate(stops[:-1]):
        pool = pending.pop(position)
        states = sorted(pool,key=lambda k:_state_rank(pool[k]),reverse=True)[:BEAM_WIDTH]
        carried = pending[stops[i+1]]
        # A path changes one source at a time. Reuse the exact keys of every
        # other source and build the back-pointer only for a winning path.
        choices = [(c, c.source, fps[c.source], pending[c.end],
                    (c.source,c.end,c.tail_exact), ((c.last,c.end_s,c.tail_clear),))
                   for c in options.get(position,())]
        for key in states:
            state = pool[key]
            old = carried.get(key)
            if old is None or state.score > old.score:
                carried[key] = state
            used = key[1]
            for candidate,source,rate,targets,boundary,token in choices:
                adjustment = _advance(state, candidate, rate)
                if adjustment is None:
                    continue
                score = state.score + adjustment + candidate.value
                new_key = boundary, used[:source]+token+used[source+1:]
                old = targets.get(new_key)
                if old is None or score > old.score:
                    selected = state.used[:source]+(candidate,)+state.used[source+1:]
                    targets[new_key] = PathState(score,candidate,selected,state)
    # A path can leave a token open while continuing on that source. The final
    # cut must end at a complete token even when the last script words are absent.
    state = max((s for s in pending[length].values() if s.last is None or s.last.tail_clear),
                key=_state_rank, default=None)
    selected = []
    while state and state.last is not None:
        selected.append(state.last)
        state = state.previous
    return list(reversed(selected))


def _choose_variants(rows, options, script, repairs):
    normal = _choose(rows,options,len(script))
    possible = defaultdict(dict)
    for repair in repairs:
        if not any(repair.covers(c) for c in normal):
            pair = repair.comparison
            possible[pair.line,pair.script_span].setdefault((repair.source,pair.tokens[repair.winner]),repair)
    # Two distinct answers to the same question do not warrant a forced cut.
    agreed = [next(iter(items.values())) for items in possible.values() if len(items)==1]
    if not agreed:
        return normal, []
    enhanced = {}
    for start, candidates in options.items():
        enhanced[start] = []
        for c in candidates:
            priorities = []
            for repair in agreed:
                if not repair.covers(c):
                    continue
                # Reimburse the old script's literal-match advantage and the
                # cost of replacing a complete spoken passage between two cuts.
                other = repair.comparison.readings[1-repair.winner].candidate
                chosen = repair.comparison.readings[repair.winner].candidate
                priorities.append(max(0.,other.value-chosen.value)+8.2)
            enhanced[start].append(replace(c,value=c.value+max(priorities)) if priorities else c)
    selected = _choose(rows,enhanced,len(script))
    applied = [repair for repair in agreed if any(repair.covers(c) for c in selected)]
    allowed = {pos for repair in applied for pos in range(*repair.comparison.script_span)}
    normal_coverage = {pos for c in normal for pos in range(c.start,c.end) if pos in c.mapping or pos in c.untimed}
    new_coverage = {pos for c in selected for pos in range(c.start,c.end) if pos in c.mapping or pos in c.untimed}
    if normal_coverage-new_coverage-allowed:
        return normal, []
    return selected, applied


def _short_reply_kind(expected, heard, names):
    """An isolated answer can be missed by the global text alignment."""
    if expected == heard:
        return '逐字'
    if len(heard) != len(expected) or len(heard) < 2:
        return None
    # The call must name a character in this script. Do not relax sound
    # matching for arbitrary two-character phrases or assign a speaker by face.
    try:
        from subtitle_language.script_spelling import _pinyin
        if (len(expected) == 2 and expected[0] == expected[1] and heard[0] == '小'
                and any(name.endswith(expected[1]) for name in names)
                and _pinyin(heard[1]) == _pinyin(expected[1])):
            return '剧中称呼异读'
        if (len(expected) >= 3 and sum(a != b for a, b in zip(expected, heard)) == 1
                and any(name[-2:] in expected for name in names)
                and all(a == b or _pinyin(a) == _pinyin(b) for a, b in zip(expected, heard))):
            return '剧中称呼同音'
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    return None


def _unit_span(candidate):
    """Candidate mappings are whole-card alignments. Count only its own words."""
    indexes = [candidate.first,candidate.last]
    for k in range(candidate.start,candidate.end):
        for source in (candidate.mapping,candidate.untimed):
            if k in source:
                indexes.append(source[k])
    return min(indexes),max(indexes)+1


def _recover_turns(rows, lines, script_lines, selected):
    """Bind isolated words to existing, continuous takes without reordering sound.

    The main path is monotone in the script. Actors sometimes finish an exchange
    with an earlier scripted response. Only a unique verbatim, adjacent response
    on that same card may be out of order. Never switch takes to get it.
    """
    recovered = []
    by_number = {line.number: line for line in script_lines}
    by_line = {}
    for c in selected:
        by_line.setdefault(c.line,[]).append(c)
    names = {clean(re.split(r'[（(]', line.get('speaker', ''))[0]) for line in lines}
    names = {name for name in names if len(name) >= 2}
    for line in script_lines:
        chosen = by_line.get(line.number)
        if chosen:
            # A trailing zero-time character far past the spoken sentence can
            # hide the preceding, timed clause. Never extend a word to it.
            head = chosen[-1]
            count = line.end - head.end
            if not 3 <= count <= 12 or head.end - head.start < 2:
                continue
            source, base = head.source, head.end
            left = selected.index(head)
            right = left + 1
        else:
            if not 2 <= len(line.text) <= SHORT_LINE_MAX_CHARS:
                continue
            before, after = by_line.get(line.number - 1), by_line.get(line.number + 1)
            if not before or not after or before[-1].source != after[0].source:
                continue
            head = before[-1]
            if head.end != by_number[head.line].end or after[0].start != by_number[after[0].line].start:
                continue
            left, right = selected.index(head), selected.index(after[0])
            if right != left + 1:
                continue
            source, base = head.source, line.start
        row = rows[source]
        scene = lines[line.number - 1].get('scene')
        if not scene or not row.get('wav'):
            continue
        units = row['units']
        expected = line.text[base - line.start:]
        choices = []
        # Look within the neighbouring exchange only. A partial tail has
        # exactly one possible place, immediately after its chosen prefix.
        for offset in range(3 if base == line.start else 1):
            insert = right + offset
            if insert > len(selected):
                break
            prev = selected[insert - 1]
            if (prev.source != source or lines[prev.line - 1].get('scene') != scene
                    or (offset and prev.line != line.number + offset)):
                break
            # A/B/A still consumes A's words after B. Bound recovery by all
            # previously chosen intervals, including zero-time word anchors.
            following = selected[insert] if insert < len(selected) else None
            prior = [c for c in selected[:insert] if c.source == source]
            later = [c for c in selected[insert:] if c.source == source]
            nxt = later[0] if later else None
            if nxt and lines[nxt.line - 1].get('scene') != scene:
                continue
            lo = max(_unit_span(c)[1] for c in prior)
            hi = min((_unit_span(c)[0] for c in later),default=len(units))
            if lo >= hi or hi - lo > 24:
                continue
            heard = ''.join(u[0] for u in units[lo:hi])
            if offset and (len(expected) < 3 or heard != expected
                           or sum(expected in s.text for s in script_lines) != 1):
                continue
            if base != line.start:
                if not heard.startswith(expected) or units[lo][1] - prev.end_s > .55:
                    continue
                heard, hi = expected, lo + len(expected)
            kind = _short_reply_kind(expected, heard, names)
            if not kind and not offset and base == line.start:
                # Bind only the actual repeated syllables, not an inferred
                # third utterance or a long row of zero-time ASR tokens.
                if (len(heard) + 1 == len(expected) and len(set(heard)) >= 2
                        and re.sub(r'(.)\1+',r'\1',heard) == re.sub(r'(.)\1+',r'\1',expected)
                        and expected.endswith(heard)):
                    kind = '实际重复次数'
                elif (len(set(expected)) == 1 and len(expected) >= 3 and len(heard) > len(expected)
                      and set(heard) == set(expected) and units[lo][2] > units[lo][1]
                      and units[lo + 1][1] - units[lo][2] <= .3):
                    hi = lo + 2
                    heard, kind = heard[:2], '重复呼声的首个发声组'
            if not kind:
                continue
            start = line.end - len(heard) if kind == '实际重复次数' else base
            stop = start + len(heard)
            if stop > line.end:
                continue
            mapping, untimed = {}, {}
            for index in range(lo, hi):
                _, a, b = units[index][:3]
                if b < a or a < prev.end_s - EPSILON or b > row['duration'] + .0001:
                    break
                if index > lo and (a - units[index - 1][2] > .65 or a < units[index - 1][1] - EPSILON):
                    break
                (mapping if b > a else untimed)[start + index - lo] = index
            if len(mapping) < (1 if kind == '重复呼声的首个发声组' else 2):
                continue
            if len(mapping) + len(untimed) < len(heard):
                if base == line.start or len(mapping) + len(untimed) < len(heard) - 1:
                    continue
                stop -= 1
                heard = heard[:-1]
            first, last = min(mapping.values()), max(mapping.values())
            a = observed_boundary(start,1,mapping,untimed,units)
            b = observed_boundary(stop-1,-1,mapping,untimed,units)
            if (a is None or b is None or b-a < .15 or a-prev.end_s > 2.5
                    or any(a < c.end_s-EPSILON for c in prior)
                    or any(b > c.start_s+EPSILON for c in later)):
                continue
            _,heads,tails = _sound_edges(units,row['duration'])
            c = Candidate(source, line.number, start, stop, first, last, a, b,
                          first in heads,last in tails,0,0,0.,mapping,untimed)
            if following is None or following.source != source:
                if not c.tail_clear or (nxt and (not nxt.head_clear or not _separate(c,nxt,float(row['fps'])))):
                    continue
            choices.append((insert, c, dict(line=line.number, path=row['path'], recognized=heard, kind=kind,
                            source_seconds=[a, b], after_line=prev.line, out_of_order=bool(offset))))
        if len(choices) == 1:
            insert, c, note = choices[0]
            selected.insert(insert, c)
            by_line.setdefault(c.line,[]).append(c)
            recovered.append(note)
    return recovered


_CROWD = re.compile(r'众人|人群|众[男女]|群[众演]|全[体班场]|大家|大伙|齐声|合声|观众|亲友|同学|们')


def collective_reply(line, text):
    """A brief repeated call by a group, not a hesitation inside a longer line."""
    return (3 <= len(text) <= 6 and len(set(text)) == 1 and text == clean(line['text'])
            and bool(_CROWD.search(line.get('speaker',''))) and not line.get('transition_before')
            and not line.get('action_before') and '…' not in line['text'])


def _recover_chorus(rows, lines, selected):
    """Prefer the first heard call to a cluster of duplicated end timestamps."""
    recovered = []
    for i in range(1,len(selected)):
        prev,c = selected[i-1:i+1]
        line = lines[c.line-1]
        text = clean(line['text'])
        if (c.end-c.start != len(text) or not collective_reply(line,text)
                or not any(p in c.untimed for p in range(c.start,c.end))
                or prev.source != c.source or prev.line+1 != c.line or prev.end != c.start
                or lines[prev.line-1].get('scene') != line.get('scene')
                or c.end_s-c.start_s > .5):
            continue
        row = rows[c.source]
        units = row['units']
        first = _unit_span(prev)[1]
        last = _unit_span(c)[1]-1
        seq = units[first:last+1]
        if not len(text) < len(seq) <= 3*len(text) or any(u[0] != text[0] for u in seq):
            continue
        timed = [j for j in range(first,last+1) if units[j][2] > units[j][1]]
        if (len(timed) != len(text) or timed[0] >= c.first or timed[-1] != c.last
                or units[timed[0]][1] < prev.end_s or units[timed[0]][2]-units[timed[0]][1] < .09
                or any(not -EPSILON <= units[b][1]-units[a][2] <= 1.35 for a,b in zip(timed,timed[1:]))):
            continue
        onset = units[timed[0]][1]
        selected[i] = replace(c, first=timed[0], start_s=onset,
                              mapping=dict(enumerate(timed,c.start)), untimed={})
        recovered.append(dict(line=c.line,path=row['path'],recognized=text,kind='集体呼声首个实际发声',
                              source_seconds=[onset,c.end_s],previous_onset=c.start_s,
                              after_line=prev.line,out_of_order=False))
    return recovered


def _describe_selection(rows, lines, options, selected, report):
    by_line = defaultdict(list)
    feasible = set()
    for items in options.values():
        for c in items:
            feasible.update(range(c.start, c.end))
    for c in selected:
        by_line[c.line].append(c)
    descriptions = []
    for line in lines:
        chosen = {}
        without_duration = {}
        spans = []
        for c in by_line.get(line.number,()):
            row = rows[c.source]
            aligned = {}
            for pos in range(c.start, c.end):
                idx = c.mapping.get(pos)
                aligned[pos] = row["units"][idx] if idx is not None else None
                chosen[pos] = aligned[pos]
                if pos in c.untimed:
                    without_duration[pos] = row["units"][c.untimed[pos]]
            text = line.text[c.start - line.start:c.end - line.start]
            heard = "".join((unit or without_duration[pos])[0] for pos, unit in aligned.items()
                            if unit or pos in without_duration)
            exact = sum(bool(u and u[0] == line.text[pos - line.start]) for pos, u in aligned.items())
            spans.append(dict(path=row["path"], text=text, recognized=heard, script_start=c.start,
                              script_end=c.end, source_seconds=[c.start_s, c.end_s],
                              matched_characters=exact, aligned_characters=sum(u is not None for u in aligned.values())))
            if heard != text and exact < len(text) * .78:
                report["warnings"].append(f'第{line.number}句 {Path(row["path"]).name} {c.start_s:.2f}秒：'
                                          f'剧本“{text}”，识别对照“{heard}”')
        missing = []
        substitutions = []
        for pos in range(line.start, line.end):
            character = line.text[pos - line.start]
            unit = chosen.get(pos)
            if unit:
                if unit[0] != character:
                    substitutions.append(dict(script_position=pos, script=character, recognized=unit[0],
                                              source_seconds=unit[1:3]))
                continue
            if pos in without_duration:
                reason = "recognized_without_duration"
            elif pos in chosen:
                reason = "no_token_in_selected_span"
            elif pos in feasible:
                reason = "unselected_continuation"
            else:
                reason = "no_timed_candidate"
            if missing and missing[-1]["script_end"] == pos and missing[-1]["reason"] == reason:
                missing[-1]["script_end"] += 1
                missing[-1]["text"] += character
            else:
                missing.append(dict(script_start=pos, script_end=pos + 1, text=character, reason=reason))
            if pos in without_duration:
                missing[-1].setdefault("source_seconds", []).append(without_duration[pos][1])
        for gap in missing:
            if gap["reason"] not in ("no_token_in_selected_span", "recognized_without_duration"):
                report["warnings"].append(f'第{line.number}句“{gap["text"]}”缺少可定位的源声证据，未生成这部分字幕')
        descriptions.append(dict(line=line.number, text=line.text, script_start=line.start, script_end=line.end,
                                 matched_characters=sum(s["matched_characters"] for s in spans),
                                 aligned_characters=sum(s["aligned_characters"] for s in spans),
                                 spans=spans, gaps=missing, substitutions=substitutions))
    report.update(script_characters=sum(len(line.text) for line in lines),
                  mapped_characters=sum(line["matched_characters"] for line in descriptions),
                  aligned_characters=sum(line["aligned_characters"] for line in descriptions),
                  dialogue_selection=dict(lines=descriptions,
                                          source_switches=sum(a.source != b.source for a, b in zip(selected, selected[1:]))))


def select_dialogue(rows, lines, word_stops, report, *, job=None, work=None):
    from subtitle_quantities import percent_matches, quantities

    script_lines = _script_lines(lines, word_stops)
    script = "".join(line.text for line in script_lines)
    percentages = [q for line in script_lines for q in quantities(lines[line.number-1]['text'], line.start)
                   if q.text.endswith(('%', '％'))]
    options = defaultdict(list)
    row_candidates = []
    for i, row in enumerate(rows):
        alignments = _card_alignments(row["units"], script, 6)
        _keep_clause_end(row, script_lines, alignments)
        row["map"], row["score"] = alignments[0]
        row["untimed"] = {}
        row["related_takes"] = set()
        row["local_dialogue_repairs"] = []
        sound = _sound_edges(row["units"], row["duration"])
        best = {}
        heard = tuple(quantities(''.join(u[0] for u in row['units']))) if percentages else ()
        for mapping, score in alignments:
            equivalent = percent_matches(percentages, heard, mapping, row['units'])
            for c in _candidates(i, row, script, script_lines, mapping, score, sound, equivalent):
                key = (c.start, c.end, c.first, c.last)
                if key not in best or c.value > best[key].value:
                    best[key] = c
        row_candidates.append(list(best.values()))
    preferred, revisions = _revision_preferences(rows, script)
    for candidates in row_candidates:
        for c in candidates:
            if c.source in preferred:
                common = sum(pos in preferred[c.source] for pos in range(c.start, c.end))
                c = replace(c, value=c.value + .48 * common)
            options[c.start].append(c)
    protected = _protect_short_lines(script, script_lines, rows, options)
    repairs, comparisons = resolve_variants(job,work,rows,script,script_lines,lines,options)
    selected, applied = _choose_variants(rows,options,script,repairs)
    selected = list(selected)
    recovered = _recover_turns(rows, lines, script_lines, selected)
    recovered.extend(_recover_chorus(rows,lines,selected))
    _describe_selection(rows, script_lines, options, selected, report)
    report["dialogue_selection"]["anchored_responses"] = recovered
    report["dialogue_selection"]["revision_candidates"] = [
        dict(info, selected_lines=sorted({c.line for c in selected if c.source == source}))
        for source, info in revisions]
    report["dialogue_selection"]["short_lines_with_unique_evidence"] = [
        dict(line=line, source=path) for line, path in protected]
    report["dialogue_selection"]["alternate_readings"] = comparisons
    if any(item['choice'] not in ('unavailable', 'review') for item in comparisons):
        report["dialogue_selection"]["alternate_reading_model"] = (
            (job.get('model_profile') or {}).get('label','本地剪辑模型'))
    report["dialogue_selection"]["local_repairs"] = [repair.receipt(rows,repair in applied) for repair in repairs]
    for repair in applied:
        rows[repair.source]["local_dialogue_repairs"].append(repair.receipt(rows,True))
    if not selected or report["mapped_characters"] < .30 * len(script):
        raise ValueError("剧本对白与本集视频的匹配不足，请核对集号、剧本和素材及制作记录中的逐句对照")

    # Existing subtitle layout and visual alternate checks consume these rows.
    # Bind the selected performance to each covered script position.
    for c in selected:
        row = rows[c.source]
        mapping = row["map"]
        for position in range(c.start, c.end):
            if position in c.mapping:
                mapping[position] = c.mapping[position]
            else:
                mapping.pop(position, None)
            if position in c.untimed:
                row["untimed"][position] = c.untimed[position]
    return selected, script
