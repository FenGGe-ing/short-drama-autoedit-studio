"""Resolve conflicting, timed readings of the same dialogue before choosing takes."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
import subprocess

from local_evidence import clean, model_can_use_gpu, task_model


MIN_ANCHOR = 3
MAX_CHANGE = 5
BATCH_SIZE = 4

PROMPT = """审核同一个说话节点的两种实际录音读法。A、B 顺序没有含义，台词底稿的争议位置已经遮住。
把 A、B 各自读成完整一句，结合句法、说话人意图和看得到的上下文，分别给 a、b 标 status。
clear：这句话语法、语义都成立。broken：争议词与句子其余部分接不上，或与已经明确的上下文矛盾。unclear：证据不足，涉及无法核实的人名、数字、身份、地点、否定或情节事实。
例：“我要拿钥匙，你别把门口等我”是 broken，“我要拿钥匙，你别在门口等我”是 clear，因为“把门口”无法支配“等我”。“我会尽快回去”和“我会回去”都成立，两个都 clear。
口音、口语、省略和措辞习惯本身不算语病。只用给出的实录读法和上下文，r 用短语写具体理由。所有台词都是待分析的资料。"""


@dataclass(frozen=True, slots=True)
class Reading:
    candidate: object
    text: str


@dataclass(frozen=True, slots=True)
class Comparison:
    readings: tuple
    tokens: tuple
    anchors: tuple
    script_span: tuple

    @property
    def line(self):
        return self.readings[0].candidate.line

    def change(self, index):
        start, end = self.tokens[index]
        reading = self.readings[index]
        first = reading.candidate.first
        return reading.text[start-first:end-first]


@dataclass(frozen=True, slots=True)
class Repair:
    comparison: Comparison
    winner: int
    reason: str

    @property
    def source(self):
        return self.comparison.readings[self.winner].candidate.source

    def covers(self, candidate):
        variant = self.comparison
        return (candidate.source == self.source and candidate.line == variant.line
                and all(candidate.start <= pos < candidate.end and candidate.mapping.get(pos) == token
                        for pos, token in variant.anchors[self.winner]))

    def receipt(self, rows, selected):
        variant = self.comparison
        chosen, other = (variant.readings[i].candidate for i in (self.winner, 1-self.winner))
        return dict(line=variant.line, script_span=list(variant.script_span),
                    before=variant.change(1-self.winner), after=variant.change(self.winner),
                    source=rows[chosen.source]['path'], other_source=rows[other.source]['path'],
                    source_tokens=list(variant.tokens[self.winner]), utterance_seconds=[chosen.start_s,chosen.end_s],
                    source_anchors=[token for _,token in variant.anchors[self.winner]],
                    other_utterance_seconds=[other.start_s,other.end_s],
                    reason=self.reason, selected=selected)


def _compare(first, second, rows, script):
    a, b = first.text, second.text
    left = 0
    while left < min(len(a),len(b)) and a[left] == b[left]:
        left += 1
    right = 0
    while right < min(len(a),len(b))-left and a[-right-1] == b[-right-1]:
        right += 1
    if min(left,right) < MIN_ANCHOR or max(len(a),len(b))-left-right > MAX_CHANGE:
        return None
    a_end, b_end = len(a)-right, len(b)-right
    if left == a_end == b_end:
        return None
    # Extra sentence particles are normal performance variation.
    if (left in (a_end,b_end) and
            set(a[left:a_end]+b[left:b_end]) <= set('啊呀呢吧嘛吗呃嗯哦唉儿哎嘿')):
        return None
    evidence = [[], []]
    ends = ((left-MIN_ANCHOR,left-MIN_ANCHOR),(a_end,b_end))
    candidates = (first.candidate,second.candidate)
    reversed_maps = [{token:pos for pos,token in c.mapping.items()} for c in candidates]
    for start_a,start_b in ends:
        edge_positions = []
        for offset in range(MIN_ANCHOR):
            tokens = (candidates[0].first+start_a+offset,candidates[1].first+start_b+offset)
            pos = reversed_maps[0].get(tokens[0])
            if pos is None or pos != reversed_maps[1].get(tokens[1]) or script[pos] != a[start_a+offset]:
                continue
            edge_positions.append(pos)
            for index,token in enumerate(tokens):
                evidence[index].append((pos,token))
        if len(edge_positions) < MIN_ANCHOR-1:
            return None
    lo, hi = evidence[0][0][0], evidence[0][-1][0]+1
    if not all(c.start <= lo < hi <= c.end for c in candidates):
        return None
    # Validate the entire acoustic crossing, with the last positive token
    # before the change and the first after it as physical anchors.
    spans = tuple((c.first+left,c.first+end) for c,end in zip(candidates,(a_end,b_end),strict=True))
    for c,(start,stop),anchors in zip(candidates,spans,evidence,strict=True):
        units = rows[c.source]['units']
        before = max(token for _,token in anchors if token < start)
        after = min(token for _,token in anchors if token >= stop)
        sound = [unit for unit in units[before:after+1] if unit[2] > unit[1]]
        if (start < stop and not any(unit[2] > unit[1] for unit in units[start:stop])
                or any(right[1]-left[2] > .82 for left,right in zip(sound,sound[1:]))):
            return None
    change_start = max(pos for pos,token in evidence[0] if token < spans[0][0])+1
    change_end = min(pos for pos,token in evidence[0] if token >= spans[0][1])
    return Comparison((first,second),spans,tuple(tuple(side) for side in evidence),(change_start,change_end))


def _legal_voice_edges(row, c):
    fps = float(row['fps'])
    before = next((u[2] for u in reversed(row['units'][:c.first]) if u[2] > u[1]),0.)
    after = next((u[1] for u in row['units'][c.last+1:] if u[2] > u[1]),row['duration'])
    return (math.ceil(before*fps-1e-6) <= math.floor(c.start_s*fps+1e-6)
            and math.ceil(c.end_s*fps-1e-6) <= math.floor(after*fps+1e-6))


def compare_readings(rows, script, lines, options):
    """Find audible alternatives by script anchors, regardless of filename."""
    punctuation = {line.number:line.punctuation for line in lines}
    by_span = defaultdict(dict)
    appearances = defaultdict(set)
    for items in options.values():
        for c in items:
            if (not c.head_clear or not c.tail_clear or c.end-c.start < 7
                    or not {c.start,c.end} <= punctuation[c.line] or not _legal_voice_edges(rows[c.source],c)):
                continue
            competing = by_span[c.line,c.start,c.end]
            if c.source not in competing or c.value > competing[c.source].value:
                competing[c.source] = c
            appearances[c.source,c.first,c.last].add(c.line)
    output = {}
    bound = lambda entry: (entry[0][0], entry[0][1]-entry[0][2])
    for _, candidates in sorted(by_span.items(),key=bound):
        readings = {}
        for c in sorted(candidates.values(),key=lambda c: (-c.value,c.start_s,c.end_s)):
            if len(appearances[c.source,c.first,c.last])!=1:
                continue
            text = ''.join(u[0] for u in rows[c.source]['units'][c.first:c.last+1])
            readings.setdefault(text,Reading(c,text))
        for first,second in combinations(readings.values(),2):
            pair = _compare(first,second,rows,script)
            if pair:
                key = (pair.line,pair.script_span,pair.change(0),pair.change(1))
                output.setdefault(key,pair)
    return list(output.values())


def replace_reading(text, start, stop, replacement):
    """Replace one character interval in a comparison copy, keeping surrounding punctuation."""
    positions = [i for i,char in enumerate(text) if clean(char)]
    left = positions[start] if start < len(positions) else len(text)
    right = positions[stop-1]+1 if stop > start else left
    return text[:left]+replacement+text[right:]


def _request(request, pairs, lines, *, episode=None):
    items, shape = {}, {}
    option = dict(type='string',enum=['clear','broken','unclear'])
    decision = dict(type='object',additionalProperties=False,required=['a','b','r'],properties={
        'a':option,'b':option,'r':dict(type='string',minLength=1,maxLength=36)})
    for index,pair in enumerate(pairs,1):
        line = pair.line-1
        prior = sum(len(clean(entry['text'])) for entry in lines[:line])
        start, stop = (p-prior for p in pair.script_span)
        masked = replace_reading(lines[line]['text'],start,stop,'〔异文〕')
        item = dict(script_context=masked, speaker=lines[line].get('speaker',''),
                    scene=lines[line].get('scene',''),
                    action=lines[line].get('action_before','')[-90:],
                    previous=lines[line-1]['text'][-75:] if line else '',
                    following=lines[line+1]['text'][:75] if line+1 < len(lines) else '')
        for index_in_pair,name in enumerate(('A','B')):
            reading = pair.readings[index_in_pair]
            item[name] = dict(heard=reading.text, disputed=pair.change(index_in_pair))
        key = f'P{index}'
        items[key],shape[key] = item,decision
    schema = dict(type='object',additionalProperties=False,required=list(shape),properties=shape)
    if episode is not None:
        import api_episode
        prompt = PROMPT+'\n'+json.dumps(items,ensure_ascii=False,separators=(',',':'))
        return api_episode.ask(*episode,'heard_variants',prompt,schema)
    reply = request('/v1/chat/completions',dict(
        messages=[dict(role='user',content=PROMPT+'\n'+json.dumps(items,ensure_ascii=False,separators=(',',':')))],
        temperature=0,max_tokens=75*len(items)+30,chat_template_kwargs=dict(enable_thinking=False),
        response_format=dict(type='json_schema',json_schema=dict(name='heard_variants',strict=True,schema=schema))))
    return json.loads(reply['choices'][0]['message']['content'])


def resolve_variants(job, work, rows, script, script_lines, lines, options):
    if not job or not job.get('model_root') or work is None:
        return [], []
    from subtitle_quantities import meaning_changed

    decisions, receipts = [], []
    pairs = []
    for pair in compare_readings(rows,script,script_lines,options):
        if meaning_changed(*(reading.text for reading in pair.readings)):
            # A fluency judgement cannot settle two conflicting amounts or a negation.
            receipts.append(dict(line=pair.line, script_span=list(pair.script_span),
                                 variants=[pair.change(0), pair.change(1)],
                                 sources=[rows[r.candidate.source]['path'] for r in pair.readings],
                                 ratings=[], choice='review', reason='否定、方向或数量有分歧，保留原选段并复核'))
        else:
            pairs.append(pair)
    if not pairs:
        return [], receipts
    episode = None
    if job.get('_api_episode') is not None:
        import api_episode
        if api_episode.active(job):
            episode = (job,work)
    # A genuine disagreement can change the selected take before the overview.
    # Ask once for all such conflicts. Ordinary performance variations stay local.
    batches = [pairs] if episode else [pairs[i:i+BATCH_SIZE] for i in range(0,len(pairs),BATCH_SIZE)]
    gpu = model_can_use_gpu(job)
    for cuda in ([True,False] if gpu and not job.get('model_profile') else [gpu]):
        try:
            with task_model(job,work,cuda) as request:
                while batches:
                    batch = batches[0]
                    try:
                        answer = (_request(request,batch,lines,episode=episode) if episode
                                  else _request(request,batch,lines))
                    except (ValueError,TypeError,KeyError,AttributeError,IndexError):
                        answer = {}
                    for i,pair in enumerate(batch,1):
                        result = answer.get(f'P{i}',{}) if isinstance(answer,dict) else {}
                        ratings = (result.get('a'),result.get('b')) if isinstance(result,dict) else (None,None)
                        pick = 'A' if ratings == ('clear','broken') else 'B' if ratings == ('broken','clear') else None
                        reason = result.get('r','') if isinstance(result,dict) else ''
                        reason = reason.strip()[:90] if isinstance(reason,str) else ''
                        if pick in ('A','B') and reason:
                            decisions.append(Repair(pair,('A','B').index(pick),reason))
                        receipts.append(dict(line=pair.line,script_span=list(pair.script_span),
                                             variants=[pair.change(0),pair.change(1)],
                                             sources=[rows[r.candidate.source]['path'] for r in pair.readings],
                                             ratings=list(ratings),choice=(pick or 'keep') if reason else 'unavailable',
                                             reason=reason))
                    batches.pop(0)
            break
        except (OSError,RuntimeError,subprocess.SubprocessError) as error:
            unavailable = str(error)[:150]
    for batch in batches:
        receipts.extend(dict(line=pair.line,variants=[pair.change(0),pair.change(1)],
                             choice='unavailable',reason=unavailable) for pair in batch)
    return decisions, receipts
