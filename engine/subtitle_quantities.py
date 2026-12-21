"""Bind written quantities to the exact selected recording, without changing word offsets."""

from dataclasses import dataclass
import re

from local_evidence import clean

# The ASR timing stream omits signs and punctuation. Never recover them from
# the script alone, or by searching for the same digits elsewhere in a line.
_FIGURES = r'零〇一二两三四五六七八九十百千万亿'
# A single Chinese digit can be a name or part of an ordinary word. Protect
# explicit identifiers too, without interpreting a homophone as its value.
_CODE_PREFIX = re.compile(r'(?:号码|尾号|编号|序号|房号|门牌号|工号|学号|密码|验证码|数字)(?:是|为)?[：:\s]*$')
_QUANTITY = re.compile(
    r'(?P<sign>[+＋−－\-负]?)(?P<currency>[￥¥$]?)'
    r'(?P<prefix>百分之|千分之|万分之)?'
    rf'(?P<number>[0-9]+(?:[,，][0-9]{{3}})*(?:[.．点][0-9]+)?|[{_FIGURES}]+(?:点[零〇一二三四五六七八九]+)?)'
    r'(?P<unit>个百分点|百分点|[%％‰‱]|(?:[十百千万亿]+)?(?:人民币|美元|元|块钱?|万元|亿元)|[十百千万亿]+)?')
_CRITICAL = re.compile(r'没有|不是|不能|不|没|未|无|非|勿|别|甭|否|禁止|拒绝|取消|同意|'
                       r'下降|减少|增长|增加|降低|涨|跌|升|降|增|减|亏|赚|正|负|加|扣')


@dataclass(frozen=True)
class Quantity:
    start: int
    end: int
    text: str
    key: str


def _percent_key(match):
    """Compare only literal decimal readings. Do not interpret colloquial amounts."""
    from subtitle_language.display_corrections import _spoken_integer

    prefix, unit = match['prefix'], match['unit']
    if (prefix, unit) not in (('百分之', None), (None, '%'), (None, '％')) or match['currency']:
        return None
    number = match['number'].replace('．', '.').replace('点', '.')
    integer, dot, fraction = number.partition('.')
    if integer.isdecimal():
        if len(integer) > 3 or (integer.startswith('0') and len(integer) > 1):
            return None
        integer = _spoken_integer(int(integer))
    if fraction.isdecimal():
        fraction = ''.join('零一二三四五六七八九'[int(v)] for v in fraction)
    sign = match['sign'].translate(str.maketrans('＋－−负', '+---'))
    return sign + '百分之' + integer + dot + fraction


def quantities(text, offset=0):
    """Offsets count real ASR/script characters, just like local_evidence.clean."""
    text = re.sub(r'(?<=[0-9])[ \t]+(?=[%％‰‱元块万亿])|(?<=[＋+−－-])[ \t]+(?=[0-9])', '', text)
    cursor = 0
    for match in _QUANTITY.finditer(text):
        raw = match[0]
        start = offset + len(clean(text[cursor:match.start()]))
        offset = start + len(clean(raw))
        cursor = match.end()
        if (offset == start or (not (match['unit'] or match['prefix'] or match['sign'])
                and not re.search(r'[0-9]|[十百千万亿].|.[十百千万亿]', raw)
                and not _CODE_PREFIX.search(text, max(0, match.start()-10), match.start()))):
            continue
        if raw == '一块':  # e.g. 大家一块去
            continue
        # A double sign, an invalid decimal or an ASR range is not a single reading.
        before = text[match.start()-1:match.start()] if match.start() else ''
        after = text[cursor:cursor+1]
        if (before and before in '.．+＋−－-' or after and after in '%％‰‱'
                or match['sign'] and before.isdecimal()):
            continue
        yield Quantity(start, offset, raw, _percent_key(match) or raw)


def meaning_changed(left, right):
    return (_CRITICAL.findall(left) != _CRITICAL.findall(right)
            or [q.key for q in quantities(left)] != [q.key for q in quantities(right)])


def repeated_call(text):
    """Do not collapse a number, code or spelling into one syllable."""
    return (bool(text) and len(set(text)) == 1 and '\u3400' <= text[0] <= '\u9fff'
            and text[0] not in _FIGURES)


def percent_matches(expected, heard, mapping, units):
    """Give short clauses like 涨了60% credit before the lexical hit threshold.

    Use the actual aligned positions, never a line-wide numeric lookup. A
    missing sign in the word stream is not proof of a percentage.
    """
    if not expected or not heard:
        return set()
    by_end = {q.end-1:q for q in heard if '百分之' in q.text}
    result = set()
    reverse = {index:pos for pos, index in mapping.items()}
    for q in expected:
        reading = by_end.get(mapping.get(q.end-1))
        if not reading or reading.key != q.key:
            continue
        positions = {reverse[i] for i in range(reading.start, reading.end) if i in reverse}
        if positions != set(range(q.start, q.end)):
            continue
        span = units[reading.start:reading.end]
        if (all(u[2] > u[1] for u in span)
                and all(-1e-6 <= b[1]-a[2] <= .24+1e-6 for a,b in zip(span,span[1:]))):
            result.update(positions)
    return result


def project_quantities(chars, display, blocked, readings, script, first, start, end):
    """Return source-bound replacements and discrepancies, keeping unproven units absent."""
    wanted = [q for q in quantities(script, first) if q.start < end and start < q.end]
    if not readings and not wanted:
        return []
    by_index = {char.index: i for i, char in enumerate(chars)}
    reports = []
    consumed = set()
    for reading in readings:
        left = by_index.get(reading.start)
        right = by_index.get(reading.end - 1)
        if left is None or right is None or right - left + 1 != reading.end - reading.start:
            continue
        span = chars[left:right+1]
        positions = {c.script_pos for c in span if c.script_pos is not None}
        candidates = [q for q in wanted if any(q.start <= p < q.end for p in positions)]
        expected = candidates[0] if len(candidates) == 1 else None
        if expected:
            consumed.add(expected)
        exact = (expected and positions == set(range(expected.start, expected.end))
                 and expected.start >= start and expected.end <= end and expected.key == reading.key)
        timed = (all(c.start < c.end for c in span) and all(
            (b.start >= a.end - 1e-6 and b.start - a.end <= .24 + 1e-6)
            or (a.start == b.start and a.end == b.end) for a, b in zip(span, span[1:])))
        # If either side lacks evidence, retain what the transcript actually said.
        # A number can only be rewritten to an equivalent notation at this very occurrence.
        value = expected.text if exact and timed else reading.text
        if clean(value) != ''.join(c.text for c in span).lower() or value != ''.join(display[left:right+1]):
            display[left:right+1] = [value] + [''] * (right-left)
        blocked.update(range(left+1, right+1))
        reports.append(dict(raw=reading.text, script=expected.text if expected else '', text=value,
                            status='verified' if exact and timed else 'review',
                            source_seconds=[span[0].start, span[-1].end]))
    reports.extend(dict(raw='', script=q.text, text='', status='review') for q in wanted if q not in consumed)
    return reports
