"""Parse episode scripts and compare dialogue with the recognized transcript."""

from __future__ import annotations

import ctypes
import io
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import Any, NamedTuple

from .chinese_lexicon import tag_words
from .linebreak_engine import _windows_icu, clean_subtitle_text, visual_char_len

_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_PARAGRAPH_BREAK = "\u2029"
SCRIPT_REFERENCE_VERSION = 3
_HAN_DIGITS = {char: number for number, char in enumerate("零一二三四五六七八九")}
_HAN_DIGITS.update({"〇": 0, "两": 2, "兩": 2})
_HAN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "萬": 10000}
_EPISODE_HAN = re.compile(r"第\s*([零〇一二两兩三四五六七八九十百千万萬\d]{1,12})\s*[集回话話]")
_EPISODE_LATIN = re.compile(r"(?<![A-Za-z0-9])(?:EP(?:ISODE)?)[.\s_#-]*(\d{1,4})(?![A-Za-z0-9])", re.I)
_NUMBERED_HEADING = re.compile(r"^(\d{1,4})(?:\s*集)?$")
_NUMBERED_TIMELINE = re.compile(r"(?<![A-Za-z\d])(\d{1,4})(?=$|[\s_()\[\]【】.·-]|改|版|字幕|尾帧|集)")
# Standalone kit equivalent of the editor's episode_bin rules.
_OPERATION = r"(?:字幕|尾帧|配乐音效|配乐|音效)"
_WORKSPACE_TIMELINE = re.compile(
    rf"(?:{_OPERATION}_)*([0-9]{{1,5}})(?:-[0-9]{{1,5}})?(?:_(?:{_OPERATION}|[0-9]{{1,5}}))*"
)
_WORKSPACE_MARKER = re.compile(
    r"(?:第\s*)?([零〇一二两三四五六七八九十百千\d]{1,8})\s*[集话]|"
    r"(?<![a-z0-9])(?:EPISODE|EP|E)[ #._-]*([0-9]{1,5})(?![0-9])", re.I,
)
_SCENE = re.compile(
    r"^(?:场\s*)?(\d{1,4})\s*[-–—]\s*(\d{1,3})(?!\d)"
    r"(?=$|[\s、.:日夜晨昏内外]|[\u3400-\u9fff].*[日夜晨昏]\s*/?\s*[内外]$)"
)
_ACTING_NOTE = r"\((?:[^()]|\([^()]*\))*\)"
_ROLE = r"(?:(?:内心\s*)?O\.?\s*S\.?|V\.?\s*O\.?|内心独白|心声|旁白|画外音|独白)"
_SPEAKER = re.compile(rf"^([\w·.-]{{1,18}}(?:\s+{_ROLE})?)(?:\s*{_ACTING_NOTE})*\s*:\s*(.*)$", re.I)
_ROLE_TAG = re.compile(rf"(?<![A-Za-z]){_ROLE}$", re.I)
_BRACKET_ROLE = re.compile(rf"[\[【]\s*({_ROLE})\s*[\]】]", re.I)
_NOTE_ROLE = re.compile(rf"(?:^|[\s(,、;:])({_ROLE})(?=$|[\s),、;:])", re.I)
_SPEAKER_PARTS = re.compile(rf"^((?:{_ACTING_NOTE}|[^:(])+):(.*)$")
_SPEAKER_NOTE = re.compile(r"(?:语气|声音|神色|表情|神情).+$")
_PARENTHETICAL = re.compile(_ACTING_NOTE)
_LEADING_NOTE = re.compile(rf"^(?:{_ACTING_NOTE}\s*)+")
_CAST = re.compile(r"^(?:人物|出场人物|角色|演员|出场|在场)\s*:\s*(.*)$")
_METADATA = re.compile(r"^(?:场景?|地点|时间|道具|服装|转场|备注|镜头|画面|动作|环境|音效|音乐|字幕|分镜|片名|梗概|大纲|说明|卡点)\s*:")
_DIRECTION = re.compile(r"^\s*(?:[△▲※◆]|\[[^\[\]]*\]\s*$|【[^【】]*】\s*$|\([^()]*\)\s*$)")
_INLINE_DIRECTION = re.compile(r"[△▲※◆]")
_QUOTES = re.compile(r"《([^《》]{2,18})》|「([^「」]{2,18})」|『([^『』]{2,18})』|[“\"]([^“”\"]{2,18})[”\"]")
_LATIN_WORD = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]{1,22}(?![A-Za-z0-9])")
_EXCLUDED_NAMES = {"os", "vo", "bgm", "sfx", "旁白", "画外音", "众人", "众", "路人", "字幕"}
_TONE_MARKS = {"\u0300", "\u0301", "\u0304", "\u030c"}
_CLAUSE_BOUNDARY = re.compile(r"[。！？!?，,；;：:…\r\n]+|\.{2,}")
_SHORT_HAN_NAME = re.compile(r"[\u3400-\u9fff]{2,3}")
_ADDRESS_TITLE = re.compile(
    r"(?:副?总监|副?经理|董事长|总裁|主任|教授|老师|大夫|医生|警官|律师|师傅|先生|女士|小姐|厂长|院长|校长)"
)
_UNTRANSCRIBED_CALL = re.compile(r"([哈呵嘿哎唉哦啊哼嗯])\1{1,7}")
_ORGANIZATION_NAME_SUFFIX = r"(?:集团|(?:有限)?公司|工作室|研究院|总部)"
_ORGANIZATION_SUFFIX = re.compile(rf"(?:副?总裁|董事长|{_ORGANIZATION_NAME_SUFFIX})$")
_REPORT_FOR_DUTY = re.compile(
    r"(?:来|去|到|赴)([\u3400-\u9fff]{0,6}(?:部|科|处|室|组|公司|总部|单位))报[到道]$"
)
_NEWS_LOCATION = re.compile(r"新闻|媒体|采访|记者|现场|宣传|编辑|广播|电视|报社")


def _han_number(value: str) -> str:
    if value.isdecimal():
        return str(int(value))
    if not any(char in _HAN_UNITS for char in value):
        return str(int("".join(char if char.isdecimal() else str(_HAN_DIGITS[char]) for char in value)))
    total = section = digit = 0
    for char in value:
        if char in _HAN_UNITS:
            unit = _HAN_UNITS[char]
            if unit == 10000:
                total += (section + digit or 1) * unit
                section = 0
            else:
                section += (digit or 1) * unit
            digit = 0
        else:
            digit = int(char) if char.isdecimal() else _HAN_DIGITS[char]
    return str(total + section + digit)


def workspace_episode(timeline_name: str) -> str | None:
    """Read the source episode before any take/retry suffix. Never infer a bin from a trailing number."""
    name = unicodedata.normalize("NFKC", timeline_name).strip()
    if match := _WORKSPACE_TIMELINE.fullmatch(name):
        return str(int(match[1])) if int(match[1]) else None
    if re.search(r"[0-9]\s*[-~～至到]\s*\d+\s*[集话]", name):
        return None
    matches = _WORKSPACE_MARKER.findall(name)
    if len(matches) != 1:
        return None
    number = _han_number("".join(matches[0]))
    return number if number != "0" else None


def episode_number(timeline_name: str) -> str | None:
    """Read an explicit episode marker or a standalone number in a timeline name."""
    name = unicodedata.normalize("NFKC", timeline_name)
    if number := workspace_episode(name):
        return number
    match = _EPISODE_HAN.search(name) or _EPISODE_LATIN.search(name) or _NUMBERED_TIMELINE.search(name)
    if match:
        return _han_number(match.group(1))
    return None


def match_script_episodes(
    episodes: Mapping[str, Any], timelines: Iterable[Mapping[str, Any] | str]
) -> dict[str, str]:
    """Map available timeline IDs (or names) to exact script episode keys."""
    matched = {}
    keys = {number: key for key in episodes if (number := episode_number(str(key))) is not None}
    for timeline in timelines:
        if isinstance(timeline, str):
            name = identity = timeline
        else:
            name = str(timeline.get("name") or timeline.get("timeline_name") or "")
            identity = str(timeline.get("id") or timeline.get("timeline_id") or name)
        number = episode_number(name)
        if number in keys:
            matched[identity] = keys[number]
    return matched


def _document_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as docx:
            root = ET.fromstring(docx.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError, RuntimeError) as exc:
        raise ValueError("无法读取 DOCX 正文。请检查文件是否损坏或受密码保护。") from exc
    paragraphs = []
    for paragraph in root.iter(_WORD_NS + "p"):
        fragments = []
        remaining = list(reversed(paragraph))
        while remaining:
            node = remaining.pop()
            if node.tag == _WORD_NS + "p":
                continue
            if node.tag == _WORD_NS + "t":
                fragments.append(node.text or "")
            elif node.tag == _WORD_NS + "tab":
                fragments.append("\t")
            elif node.tag in {_WORD_NS + "br", _WORD_NS + "cr"}:
                fragments.append("\n")
            remaining.extend(reversed(node))
        paragraphs.append("".join(fragments))
    # A Word paragraph can contain soft line breaks. Store both boundaries for later re-parsing.
    return _PARAGRAPH_BREAK.join(paragraphs)


def _read_text(filename: str, data: bytes) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return _document_text(data), "docx"
    if suffix != ".txt":
        raise ValueError("剧本文件必须为 .docx 或 .txt。")
    encodings = ("utf-8-sig", "gb18030")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16", *encodings)
    for encoding in encodings:
        try:
            decoded = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in decoded:
            label = "utf-8" if encoding == "utf-8-sig" and not data.startswith(b"\xef\xbb\xbf") else encoding
            return decoded, label
    raise ValueError("无法识别剧本编码。请将文本另存为 UTF-8 或 GB18030。")


def _heading(line: str) -> str | None:
    candidate = line.lstrip("#*—-【[〈《(").strip()
    number = _EPISODE_HAN.match(candidate) or _EPISODE_LATIN.match(candidate)
    if number:
        return _han_number(number.group(1))
    number = _NUMBERED_HEADING.fullmatch(candidate.rstrip("*—-】]〉》)").strip())
    return _han_number(number.group(1)) if number else None


def _register_name(terms: Counter[str], value: str) -> None:
    name = clean_subtitle_text(_ROLE_TAG.sub("", _SPEAKER_NOTE.sub("", value))).strip()
    if 1 < len(name) <= 16 and name.casefold() not in _EXCLUDED_NAMES:
        terms[name] += 1


def _speaker_label(value: str) -> str:
    """Keep the delivery distinct from live speech, but out of names and captions."""
    value = _SPEAKER_NOTE.sub("", value).strip()
    role = _ROLE_TAG.search(value)
    if not role:
        return value
    name = value[:role.start()].strip()
    tag = re.sub(r"[\s.]", "", role[0]).upper()
    if tag in ("内心OS", "内心独白", "心声"):
        tag = "OS"
    elif tag == "画外音":
        tag = "VO"
    return f"{name} {tag}".strip()


def _speaker_match(line: str) -> re.Match[str] | None:
    """Normalize only the label, never role-like words inside the dialogue."""
    # An explicit bracketed narrator may introduce the words without a colon.
    if role := _BRACKET_ROLE.match(line):
        return _SPEAKER.match(role[1] + ":" + line[role.end():].lstrip(" :"))
    if ":" not in line or not (parts := _SPEAKER_PARTS.match(line)):
        return None
    head, body = parts.groups()
    head = _BRACKET_ROLE.sub(r" \1", head).strip()
    # “姓名（轻声，OS）” and “姓名（轻声）内心OS” both retain their delivery.
    if "(" in head:
        tag = next((role[1] for note in _PARENTHETICAL.finditer(head)
                    if (role := _NOTE_ROLE.search(note[0]))), "")
        head = _PARENTHETICAL.sub(" ", head).strip()
        if tag and not _ROLE_TAG.search(head):
            head = f"{head} {tag}".strip()
    return _SPEAKER.match(head + ":" + body)


def _section_dialogue(
    rows: Sequence[tuple[str, bool]], names: Counter[str], quotes: Counter[str], latin: Counter[str],
    speakers: list[str] | None = None,
) -> list[str]:
    located = []
    speaker_count = 0
    has_cast = has_scene = has_direction = False
    for line, new_paragraph in rows:
        cast = _CAST.match(line)
        scene = _SCENE.match(line)
        direction = bool(scene or cast or _METADATA.match(line) or _DIRECTION.match(line))
        speaker = None if direction else _speaker_match(line)
        has_cast |= cast is not None
        has_scene |= scene is not None
        has_direction |= direction
        speaker_count += speaker is not None
        located.append((line, new_paragraph, cast, direction, speaker))

    structured = speaker_count >= 2 or (speaker_count == 1 and has_direction) or (has_cast and has_scene)
    spoken = []
    label = ""
    mode = ""
    hanging = False
    for line, new_paragraph, cast, direction, speaker in located:
        if new_paragraph and not hanging:
            mode = ""
            label = ""
        if direction:
            if cast:
                for name in re.split(r"[,、/;\s]+", _PARENTHETICAL.sub("", cast[1])):
                    _register_name(names, name)
            mode, hanging = "direction", False
            continue
        if speaker:
            _register_name(names, speaker[1])
            label = _speaker_label(speaker[1])
            line = _LEADING_NOTE.sub("", speaker[2]).strip()
            mode = "speech"
        elif mode == "direction" or (structured and mode != "speech"):
            continue
        dialogue = _INLINE_DIRECTION.split(line, maxsplit=1)[0].strip()
        if clean_subtitle_text(dialogue):
            spoken.append(dialogue)
            if speakers is not None:
                speakers.append(label)
            for quoted in _QUOTES.finditer(dialogue):
                term = clean_subtitle_text(next(value for value in quoted.groups() if value is not None))
                if 1 < len(term) <= 14 and visual_char_len(term) <= 9:
                    quotes[term] += 1
            latin.update(_LATIN_WORD.findall(dialogue))
        hanging = mode == "speech" and (not dialogue or dialogue.endswith((",", "、")))
        if dialogue != line:
            mode, hanging = "direction", False
    return spoken


def parse_script_bytes(filename: str, data: bytes) -> dict[str, Any]:
    """Return raw source, per-episode dialogue and candidate ASR context terms."""
    raw_text, encoding = _read_text(filename, data)
    return {**parse_script_text(filename, raw_text, word_paragraphs=encoding == "docx"), "encoding": encoding}


def parse_script_text(filename: str, raw_text: str, *, word_paragraphs: bool = False) -> dict[str, Any]:
    """Extract dialogue from new sources or the plain text saved by older uploads."""
    sections: dict[str, list[tuple[str, bool]]] = {}
    titles: dict[str, str] = {}
    preface: list[tuple[str, bool]] = []
    names: Counter[str] = Counter()
    quotes: Counter[str] = Counter()
    latin: Counter[str] = Counter()
    episode = None
    blocks = raw_text.split(_PARAGRAPH_BREAK) if word_paragraphs or _PARAGRAPH_BREAK in raw_text else raw_text.splitlines()
    for block in blocks:
        new_paragraph = True
        for raw_line in block.splitlines():
            line = unicodedata.normalize("NFKC", raw_line).strip()
            if not line:
                continue
            heading = _heading(line)
            if heading is not None:
                episode = heading
                titles.setdefault(episode, raw_line.strip())
                sections.setdefault(episode, [])
                new_paragraph = True
                continue
            scene = _SCENE.match(line)
            if scene and scene[2].lstrip("0") == "1":
                number = str(int(scene[1]))
                if number != episode and number not in titles:
                    episode = number
                    sections.setdefault(episode, [])
            target = preface if episode is None else sections[episode]
            target.append((line, new_paragraph))
            new_paragraph = False

    if not sections:
        sections[episode_number(Path(filename).stem) or "1"] = preface
        preface = []
    speakers: dict[str, list[str]] = {number: [] for number in sections}
    episodes = {
        number: _section_dialogue(rows, names, quotes, latin, speakers[number])
        for number, rows in sections.items()
    }
    unassigned = _section_dialogue(preface, Counter(), Counter(), Counter())
    terms = [name for name, _ in names.most_common()]
    terms.extend(term for term, _ in quotes.most_common())
    terms.extend(term for term, count in latin.most_common() if count >= 2 or term.isupper())
    seen = set(_EXCLUDED_NAMES)
    hotwords = []
    for term in terms:
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            hotwords.append(term)
    return {
        "filename": Path(filename).name,
        "raw_text": raw_text,
        "episodes": episodes,
        "speakers": speakers,
        "episode_titles": titles,
        "hotwords": hotwords,
        "unassigned": unassigned,
    }


@cache
def _pinyin_reader():
    try:
        from pypinyin import Style, lazy_pinyin

        return lambda char: "".join(lazy_pinyin(char, style=Style.NORMAL))
    except ImportError:
        pass
    library = _windows_icu()
    if library is None:
        return str
    try:
        uchar = ctypes.c_uint16
        index = ctypes.c_int32
        open_translator = library.utrans_openU
        open_translator.argtypes = [ctypes.POINTER(uchar), index, ctypes.c_int, ctypes.POINTER(uchar), index, ctypes.c_void_p, ctypes.POINTER(index)]
        open_translator.restype = ctypes.c_void_p
        transliterate = library.utrans_transUChars
        transliterate.argtypes = [ctypes.c_void_p, ctypes.POINTER(uchar), ctypes.POINTER(index), index, index, ctypes.POINTER(index), ctypes.POINTER(index)]
        transliterate.restype = None
        rule = "Han-Latin".encode("utf-16-le")
        rule_text = (uchar * (len(rule) // 2)).from_buffer_copy(rule)
        error = index(0)
        handle = open_translator(rule_text, len(rule_text), 0, None, 0, None, ctypes.byref(error))
        if error.value > 0 or not handle:
            return str
    except (AttributeError, OSError):
        return str
    lock = threading.Lock()

    def read(char: str) -> str:
        utf16 = char.encode("utf-16-le")
        buffer = (uchar * 32)()
        ctypes.memmove(buffer, utf16, len(utf16))
        length = index(len(utf16) // 2)
        limit = index(length.value)
        status = index(0)
        with lock:
            transliterate(handle, buffer, ctypes.byref(length), len(buffer), 0, ctypes.byref(limit), ctypes.byref(status))
        if status.value > 0:
            return char
        latin = bytes(buffer)[: length.value * 2].decode("utf-16-le")
        without_tone = "".join(mark for mark in unicodedata.normalize("NFD", latin) if mark not in _TONE_MARKS)
        return unicodedata.normalize("NFC", without_tone).replace("ü", "v")

    return read


def _is_han(char: str) -> bool:
    return "CJK UNIFIED IDEOGRAPH" in unicodedata.name(char, "")


@cache
def _pinyin(char: str) -> str:
    if not _is_han(char):
        return char.casefold()
    return _pinyin_reader()(char).casefold()


def _same_spelling_sound(actual: str, expected: str) -> bool:
    return all(
        left.casefold() == right.casefold()
        or (_is_han(left) and _is_han(right) and _pinyin(left) == _pinyin(right))
        for left, right in zip(actual, expected)
    )


def _hotword_ranges(text: str, hotwords: Iterable[str]) -> list[tuple[int, int]]:
    ranges = []
    for word in hotwords:
        if len(word) > 1:
            ranges.extend((item.start(), item.end()) for item in re.finditer(re.escape(word), text, re.IGNORECASE))
    return ranges


def _organization_stems(terms: Iterable[str]) -> set[str]:
    return {stem for term in terms if 2 <= len(stem := _ORGANIZATION_SUFFIX.sub("", term)) < len(term)}


def organization_references(text: str, hotwords: Iterable[str]) -> tuple[str, ...]:
    """Find names spoken in short form or with a different registered suffix."""
    names = {
        match[0]
        for stem in _organization_stems(clean_subtitle_text(word) for word in hotwords)
        for match in re.finditer(re.escape(stem) + _ORGANIZATION_NAME_SUFFIX + "?", text)
    }
    return tuple(sorted(names, key=lambda name: (-len(name), name)))


def _inferred_hotwords(terms: set[str]) -> set[str]:
    inferred = _organization_stems(terms)
    for term in terms:
        if _SHORT_HAN_NAME.fullmatch(term):
            last = term[-1]
            inferred.update({last * 2, "小" + last, "老" + last, "阿" + last})
    return inferred


def _script_reference(script_lines: Iterable[str]) -> tuple[str, list[int], set[int]]:
    phrases = []
    ends = []
    spelling_positions = set()
    length = 0
    for line in script_lines:
        for clause in _CLAUSE_BOUNDARY.split(line):
            phrase = clean_subtitle_text(clause)
            if not phrase:
                continue
            # Arrival at an office takes 报到 even when the submitted script uses 报道.
            check_in = _REPORT_FOR_DUTY.search(phrase)
            if check_in and not _NEWS_LOCATION.search(check_in[1]):
                phrase = phrase[:-1] + "到"
                spelling_positions.add(length + len(phrase) - 1)
            length += len(phrase)
            phrases.append(phrase)
            ends.append(length)
    return "".join(phrases), ends, spelling_positions


def _adjacent_matches(opcodes: Sequence[tuple[str, int, int, int, int]], index: int) -> tuple[int, int]:
    left = opcodes[index - 1] if index else None
    right = opcodes[index + 1] if index + 1 < len(opcodes) else None
    return (
        left[4] - left[3] if left and left[0] == "equal" else 0,
        right[4] - right[3] if right and right[0] == "equal" else 0,
    )


def _has_local_phrase(
    opcodes: Sequence[tuple[str, int, int, int, int]], index: int, phrase_ends: Sequence[int]
) -> bool:
    """Require exact context on both sides of an inferred term."""
    _, _, _, start, end = opcodes[index]
    phrase_index = bisect_right(phrase_ends, start)
    phrase_start = phrase_ends[phrase_index - 1] if phrase_index else 0
    phrase_end = phrase_ends[phrase_index]
    left_match, right_match = _adjacent_matches(opcodes, index)
    return (
        phrase_start <= start < end <= phrase_end
        and left_match >= start - phrase_start
        and right_match >= phrase_end - end
        and (max(left_match, right_match) >= 4 or min(left_match, right_match) >= 2)
    )


def _review_clause(
    phrase_ends: Sequence[int], opcodes: Sequence[tuple[str, int, int, int, int]], index: int,
) -> tuple[int, int] | None:
    """Find a spoken clause that actually shares nearby exact text with a difference."""
    tag, a, b, start, end = opcodes[index]
    phrase_index = bisect_right(phrase_ends, start)
    if phrase_index == len(phrase_ends) or end > phrase_ends[phrase_index]:
        return None
    phrase_start = phrase_ends[phrase_index - 1] if phrase_index else 0
    phrase_end = phrase_ends[phrase_index]
    left_match, right_match = _adjacent_matches(opcodes, index)
    before = min(start - phrase_start, left_match)
    after = min(phrase_end - end, right_match)
    if tag != "replace" and min(before, after) < 2:
        return None
    enough_context = max(before, after) >= 4 or min(before, after) >= 2
    if not enough_context or before + after < max(b - a, end - start):
        return None
    return phrase_start, phrase_end


def _distinct_anchor(anchor: str, text: str, script: str) -> bool:
    return len(set(anchor)) >= 3 and all(
        value.find(anchor) == value.rfind(anchor) >= 0 for value in (text, script)
    )


class _AnchoredGap(NamedTuple):
    clause: tuple[int, int] | None
    script_edge: int
    spoken_edge: int | None
    missing_lines: int = 0


def _anchored_gaps(
    lines: Iterable[str], text: str, script: str, ends: Sequence[int], ops: Sequence[tuple],
) -> dict[int, _AnchoredGap]:
    """Locate cuts near a script-only gap. No text or token time is synthesized."""
    roles = getattr(lines, "speakers", ())
    if not any(roles) or not any(op[0] == "insert" for op in ops):
        return {}
    rows = [0, *accumulate(len(clean_subtitle_text(line)) for line in lines)]
    if (len(rows) != len(roles) + 1 or rows[-1] != len(script)
            or any(end <= start for start, end in zip(rows, rows[1:]))):
        return {}
    before, after = getattr(lines, "selection", (0, 0))
    joins = {before, len(roles) - after}
    gaps = {}

    for i, (tag, a, _, c, d) in enumerate(ops):
        if tag != "insert" or not c or d >= len(script):
            continue
        left, right = _adjacent_matches(ops, i)
        row = bisect_right(rows, c) - 1
        if d - c == 1:
            # One missing character, *inside* one clause, one syllable from
            # a known speaker change. Prove the two utterances independently.
            p = bisect_right(ends, c)
            start, end = ends[p - 1] if p else 0, ends[p]
            if not start < c < d < end or script[c] in (script[c - 1], script[d]):
                continue
            if d + 1 == rows[row + 1] and row + 1 < len(roles):
                change = row + 1
                other_end = ends[p + 1]
                l, r = min(8, c - start, left), min(8, other_end - end, right - 1)
                if l < 3 or r < 4:
                    continue
                first, second, edge = script[c-l:c], script[end:end+r], a + 1
            elif c - 1 == rows[row] and row:
                change = row
                other_start = ends[p - 2] if p > 1 else 0
                l, r = min(8, start - other_start, left - 1), min(8, end - d, right)
                if l < 4 or r < 3:
                    continue
                first, second, edge = script[start-l:start], script[d:d+r], a - 1
            else:
                continue
            if (change in joins or not roles[change - 1] or not roles[change]
                    or roles[change - 1] == roles[change] or text[edge - 1] == text[edge]):
                continue
            if l + r >= 8 and _distinct_anchor(first, text, script) and _distinct_anchor(second, text, script):
                gaps[i] = _AnchoredGap((start, end), rows[change], edge)
        elif (row and row not in joins and rows[row] == c and d < rows[row + 1] and d in ends
              and roles[row] and roles[row - 1] and roles[row] != roles[row - 1]
              and _UNTRANSCRIBED_CALL.fullmatch(script[c:d])):
            # A repeated laugh or call at the start of the reply was not transcribed.
            # Project only the turn. Never insert the call or a standalone line.
            l, r = min(10, c - rows[row - 1], left), min(10, rows[row + 1] - d, right)
            if (min(l, r) >= 5 and l + r >= 12 and _distinct_anchor(script[c-l:c], text, script)
                    and _distinct_anchor(script[d:d+r], text, script)):
                gaps[i] = _AnchoredGap(None, c, a)
        elif (4 <= d - c <= 18 and rows[row] < c < d < rows[row + 1] and roles[row]
              and script[c:d] not in text and len(set(script[c:d])) >= 3
              and bisect_left(ends, c) < bisect_right(ends, d)):
            # Two recorded fragments of one person's line can straddle an edit.
            # This is a review hint only, never a new speaker or new spoken words.
            l, r = min(10, c - rows[row], left), min(10, rows[row + 1] - d, right)
            if (min(l, r) >= 5 and l + r >= 12 and _distinct_anchor(script[c-l:c], text, script)
                    and _distinct_anchor(script[d:d+r], text, script)):
                gaps[i] = _AnchoredGap((c-l, d+r), c, None)
        elif 2 <= d - c <= 24 and row and rows[row] == c:
            stop = bisect_left(rows, d)
            count = stop - row
            if (stop >= len(roles) or rows[stop] != d or not 1 <= count <= 3
                    or any(row <= join <= stop for join in joins)):
                continue
            prev, missing, following = roles[row - 1], roles[row], roles[stop]
            if (not prev or not following or missing not in (prev, following)
                    or any(role != missing for role in roles[row:stop])
                    or script[c:d] in text or script.find(script[c:d]) != script.rfind(script[c:d])):
                continue
            l, r = min(10, c - rows[row - 1], left), min(10, rows[stop + 1] - d, right)
            # A short reply or a run of missing lines needs stronger flanks.
            # It is review-only: never derive a speaker turn from an absent run.
            review_only = count > 1 or d - c < 4
            if review_only:
                absent = [script[rows[j]:rows[j + 1]] for j in range(row, stop)]
                if min(l, r) < 8 or any(len(set(line)) < 2 or line in text
                                        or script.find(line) != script.rfind(line) for line in absent):
                    continue
            if (min(l, r) >= 6 and l + r >= 14 and _distinct_anchor(script[c-l:c], text, script)
                    and _distinct_anchor(script[d:d+r], text, script)):
                turn = a if not review_only and prev != following else None
                gaps[i] = _AnchoredGap((c, d), c, turn, count)
    return gaps


def _row_gap_shifts(script, rows, ops, i, *, flank):
    """Equivalent whole-row insertions across a repeated prefix or suffix."""
    tag, _, _, c, d = ops[i]
    if tag != "insert":
        return []
    left, right = _adjacent_matches(ops, i)
    choices = []
    # A competing whole-row placement is negative speaker evidence even
    # when the gap is too long or too ambiguous for a missing-line review.
    for step in range(flank - left, right - flank + 1):
        if not step or c + step not in rows or d + step not in rows:
            continue
        lo, hi = sorted((0, step))
        if script[c + lo:c + hi] == script[d + lo:d + hi]:
            choices.append(step)
    return choices


def _review_line_gaps(lines, text, script, ends, ops):
    """Accept each equivalent placement independently, only for review."""
    gaps = _anchored_gaps(lines, text, script, ends, ops)
    if not any(getattr(lines, "speakers", ())):
        return ops, gaps
    rows = set(accumulate(len(clean_subtitle_text(line)) for line in lines))
    revised = list(ops)
    for i, (tag, a, b, c, d) in enumerate(ops):
        if tag != "insert" or i in gaps or (c in rows and d in rows):
            continue
        left, right = _adjacent_matches(revised, i)
        # Terminal repeats can invalidate a speaker, but cannot invent a
        # second flank to substantiate a positive missing-line review.
        if not left or not right:
            continue
        choices = _row_gap_shifts(script, rows, revised, i, flank=8)
        if len(choices) != 1:
            continue
        step, = choices
        candidate = revised.copy()
        candidate[i - 1] = ("equal", a - left, a + step, c - left, c + step)
        candidate[i] = ("insert", a + step, b + step, c + step, d + step)
        candidate[i + 1] = ("equal", b + step, b + right, d + step, d + right)
        confirmed = _anchored_gaps(lines, text, script, ends, candidate)
        # Consecutive edits share an equal block. Preserve prior valid anchors,
        # but never discard an unrelated valid hint because this one is weak.
        if i in confirmed and confirmed[i].missing_lines and gaps.keys() <= confirmed.keys():
            revised, gaps = candidate, confirmed
    return revised, gaps


def _cue_script_spans(cue_ends: Sequence[int], opcodes: Sequence[tuple]) -> list[tuple[int, int]]:
    """Project cue edges using the aligned *spoken* characters on each side of a cut."""
    spoken = [op for op in opcodes if op[1] < op[2]]
    block_ends = [op[2] for op in spoken]

    def edge(char: int, after: bool) -> int:
        _, a, b, c, d = spoken[bisect_right(block_ends, char)]
        if b - a == d - c:
            return c + char - a + int(after)
        # A deletion has c == d. An unequal replacement has no reliable internal
        # character alignment, so keep it with its first spoken character.
        return c if char == a and not after else d

    return [
        (edge(a, False), edge(b - 1, True)) if a < b else (0, 0)
        for a, b in zip((0, *cue_ends), cue_ends)
    ]


def _cue_differences(
    difference: dict, opcode: tuple, clause: tuple[int, int], script: str,
    cue_ends: Sequence[int], cue_spans: Sequence[tuple[int, int]],
) -> Iterable[dict]:
    tag, a, b, c, d = opcode
    boundary = tag == "insert" and a in cue_ends
    if boundary:
        # The caller verified both flanks. Report the gap once, at the preceding cue.
        first = last = bisect_left(cue_ends, a)
    else:
        first = bisect_right(cue_ends, a)
        last = bisect_right(cue_ends, max(a, b - 1))
    unaligned = tag == "replace" and first != last and d - c != b - a
    for row in range(first, last + 1):
        cue_start = 0 if row == 0 else cue_ends[row - 1]
        if cue_start == cue_ends[row]:
            continue
        script_left, script_right = cue_spans[row]
        if boundary:
            script_right = d
        left, right = max(clause[0], script_left), min(clause[1], script_right)
        if unaligned:
            if row != first:
                continue
            # Only the unmatched block can be attributed, and only as a whole.
            yield {**difference, "script_reference": script[c:d], "cue_idx": row, "across_cues": True}
            continue
        reference_start, reference_end = max(left, c - 10), min(right, d + 10)
        reference = script[reference_start:reference_end]
        if reference:
            reference = ("…" if reference_start > left else "") + reference + ("…" if reference_end < right else "")
        yield {
            **difference,
            "asr_start": max(a, cue_start), "asr_end": min(b, cue_ends[row]),
            "asr_text": difference["asr_text"][max(0, cue_start - a):cue_ends[row] - a],
            "script_text": script[max(c, left):min(d, right)],
            "script_reference": reference, "cue_idx": row,
            **({"between_cues": True} if boundary else {}),
        }


def _compare_dialogue(
    script_lines: Iterable[str], asr_text: str, hotwords: Iterable[str], *, correct: bool,
    cue_ends: Sequence[int] = (),
) -> dict[str, Any]:
    original = clean_subtitle_text(asr_text)
    script, phrase_ends, spelling_positions = _script_reference(script_lines)
    if not script:
        return {"text": original, "differences": []}
    matcher = SequenceMatcher(
        None, [ch.casefold() for ch in original], [ch.casefold() for ch in script], autojunk=False
    )
    opcodes = matcher.get_opcodes()
    gaps = {}
    if cue_ends and not correct:
        opcodes, gaps = _review_line_gaps(script_lines, original, script, phrase_ends, opcodes)
    cue_spans = _cue_script_spans(cue_ends, opcodes) if cue_ends else []
    terms = {clean_subtitle_text(term) for term in hotwords}
    inferred_terms = _inferred_hotwords(terms) - terms
    script_ranges = _hotword_ranges(script, terms)
    inferred_ranges = _hotword_ranges(script, inferred_terms)
    asr_ranges = _hotword_ranges(original, terms | inferred_terms) if correct else []
    shared_context = correct and matcher.ratio() >= 0.45
    readings = tuple(map(_pinyin, script)) if shared_context and any(op[0] == "replace" for op in opcodes) else ()
    output = []
    differences = []
    for index, (tag, a, b, c, d) in enumerate(opcodes):
        actual, expected = original[a:b], script[c:d]
        if tag == "equal":
            output.append(actual)
            continue
        is_script_term = any(start <= c < d <= end for start, end in script_ranges)
        is_inferred_term = any(start <= c < d <= end for start, end in inferred_ranges)
        is_attendance_spelling = (
            d - c == 1 and c in spelling_positions and actual == "道"
            and (index + 1 == len(opcodes) or opcodes[index + 1][0] == "equal")
        )
        if (
            shared_context
            and tag == "replace"
            and len(actual) == len(expected)
            and not any(start < b and a < end for start, end in asr_ranges)
            and (is_attendance_spelling or _same_spelling_sound(actual, expected))
        ):
            trusted_term = is_script_term or (
                (is_inferred_term or is_attendance_spelling) and _has_local_phrase(opcodes, index, phrase_ends)
            )
            if _unambiguous_spelling(original, script, readings, phrase_ends, opcodes, index, trusted_term):
                output.append(expected)
                continue
        output.append(actual)
        difference = {
            "code": "SCRIPT_DIFF",
            "asr_start": a,
            "asr_end": b,
            "asr_text": actual,
            "script_text": expected,
            "reason": {
                "insert": "剧本有额外台词",
                "delete": "仅识别稿中出现",
                "replace": "剧本与识别稿专名用字不同" if is_script_term or is_inferred_term else "剧本与识别稿用字不同",
            }[tag],
        }
        if correct:
            differences.append(difference)
        elif index in gaps:
            gap = gaps[index]
            if gap.clause is None:
                continue
            if gap.missing_lines:
                extent = "一整行" if gap.missing_lines == 1 else f"连续{gap.missing_lines}行"
                difference.update(missing_line=True, missing_line_count=gap.missing_lines,
                                  reason=f"剧本有{extent}未在相邻字幕中找到，请试听核对")
            differences.extend(_cue_differences(difference, opcodes[index], gap.clause, script, cue_ends, cue_spans))
        elif (clause := _review_clause(phrase_ends, opcodes, index)) is not None:
            differences.extend(_cue_differences(difference, opcodes[index], clause, script, cue_ends, cue_spans))
    return {"text": "".join(output), "differences": differences}


def _unambiguous_spelling(
    original: str, script: str, readings: Sequence[str], phrase_ends: Sequence[int],
    opcodes: Sequence[tuple[str, int, int, int, int]], index: int, trusted_term: bool,
) -> bool:
    """Accept a spelling supported by the aligned dialogue and without a competing reading."""
    _, asr_start, _, start, end = opcodes[index]
    before, after = _adjacent_matches(opcodes, index)
    left, right = start - min(before, 8), end + min(after, 8)
    if not trusted_term:
        first_phrase = bisect_right(phrase_ends, start)
        clause_start = phrase_ends[first_phrase - 1] if first_phrase else 0
        clause_end = phrase_ends[bisect_left(phrase_ends, end)]
        offset = asr_start - start + clause_start
        size = clause_end - clause_start
        if offset < 0 or offset + size > len(original):
            return False
        spoken = original[offset:offset + size]
        phrase = script[clause_start:clause_end]
        if not _same_spelling_sound(spoken, phrase):
            return False
        matched = sum(a.casefold() == b.casefold() for a, b in zip(spoken, phrase))
        # A short phrase can borrow exact, contiguous matches across punctuation.
        left, right = min(left, clause_start), max(right, clause_end)
        if matched < max(4, size / 2) and matched + right - left - size < max(6, size / 2):
            return False

    phonetics = readings[left:right]
    width = right - left
    relative = start - left
    expected = script[start:end].casefold()
    return not any(
        readings[candidate] == phonetics[0]
        and readings[candidate:candidate + width] == phonetics
        and script[candidate + relative:candidate + relative + end - start].casefold() != expected
        for candidate in range(len(script) - width + 1)
    )


def correct_episode_text(
    script_lines: Iterable[str], asr_text: str, hotwords: Iterable[str] = ()
) -> dict[str, Any]:
    """Use context and pronunciation to correct unambiguous script spellings."""
    return _compare_dialogue(script_lines, asr_text, hotwords, correct=True)


def episode_hotwords(lines: Sequence[str], terms: Sequence[str]) -> list[str]:
    """Keep ASR context local to the selected dialogue, including spoken aliases."""
    dialogue = "\n".join(clean_subtitle_text(line) for line in lines)
    names = [clean_subtitle_text(word) for word in terms]
    aliases = sorted(_inferred_hotwords(set(names)))
    candidates = dict.fromkeys([*names, *aliases, *organization_references(dialogue, names)])
    return [word for word in candidates if len(word) > 1 and word in dialogue]


def _supported_replacement(original: str, script: str, ends: list[int], ops: Sequence[tuple], i: int) -> bool:
    """A workspace substitution needs a distinct place in both versions of the dialogue."""
    tag, a, b, c, d = ops[i]
    if tag != "replace" or b - a != d - c or not 1 <= b - a <= 4:
        return False
    left, right = _adjacent_matches(ops, i)
    left, right = min(left, 10), min(right, 10)
    # Short replies can borrow exact evidence from an adjacent spoken line.
    # Never borrow across a script omission, or replace an entire unrelated reply.
    phrase = bisect_right(ends, c)
    start = ends[phrase - 1] if phrase else 0
    if d > ends[phrase] or (c == start and d == ends[phrase]):
        return False
    if _review_clause(ends, ops, i) is None and not (
        left + right >= 6 and (min(left, right) >= 2 or max(left, right) >= 6)
        and (min(left, c - start) + min(right, ends[phrase] - d)) >= b - a
    ):
        return False
    before, after = script[c-left:c], script[d:d+right]
    # Two otherwise identical lines with different speakers, names or numbers
    # are not enough to decide which version was actually performed.
    context = re.compile("(?=" + re.escape(before) + "." * (d - c) + re.escape(after) + ")")
    return all(len(context.findall(value)) == 1 for value in (script, original))


def _word_after_omission(
    heard: str, expected: str, following: str, script: str, names: set[str],
) -> bool:
    """Require independent evidence for a homophone on an otherwise unaligned edge."""
    if not _same_spelling_sound(heard, expected):
        return False
    if any(ch.isdigit() or ch in _HAN_DIGITS or ch in _HAN_UNITS or ch in "不没别无未非我你他她它您"
           for ch in heard + expected):
        return False
    spoken, written = heard + following, expected + following
    if any(spoken.startswith(name) for name in names):
        return False
    title = _ADDRESS_TITLE.match(following)
    if title and len(expected) == 1:
        # A title alone does not identify its owner. Require a known surname
        # or a second mention and reject a competing member of the cast.
        surnames = {name[0] for name in names}
        return (heard not in surnames and heard + title[0] not in script
                and (expected in surnames or script.count(expected + title[0]) >= 2))
    if any(written.startswith(name) for name in names):
        return not any(_same_spelling_sound(spoken[:len(name)], name) and not written.startswith(name)
                       for name in names if len(name) <= len(spoken))
    if len(expected) != 1:
        return False
    original, replacement = tag_words(spoken), tag_words(written)
    return bool(
        replacement and replacement[0].tag == "n" and replacement[0].end >= 2
        and original and original[0].end == 1 and original[0].tag not in {"nr", "m", "q"}
    )


def _terminal_particle(
    original: str, script: str, ends: list[int], match: SequenceMatcher,
) -> str | None:
    """Resolve an excerpt's last syllable even if it matches an unrelated line much later."""
    if original[-1] not in "呢呐哪":
        return None
    for a, c, size in match.get_matching_blocks():
        edge = c + size
        if (a + size != len(original) - 1 or size < 6 or edge + 1 >= len(script)
                or edge + 1 not in ends or script[edge] not in "呐哪"):
            continue
        # The full clause (except its particle) must be spoken. Avoid
        # reinterpreting a location question or changing question polarity.
        p = bisect_right(ends, edge)
        start = ends[p - 1] if p else 0
        anchor = script[edge-min(size, 10):edge]
        if (c <= start <= edge - 2 and script[edge - 1] not in "去到在是向往从回找选上"
                and original[:-1].endswith(anchor) and _distinct_anchor(anchor, original, script)):
            return script[edge]
    return None


def _edge_spelling(
    original: str, script: str, ends: list[int], ops: Sequence[tuple], index: int,
    lines: Sequence[str], hotwords: Sequence[str],
) -> str | None:
    """Split a replacement coalesced with a script-only passage, preserving all ASR offsets."""
    _, a, b, c, d = ops[index]
    size = b - a
    if not 1 <= size <= 2 or d - c <= size:
        return None
    left, right = _adjacent_matches(ops, index)
    heard = original[a:b]
    if not (2 <= d - c - size <= 18 and left >= 5 and right >= 5):
        return None
    # The omitted words and the proposed word must belong to the same row.
    rows = [0, *accumulate(len(clean_subtitle_text(line)) for line in lines)]
    row = bisect_right(rows, c) - 1
    if rows[-1] != len(script) or d >= rows[row + 1]:
        return None
    if c == rows[row]:
        before, after = getattr(lines, "selection", (0, 0))
        if (row in (before, len(lines) - after) or d - size not in ends
                or not _UNTRANSCRIBED_CALL.fullmatch(script[c:d-size])):
            return None
        left = min(left, c - rows[row - 1])
    else:
        left = min(left, c - rows[row])
    if left < 5:
        return None
    p = bisect_right(ends, d - size)
    following = script[d:min(ends[p], d + right, d + 10)]
    preceding = script[c-min(left, 10):c]
    if (len(following) < 4 or not original.startswith(following, b) or not original.endswith(preceding, 0, a)
            or not _distinct_anchor(following, original, script) or not _distinct_anchor(preceding, original, script)):
        return None
    expected = script[d-size:d]
    names = {name for name in (*hotwords, *getattr(lines, "speakers", ())) if name and _SHORT_HAN_NAME.fullmatch(name)}
    if _word_after_omission(heard, expected, following, script, names):
        return expected
    return None


def workspace_dialogue(lines: Sequence[str], recognized: str, hotwords: Sequence[str]) -> tuple[str, list[int], bool]:
    """Project only supported, time-preserving spellings and aligned clause edges."""
    script, ends, _ = _script_reference(lines)
    if not script or not recognized:
        return recognized, [], False
    corrected = correct_episode_text(lines, recognized, hotwords)["text"]
    match = SequenceMatcher(None, corrected, script, autojunk=False)
    ops = match.get_opcodes()
    chars = list(corrected)
    if match.ratio() >= .45:
        for i, (tag, a, b, c, d) in enumerate(ops):
            if tag != "replace":
                continue
            if _supported_replacement(corrected, script, ends, ops, i):
                chars[a:b] = script[c:d]
            elif replacement := _edge_spelling(recognized, script, ends, ops, i, lines, hotwords):
                chars[a:b] = replacement
        if particle := _terminal_particle(recognized, script, ends, match):
            chars[-1] = particle
    revised = "".join(chars)
    if revised != corrected:
        match = SequenceMatcher(None, revised, script, autojunk=False)
    breaks = []
    supported = match.ratio() >= .45
    for a, c, size in match.get_matching_blocks():
        if size < 4:
            continue
        supported |= size >= 8
        # Both sides must be contiguous in the recording. A skipped speech
        # or a repeated short word cannot lend its punctuation to another line.
        for edge in ends[bisect_left(ends, c + 2):bisect_right(ends, c + size - 2)]:
            breaks.append(a + edge - c)
    return revised, breaks, supported


def script_diff(
    cues: Sequence[Mapping[str, Any]], script_lines: Iterable[str], hotwords: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Attach only locally supported script references to the cues they affect."""
    ends = []
    texts = []
    size = 0
    for cue in cues:
        value = clean_subtitle_text(str(cue.get("text", "")))
        texts.append(value)
        size += len(value)
        ends.append(size)
    if not size:
        return []
    return _compare_dialogue(script_lines, "".join(texts), hotwords, correct=False, cue_ends=ends)["differences"]
