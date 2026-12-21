#!/usr/bin/env python3
"""Inspect a script and video filenames without inferring plot or choosing takes.

Uses only the Python standard library. Video content is never opened. This is
an inventory step, not semantic scene matching or an editing decision maker.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile


SCHEMA_VERSION = 1
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mxf", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".m2ts", ".ts", ".braw", ".r3d"}
)
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = "{" + WORD_NS + "}"
CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
NUMBER_PATTERN = r"[0-9０-９零〇一二两三四五六七八九十百千]+"
HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:"
    r"第\s*(?P<chinese>" + NUMBER_PATTERN + r")\s*[集话回](?=$|\s|[:：.、\-—（(]|[^0-9A-Za-z])"
    r"|(?:episode|ep\.?)\s*(?P<english>[0-9]+)(?=$|\s|[:：.、\-—（(])"
    r")(?P<title>.*)$",
    re.IGNORECASE,
)
CARD_RE = re.compile(r"^(?:EP[._ -]?)?(?P<episode>[0-9]+)[-_](?P<scene>[0-9]+)[-_](?P<card>[0-9]+)(?P<suffix>.*)$", re.IGNORECASE)


class InputError(ValueError):
    """An input cannot be inventoried safely or meaningfully."""


def episode_number(value: str | int) -> int:
    """Convert an Arabic or common Chinese episode number, without guessing."""
    text = str(value).strip()
    if text.startswith("第") and text.endswith(("集", "话", "回")):
        text = text[1:-1].strip()
    text = text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if re.fullmatch(r"[0-9]+", text):
        return int(text)
    if not text or any(c not in CN_DIGITS and c not in CN_UNITS for c in text):
        raise InputError(f"Unsupported episode number: {value!r}")
    if not any(c in CN_UNITS for c in text):
        return int("".join(str(CN_DIGITS[c]) for c in text))
    total, digit, last_unit = 0, None, 10000
    for char in text:
        if char in CN_DIGITS:
            if digit not in (None, 0):
                raise InputError(f"Ambiguous Chinese episode number: {value!r}")
            digit = CN_DIGITS[char]
        else:
            unit = CN_UNITS[char]
            if unit >= last_unit:
                raise InputError(f"Unsupported Chinese episode number: {value!r}")
            total += (1 if digit is None else digit) * unit
            digit, last_unit = None, unit
    return total + (digit or 0)


def _paragraph_text(paragraph: ET.Element) -> str:
    pieces: list[str] = []
    for element in paragraph.iter():
        if element.tag == W + "t":
            pieces.append(element.text or "")
        elif element.tag == W + "tab":
            pieces.append("\t")
        elif element.tag in (W + "br", W + "cr"):
            pieces.append("\n")
    return "".join(pieces)


def read_script(path: Path) -> tuple[str, str]:
    """Read main document paragraphs, including tables, in document order."""
    if not path.is_file():
        raise InputError(f"Script file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".docx":
        try:
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml")
            root = ET.fromstring(xml)
        except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
            raise InputError(f"Cannot read DOCX main document: {path}: {exc}") from exc
        body = root.find(W + "body")
        if body is None:
            raise InputError(f"DOCX has no document body: {path}")
        # Paragraphs in table cells are included; headers/footers, comments,
        # deleted text and formatting are not treated as screenplay content.
        paragraphs = []
        def visit(element: ET.Element) -> None:
            if element.tag == W + "p":
                paragraphs.append(_paragraph_text(element))
                return
            for child in element:
                visit(child)
        visit(body)
        return "\n".join(paragraphs), "docx-main-document"
    if suffix not in {".txt", ".md"}:
        raise InputError(f"Unsupported script format {suffix!r}; use DOCX, TXT or MD")
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError as exc:
            raise InputError(f"Invalid UTF-16 script: {path}") from exc
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            pass
    raise InputError(f"Cannot decode script as UTF-8, BOM-marked UTF-16 or GB18030: {path}")


def extract_episodes(text: str) -> tuple[list[dict], str, list[dict]]:
    """Keep heading and original body text; duplicate numbers remain separate."""
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, int, str]] = []
    warnings: list[dict] = []
    for index, line in enumerate(lines):
        match = HEADING_RE.fullmatch(line.rstrip("\r\n"))
        if match:
            token = match.group("chinese") or match.group("english")
            try:
                number = episode_number(token)
            except InputError as exc:
                warnings.append({"code": "unparsed_episode_heading", "line": index + 1, "message": str(exc)})
                continue
            headings.append((index, number, line.rstrip("\r\n")))
    if not headings:
        warnings.append({"code": "no_episode_headings", "message": "No supported episode headings found. Text is retained as unassigned_text; no episode has been guessed."})
        return [], text, warnings
    episodes: list[dict] = []
    occurrences: dict[int, int] = {}
    for offset, (start, number, heading) in enumerate(headings):
        end = headings[offset + 1][0] if offset + 1 < len(headings) else len(lines)
        occurrences[number] = occurrences.get(number, 0) + 1
        episodes.append({
            "episode": number,
            "occurrence": occurrences[number],
            "heading": heading,
            "start_line": start + 1,
            "end_line": end,
            "raw_text": "".join(lines[start:end]),
        })
    for number, count in occurrences.items():
        if count > 1:
            warnings.append({"code": "duplicate_episode_heading", "episode": number, "count": count, "message": "Repeated episode headings retained as separate occurrences; no version chosen."})
    return episodes, "".join(lines[:headings[0][0]]), warnings


def parse_card_filename(filename: str) -> tuple[dict | None, str | None]:
    """Read only an explicit numeric episode-scene-card prefix."""
    match = CARD_RE.fullmatch(Path(filename).stem)
    if not match:
        return None, "no_explicit_episode_scene_card_prefix"
    episode, scene, card = (int(match.group(key)) for key in ("episode", "scene", "card"))
    if 1900 <= episode <= 2099:
        try:
            dt.date(episode, scene, card)
        except ValueError:
            pass
        else:
            return None, "ambiguous_date_like_prefix"
    return {"episode": episode, "scene": scene, "card": card, "key": f"{episode}-{scene}-{card}", "variant_suffix": match.group("suffix"), "evidence": "filename_prefix"}, None


def scan_media(directory: Path, target_episode: int | None = None) -> tuple[dict, list[dict]]:
    if not directory.is_dir():
        raise InputError(f"Media directory does not exist: {directory}")
    root = directory.resolve()
    warnings: list[dict] = []
    paths: list[Path] = []
    def on_error(error: OSError) -> None:
        warnings.append({"code": "media_directory_unreadable", "path": str(error.filename), "message": str(error)})
    for current, subdirs, filenames in os.walk(root, followlinks=False, onerror=on_error):
        subdirs.sort(key=str.casefold)
        for filename in filenames:
            if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
                paths.append(Path(current) / filename)
    paths.sort(key=lambda p: (str(p.relative_to(root)).casefold(), str(p)))
    files: list[dict] = []
    grouped: dict[tuple[int, int, int], list[dict]] = {}
    ungrouped: list[dict] = []
    for path in paths:
        try:
            info = path.stat()
        except OSError as exc:
            warnings.append({"code": "media_stat_failed", "path": str(path), "message": str(exc)})
            continue
        parsed, reason = parse_card_filename(path.name)
        identity = hashlib.sha256(os.path.normcase(str(path)).encode("utf-8")).hexdigest()[:20]
        entry = {
            "id": "path-" + identity,
            "path": str(path),
            "relative_path": str(path.relative_to(root)),
            "name": path.name,
            "size_bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns,
            "mtime_utc": dt.datetime.fromtimestamp(info.st_mtime, dt.timezone.utc).isoformat(),
            "is_symlink": path.is_symlink(),
            "parsed_card": parsed,
            "unparsed_reason": reason,
            "target_relation": "unknown" if parsed is None else ("not_filtered" if target_episode is None else ("requested_episode" if parsed["episode"] == target_episode else "other_episode")),
        }
        files.append(entry)
        if parsed is None:
            ungrouped.append({"file_id": entry["id"], "path": str(path), "reason": reason})
        elif target_episode is None or parsed["episode"] == target_episode:
            key = (parsed["episode"], parsed["scene"], parsed["card"])
            grouped.setdefault(key, []).append(entry)
    groups = []
    for (episode, scene, card), candidates in sorted(grouped.items()):
        groups.append({
            "key": f"{episode}-{scene}-{card}", "episode": episode, "scene": scene, "card": card,
            "candidate_count": len(candidates), "candidate_ids": [f["id"] for f in candidates],
            "candidate_paths": [f["path"] for f in candidates],
            # Compatibility only: readers must not use this old scalar as a
            # one-winner constraint. A card may span complementary files.
            "selected_candidate_id": None,
            "selected_candidate_ids": [],
            "selection_policy": "independent_file_review_not_mutually_exclusive",
            "file_decisions": [{"file_id": f["id"], "path": f["path"],
                                "decision": "not_evaluated", "relationship": "not_evaluated"}
                               for f in candidates],
            "selection_status": "not_evaluated",
        })
    if not files:
        warnings.append({"code": "no_video_files", "message": "No video files with supported extensions were inventoried."})
    if ungrouped:
        warnings.append({"code": "unparsed_media_names", "count": len(ungrouped), "message": "These files remain ungrouped, including possible tail cards. Folder names or words such as copy are not used to infer episode/card identity."})
    multiple = [g["key"] for g in groups if g["candidate_count"] > 1]
    if multiple:
        warnings.append({"code": "multiple_card_candidates", "groups": multiple, "message": "Each file requires independent content review and a use/exclude decision. Complementary files may all be used; same card identity does not mean mutually exclusive takes. Filename suffix, size and modification time do not determine quality or duplication."})
    if target_episode is not None and not groups:
        warnings.append({"code": "no_parsed_media_for_episode", "episode": target_episode, "message": "No filenames explicitly match the requested episode; ungrouped files may still need manual mapping."})
    return {
        "root": str(root), "recursive": True, "directory_symlinks_followed": False,
        "video_content_read": False, "file_id_basis": "normalized_absolute_path_only_not_content_hash",
        "supported_extensions": sorted(VIDEO_EXTENSIONS), "file_count": len(files),
        "files": files, "candidate_groups": groups, "ungrouped": ungrouped,
    }, warnings


def inspect_inputs(script: Path, media: Path, target_episode: int | None = None) -> dict:
    script = Path(script).resolve()
    text, encoding = read_script(script)
    episodes, preamble, warnings = extract_episodes(text)
    available = list(dict.fromkeys(e["episode"] for e in episodes))
    selected = episodes if target_episode is None else [e for e in episodes if e["episode"] == target_episode]
    if target_episode is not None and not selected:
        warnings.append({"code": "requested_episode_missing", "episode": target_episode, "message": "Requested episode heading was not found. No text was assigned by guessing."})
    media_info, media_warnings = scan_media(Path(media), target_episode)
    warnings.extend(media_warnings)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "requested_episode": target_episode,
        "scope": "input_inventory_only_no_semantic_matching_or_take_selection",
        "script": {"path": str(script), "format": script.suffix.lower().lstrip("."), "encoding_or_source": encoding,
                   "available_episodes": available, "episodes": selected, "unassigned_text": preamble,
                   "text_fidelity": "original_decoded_text" if script.suffix.lower() != ".docx" else "main_document_paragraph_text_including_tables_without_formatting"},
        "media": media_info,
        "warnings": warnings,
    }


def write_manifest(manifest: dict, output: Path) -> None:
    output = output.resolve()
    if output.suffix.lower() != ".json":
        raise InputError("Output must use a .json extension")
    if output == Path(manifest["script"]["path"]):
        raise InputError("Output cannot overwrite the source script")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, prefix="." + output.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, type=Path, help="DOCX, TXT or MD screenplay")
    parser.add_argument("--media", required=True, type=Path, help="Single-episode or full-project media directory; scanned recursively")
    parser.add_argument("--output", required=True, type=Path, help="JSON manifest output path")
    parser.add_argument("--episode", help="Optional Arabic or Chinese episode number; e.g. 33 or 三十三")
    args = parser.parse_args(argv)
    try:
        number = episode_number(args.episode) if args.episode is not None else None
        manifest = inspect_inputs(args.script, args.media, number)
        write_manifest(manifest, args.output)
    except (InputError, OSError) as exc:
        print(f"Input inspection failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(args.output.resolve()), "script_episode_occurrences": len(manifest["script"]["episodes"]),
                      "video_files": manifest["media"]["file_count"], "candidate_groups": len(manifest["media"]["candidate_groups"]),
                      "warnings": len(manifest["warnings"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
