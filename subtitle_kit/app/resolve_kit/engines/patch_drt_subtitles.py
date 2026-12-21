"""Build a new DaVinci Resolve timeline archive with a revised subtitle track."""

import argparse
import copy
import glob
import json
import os
import re
import sqlite3
import struct
import sys
import uuid
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

if __package__:
    from .patch_drt_endframe import _sequence_name as main_sequence_name
else:
    from patch_drt_endframe import _sequence_name as main_sequence_name


def _parse_qmap(buf, off=0):
    ver, cnt = struct.unpack_from(">II", buf, off)
    off += 8
    out = {}
    for _ in range(cnt):
        klen = struct.unpack_from(">I", buf, off)[0]
        off += 4
        key = buf[off : off + klen].decode("utf-16-be")
        off += klen
        vtype, _is_null = struct.unpack_from(">IB", buf, off)
        off += 5
        if vtype == 2:
            val = struct.unpack_from(">i", buf, off)[0]
            off += 4
        elif vtype == 12:
            blen = struct.unpack_from(">I", buf, off)[0]
            off += 4
            val = b"" if blen == 0xFFFFFFFF else buf[off : off + blen]
            if blen != 0xFFFFFFFF:
                off += blen
        elif vtype == 10:
            slen = struct.unpack_from(">I", buf, off)[0]
            off += 4
            val = "" if slen == 0xFFFFFFFF else buf[off : off + slen].decode("utf-16-be")
            if slen != 0xFFFFFFFF:
                off += slen
        else:
            break
        out[key] = (vtype, val)
    return out


def _parse_subtitle_presets_ba(ba):
    _ver, cnt = struct.unpack_from(">II", ba, 0)
    off = 8
    presets = {}
    for _ in range(cnt):
        nlen = struct.unpack_from(">I", ba, off)[0]
        off += 4
        name = ba[off : off + nlen].decode("utf-16-be")
        off += nlen
        plen = struct.unpack_from(">I", ba, off)[0]
        off += 4
        pdata = ba[off : off + plen]
        off += plen
        presets[name] = pdata
    return presets


def _encode_qstring(s):
    b = s.encode("utf-16-be")
    return struct.pack(">I", len(b)) + b


def build_track_fields_blob(effect_filters_ba):
    return (
        struct.pack(">II", 1, 2)
        + _encode_qstring("NumLayers")
        + struct.pack(">IBi", 2, 0, 0)
        + _encode_qstring("EffectFiltersBA")
        + struct.pack(">IBI", 12, 0, len(effect_filters_ba))
        + effect_filters_ba
    )


def _norm_preset_name(s):
    return re.sub(r"\s+", "", s).lower().replace("perset", "preset")


def _locate_user_db(user_db_path=None):
    explicit = user_db_path or os.environ.get("RESOLVE_SKILL_USER_DB")
    if explicit:
        return Path(explicit)

    bases = []
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        bases.append(
            Path(appdata)
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Resolve Project Library"
            / "Resolve Projects"
            / "Users"
        )
    home = Path.home()
    bases.append(
        home
        / "Library"
        / "Application Support"
        / "Blackmagic Design"
        / "DaVinci Resolve"
        / "Resolve Project Library"
        / "Resolve Projects"
        / "Users"
    )
    bases.append(
        home
        / ".local"
        / "share"
        / "DaVinciResolve"
        / "Resolve Project Library"
        / "Resolve Projects"
        / "Users"
    )

    for base in bases:
        guest_db = base / "guest" / "User.db"
        if guest_db.is_file():
            return guest_db
        hits = sorted(glob.glob(str(base / "*" / "User.db")))
        if hits:
            return Path(hits[0])

    raise ValueError("Could not locate Resolve User.db. Pass --user-db or set RESOLVE_SKILL_USER_DB.")


def resolve_preset_from_user_db(preset_name, user_db_path=None):
    db_path = _locate_user_db(user_db_path)
    require(db_path.is_file(), f"User.db not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT FieldsBlob FROM SM_User LIMIT 1").fetchone()
    finally:
        conn.close()
    require(row and row[0], "SM_User.FieldsBlob is empty in User.db.")

    qmap = _parse_qmap(row[0])
    require("SubtitlePresetsBA" in qmap, "SubtitlePresetsBA not found in User.db.")
    presets = _parse_subtitle_presets_ba(qmap["SubtitlePresetsBA"][1])
    require(presets, "No subtitle presets found in User.db.")

    if preset_name in presets:
        matched_name = preset_name
    else:
        target_norm = _norm_preset_name(preset_name)
        norm_hits = [k for k in presets if _norm_preset_name(k) == target_norm]
        if len(norm_hits) == 1:
            matched_name = norm_hits[0]
        else:
            prefix_hits = [k for k in presets if _norm_preset_name(k).startswith(target_norm)]
            require(
                len(prefix_hits) == 1,
                f"Preset '{preset_name}' not found. Available: {list(presets.keys())}",
            )
            matched_name = prefix_hits[0]

    fb = build_track_fields_blob(presets[matched_name])
    return matched_name, fb


def list_user_db_presets(user_db_path=None):
    """Read-only list of subtitle preset names stored in Resolve User.db."""
    db_path = _locate_user_db(user_db_path)
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT FieldsBlob FROM SM_User LIMIT 1").fetchone()
    finally:
        conn.close()
    if not row or not row[0]:
        return []
    qmap = _parse_qmap(row[0])
    if "SubtitlePresetsBA" not in qmap:
        return []
    presets = _parse_subtitle_presets_ba(qmap["SubtitlePresetsBA"][1])
    return list(presets.keys())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cue_list(value, length, label, disallow_overlap):
    require(isinstance(value, list), f"{label} must be a list.")
    previous_start = previous_end = 0
    for cue in value:
        require(isinstance(cue, list) and len(cue) == 3, f"Invalid cue in {label}.")
        start, end, text = cue
        require(type(start) is int and type(end) is int, f"{label} requires integer frames.")
        require(0 <= start < end <= length, f"Cue is outside the timeline in {label}.")
        require(start >= previous_start, f"Cues must be sorted in {label}.")
        if disallow_overlap:
            require(start >= previous_end, "Target subtitle cues overlap.")
        require(isinstance(text, str) and text.strip(), f"Caption text is empty in {label}.")
        require(
            all(char in "\t\n" or (ord(char) >= 32 and ord(char) not in (0xFFFE, 0xFFFF)) for char in text),
            f"Unsupported XML control character in {label}.",
        )
        text.encode("utf-8")
        previous_start, previous_end = start, end
    return value


def subtitle_section(archive):
    name = main_sequence_name(archive)
    xml = archive.read(name).decode("utf-8")
    matches = list(re.finditer(r"<SubtitleTrackVec>.*?</SubtitleTrackVec>", xml, re.S))
    require(len(matches) == 1, "Expected one subtitle section in the sequence.")
    return name, xml, matches[0], ET.fromstring(matches[0].group())


def track_items(section, index):
    tracks = section.findall("Element/Sm2TiTrack")
    require(type(index) is int and 1 <= index <= len(tracks), "Subtitle track was not found.")
    track = tracks[index - 1]
    items = track.find("Items")
    require(items is not None, "Unknown DRT subtitle track layout.")
    return track, items


def generator(item):
    g = item.find("Sm2TiGenerator")
    require(item.tag == "Element" and g is not None, "Unknown DRT subtitle item layout.")
    require(
        all(g.find(field) is not None for field in ("Start", "Duration", "Name")),
        "Unreadable DRT subtitle item fields.",
    )
    return g


def patch_archive(source_path, output_path, plan, draft_path=None, fields_blob_hex=None):
    require(source_path.is_file(), "The source DRT could not be found.")
    require(output_path.suffix.lower() == ".drt", "The output must have a .drt extension.")
    require(not output_path.exists(), "Choose a new output path.")
    start = plan["timeline_start_frame"]
    end = plan["timeline_end_frame"]
    require(type(start) is int and type(end) is int and 0 <= start < end, "Invalid timeline frame range.")
    mode = plan["mode"]
    require(mode in ("add", "timing-only", "retime"), "Use add, timing-only, or retime mode.")
    timeline_name = plan["timeline_name"]
    require(isinstance(timeline_name, str) and timeline_name.strip(), "Specify the source timeline name.")
    expected = cue_list(plan["expected_before"], end - start, "expected_before", False)
    target = cue_list(plan["cues"], end - start, "cues", True)
    require(target, "Specify at least one output cue.")

    with zipfile.ZipFile(source_path) as source:
        project_xml = source.read("project.xml").decode("utf-8")
        name_tag = f"<ProjectName>{escape(timeline_name)}</ProjectName>"
        require(project_xml.count(name_tag) == 1, "The DRT timeline name differs from the plan.")
        sequence_name, xml, region, section = subtitle_section(source)
        track, items = track_items(section, plan.get("track", 1))
        originals = [generator(item) for item in items]
        actual = []
        for g in originals:
            first = int(g.findtext("Start")) - start
            actual.append([first, first + int(g.findtext("Duration")), g.findtext("Name")])
        require(actual == expected, "The DRT subtitle track differs from the read-back plan.")

        if mode in ("timing-only", "retime"):
            require(draft_path is None, "Retiming uses the existing items.")
            require(len(actual) == len(target), "Retiming requires the same cue count.")
            for g, before, after in zip(originals, actual, target):
                first, last, text = after
                require(before[2] == text, "Retiming preserves cue order and text.")
                if mode == "timing-only":
                    require(before[0] == first, "Timing-only mode preserves in points.")
                else:
                    g.find("Start").text = str(start + first)
                g.find("Duration").text = str(last - first)
        else:
            require(not actual, "Add mode requires an empty target subtitle track.")
            subtype_el = track.find("SubType")
            if subtype_el is not None and subtype_el.text != "0":
                subtype_el.text = "0"
            require(draft_path is not None, "Add mode requires a draft DRT template.")
            with zipfile.ZipFile(draft_path) as draft:
                _, _, _, draft_section = subtitle_section(draft)
                _, draft_items = track_items(draft_section, plan.get("draft_track", 1))
                require(len(draft_items) > 0, "The draft subtitle track is empty.")
                template = draft_items[0]
                g = generator(template)
                clear_fields = ("FieldsBlob", "EffectFiltersBA", "In")
                require(
                    "DbId" in g.attrib and all(g.find(key) is not None for key in clear_fields),
                    "Unknown draft subtitle item layout.",
                )
                for first, last, text in target:
                    item = copy.deepcopy(template)
                    g = generator(item)
                    g.set("DbId", str(uuid.uuid4()))
                    g.find("Start").text = str(start + first)
                    g.find("Duration").text = str(last - first)
                    g.find("Name").text = text
                    for key in clear_fields:
                        g.find(key).text = None
                    items.append(item)

        if fields_blob_hex:
            fb_el = track.find("FieldsBlob")
            if fb_el is None:
                fb_el = ET.SubElement(track, "FieldsBlob")
            fb_el.text = fields_blob_hex

        new_section = ET.tostring(section, encoding="unicode")
        patched = (xml[:region.start()] + new_section + xml[region.end():]).encode("utf-8")
        destination = output_path.open("xb")
        try:
            with destination, zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as output:
                for entry in source.infolist():
                    data = patched if entry.filename == sequence_name else source.read(entry)
                    output.writestr(entry, data)
        except (OSError, ValueError, zipfile.BadZipFile):
            output_path.unlink(missing_ok=True)
            raise
    return len(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("plan", nargs="?", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--preset-name")
    parser.add_argument("--user-db", type=Path)
    parser.add_argument("--fields-blob-hex")
    parser.add_argument("--batch-json", type=Path)
    args = parser.parse_args()

    preset_cache = {}

    def _resolve_fb(p_name, u_db, fb_hex):
        if p_name:
            require(not fb_hex, "Specify either --preset-name or --fields-blob-hex, not both.")
            ck = (p_name, str(u_db) if u_db else "")
            if ck not in preset_cache:
                preset_cache[ck] = resolve_preset_from_user_db(p_name, u_db)
            matched_name, fb_bytes = preset_cache[ck]
            return fb_bytes.hex(), f" | Applied subtitle preset '{matched_name}' (FieldsBlob {len(fb_bytes)}B)"
        return fb_hex, ""

    try:
        if args.batch_json:
            raw_batch = json.loads(args.batch_json.read_text(encoding="utf-8-sig"))
            jobs = raw_batch if isinstance(raw_batch, list) else raw_batch.get("jobs", [])
            require(jobs, f"No jobs found in {args.batch_json}")
            results = []
            for idx, job in enumerate(jobs):
                src = Path(job["source"])
                out = Path(job["output"])
                plan_path = Path(job["plan"])
                draft = Path(job["draft"]) if job.get("draft") else args.draft
                p_name = job.get("preset_name", args.preset_name)
                u_db = Path(job["user_db"]) if job.get("user_db") else args.user_db
                fb_hex = job.get("fields_blob_hex", args.fields_blob_hex)
                plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
                resolved_hex, preset_msg = _resolve_fb(p_name, u_db, fb_hex)
                count = patch_archive(src, out, plan, draft, fields_blob_hex=resolved_hex)
                print(f"[{idx+1}/{len(jobs)}] Wrote {count} subtitle cues to {out}{preset_msg}")
                results.append({"source": str(src), "output": str(out), "cues": count})
            print(json.dumps({"ok": True, "jobs": results}, ensure_ascii=True))
            return 0

        require(args.source and args.output and args.plan, "Provide source, output, plan or --batch-json.")
        plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
        resolved_hex, preset_msg = _resolve_fb(args.preset_name, args.user_db, args.fields_blob_hex)
        count = patch_archive(args.source, args.output, plan, args.draft, fields_blob_hex=resolved_hex)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, ET.ParseError, zipfile.BadZipFile) as exc:
        print(f"DRT patch failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {count} subtitle cues to {args.output}{preset_msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
