#!/usr/bin/env python3
"""Offline story/sound contract checks. No model, audio classifier or Resolve API.

Times use half-open timeline frames, except source_hit_frame (source frames).
The installed policy is authoritative; plans cannot supply a looser policy.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import ntpath
from fractions import Fraction
from pathlib import Path
import sys
from functools import lru_cache


POLICY_PATH = Path(__file__).resolve().parents[1] / "assets" / "sound_story_policy.json"


@lru_cache(maxsize=1)
def _music_helpers():
    spec = importlib.util.spec_from_file_location("sound_story_music_helpers", Path(__file__).with_name("music_reuse.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _integer(value):
    return type(value) is int


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _path(value):
    return ntpath.normcase(ntpath.normpath(str(value)))


def _span(row, fps):
    if not isinstance(row, dict):
        return None
    if not (_integer(row.get("at")) and _integer(row.get("in")) and
            _integer(row.get("out")) and _number(row.get("source_fps")) and
            row["source_fps"] > 0 and 0 <= row["in"] < row["out"]):
        return None
    length = row.get("duration", math.floor((row["out"] - row["in"]) * fps / row["source_fps"] + 1e-7))
    if not _integer(length) or length <= 0 or row["at"] < 0:
        return None
    return row["at"], row["at"] + length


def _source_seconds(row):
    if not isinstance(row, dict) or not all(_number(row.get(k)) for k in ("in", "out", "source_fps")) or row["source_fps"] <= 0:
        return None
    return Fraction(str(row["in"])) / Fraction(str(row["source_fps"])), Fraction(str(row["out"])) / Fraction(str(row["source_fps"]))


def _covered(start, end, spans):
    cursor = start
    for first, last in sorted(spans):
        if first > cursor:
            break
        if last > cursor:
            cursor = last
    return cursor >= end


def _selected_source_seconds(row, start, end, fps):
    source, span = _source_seconds(row), _span(row, fps)
    if not source or not span:
        return None
    first, last = max(start, span[0]), min(end, span[1])
    if first >= last:
        return None
    return tuple(source[0] + Fraction(point - row["at"], 1) / Fraction(str(fps)) for point in (first, last))


def _audible_original(audio):
    properties = audio.get("properties", {})
    # Only properties the native executor actually applies may establish mute.
    gain = properties.get("AudioVolume", audio.get("gain_db", 0)) if isinstance(properties, dict) else audio.get("gain_db", 0)
    return audio.get("role") == "original" and _number(gain) and gain > -100


def _overlay_tail_geometry(videos, audios, style, story_end, fps, total):
    """Prove the normal 2.2s Screen tail over the final story and 1.28s freeze.

    A tail starting before story_end is packaging over still-active story,
    never a reason to truncate the story or its dialogue checks. This only
    admits the user-fixed geometry; legacy appended-tail timing stays separate.
    """
    indices = [style.get(key) for key in ("tail_video_index", "freeze_video_index", "tail_audio_index")]
    tail_index, freeze_index, audio_index = indices
    if not (all(_integer(i) for i in indices) and tail_index != freeze_index and
            0 <= tail_index < len(videos) and 0 <= freeze_index < len(videos) and
            0 <= audio_index < len(audios)):
        return False
    tail, freeze, audio = videos[tail_index], videos[freeze_index], audios[audio_index]
    tail_frames = round(Fraction(11, 5) * Fraction(str(fps)))
    freeze_frames = round(Fraction(32, 25) * Fraction(str(fps)))
    tail_span, freeze_span, audio_span = _span(tail, fps), _span(freeze, fps), _span(audio, fps)
    if not (tail_span == (total - tail_frames, total) and
            freeze_span == (story_end, total) and total - story_end == freeze_frames and
            tail_span[0] < story_end and audio_span == tail_span):
        return False
    if (ntpath.splitext(str(tail.get("path", "")))[1].lower() != ".mov" or
            _path(tail.get("path")) != _path(audio.get("path")) or audio.get("role") != "tail" or
            any(tail.get(key) != audio.get(key) for key in ("in", "out", "source_fps"))):
        return False
    tail_track, freeze_track = tail.get("track", 1), freeze.get("track", 1)
    if not (_integer(tail_track) and _integer(freeze_track) and tail_track > freeze_track >= 1):
        return False
    story_spans = []
    for index, video in enumerate(videos):
        if index in (tail_index, freeze_index):
            continue
        span = _span(video, fps)
        if not span or span[1] > story_end:
            return False
        if span[0] < story_end and span[1] > tail_span[0]:
            if not _integer(video.get("track", 1)) or video.get("track", 1) >= tail_track:
                return False
            story_spans.append(span)
    return _covered(tail_span[0], story_end, story_spans)


QUALITY_PENDING_CODES = {
    "false_listening_claim", "source_sufficient_unheard", "mandatory_hit_unverified",
    "source_audio_listening_missing", "source_not_observed", "source_event_scan",
    "missing_source_review", "unreviewed_event", "incompatible_continue",
    "incompatible_music", "develop_unverified", "mandatory_sfx_omitted",
    "empty_added_event", "score_gap", "fake_music_replace", "fake_music_develop",
    "sfx_hit_misaligned", "stop_not_executed", "enter_not_executed",
    "replace_not_executed", "unlisted_music", "false_music_silence",
    "music_cue_outside_beat",
    "transition_position_misaligned",
    "dialogue_audio_coverage", "dialogue_source_mapping", "dialogue_alternative_missing",
}


class _Audit:
    def __init__(self, plan, policy, normalization_receipt=None):
        self.plan, self.policy = plan, policy
        self.normalization_receipt = normalization_receipt
        self.errors, self.warnings, self.pending = [], [], []
        self.evidence = {}
        self.music_identities = {}
        self.catalog = _music_helpers().reviewed_catalog(plan)

    def error(self, code, where, message, at=None):
        # Editorial/listening concerns stay visible without preventing a safe,
        # editable native build. They never become a quality approval.
        if code in QUALITY_PENDING_CODES:
            audio = next((row for row in self.plan.get("audio", [])
                          if isinstance(row, dict) and row.get("cue_id") == where), {})
            self.unresolved(code, where, message, audio.get("at", 0) if at is None else at)
            self.warning(code, where, message)
            return
        self.errors.append({"code": code, "where": where, "message": message})

    def warning(self, code, where, message):
        self.warnings.append({"code": code, "where": where, "message": message})

    def unresolved(self, code, where, message, at=0):
        row = {"code": code, "where": where, "at": at if _integer(at) and at >= 0 else 0, "message": message}
        if not any(x["code"] == code and x["where"] == where for x in self.pending):
            self.pending.append(row)

    def rows(self, parent, key):
        value = parent.get(key)
        if not isinstance(value, list):
            self.error("required_array", key, key + " must be an array")
            return []
        result = []
        for index, row in enumerate(value):
            if not isinstance(row, dict):
                self.error("required_object", key + "[" + str(index) + "]", "Entry must be an object")
            else:
                result.append(row)
        return result

    def index(self, rows, key, label):
        result = {}
        for number, row in enumerate(rows):
            value = row.get(key)
            if not _text(value):
                self.error("missing_id", label + "[" + str(number) + "]", key + " must be nonempty")
            elif value in result:
                self.error("duplicate_id", label, "Duplicate " + key + ": " + value)
            else:
                result[value] = row
        return result

    def refs(self, row, where, key="evidence_refs"):
        refs = row.get(key)
        if not isinstance(refs, list) or not refs:
            self.error("missing_evidence", where, key + " must be a nonempty evidence ID array")
            return []
        result = []
        for value in refs:
            if not _text(value) or value not in self.evidence:
                self.error("unknown_evidence", where, "Unknown evidence ID: " + str(value))
            else:
                result.append(self.evidence[value])
        return result

    def listening(self, rows, function=None, media_path=None, source_span=None, at=0, hit_seconds=None):
        """Validate reusable attestations; legacy declarations remain pending, not approval.

        No media is played here. Content hashes are cached per audit. Same-byte
        moves/renames can reuse a bound observation without another model pass.
        """
        observed = [r for r in rows if r.get("type") == "listening" and r.get("review_status") == "observed" and
                    (function is None or r.get("function") == function)]
        if not observed:
            return False
        identity = self.music_identity(media_path) if media_path is not None else None
        digest = identity.removeprefix("sha256:") if identity and identity.startswith("sha256:") else None
        matches = [r for r in observed if media_path is None or
                   _path(r.get("media_path", r.get("source"))) == _path(media_path) or
                   (digest and r.get("media_sha256", r.get("sha256")) == digest)]
        if not matches:
            return False
        intervals = []
        for row in matches:
            first, last = row.get("source_start_seconds"), row.get("source_end_seconds")
            if digest and row.get("media_sha256", row.get("sha256")) == digest and _number(first) and _number(last) and 0 <= first < last:
                intervals.append((Fraction(str(first)), Fraction(str(last))))
        if source_span is None or not _covered(*source_span, intervals):
            required = "unknown" if source_span is None else f"{float(source_span[0]):.6g}-{float(source_span[1]):.6g}s"
            self.unresolved("listening_binding_unverified", str(media_path) + ":" + required,
                            "Listening declaration lacks current content hash or source coverage for " + required, at)
        if hit_seconds is not None and not any(digest and row.get("media_sha256", row.get("sha256")) == digest and _number(row.get("principal_hit_seconds")) and abs(row["principal_hit_seconds"] - float(hit_seconds)) <= 1e-6 for row in matches):
            self.unresolved("listening_hit_unverified", str(media_path) + ":" + str(float(hit_seconds)),
                            "Principal-hit source position is not bound to the cached listening observation", at)
        return True

    def incompatible(self, first, second):
        positive, negative = self.policy["pleasant_states"], self.policy["adverse_states"]
        return (first in positive and second in negative) or (first in negative and second in positive)

    def _continues_without_added_music(self, left, right, audios, fps):
        """A continuation of explicit no-score space, not proof of silent source audio."""
        if any(beat.get("arrangement") != "intentional_silence" or
               beat.get("music_cue_ids") != [] for beat in (left, right)):
            return False
        for audio in audios:
            if audio.get("role") != "music":
                continue
            span = _span(audio, fps)
            # Scan actual audio rather than only bound cues or the boundary frame.
            # An invalid span cannot establish absence; normal errors still apply.
            if span is None or any(span[0] < beat["end"] and span[1] > beat["start"]
                                   for beat in (left, right)):
                return False
        return True

    def music_identity(self, media_path):
        """Hash available media once per path; filename changes are not new music."""
        key = _path(media_path)
        if key in self.music_identities:
            return self.music_identities[key]["identity"]
        row = {"path": str(media_path), "identity": "path:" + key,
               "method": "path_only", "status": "unverified"}
        try:
            source = Path(str(media_path))
            if source.is_file():
                with source.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                row.update(identity="sha256:" + digest, method="sha256", sha256=digest,
                           status="file_bytes_verified_not_audio_content")
            else:
                self.warning("music_identity_unverified", str(media_path),
                             "Media file is unavailable; path is only a structural fixture identity, not verified audio identity")
                self.unresolved("media_identity_unverified", str(media_path), "Current media bytes are unavailable; cached listening/mix evidence cannot be verified")
        except OSError as exc:
            self.error("music_identity_unreadable", str(media_path),
                       "Existing music file cannot be hashed: " + str(exc))
        self.music_identities[key] = row
        return row["identity"]

    def song_match(self, first, second):
        def cue(audio):
            return {"identity": self.music_identity(audio.get("path")), "source_in": audio.get("in"),
                    "source_out": audio.get("out"), "source_fps": audio.get("source_fps")}
        return _music_helpers().song_match(cue(first), cue(second), self.catalog)

    def run(self, contract):
        if contract.get("phase") != "executable":
            code = "draft_not_buildable" if contract.get("phase") == "draft" else "sound_story_phase"
            self.error(code, "sound_story.phase", "Only phase=executable can pass preflight; draft plans may retain questions and approximate timing without inventing audio or evidence")
            return
        if contract.get("schema_version") != 1:
            self.error("schema_version", "sound_story", "sound_story.schema_version must be 1")
        if any(k in contract for k in ("policy", "policy_path", "policy_override", "transition_grace_seconds", "sfx_hit_tolerance_seconds")):
            self.error("policy_override_forbidden", "sound_story", "Policy thresholds come from the installed plugin only")
        fps, total = self.plan.get("fps"), self.plan.get("duration")
        if not _number(fps) or fps <= 0 or not _integer(total) or total <= 0:
            self.error("invalid_timebase", "plan", "Positive fps and integer duration are required")
            return
        end = contract.get("story_end")
        if not _integer(end) or not 0 < end <= total:
            self.error("invalid_story_end", "sound_story.story_end", "Must be a positive timeline frame at or before duration")
            return
        videos, audios = self.rows(self.plan, "video"), self.rows(self.plan, "audio")
        style = self.plan.get("style_contract", {})
        if not isinstance(style, dict):
            style = {}
        excluded = set()
        overlay_tail = _overlay_tail_geometry(videos, audios, style, end, fps, total)
        for key in ("tail_video_index", "freeze_video_index"):
            index = style.get(key)
            if _integer(index) and 0 <= index < len(videos):
                excluded.add(index)
                if key == "tail_video_index" and videos[index].get("at") != end and not overlay_tail:
                    self.error("story_end_tail_mismatch", "sound_story.story_end", "story_end must equal an appended tail start, or the exact 1.28s freeze start under a 2.2s aligned tail overlay")
                if key == "freeze_video_index" and (not _integer(videos[index].get("at")) or videos[index]["at"] < end):
                    self.error("freeze_story_overlap", "style_contract", "Excluded packaging freeze must start at or after story_end")
            elif key in style:
                self.error("invalid_packaging_index", "style_contract", key + " must reference an actual video segment")
        if "tail_video_index" in style and style.get("tail_video_index") == style.get("freeze_video_index"):
            self.error("duplicate_packaging_index", "style_contract", "Tail and freeze must identify different video segments")
        if "tail_video_index" not in style and end != total:
            self.error("unbound_story_end", "sound_story.story_end", "Without a tail contract, story_end must equal duration")
        evidence = self.rows(contract, "evidence")
        self.evidence = self.index(evidence, "id", "evidence")
        for key, row in self.evidence.items():
            if row.get("type") not in self.policy["evidence_types"]:
                self.error("evidence_type", key, "Unknown evidence type")
            if row.get("review_status") not in self.policy["evidence_review_states"]:
                self.error("evidence_status", key, "review_status must distinguish observed, unverified and synthetic_fixture")
            for field in ("source", "observation"):
                if not _text(row.get(field)):
                    self.error("evidence_content", key, field + " must identify the source and actual observation")
            if row.get("review_status") != "observed":
                self.warning("evidence_not_observed", key, "Evidence is unverified or a synthetic fixture; no listening approval is inferred")

        beats = self.rows(contract, "beats")
        beat_map = self.index(beats, "id", "beats")
        cursor = 0
        good_beats = []
        for row in beats:
            where = str(row.get("id", "beat"))
            start, finish = row.get("start"), row.get("end")
            if not (_integer(start) and _integer(finish) and 0 <= start < finish <= end):
                self.error("beat_interval", where, "Beat must have a positive in-story interval")
                continue
            if start != cursor:
                self.error("beat_coverage", where, "Beats must be ordered and cover the story continuously without overlaps")
            cursor = finish
            good_beats.append(row)
            if row.get("state") not in self.policy["states"]:
                self.error("beat_state", where, "Unknown story state")
            for field in ("story", "audience_emotion", "reason"):
                if not _text(row.get(field)):
                    self.error("beat_explanation", where, field + " must be explained")
            self.refs(row, where)
            if row.get("arrangement") not in ("score", "intentional_silence", "source_only"):
                self.error("beat_arrangement", where, "Explicit score, intentional_silence or source_only is required")
            if not isinstance(row.get("music_cue_ids"), list) or any(not _text(x) for x in row.get("music_cue_ids", [])):
                self.error("beat_cue_ids", where, "music_cue_ids must be an array of IDs")
        if not beats or cursor != end:
            self.error("beat_coverage", "beats", "Beats must cover 0 through story_end")

        cues = self.rows(contract, "cues")
        cue_map = self.index(cues, "cue_id", "cues")
        bound = {}
        source_paths = {_path(v.get("path")) for i, v in enumerate(videos) if i not in excluded}
        overrides = contract.get("dialogue_spans", [])
        alternative_audio = {r.get("audio_index") for r in overrides if isinstance(r, dict) and
                             r.get("mode") in ("voiceover", "replacement") and _integer(r.get("audio_index"))} if isinstance(overrides, list) else set()
        for index, row in enumerate(audios):
            where = "audio[" + str(index) + "]"
            role = row.get("role")
            if role not in ("original", "music", "sfx", "tail"):
                self.error("audio_role", where, "Every audio segment needs explicit original/music/sfx/tail role")
            if role == "original":
                properties = row.get("properties", {})
                if not _text(row.get("path")):
                    self.error("dialogue_audio_source", where, "Dialogue audio needs a nonempty source path")
                if not isinstance(properties, dict):
                    self.error("dialogue_audio_properties", where, "Dialogue audio properties must be an object")
                elif not _number(properties.get("AudioVolume", row.get("gain_db", 0))):
                    self.error("dialogue_audio_gain", where, "Dialogue audio gain must be a finite number; malformed gain is not a mute-quality finding")
            span = _span(row, fps)
            if not span or span[1] > total:
                self.error("audio_interval", where, "Invalid or out-of-timeline audio interval")
            if role in ("music", "sfx"):
                cue_id = row.get("cue_id")
                if not _text(cue_id) or cue_id not in cue_map:
                    self.error("unbound_audio_cue", where, "music/sfx must bind an existing stable cue_id")
                elif cue_id in bound:
                    self.error("duplicate_audio_cue", where, "Each cue_id binds exactly one audio segment; split cues need distinct IDs")
                else:
                    bound[cue_id] = (row, span, index)
                    if cue_map[cue_id].get("role") != role:
                        self.error("cue_role_mismatch", where, "Cue and actual audio roles differ")
            elif row.get("cue_id") is not None:
                self.error("disguised_cue", where, "Only music/sfx may declare cue_id")
            if role == "original" and _path(row.get("path")) not in source_paths and index not in alternative_audio:
                self.error("original_source_mismatch", where, "Original audio must reference a selected story video; external scoring cannot be disguised as original")
            if role == "tail" and index != style.get("tail_audio_index"):
                self.error("tail_role_mismatch", where, "Tail role must match style_contract.tail_audio_index")
        for cue_id, row in cue_map.items():
            if cue_id not in bound:
                self.error("paper_cue", cue_id, "Cue has no actual audio segment")
            if row.get("role") not in ("music", "sfx"):
                self.error("cue_role", cue_id, "Cues are only music or sfx")
            refs = self.refs(row, cue_id)
            if row.get("audition_status") not in ("auditioned", "unverified"):
                self.error("audition_status", cue_id, "Cue must declare auditioned or unverified")
            elif row["audition_status"] == "auditioned" and (cue_id not in bound or not self.listening(refs, media_path=bound[cue_id][0].get("path"), source_span=_source_seconds(bound[cue_id][0]), at=bound[cue_id][0].get("at", 0))):
                self.error("false_listening_claim", cue_id, "Auditioned requires observed listening evidence bound to this media path; script, frame and transcript cannot substitute")
            elif row["audition_status"] == "unverified":
                self.warning("cue_not_auditioned", cue_id, "Cue mood/function has not received actual listening approval")
                self.unresolved("cue_not_auditioned", cue_id, "Selected cue requires a reusable bound listening observation", bound.get(cue_id, ({},))[0].get("at", 0))
            if row.get("role") == "music" and row.get("mood") not in self.policy["states"]:
                self.error("music_mood", cue_id, "Music cue needs a supported mood")
            if row.get("role") == "music" and cue_id in bound:
                self.music_identity(bound[cue_id][0].get("path"))

        transitions = self.rows(contract, "transitions")
        transition_map = {}
        for row in transitions:
            pair = (row.get("from_beat"), row.get("to_beat"))
            if any(not _text(x) for x in pair):
                self.error("transition_beats", "transitions", "Transition requires from_beat/to_beat IDs")
                continue
            if pair in transition_map:
                self.error("duplicate_transition", str(pair), "Only one boundary decision is allowed")
            transition_map[pair] = row
            if row.get("response") not in self.policy["responses"] or not _text(row.get("reason")):
                self.error("transition_response", str(pair), "Explicit supported response and reason required")
            self.refs(row, str(pair))
        expected_pairs = {(a.get("id"), b.get("id")) for a, b in zip(beats, beats[1:]) if _text(a.get("id")) and _text(b.get("id"))}
        for pair in transition_map.keys() - expected_pairs:
            self.error("nonadjacent_transition", str(pair), "Transition must refer to an adjacent beat boundary")
        grace = fps * self.policy["transition_grace_seconds"]
        incompatible_boundaries = []
        for left, right in zip(good_beats, good_beats[1:]):
            pair = (left.get("id"), right.get("id"))
            transition = transition_map.get(pair)
            if not transition:
                self.error("missing_transition", str(pair), "Every adjacent beat boundary needs a sound decision")
                continue
            boundary = right["start"]
            if transition.get("at") != boundary:
                declared_at = transition.get("at")
                if (transition.get("response") in ("stop", "enter", "replace")
                        and _integer(declared_at) and 0 <= declared_at < end):
                    self.error("transition_position_misaligned", str(pair),
                               "Declared transition frame " + str(declared_at) + " differs from beat boundary " +
                               str(boundary) + "; retain an editable alignment warning", at=boundary)
                else:
                    self.error("transition_position", str(pair), "Transition at must equal the right beat start/observed trigger")
            if self.incompatible(left.get("state"), right.get("state")):
                incompatible_boundaries.append(boundary)
                if (transition.get("response") == "continue" and
                        not self._continues_without_added_music(left, right, audios, fps)):
                    self.error("incompatible_continue", str(pair), "An incompatible emotion shift cannot continue the previous musical mood", at=boundary)
            self._transition_media(transition, left, right, cue_map, bound, fps)

        for beat in good_beats:
            ids = beat.get("music_cue_ids", [])
            if not isinstance(ids, list):
                ids = []
            actual = []
            for cue_id, (audio, span, index) in bound.items():
                cue = cue_map[cue_id]
                if cue.get("role") != "music" or span is None:
                    continue
                overlap_start, overlap_end = max(span[0], beat["start"]), min(span[1], beat["end"])
                if overlap_start >= overlap_end:
                    continue
                actual.append((overlap_start, overlap_end))
                if cue_id not in ids:
                    self.error("unlisted_music", beat.get("id", "beat"), "Actual overlapping music cue is not listed: " + cue_id, at=beat["start"])
                if self.incompatible(beat.get("state"), cue.get("mood")):
                    allowed_exit = (beat["start"] in incompatible_boundaries and span[0] < beat["start"] and
                                    span[1] <= beat["start"] + grace and audio.get("fade_out", 0) >= span[1] - beat["start"])
                    if not allowed_exit:
                        self.error("incompatible_music", cue_id, "Music mood conflicts with beat " + str(beat.get("id")) + "; a short verified outgoing fade is the only boundary grace", at=beat["start"])
            for cue_id in ids:
                entry = bound.get(cue_id)
                if cue_id not in cue_map or cue_map[cue_id].get("role") != "music" or not entry or not entry[1]:
                    self.error("false_beat_music_binding", str(beat.get("id")), "Listed music must actually overlap this beat: " + str(cue_id))
                elif not (entry[1][0] < beat["end"] and entry[1][1] > beat["start"]):
                    self.error("music_cue_outside_beat", str(beat.get("id")), "A valid music cue does not overlap the intended beat: " + str(cue_id), at=beat["start"])
            if beat.get("arrangement") == "score":
                cursor = beat["start"]
                for first, last in sorted(actual):
                    if first > cursor:
                        break
                    cursor = max(cursor, last)
                if cursor < beat["end"]:
                    self.error("score_gap", str(beat.get("id")), "Score arrangement must have actual music coverage for the whole beat", at=beat["start"])
            elif actual or ids:
                self.error("false_music_silence", str(beat.get("id")), "intentional_silence/source_only must contain no added music; use a separate transition beat for fades", at=beat["start"])

        events = self.rows(contract, "events")
        event_map = self.index(events, "id", "events")
        sfx_owners = {}
        for event_id, row in event_map.items():
            refs = self.refs(row, event_id)
            at = row.get("at")
            if not _integer(at) or not 0 <= at < end:
                self.error("event_position", event_id, "Event at must be inside the story")
                continue
            if not _text(row.get("kind")) or row.get("salience") not in ("major", "minor") or not _text(row.get("reason")):
                self.error("event_description", event_id, "Event kind, major/minor salience and decision reason are required")
            if type(row.get("mandatory_sfx")) is not bool:
                self.error("mandatory_sfx", event_id, "mandatory_sfx must explicitly be true or false")
            decision = row.get("decision")
            if decision not in self.policy["event_decisions"]:
                self.error("event_decision", event_id, "Every event needs add/source_sufficient/omit decision")
            if row.get("mandatory_sfx") and decision == "omit":
                self.error("mandatory_sfx_omitted", event_id, "User-required sound event cannot be omitted")
            ids = row.get("cue_ids")
            if not isinstance(ids, list) or any(not _text(x) for x in ids):
                self.error("event_cue_ids", event_id, "cue_ids must be an array of IDs")
                ids = []
            if decision == "add" and not ids:
                self.error("empty_added_event", event_id, "add must bind at least one actual sfx cue")
            if decision != "add" and ids:
                self.error("unexpected_event_cues", event_id, "Only add decisions may bind sfx cues")
            if decision == "source_sufficient":
                function = row.get("source_effect_function")
                originals = [a for a in audios if a.get("role") == "original" and _span(a, fps) and _span(a, fps)[0] <= at < _span(a, fps)[1]]
                if not _text(function) or not any(self.listening(refs, function, a.get("path"), _source_seconds(a), at) for a in originals):
                    self.error("source_sufficient_unheard", event_id, "Existing source effect must have observed listening evidence bound to the active source media and the same explicit function")
                if not originals:
                    self.error("source_effect_not_present", event_id, "source_sufficient requires original audio at the event")
            for cue_id in ids:
                if cue_id in sfx_owners:
                    self.error("reused_sfx_event", cue_id, "One sfx cue cannot claim multiple distinct event hits")
                sfx_owners[cue_id] = event_id
                cue, entry = cue_map.get(cue_id), bound.get(cue_id)
                if not cue or cue.get("role") != "sfx" or not entry or not entry[1]:
                    self.error("event_cue_missing", event_id, "Event must bind an actual sfx cue: " + str(cue_id))
                    continue
                audio = entry[0]
                hit = audio.get("source_hit_frame")
                if not _number(hit) or not audio["in"] <= hit < audio["out"]:
                    self.error("missing_sfx_hit", cue_id, "source_hit_frame must identify the principal hit inside the actual source trim")
                    continue
                mapped = audio["at"] + (hit - audio["in"]) * fps / audio["source_fps"]
                if not entry[1][0] <= mapped < entry[1][1]:
                    self.error("sfx_hit_outside_clip", cue_id, "The mapped principal hit is outside the actual timeline segment")
                if abs(mapped - at) > fps * self.policy["sfx_hit_tolerance_seconds"] + 1e-7:
                    self.error("sfx_hit_misaligned", cue_id,
                               "Principal hit at " + str(mapped) + " differs from event frame " + str(at) +
                               "; keep the editable effect with an alignment warning, not listening approval", at=at)
                hit_refs = self.refs(cue, cue_id, "hit_evidence_refs")
                if not self.listening(hit_refs, media_path=audio.get("path"), source_span=_source_seconds(audio), at=audio.get("at", 0), hit_seconds=Fraction(str(hit)) / Fraction(str(audio["source_fps"]))):
                    if row.get("mandatory_sfx"):
                        self.error("mandatory_hit_unverified", cue_id, "Mandatory event hit needs observed listening evidence")
                    else:
                        self.warning("sfx_hit_unverified", cue_id, "Principal hit is located but not supported by observed listening evidence")
                        self.unresolved("sfx_hit_unverified", cue_id, "Principal hit lacks a bound listening observation", audio.get("at", 0))
        for cue_id, row in cue_map.items():
            if row.get("role") == "sfx" and cue_id not in sfx_owners:
                self.error("orphan_sfx", cue_id, "Every sfx cue must bind a reviewed story event")

        reviews = self.rows(contract, "source_review")
        reviewed = set()
        linked_events = set()
        for row in reviews:
            index = row.get("video_index")
            if not _integer(index) or not 0 <= index < len(videos) or index in excluded:
                self.error("source_review_index", "source_review", "video_index must identify a used story video segment")
                continue
            if index in reviewed:
                self.error("duplicate_source_review", str(index), "One review per selected video segment is required")
            reviewed.add(index)
            refs = self.refs(row, "source_review[" + str(index) + "]")
            picture_review, audio_review = row.get("picture_review"), row.get("audio_review")
            if picture_review not in ("sampled", "continuous", "not_reviewed"):
                self.error("picture_review_status", str(index), "picture_review must be sampled, continuous or not_reviewed")
            elif picture_review == "not_reviewed":
                self.warning("source_picture_not_reviewed", str(index), "Source picture has not been reviewed; event_scan_complete does not prove viewing")
                self.unresolved("source_picture_not_reviewed", str(index), "Selected source picture remains unreviewed; reuse existing observations or review this source only", videos[index].get("at", 0))
            elif picture_review == "sampled":
                self.warning("source_picture_sampled_only", str(index), "Only sampled source pictures were reviewed; this does not prove continuous viewing or complete event detection")
            if audio_review not in ("listened", "transcript_only", "not_reviewed"):
                self.error("audio_review_status", str(index), "audio_review must be listened, transcript_only or not_reviewed")
            elif audio_review == "listened":
                if not self.listening(refs, media_path=videos[index].get("path"), source_span=_source_seconds(videos[index]), at=videos[index].get("at", 0)):
                    self.error("source_audio_listening_missing", str(index), "audio_review=listened requires observed listening evidence bound to this video path; a transcript or complete event scan cannot substitute")
            elif audio_review == "transcript_only":
                self.warning("source_audio_transcript_only", str(index), "Only a transcript was reviewed; source audio has not been heard and event_scan_complete is not listening evidence")
                self.unresolved("source_audio_not_reviewed", str(index), "Selected source audio has only transcript evidence", videos[index].get("at", 0))
            else:
                self.warning("source_audio_not_reviewed", str(index), "Source audio has not been heard; event_scan_complete does not prove listening")
                self.unresolved("source_audio_not_reviewed", str(index), "Selected source audio has not been heard", videos[index].get("at", 0))
            if not any(r.get("type") in ("frame", "listening") for r in refs):
                self.error("source_not_observed", str(index), "Source review requires picture or listening evidence, not script/transcript alone")
            if row.get("event_scan_complete") is not True or not _text(row.get("observation")):
                self.error("source_event_scan", str(index), "Declare a complete event scan with a concrete observation; program cannot discover omitted semantics")
            ids = row.get("event_ids")
            if not isinstance(ids, list) or any(not _text(x) for x in ids):
                self.error("source_review_events", str(index), "event_ids must be an array")
                ids = []
            if row.get("result") not in ("events_found", "none_found") or (row.get("result") == "events_found") != bool(ids):
                self.error("source_scan_result", str(index), "events_found needs event IDs; none_found needs an explicit empty list and observation")
            span = _span(videos[index], fps)
            for event_id in ids:
                event = event_map.get(event_id)
                if not event:
                    self.error("source_review_unknown_event", str(index), "Unknown event ID: " + str(event_id))
                elif span and _integer(event.get("at")) and not span[0] <= event["at"] < min(span[1], end):
                    self.error("source_review_event_range", str(index), "Reviewed event does not occur in this selected video segment")
                else:
                    linked_events.add(event_id)
        for index in set(range(len(videos))) - excluded - reviewed:
            self.error("missing_source_review", str(index), "Every selected story video needs an event review")
        for event_id in event_map.keys() - linked_events:
            self.error("unreviewed_event", event_id, "Each event must be linked to the source video review where it occurs")
        self._dialogue_mapping(contract, videos, audios, reviews, excluded, fps, end)
        self._mix_status(contract, audios, good_beats, reviews, videos, excluded, fps)

    def _dialogue_mapping(self, contract, videos, audios, reviews, excluded, fps, story_end):
        def mapped(video):
            span, source = _span(video, fps), _source_seconds(video)
            if not span or not source:
                return []
            intervals = []
            for audio in audios:
                a_span, a_source = _span(audio, fps), _source_seconds(audio)
                if not _audible_original(audio) or not a_span or not a_source or _path(audio.get("path")) != _path(video.get("path")):
                    continue
                delta = a_source[0] - Fraction(audio["at"], 1) / Fraction(str(fps)) - source[0] + Fraction(video["at"], 1) / Fraction(str(fps))
                if abs(delta) <= Fraction(self.policy.get("dialogue_source_tolerance_frames", 1), 1) / Fraction(str(fps)):
                    intervals.append((max(span[0], a_span[0]), min(span[1], a_span[1])))
            return [(a, b) for a, b in intervals if a < b]

        explicit = contract.get("dialogue_spans", [])
        if not isinstance(explicit, list):
            self.error("dialogue_spans", "dialogue_spans", "dialogue_spans must be an array")
            explicit = []
        approved, explicit_videos = [], set()
        for number, row in enumerate(explicit):
            where = "dialogue_spans[" + str(number) + "]"
            if not isinstance(row, dict):
                self.error("dialogue_span", where, "Dialogue span must be an object")
                continue
            start, end, mode = row.get("start_frames"), row.get("end_frames"), row.get("mode")
            if not (_integer(start) and _integer(end) and 0 <= start < end <= story_end) or mode not in ("sync", "voiceover", "replacement"):
                self.error("dialogue_span", where, "Declare an in-story interval and sync/voiceover/replacement mode")
                continue
            index = row.get("video_index")
            if mode == "sync" or index is not None:
                if not _integer(index) or not 0 <= index < len(videos) or index in excluded:
                    self.error("dialogue_video_index", where, "Dialogue video_index must identify a selected story video")
                    continue
            if mode == "sync":
                video_span = _span(videos[index], fps)
                if not video_span or video_span[1] > self.plan["duration"] or not video_span[0] <= start < end <= video_span[1]:
                    self.error("dialogue_video_interval", where, "Sync dialogue interval must lie inside its valid selected video segment")
                    continue
                if not _covered(start, end, mapped(videos[index])):
                    self.unresolved("dialogue_source_mapping", where, "Spoken video has missing or source-misaligned audio; keep unsynced and review this interval", start)
                    continue
            else:
                audio_index = row.get("audio_index")
                refs = self.refs(row, where)
                if not _text(row.get("reason")) or not _integer(audio_index) or not 0 <= audio_index < len(audios):
                    self.error("dialogue_alternative", where, "Voiceover/replacement requires its audio_index, reason and evidence")
                    continue
                audio = audios[audio_index]
                span = _span(audio, fps)
                if not span or span[1] > self.plan["duration"]:
                    self.error("dialogue_alternative_interval", where, "Alternative dialogue audio needs a valid in-timeline source interval")
                    continue
                if audio.get("role") != "original":
                    self.error("dialogue_alternative_role", where, "Alternative dialogue must use an original-dialogue audio segment")
                    continue
                if not _audible_original(audio) or not span[0] <= start < end <= span[1]:
                    self.unresolved("dialogue_alternative_missing", where, "Alternative dialogue is silent or does not cover the spoken interval; authorization is not proof of audible coverage", start)
                    continue
                if not any(r.get("review_status") == "observed" for r in refs):
                    self.unresolved("dialogue_alternative_unverified", where, "Alternative dialogue authorization/evidence remains unverified", start)
                self.listening(refs, media_path=audio.get("path"), source_span=_source_seconds(audio), at=start)
            approved.append((start, end))
            if _integer(index):
                explicit_videos.add(index)
        automatic = [interval for i, video in enumerate(videos) if i not in excluded and video.get("track", 1) == 1 for interval in mapped(video)]
        for index, subtitle in enumerate(self.plan.get("subtitles", [])):
            if isinstance(subtitle, dict) and _integer(subtitle.get("start")) and _integer(subtitle.get("end")):
                start, end = subtitle["start"], min(subtitle["end"], story_end)
                if start < end and not _covered(start, end, approved + automatic):
                    self.unresolved("dialogue_audio_coverage", "subtitles[" + str(index) + "]", "Dialogue subtitle interval has missing or source-misaligned audio; retain this unsynced quality finding for human review", start)
        review_map = {r.get("video_index"): r for r in reviews if _integer(r.get("video_index"))}
        for index, video in enumerate(videos):
            span = _span(video, fps)
            if index in excluded or not span or video.get("track", 1) != 1:
                continue
            review = review_map.get(index, {})
            status = review.get("dialogue_status", "unknown")
            if status not in ("present", "none", "unknown"):
                self.error("dialogue_status", str(index), "dialogue_status must be present/none/unknown")
            if status == "none":
                if not _text(review.get("dialogue_reason")):
                    self.unresolved("no_dialogue_evidence_missing", str(index), "A no-dialogue source needs its observed reason", span[0])
                continue
            if index in explicit_videos or _covered(span[0], min(span[1], story_end), mapped(video) + approved):
                continue
            if status == "present":
                self.unresolved("dialogue_source_mapping", str(index), "Dialogue-bearing video has missing/source-misaligned audio; specify exact dialogue_spans if only part contains speech", span[0])
            else:
                self.unresolved("dialogue_presence_unverified", str(index), "Uncovered source audio needs a dialogue/no-dialogue decision; existing evidence may be reused", span[0])

    def _mix_status(self, contract, audios, beats, reviews, videos, excluded, fps):
        for row in reviews:
            index = row.get("video_index")
            if not _integer(index) or index in excluded or not 0 <= index < len(videos):
                continue
            embedded = row.get("embedded_music", {})
            status = embedded.get("status") if isinstance(embedded, dict) else None
            if status not in ("absent", "compatible", "removed_verified"):
                self.unresolved("embedded_music_unverified", str(index), "Source embedded score is unknown or unresolved; preserve dialogue and review only this source interval", videos[index].get("at", 0))
            else:
                refs = [self.evidence[x] for x in embedded.get("evidence_refs", []) if isinstance(x, str) and x in self.evidence]
                source = videos[index]
                if status == "removed_verified":
                    audio_index = embedded.get("audio_index")
                    selected = audios[audio_index] if _integer(audio_index) and 0 <= audio_index < len(audios) else None
                    vspan = _span(source, fps)
                    aspan = _span(selected, fps)
                    raw_retained = any(_audible_original(a) and _path(a.get("path")) == _path(source.get("path")) and _span(a, fps) and vspan and _span(a, fps)[0] < vspan[1] and _span(a, fps)[1] > vspan[0] for a in audios)
                    if not selected or not _audible_original(selected) or not vspan or not aspan or not aspan[0] <= vspan[0] < vspan[1] <= aspan[1] or raw_retained:
                        self.unresolved("embedded_music_removal_not_bound", str(index), "Removed-score claim needs actual replacement audio coverage with mixed original removed", source.get("at", 0))
                        continue
                    source = selected
                if status == "compatible" and not _text(embedded.get("reason")):
                    self.unresolved("embedded_music_compatibility_unverified", str(index), "Retained embedded score needs the story compatibility reason", source.get("at", 0))
                if not self.listening(refs, media_path=source.get("path"), source_span=_source_seconds(source), at=source.get("at", 0)):
                    self.unresolved("embedded_music_unverified", str(index), "Embedded-score result lacks bound source listening evidence", videos[index].get("at", 0))
        measurements = contract.get("mix_measurements", [])
        if not isinstance(measurements, list):
            self.error("mix_measurements", "mix_measurements", "mix_measurements must be an array")
            measurements = []
        by_beat = {r.get("beat_id"): r for r in measurements if isinstance(r, dict) and _text(r.get("beat_id"))}
        explicit_normalization = self.plan.get('audio_normalization') is not None
        normalization = None
        if explicit_normalization:
            from audio_normalization import inspect_audio_normalization
            normalization = inspect_audio_normalization(self.plan, self.normalization_receipt)
            for issue in normalization['issues']:
                if issue['severity']=='error':
                    self.error(issue['code'], 'audio_normalization', issue['message'])
                else:
                    self.unresolved(issue['code'], 'audio_normalization', issue['message'], 0)
        for beat in beats:
            active = [(i, a) for i, a in enumerate(audios) if a.get("role") in ("original", "music", "sfx") and _span(a, fps) and _span(a, fps)[0] < beat["end"] and _span(a, fps)[1] > beat["start"]]
            if not any(a.get("role") in ("music", "sfx") for _, a in active):
                continue
            if explicit_normalization:
                self.unresolved('normalized_mix_peak_unverified', str(beat.get('id')),
                    'Native role normalization does not prove final summed mix peak; measure actual rendered mix separately', beat['start'])
                if not any(a.get('role')=='sfx' for _,a in active):
                    continue
            row = by_beat.get(beat.get("id"), {})
            required_roles = {a["role"] for _, a in active}
            bound = row.get("status") == "measured" and row.get("audio_binding") == self.mix_binding([i for i, _ in active])
            numeric = all(_number(row.get(k)) for k in ("dialogue_peak_db", "mix_peak_db"))
            metric = row.get("peak_metric") in ("sample_peak_dbfs", "true_peak_dbtp") and _text(row.get("channel_policy"))
            reference = row.get("dialogue_reference")
            reference_ok = isinstance(reference, dict) and _integer(reference.get("start_frames")) and _integer(reference.get("end_frames")) and 0 <= reference["start_frames"] < reference["end_frames"] <= self.plan["duration"] and _text(reference.get("evidence_id")) and reference["evidence_id"] in self.evidence and self.evidence[reference["evidence_id"]].get("review_status") == "observed" and reference.get("isolated_dialogue") is True
            if reference_ok:
                reference_audio = [a for a in audios if _audible_original(a) and _span(a, fps) and _span(a, fps)[0] < reference["end_frames"] and _span(a, fps)[1] > reference["start_frames"]]
                reference_ok = _covered(reference["start_frames"], reference["end_frames"], [_span(a, fps) for a in reference_audio])
                if reference_ok:
                    ref_evidence = [self.evidence[reference["evidence_id"]]]
                    reference_ok = all(self.listening(ref_evidence, media_path=a.get("path"), source_span=_selected_source_seconds(a, reference["start_frames"], reference["end_frames"], fps), at=reference["start_frames"]) for a in reference_audio)
            offsets = (("sfx", 5),) if explicit_normalization else (("music", 7), ("sfx", 5))
            differences_ok = all(_number(row.get(role + "_peak_db")) and abs(row["dialogue_peak_db"] - row[role + "_peak_db"] - offset) <= self.policy.get("relative_peak_tolerance_db", 0.1) for role, offset in offsets if role in required_roles) if numeric else False
            if not (row.get("status") == "measured" and row.get("stage") == "actual_local_mix" and row.get("role_peaks_are_summed") is True and bound and numeric and metric and reference_ok and differences_ok and row["mix_peak_db"] <= 0):
                self.unresolved("sfx_mix_measurement_unverified" if explicit_normalization else "mix_measurement_unverified", str(beat.get("id")),
                    "SFX 5dB offset still needs a bound isolated dialogue reference and measured SFX/mix" if explicit_normalization else "Actual local mix needs current bindings, isolated dialogue reference and summed role peaks at 7dB/5dB offsets; no automatic render is requested", beat["start"])

    def mix_binding(self, indices):
        """Deterministic binding permits unchanged measured beats to reuse evidence."""
        rows = []
        for index in indices:
            audio = self.plan["audio"][index]
            rows.append({"audio_index": index, "identity": self.music_identity(audio.get("path")),
                         **{key: audio.get(key) for key in ("role", "in", "out", "source_fps", "at", "duration", "gain_db", "fade_in", "fade_out", "properties", "track", "enabled", "mute")}})
        return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _transition_media(self, transition, left, right, cues, bound, fps):
        boundary = right["start"]
        before = {key for key, (a, span, i) in bound.items() if cues[key].get("role") == "music" and span and span[0] < boundary <= span[1]}
        after = {key for key, (a, span, i) in bound.items() if cues[key].get("role") == "music" and span and span[0] <= boundary < span[1]}
        response = transition.get("response")
        where = str((left.get("id"), right.get("id")))
        if response == "stop" and after:
            self.error("stop_not_executed", where, "stop requires no added music from the boundary; end the outgoing fade by this frame", at=boundary)
        if response == "enter" and (not after or before):
            self.error("enter_not_executed", where, "enter requires music to begin after a music-free boundary", at=boundary)
        if response == "replace":
            incoming = after - before
            if not before or not incoming:
                self.error("replace_not_executed", where, "replace requires an actual newly starting music cue at the boundary", at=boundary)
            if any(self.song_match(bound[k][0], bound[old][0])[0] for k in incoming for old in before):
                self.error("fake_music_replace", where, "Renaming/copying/splitting the same music bytes is not replacement; use develop with listened passage evidence", at=boundary)
        if response == "develop" and self.incompatible(left.get("state"), right.get("state")):
            incoming = after - before
            if not incoming:
                self.error("develop_not_executed", where, "Incompatible development requires a distinct compatible musical passage, not a gain change")
            for key in incoming:
                cue = cues[key]
                refs = [self.evidence[x] for x in cue.get("evidence_refs", []) if isinstance(x, str) and x in self.evidence]
                if cue.get("audition_status") != "auditioned" or not self.listening(refs, media_path=bound[key][0].get("path"), source_span=_source_seconds(bound[key][0]), at=bound[key][0].get("at", 0)) or self.incompatible(right.get("state"), cue.get("mood")):
                    self.error("develop_unverified", key, "Mood development requires observed listening of the incoming compatible passage")
                new = bound[key][0]
                for old_key in before:
                    old = bound[old_key][0]
                    same_song, new_span, old_span = self.song_match(new, old)
                    if same_song and (new_span is None or old_span is None):
                        self.unresolved("develop_source_alignment_unverified", key, "Reviewed same-song files need canonical offsets before claiming a new passage", boundary)
                    if same_song and new_span and old_span and max(new_span[0], old_span[0]) < min(new_span[1], old_span[1]):
                        self.error("fake_music_develop", key, "Replaying an overlapping source passage cannot prove a musical mood development")


def inspect_sound_story(plan, required=True, normalization_receipt=None):
    """Return an accumulated, JSON-safe structural report; never claims listening."""
    policy_bytes = POLICY_PATH.read_bytes()
    policy = json.loads(policy_bytes)
    report = {"schema_version": 1, "policy_revision": policy["revision"],
              "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(), "errors": [], "warnings": [], "pending": [],
              "limitations": policy["limitations"], "semantic_completeness_verified": False,
              "listening_approval": False}
    if not isinstance(plan, dict):
        report["errors"].append({"code": "invalid_plan", "where": "plan", "message": "Plan must be an object"})
    elif "sound_story" not in plan:
        if required:
            report["errors"].append({"code": "missing_sound_story", "where": "plan", "message": "New builds require a sound_story contract"})
        else:
            report.update(status="legacy_contract_absent", passed=True, required=False, completion_ready=False)
            return report
    elif not isinstance(plan["sound_story"], dict):
        report["errors"].append({"code": "invalid_contract", "where": "sound_story", "message": "Contract must be an object"})
    else:
        audit = _Audit(plan, policy, normalization_receipt)
        try:
            audit.run(plan["sound_story"])
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            audit.error("malformed_contract", "sound_story", "Malformed nested contract data: " + str(exc))
        report["errors"], report["warnings"] = audit.errors, audit.warnings
        report["pending"] = audit.pending
        report["music_identities"] = list(audit.music_identities.values())
        report["contract_sha256"] = hashlib.sha256(json.dumps(plan["sound_story"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    report.update(status="failed" if report["errors"] else "technical_pass_not_listening_approval", passed=not report["errors"], required=required,
                  completion_ready=not report["errors"] and not report["pending"])
    report["quality_pending"] = bool(report["errors"] or report["pending"])
    return report


def build_mix_bindings(plan):
    """Read-only hashes for measurement receipts; unchanged segments reuse them."""
    audit = _Audit(plan, json.loads(POLICY_PATH.read_bytes()))
    result = {}
    for beat in plan.get("sound_story", {}).get("beats", []):
        indices = [i for i, a in enumerate(plan.get("audio", [])) if a.get("role") in ("original", "music", "sfx") and _span(a, plan["fps"]) and _span(a, plan["fps"])[0] < beat["end"] and _span(a, plan["fps"])[1] > beat["start"]]
        result[beat["id"]] = audit.mix_binding(indices)
    return result


def validate_sound_story(plan, required=False, normalization_receipt=None):
    report = inspect_sound_story(plan, required=required, normalization_receipt=normalization_receipt)
    if report["errors"]:
        raise RuntimeError("Sound story validation failed: " + "; ".join(row["code"] + " at " + row["where"] + ": " + row["message"] for row in report["errors"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
        report = inspect_sound_story(plan, required=True)
    except (OSError, ValueError, TypeError) as exc:
        report = {"status": "failed", "passed": False, "errors": [{"code": "input_error", "where": "plan", "message": str(exc)}], "warnings": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "errors": len(report["errors"]), "warnings": len(report["warnings"]), "report": str(args.output)}, ensure_ascii=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
