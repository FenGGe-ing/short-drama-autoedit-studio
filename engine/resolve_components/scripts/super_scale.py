"""Conservative 480p classification and ordinary native Resolve clip Super Scale.

No Resolve connection or mutations occur on import. Call the apply helper only
after the executor's normal native preflight. This uses MediaPoolItem properties,
never timeline Inspector zoom. The installed Resolve 21 scripting README's
"Clip properties with enumerated values" section documents the two-argument
SetClipProperty('Super Scale', 2) form as ordinary 2x. The four-argument form
selects 2x Enhanced and is deliberately not used here.

496x864 is an exact project-observed 480p-tier size (EP33 source inventory).
It is not evidence for a general <= 540p or <= 720p rule. Other nonstandard
dimensions require an explicit tier override with provenance.
"""
from __future__ import annotations

import math
import re


POLICY_VERSION = "480p-native-2x-v1"
PROJECT_480P_DIMENSIONS = frozenset({(496, 864)})  # Sorted short, long sides.
PROPERTY_KEYS = ("Super Scale", "SuperScale Sharpness", "SuperScale Noise Reduction")


class SuperScaleError(RuntimeError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


def parse_resolution(value):
    """Return dimensions for an unambiguous native Resolution string, else None."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*([1-9][0-9]*)\s*[xX\u00d7]\s*([1-9][0-9]*)\s*", value)
    return tuple(map(int, match.groups())) if match else None


def classify_480p(width, height, *, tier_override=None, override_reason=None):
    """Classify source dimensions without resizing or claiming all SD is 480p.

    Automatic: short side exactly 480 and long side 480..960, or the exact
    project-observed 496x864 pair, in either orientation. Explicit 480p override
    requires a reason and dimensions below 720 (short) / 1280 (long), so HD is
    never silently treated as 480p. 'not_480p' explicitly excludes a source.
    Invalid/unknown dimensions are reported as ineligible without mutation.
    """
    report = {"policy_version": POLICY_VERSION, "width": width, "height": height,
              "eligible": False, "status": "unknown", "source": "dimensions",
              "tier_override": tier_override, "override_reason": override_reason}
    if tier_override not in (None, "480p", "not_480p"):
        raise SuperScaleError("tier_override must be '480p', 'not_480p', or None", report)
    if tier_override is not None and (not isinstance(override_reason, str) or not override_reason.strip()):
        raise SuperScaleError("An explicit tier override requires a provenance reason", report)
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        report["reason"] = "Unknown or invalid source dimensions; do not apply Super Scale"
        return report
    short, long = sorted((width, height))
    report.update(short_side=short, long_side=long)
    if short >= 720 or long >= 1280:
        report.update(status="not_480p", reason="At or above the HD safety boundary")
        if tier_override == "480p":
            raise SuperScaleError("480p override cannot classify HD dimensions as 480p", report)
        return report
    if tier_override == "not_480p":
        report.update(status="not_480p", source="explicit_override", reason=override_reason.strip())
    elif tier_override == "480p":
        report.update(eligible=True, status="480p", source="explicit_override", reason=override_reason.strip())
    elif short == 480 and 480 <= long <= 960:
        report.update(eligible=True, status="480p", reason="Exact 480-pixel short side within 1:1 to 2:1 aspect range")
    elif (short, long) in PROJECT_480P_DIMENSIONS:
        report.update(eligible=True, status="480p", source="project_observed_size",
                      reason="Exact 496x864 project-observed 480p-tier size, orientation independent")
    else:
        report["reason"] = "Unrecognized non-HD dimensions; explicit tier evidence is required"
    return report


def _read_clip_properties(media_pool_item):
    """Prefer the current native snapshot API, with legacy keyed compatibility.

    Resolve's current scripting README deprecates the keyed getter. Reading a
    single snapshot also keeps the resolution and scaling evidence together and
    avoids one native call per property. Some older bridges only implement the
    keyed form; those remain supported without guessing a missing property.
    """
    try:
        properties = media_pool_item.GetClipProperty()
    except TypeError:
        properties = None
    if isinstance(properties, dict):
        return properties
    result = {}
    for key in ("Resolution", *PROPERTY_KEYS):
        value = media_pool_item.GetClipProperty(key)
        # A bridge returning the whole snapshot despite a key is not a string
        # resolution or a verified multiplier. Index its actual property.
        result[key] = value.get(key) if isinstance(value, dict) else value
    return result


def read_super_scale_state(media_pool_item):
    """Preserve raw readbacks, including tuning values whose UI labels may vary."""
    properties = _read_clip_properties(media_pool_item)
    return {key: properties.get(key) for key in PROPERTY_KEYS}


def _multiplier(value):
    if type(value) is int and 1 <= value <= 4:
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-4]", value.strip()):
        return int(value.strip())
    return None


def _same_tuning(first, second):
    if first is None or second is None or first == "" or second == "":
        return None
    if isinstance(first, bool) or isinstance(second, bool):
        return False
    try:
        a, b = float(first), float(second)
    except (ValueError, TypeError):
        return first == second
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9


def validate_super_scale_readback(after, *, before=None, expected_multiplier=2):
    """Validate a native snapshot. Does not certify rendered quality or UI labels."""
    if type(expected_multiplier) is not int or expected_multiplier not in (1, 2, 3, 4):
        raise SuperScaleError("Expected multiplier must be an integer 1..4")
    if not isinstance(after, dict):
        raise SuperScaleError("Native Super Scale readback must be a property object")
    report = {"expected_multiplier": expected_multiplier, "after": dict(after),
              "multiplier_verified": _multiplier(after.get("Super Scale")) == expected_multiplier,
              "tuning_unchanged": None, "tuning_ui_labels_verified": False}
    if before is not None:
        if not isinstance(before, dict):
            raise SuperScaleError("Before snapshot must be a property object", report)
        checks = {key: _same_tuning(before.get(key), after.get(key)) for key in PROPERTY_KEYS[1:]}
        report.update(before=dict(before), tuning_checks=checks)
        report["tuning_unchanged"] = all(checks.values()) if all(value is not None for value in checks.values()) else None
        if any(value is False for value in checks.values()):
            raise SuperScaleError("Super Scale tuning changed unexpectedly", report)
    if not report["multiplier_verified"]:
        raise SuperScaleError("Native Super Scale multiplier readback differs from request", report)
    return report


def _classification_report(properties, *, width=None, height=None,
                           tier_override=None, override_reason=None):
    resolution_raw = properties.get("Resolution")
    native_dimensions = parse_resolution(resolution_raw)
    if width is None and height is None:
        width, height = native_dimensions if native_dimensions else (None, None)
    elif native_dimensions is not None and (width, height) != native_dimensions:
        raise SuperScaleError("Supplied dimensions differ from the native media item",
                              {"supplied": [width, height], "native_resolution": resolution_raw})
    classification = classify_480p(width, height, tier_override=tier_override, override_reason=override_reason)
    return {"classification": classification, "native_resolution": resolution_raw,
              "operation": "MediaPoolItem.SetClipProperty('Super Scale', 2)",
              "modified": False, "verified": None, "before": None, "after": None,
              "set_return": None, "requires_review": classification["status"] == "unknown"}


def verify_default_480p_super_scale(media_pool_item, *, width=None, height=None,
                                   tier_override=None, override_reason=None):
    """Read-only check of the actual native media item, including after reopen.

    A previously successful write is never used as proof of persisted state.
    Unknown dimensions remain explicitly unverified and require review; known
    non-480p clips are excluded without changing their existing settings.
    """
    properties = _read_clip_properties(media_pool_item)
    report = _classification_report(properties, width=width, height=height,
                                    tier_override=tier_override, override_reason=override_reason)
    report["operation"] = "MediaPoolItem.GetClipProperty()"
    if not report["classification"]["eligible"]:
        report["status"] = "skipped"
        return report
    report["after"] = {key: properties.get(key) for key in PROPERTY_KEYS}
    try:
        report["validation"] = validate_super_scale_readback(report["after"])
    except SuperScaleError as exc:
        report.update(verified=False, validation=exc.report, status="readback_failed", requires_review=True)
        raise SuperScaleError(str(exc), report) from exc
    report.update(status="verified_2x", verified=True)
    return report


def apply_default_480p_super_scale(media_pool_item, *, width=None, height=None,
                                  tier_override=None, override_reason=None, multiplier=2):
    """Apply an ordinary multiplier (1 disables, default 2) to eligible sources.

    Unrecognized dimensions produce a skipped, requires-review report. An API
    refusal, stale resolution, incorrect multiplier, or changed known tuning
    raises with evidence. Neither source dimensions nor tuning are written.
    The executor must save/reopen and call verify_default_480p_super_scale.
    """
    if type(multiplier) is not int or multiplier not in (1, 2, 3, 4):
        raise SuperScaleError("Super Scale must be an integer 1..4")
    properties = _read_clip_properties(media_pool_item)
    report = _classification_report(properties, width=width, height=height,
                                    tier_override=tier_override, override_reason=override_reason)
    report["operation"] = f"MediaPoolItem.SetClipProperty('Super Scale', {multiplier})"
    before = {key: properties.get(key) for key in PROPERTY_KEYS}
    report["before"] = before
    if not report["classification"]["eligible"]:
        report["status"] = "skipped"
        report["after"] = before
        return report
    if _multiplier(before.get("Super Scale")) == multiplier:
        report.update(status=f"already_{multiplier}x", after=before)
    else:
        result = media_pool_item.SetClipProperty("Super Scale", multiplier)
        report.update(set_return=result, modified=result is True, after=read_super_scale_state(media_pool_item))
        if result is not True:
            report["status"] = "api_refused"
            raise SuperScaleError("Native SetClipProperty did not return True", report)
        report["status"] = "applied"
    try:
        report["validation"] = validate_super_scale_readback(report["after"], before=before,
                                                            expected_multiplier=multiplier)
    except SuperScaleError as exc:
        report.update(verified=False, validation=exc.report, status="readback_failed")
        raise SuperScaleError(str(exc), report) from exc
    report["verified"] = True
    return report
