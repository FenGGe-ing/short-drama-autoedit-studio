"""Apply and verify the native Screen composite mode on a tail video item.

The Resolve scripting API exposes resolve.COMPOSITE_SCREEN. Its numeric value
belongs to the running Resolve version, so this module never infers it from an
old edit plan or hard-codes a mode number. A failed native operation produces
an explicit review status instead of an unverified success claim.
"""

from __future__ import annotations

import math


SCREEN_SYMBOL = "resolve.COMPOSITE_SCREEN"


def _screen_constant(resolve):
    try:
        value = getattr(resolve, "COMPOSITE_SCREEN", None)
    except Exception:
        value = None
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return value


def inspect_tail_screen(resolve, item):
    """Read a timeline item's CompositeMode and compare it with Resolve's Screen."""
    expected = _screen_constant(resolve)
    report = {
        "status": "needs_review",
        "expected_symbol": SCREEN_SYMBOL,
        "expected_value": expected,
        "observed_value": None,
        "reason": None,
    }
    if expected is None:
        report["reason"] = "Resolve did not expose a numeric COMPOSITE_SCREEN constant"
        return report
    try:
        properties = item.GetProperties()
    except Exception as exc:
        report["reason"] = "Timeline item properties could not be read: " + str(exc)
        return report
    if not isinstance(properties, dict):
        report["reason"] = "Timeline item properties were not a dictionary"
        return report
    actual = properties.get("CompositeMode")
    report["observed_value"] = actual
    if type(actual) not in (int, float) or not math.isfinite(actual):
        report["reason"] = "CompositeMode was absent or nonnumeric"
    elif actual != expected:
        report["reason"] = "CompositeMode readback did not match COMPOSITE_SCREEN"
    else:
        report["status"] = "verified_screen"
    return report


def apply_tail_screen(resolve, item):
    """Set native Screen and immediately read it back; never guess its value."""
    expected = _screen_constant(resolve)
    if expected is None:
        report = inspect_tail_screen(resolve, item)
        report["set_return"] = None
        return report
    try:
        set_return = item.SetProperties({"CompositeMode": expected})
    except Exception as exc:
        report = inspect_tail_screen(resolve, item)
        report["status"] = "needs_review"
        report["set_return"] = False
        report["reason"] = "Setting COMPOSITE_SCREEN failed: " + str(exc)
        return report
    report = inspect_tail_screen(resolve, item)
    report["set_return"] = bool(set_return)
    if set_return is not True:
        report["status"] = "needs_review"
        report["reason"] = "SetProperties did not confirm COMPOSITE_SCREEN"
    return report
