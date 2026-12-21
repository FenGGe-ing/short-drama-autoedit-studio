"""Verified offline subtitle/tail defaults and conservative Windows font setup.

Native subtitle text and the approved DRT remain unchanged. Font registration is
user-scoped, never replaces a different file/registration, and is not evidence
that Resolve rendered the requested family. The existing native style/render
checks still own that conclusion. This module never connects to Resolve.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys


MANIFEST_PATH = "assets/bundled/manifest.json"
# Pinned with the packaged asset inventory, not learned from mutable task input.
MANIFEST_SHA256 = "bad9912c1468cd6ef62c8f42488649c2e19f165e5e54067cdc34ea2a34ae72f7"
_FONT_REGISTRY_KEY = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"


class BundledResourcesError(RuntimeError):
    """An offline resource or safe exact-font preparation could not be verified."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise BundledResourcesError("Unsafe bundled resource path: " + repr(relative))
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(p in ("", ".", "..") for p in relative.split("/")):
        raise BundledResourcesError("Unsafe bundled resource path: " + repr(relative))
    resolved = (root / Path(*parts.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise BundledResourcesError("Bundled resource escapes plugin root: " + relative)
    return resolved


def _manifest(root=None):
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    path = _safe_path(root, MANIFEST_PATH)
    try:
        if not path.is_file() or _sha256(path) != MANIFEST_SHA256:
            raise BundledResourcesError("Bundled resource manifest is missing or changed: " + str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BundledResourcesError("Cannot read bundled resource manifest: " + str(path)) from exc
    if data.get("schema_version") != 1 or set(data.get("profiles", {})) != {"domestic", "overseas"}:
        raise BundledResourcesError("Unsupported bundled resource manifest schema")
    return root, data


def _profile(manifest, profile):
    if profile not in ("domestic", "overseas"):
        raise BundledResourcesError("Bundled subtitle profile must be domestic or overseas")
    return manifest["profiles"][profile]


def _verify_files(root, manifest, names):
    verified = {}
    for relative in dict.fromkeys(names):
        spec = manifest.get("files", {}).get(relative)
        if not isinstance(spec, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(spec.get("sha256", ""))):
            raise BundledResourcesError("Bundled resource is not declared: " + relative)
        path = _safe_path(root, relative)
        try:
            if not path.is_file() or path.stat().st_size != spec["size_bytes"] or _sha256(path) != spec["sha256"]:
                raise BundledResourcesError("Bundled resource is missing or changed: " + str(path))
        except OSError as exc:
            raise BundledResourcesError("Cannot read bundled resource: " + str(path)) from exc
        verified[relative] = spec["sha256"]
    return verified


def resolve_defaults(profile, root=None):
    """Read/hash the selected package defaults; no font or Resolve mutations.

    ``root`` is the relocated plugin root, not an asset subdirectory. ``files``
    maps root-relative paths to verified SHA256 values for durable task binding.
    """
    root, manifest = _manifest(root)
    selected = _profile(manifest, profile)
    font = manifest["fonts"][selected["font_id"]]
    tail = manifest["tail"]
    names = [font["path"], selected["timeline_template"], selected["subtitle_preset"],
             tail["path"], tail["provenance"], *manifest["licenses"]]
    files = _verify_files(root, manifest, names)
    files[MANIFEST_PATH] = MANIFEST_SHA256
    return {
        "status": "verified", "profile": profile, "resource_root": str(root),
        "font_id": selected["font_id"], "font_family": font["family"],
        "font_registration_name": font["registration_name"],
        "font_path": str(_safe_path(root, font["path"])), "font_sha256": files[font["path"]],
        "timeline_template": str(_safe_path(root, selected["timeline_template"])),
        "template_sha256": files[selected["timeline_template"]],
        "subtitle_preset": str(_safe_path(root, selected["subtitle_preset"])),
        "preset_sha256": files[selected["subtitle_preset"]],
        "tail_template": str(_safe_path(root, tail["path"])), "tail_sha256": files[tail["path"]],
        "tail_provenance": str(_safe_path(root, tail["provenance"])),
        "license_paths": [str(_safe_path(root, name)) for name in manifest["licenses"]],
        "files": files,
    }


class _WindowsFontBackend:
    """Small OS adapter; tests replace this, never the real user font state."""

    def __init__(self):
        if sys.platform != "win32":
            raise BundledResourcesError("Automatic bundled font setup currently supports Windows only")
        import winreg
        self.winreg = winreg
        local = os.environ.get("LOCALAPPDATA")
        windows = os.environ.get("WINDIR")
        if not local or not windows:
            raise BundledResourcesError("Windows user/font directories are unavailable")
        self.user_fonts = Path(local).resolve() / "Microsoft" / "Windows" / "Fonts"
        self.system_fonts = Path(windows).resolve() / "Fonts"

    def entries(self):
        result = []
        reg = self.winreg
        for scope, hive, directory in (("user", reg.HKEY_CURRENT_USER, self.user_fonts),
                                       ("machine", reg.HKEY_LOCAL_MACHINE, self.system_fonts)):
            try:
                key = reg.OpenKey(hive, _FONT_REGISTRY_KEY, 0, reg.KEY_READ)
            except FileNotFoundError:
                continue
            with key:
                for index in range(reg.QueryInfoKey(key)[1]):
                    name, value, kind = reg.EnumValue(key, index)
                    if kind not in (reg.REG_SZ, reg.REG_EXPAND_SZ) or not isinstance(value, str):
                        continue
                    path = Path(os.path.expandvars(value))
                    if not path.is_absolute():
                        path = directory / path
                    result.append({"scope": scope, "name": name, "path": path.resolve()})
        return result

    def register(self, name, path):
        # Recheck immediately before writing; never replace an existing value.
        reg = self.winreg
        with reg.CreateKeyEx(reg.HKEY_CURRENT_USER, _FONT_REGISTRY_KEY, 0,
                             reg.KEY_QUERY_VALUE | reg.KEY_SET_VALUE) as key:
            try:
                value, kind = reg.QueryValueEx(key, name)
            except FileNotFoundError:
                value = None
            if value is not None:
                if not isinstance(value, str):
                    raise BundledResourcesError("Existing user font registration conflicts: " + name)
                registered = Path(os.path.expandvars(value))
                if not registered.is_absolute():
                    registered = self.user_fonts / registered
                if registered.resolve() != path.resolve():
                    raise BundledResourcesError("Existing user font registration conflicts: " + name)
                return False
            reg.SetValueEx(key, name, 0, reg.REG_SZ, str(path))
            return True

    def load(self, path):
        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        add = gdi.AddFontResourceExW
        add.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_void_p)
        add.restype = ctypes.c_int
        # 0 means public session availability. FR_PRIVATE would expose the font
        # only to this Python process, which cannot make it available to Resolve.
        return int(add(str(path), 0, None))

    def unload(self, path):
        remove = ctypes.WinDLL("gdi32", use_last_error=True).RemoveFontResourceExW
        remove.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_void_p)
        remove.restype = ctypes.c_int
        return bool(remove(str(path), 0, None))

    def notify(self):
        send = ctypes.WinDLL("user32", use_last_error=True).SendMessageTimeoutW
        send.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t,
                         ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t))
        send.restype = ctypes.c_void_p
        result = ctypes.c_size_t(0)
        return bool(send(0xffff, 0x001D, 0, 0, 2, 1000, ctypes.byref(result)))


def _family_key(value):
    return re.sub(r"\s*\((?:TrueType|OpenType)\)\s*$", "", value, flags=re.I).casefold()


def _font_plan(root, manifest, font_id, backend, entries):
    font = manifest["fonts"][font_id]
    source = _safe_path(root, font["path"])
    expected = manifest["files"][font["path"]]["sha256"]
    families = {_family_key(name) for name in font["registration_aliases"]}
    related = [entry for entry in entries if _family_key(entry["name"]) in families
               or entry["path"].name.casefold() == source.name.casefold()]
    exact = []
    for entry in related:
        candidate = entry["path"]
        if candidate.is_file() and _sha256(candidate) == expected:
            exact.append(entry)
        else:
            raise BundledResourcesError("Different or missing registered font for " + font_id + ": "
                                        + entry["scope"] + "/" + entry["name"] + " -> " + str(candidate))
    if exact:
        return {"id": font_id, "status": "exact_font_present", "path": exact[0]["path"],
                "sha256": expected, "registry_verified": True, "installed_by_this_run": False,
                "session_font_loaded": None, "registration_scope": exact[0]["scope"]}
    destination = backend.user_fonts / source.name
    if destination.exists() and (not destination.is_file() or _sha256(destination) != expected):
        raise BundledResourcesError("User font file conflicts; existing file is preserved: " + str(destination))
    return {"id": font_id, "status": "per_user_registered" if destination.exists() else "per_user_installed",
            "path": destination, "source": source, "sha256": expected,
            "registration_name": font["registration_name"], "registration_scope": "user"}


def ensure_fonts(profile=None, root=None, *, _backend=None):
    """Prepare exact fonts without prompts, HKLM writes, or replacing conflicts.

    ``profile=None`` prepares both defaults. Every selected source/license and
    every conflict is checked before any changes. ``ready`` means verified font
    files/registration, not proof of the application's font cache or appearance.
    """
    root, manifest = _manifest(root)
    profiles = (profile,) if profile is not None else ("domestic", "overseas")
    font_ids = list(dict.fromkeys(_profile(manifest, name)["font_id"] for name in profiles))
    _verify_files(root, manifest, [manifest["fonts"][font_id]["path"] for font_id in font_ids]
                  + manifest["licenses"])
    backend = _backend if _backend is not None else _WindowsFontBackend()
    try:
        entries = backend.entries()
        plans = [_font_plan(root, manifest, font_id, backend, entries) for font_id in font_ids]
        receipts = []
        changed = False
        for plan in plans:
            if plan["status"] == "exact_font_present":
                receipts.append(plan)
                continue
            destination = plan["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            copied = False
            if not destination.exists():
                # Exclusive creation avoids overwriting a concurrent installer.
                try:
                    with destination.open("xb") as target, plan["source"].open("rb") as source:
                        shutil.copyfileobj(source, target, 1024 * 1024)
                    copied = True
                except FileExistsError:
                    pass
            if not destination.is_file() or _sha256(destination) != plan["sha256"]:
                raise BundledResourcesError("User font changed during preparation: " + str(destination))
            if backend.load(destination) < 1:
                raise BundledResourcesError("Windows could not load the exact bundled font: " + str(destination))
            try:
                backend.register(plan["registration_name"], destination)
            except Exception:
                backend.unload(destination)
                raise
            registered = any(entry["scope"] == "user" and entry["name"] == plan["registration_name"]
                             and entry["path"].resolve() == destination.resolve() for entry in backend.entries())
            if not registered:
                raise BundledResourcesError("User font registration readback failed: " + str(destination))
            receipts.append({key: value for key, value in plan.items() if key not in ("source", "registration_name")}
                            | {"registry_verified": True, "installed_by_this_run": copied,
                               "session_font_loaded": True})
            changed = True
        notified = backend.notify() if changed else None
    except BundledResourcesError:
        raise
    except OSError as exc:
        raise BundledResourcesError("Automatic user font preparation failed: " + str(exc)) from exc
    for receipt in receipts:
        receipt["path"] = str(receipt["path"])
    return {"status": "ready", "profile": profile if profile is not None else "all", "fonts": receipts,
            "font_change_notified": notified, "resolve_runtime_recognition_verified": False}
