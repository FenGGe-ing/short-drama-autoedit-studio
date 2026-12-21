"""Portable configuration, Resolve SDK discovery, and per-drama profile definitions."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
APP_ROOT = PACKAGE_DIR.parent  # .../app
PRESETS_DIR = APP_ROOT / "presets"
WEB_DIR = APP_ROOT / "web"

# In portable distribution: <BundleRoot>/app/... -> BundleRoot = APP_ROOT.parent
# In dev workspace: .../apps/resolve-shortdrama-kit/app/... -> BUNDLE_ROOT = APP_ROOT.parent
BUNDLE_ROOT = APP_ROOT.parent


def _resolve_dir(env_key: str, default: Path) -> Path:
    val = os.environ.get(env_key, "").strip()
    return Path(val).expanduser().resolve() if val else default


DATA_DIR = _resolve_dir("RESOLVE_KIT_DATA_DIR", BUNDLE_ROOT / "data")
MODELS_DIR = _resolve_dir("RESOLVE_KIT_MODELS_DIR", BUNDLE_ROOT / "models")
RUNTIME_DIR = _resolve_dir("RESOLVE_KIT_RUNTIME_DIR", BUNDLE_ROOT / "runtime")
CONFIG_PATH = _resolve_dir("RESOLVE_KIT_CONFIG", DATA_DIR / "config.json")
DEFAULT_PRESET_FILE = PRESETS_DIR / "default_subtitle_preset.json"
SUBTITLE_DRAFT_TEMPLATE = PRESETS_DIR / "subtitle_draft_template.drt"


@dataclass
class EndFrameDefaults:
    pre_roll_sec: float = 0.88  # 22 frames at 25fps
    freeze_duration_override: Optional[int] = None  # None -> auto (overlay_tl_frames - pre_roll)
    zoom_start: float = 1.0
    zoom_end: float = 1.1
    bgm_fade_mult: float = 1.5  # 55f * 1.5 = 83f at 25fps
    overlay_path: list[str] = field(default_factory=lambda: ["尾帧", "尾帧.mov"])
    target_bin: str = "尾帧制作"
    name_prefix: str = "尾帧_"
    conflict_policy: str = "refuse"
    bgm_tracks: list[int] = field(default_factory=list)


@dataclass
class SubtitleDefaults:
    max_visual_chars: int = 9
    min_frames: int = 13
    gap_snap_sec: float = 0.5
    preset_name: str = "国内统一字幕perset"
    target_bin: str = "字幕创建"
    name_prefix: str = "字幕_"
    commit_mode: str = "review"  # review | auto_clean | auto_all
    conflict_policy: str = "refuse"
    dialogue_tracks: list[int] = field(default_factory=list)
    vocal_separation: bool = False


@dataclass
class LLMSettings:
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_sec: float = 45.0


@dataclass
class ProfileConfig:
    name: str = "默认短剧模板"
    subtitle: SubtitleDefaults = field(default_factory=SubtitleDefaults)
    endframe: EndFrameDefaults = field(default_factory=EndFrameDefaults)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfileConfig":
        sub = SubtitleDefaults(**(data.get("subtitle") or {}))
        ef = EndFrameDefaults(**(data.get("endframe") or {}))
        return cls(name=data.get("name", "默认短剧模板"), subtitle=sub, endframe=ef)


@dataclass
class AppConfig:
    resolve_script_api: str = ""
    resolve_script_lib: str = ""
    ffmpeg_path: str = ""
    user_db_path: str = ""
    qwen_asr_model: str = ""
    qwen_aligner_model: str = ""
    vocal_sep_model: str = ""
    asr_device: str = "auto"
    model_idle_unload_sec: int = 900
    llm: LLMSettings = field(default_factory=LLMSettings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        llm = LLMSettings(**(data.get("llm") or {}))
        fields = {
            k: v
            for k, v in data.items()
            if k != "llm" and k in cls.__dataclass_fields__
        }
        return cls(llm=llm, **fields)


def load_app_config(path: Optional[Path] = None) -> AppConfig:
    cfg_file = path or CONFIG_PATH
    cfg = AppConfig()
    if cfg_file.is_file():
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                cfg = AppConfig.from_dict(raw)
        except (OSError, json.JSONDecodeError):
            pass
    for attr, name in {
        "resolve_script_api": "RESOLVE_KIT_RESOLVE_SCRIPT_API",
        "resolve_script_lib": "RESOLVE_KIT_RESOLVE_SCRIPT_LIB",
        "ffmpeg_path": "RESOLVE_KIT_FFMPEG",
        "user_db_path": "RESOLVE_KIT_USER_DB",
        "qwen_asr_model": "RESOLVE_KIT_ASR_MODEL",
        "qwen_aligner_model": "RESOLVE_KIT_ALIGNER_MODEL",
        "vocal_sep_model": "RESOLVE_KIT_VOCAL_SEP_MODEL",
        "asr_device": "RESOLVE_KIT_ASR_DEVICE",
    }.items():
        if value := os.environ.get(name, "").strip():
            setattr(cfg, attr, value)
    if not cfg.ffmpeg_path:
        name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        for candidate in (RUNTIME_DIR / name, RUNTIME_DIR / "bin" / name):
            if candidate.is_file():
                cfg.ffmpeg_path = str(candidate)
                break
    return cfg


def save_app_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    cfg_file = path or CONFIG_PATH
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cfg_file


def make_session_temp_dir(prefix: str = "rk_", base: Optional[Path] = None) -> Path:
    base = (base or DATA_DIR / "tmp").resolve()
    base.mkdir(parents=True, exist_ok=True)
    path = base / (prefix + uuid.uuid4().hex[:12])
    # Resolve exports from its own process. Inherit the folder ACL so it can save and load DRTs.
    path.mkdir()
    return path


@contextmanager
def resolve_workdir(prefix: str = "rk_", base: Optional[Path] = None):
    path = make_session_temp_dir(prefix, base)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def load_fallback_subtitle_preset() -> dict[str, Any]:
    if not DEFAULT_PRESET_FILE.is_file():
        return {}
    try:
        return json.loads(DEFAULT_PRESET_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _find_running_resolve_exe_dir() -> Optional[Path]:
    """Inspect running Windows processes to locate Resolve.exe without hardcoding paths."""
    if os.name != "nt":
        return None
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.wintypes.DWORD),
            ("cntUsage", ctypes.wintypes.DWORD),
            ("th32ProcessID", ctypes.wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
            ("th32ModuleID", ctypes.wintypes.DWORD),
            ("cntThreads", ctypes.wintypes.DWORD),
            ("th32ParentProcessID", ctypes.wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == ctypes.wintypes.HANDLE(-1).value:
        return None
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == "resolve.exe":
                proc = kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, entry.th32ProcessID
                )
                if proc:
                    try:
                        buf = ctypes.create_unicode_buffer(1024)
                        size = ctypes.wintypes.DWORD(1024)
                        if kernel32.QueryFullProcessImageNameW(
                            proc, 0, buf, ctypes.byref(size)
                        ):
                            p = Path(buf.value)
                            if p.is_file():
                                return p.parent
                    finally:
                        kernel32.CloseHandle(proc)
            ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snap)
    return None


def _find_resolve_dir_from_registry() -> Optional[Path]:
    if os.name != "nt":
        return None
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for sub in (
                r"SOFTWARE\Blackmagic Design\DaVinci Resolve",
                r"SOFTWARE\WOW6432Node\Blackmagic Design\DaVinci Resolve",
            ):
                try:
                    with winreg.OpenKey(hive, sub) as k:
                        for val_name in ("InstallLocation", "Path", "InstallDir"):
                            try:
                                v, _ = winreg.QueryValueEx(k, val_name)
                                if v and (Path(v) / "fusionscript.dll").is_file():
                                    return Path(v)
                            except OSError:
                                pass
                except OSError:
                    pass
    except Exception:
        pass
    return None


def discover_resolve_sdk(cfg: Optional[AppConfig] = None) -> dict[str, Optional[Path]]:
    """Locate DaVinci Resolve Scripting API Modules and fusionscript library portably."""
    cfg = cfg or load_app_config()

    api_candidates: list[Path] = []
    for raw in (
        os.environ.get("RESOLVE_SCRIPT_API", ""),
        cfg.resolve_script_api,
    ):
        if raw.strip():
            api_candidates.append(Path(raw.strip()))
    if os.name == "nt":
        prog_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        api_candidates.append(
            Path(prog_data)
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Developer"
            / "Scripting"
        )
    elif os.name == "posix":
        api_candidates.extend(
            [
                Path(
                    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
                ),
                Path("/opt/resolve/Developer/Scripting"),
            ]
        )

    api_dir: Optional[Path] = None
    for cand in api_candidates:
        if (cand / "Modules" / "DaVinciResolveScript.py").is_file():
            api_dir = cand
            break

    lib_candidates: list[Path] = []
    for raw in (
        os.environ.get("RESOLVE_SCRIPT_LIB", ""),
        cfg.resolve_script_lib,
    ):
        if raw.strip():
            lib_candidates.append(Path(raw.strip()))

    if os.name == "nt":
        proc_dir = _find_running_resolve_exe_dir()
        if proc_dir:
            lib_candidates.append(proc_dir / "fusionscript.dll")
        reg_dir = _find_resolve_dir_from_registry()
        if reg_dir:
            lib_candidates.append(reg_dir / "fusionscript.dll")
        for pf in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ):
            lib_candidates.append(
                Path(pf) / "Blackmagic Design" / "DaVinci Resolve" / "fusionscript.dll"
            )
    elif os.name == "posix":
        lib_candidates.extend(
            [
                Path(
                    "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
                ),
                Path("/opt/resolve/libs/Fusion/fusionscript.so"),
            ]
        )

    lib_path: Optional[Path] = None
    for cand in lib_candidates:
        if cand.is_file():
            lib_path = cand
            break

    return {"api_dir": api_dir, "lib_path": lib_path}
