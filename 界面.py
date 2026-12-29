from __future__ import annotations

import codecs
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from uuid import uuid4


APP_VERSION = "v0.4.1-rc.20"
APP_TITLE = "自动剪辑工作台"
APP_USER_MODEL_ID = "AutoEdit.Studio.Desktop"

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
from engine import model_api
from engine.bundled_readiness import bundled_error, checked_bundled_profile
from engine.native.state import write as write_json
from engine.task_recovery import own_worker, resume_flag
from engine.virtual_library_dialogs import VirtualLibraryBridge

UI_DIST = APP_DIR / "ui_dist"
SETTINGS_PATH = APP_DIR / "界面设置.json"
JOB_SCRIPT = APP_DIR / "edit_job.py"
RUNTIME_PATH = Path("autoedit/asr/python/python.exe")
GUI_RUNTIME_PATH = Path("runtime/python/pythonw.exe")
BUNDLED_MODEL_PROFILE = Path("autoedit/qwen4/profile.json")
WORK_DIR = "工作记录"
LOG_NAME = "运行日志.txt"
SNAPSHOT_PATH = Path(WORK_DIR) / "本次设置.json"

DEFAULT_THEME = "dark"
THEME_BACKGROUNDS = {"dark": "#111216", "light": "#f4f3ef"}
WINDOW_SHADOW_PAD = 0
WINDOW_CORNER_RADIUS = 24
SHADOW_HALO_PAD = 32
MIN_WINDOW_SIZE = (960, 640)
DEFAULT_WINDOW_SIZE = (1180, 760)

DEFAULT_VALUES = {
    "installation": "",
    "resolve_home": "",
    "title": "",
    "script": "",
    "media_root": "",
    "episode_selection": "",
    "output_root": "",
    "subtitle_template": "",
    "tail_template": "",
    "music_file": "",
    "sfx_file": "",
    "analysis_mode": "balanced",
    "model_profile_file": "",
    "picture_fixes_file": "",
    "plan_only": False,
}

STATE_LABELS = {
    "idle": "等待开始",
    "starting": "正在启动",
    "running": "运行中",
    "completed": "已完成",
    "partial": "部分完成",
    "failed": "失败",
    "cancelled": "已停止",
    "queued": "等待处理",
    "ready": "计划已生成",
    "skipped": "已跳过",
}
FINAL_STATES = ("completed", "partial", "failed", "cancelled")
RECOVERY_LABELS = {"--resume": "续跑任务", "--resume-native": "写入达芬奇"}

PATH_TYPES = {
    "installation": ("本地组件目录", "dir"),
    "resolve_home": ("Resolve 安装目录", "dir"),
    "script": ("剧本", "file"),
    "media_root": ("分集素材目录", "dir"),
    "output_root": ("输出目录", "create"),
    "subtitle_template": ("字幕模板", "file"),
    "tail_template": ("尾帧模板", "file"),
    "music_file": ("音乐", "either"),
    "sfx_file": ("音效", "either"),
    "model_profile_file": ("实验模型配置", "file"),
    "picture_fixes_file": ("画面修正清单", "file"),
}

AUDIO_FILE_FILTER = (
    "音频或 Markdown 索引 (*.wav;*.wave;*.mp3;*.flac;*.m4a;*.aac;*.ogg;*.aif;*.aiff;*.wma;*.md)",
)
FILE_TYPES = {
    "script": ("剧本 (*.docx;*.txt)",),
    "subtitle_template": ("字幕模板 (*.drt;*.preset)",),
    "tail_template": ("尾帧模板 (*.mov)",),
    "music_file": AUDIO_FILE_FILTER,
    "sfx_file": AUDIO_FILE_FILTER,
    "model_profile_file": ("模型配置 (*.json)",),
    "picture_fixes_file": ("画面修正清单 (*.json)",),
}


def application_path(value):
    return (APP_DIR / Path(value).expanduser()).resolve()


def default_installation():
    runtime_parents = Path(sys.executable).absolute().parents[:4]
    candidates = (APP_DIR, APP_DIR.parent, *runtime_parents)
    for candidate in candidates:
        if (candidate / GUI_RUNTIME_PATH).is_file() and (candidate / RUNTIME_PATH).is_file():
            return str(candidate)
    return ""


def default_resolve_home():
    scripting = os.environ.get("RESOLVE_SCRIPT_LIB")
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    candidates = [program_files / "Blackmagic Design" / "DaVinci Resolve", Path(APP_DIR.anchor) / "达芬奇"]
    if scripting:
        candidates.insert(0, Path(scripting).parent)
    return next((str(path) for path in candidates if (path / "fusionscript.dll").is_file()), "")


def read_json_version(path):
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            value = json.load(stream)
            metadata = os.fstat(stream.fileno())
    except (OSError, UnicodeError, ValueError, RecursionError):
        return {}, None
    if not isinstance(value, dict):
        return {}, None
    return value, (metadata.st_ino, metadata.st_mtime_ns, metadata.st_size)


def read_json(path):
    return read_json_version(path)[0]


def _read_preferences():
    """Missing, invalid and temporarily inaccessible settings have different remedies."""
    try:
        data = SETTINGS_PATH.read_bytes()
    except FileNotFoundError:
        return {}, None
    try:
        saved = json.loads(data.decode("utf-8-sig"))
        if isinstance(saved, dict):
            return saved, None
    except (ValueError, RecursionError):
        pass
    return {}, data


def _desktop_lock(name, *, retries=0):
    """Hold a per-installation lock until the returned file handle is closed."""
    folder = SETTINGS_PATH.parent / "数据"
    folder.mkdir(exist_ok=True)
    stream = (folder / name).open("a+b")
    try:
        stream.seek(0)
        for attempt in range(retries + 1):
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return stream
            except OSError:
                if attempt == retries:
                    raise
                time.sleep(0.02)
    except BaseException:
        stream.close()
        raise


def _saved_path(value):
    if not value or "\x00" in value:
        return None
    try:
        return application_path(value)
    except (OSError, RuntimeError, ValueError):
        return None


def normalize_preferences(raw=None, *, autofill_installation=False):
    source = raw if isinstance(raw, dict) else {}
    detected_install = default_installation() if autofill_installation else ""
    detected_resolve = default_resolve_home() if autofill_installation else ""
    defaults = dict(DEFAULT_VALUES, installation=detected_install, resolve_home=detected_resolve)
    values = {}
    for key, default in defaults.items():
        if key == "analysis_mode":
            mode = source.get(key, default)
            values[key] = mode if mode in ("balanced", "thorough", "ultra") else "balanced"
        elif key == "plan_only":
            values[key] = source.get(key) is True
        else:
            raw_value = source.get(key)
            text = raw_value.strip() if isinstance(raw_value, str) else default
            if "\x00" in text or any("\ud800" <= ch <= "\udfff" for ch in text):
                text = default
            if key in PATH_TYPES:
                text = text.strip('"')
            values[key] = text

    if autofill_installation and detected_install:
        saved = _saved_path(values["installation"])
        if (not saved or not (saved / RUNTIME_PATH).is_file()
                or (not (saved / "runtime/ffmpeg.exe").is_file()
                    and (Path(detected_install) / "runtime/ffmpeg.exe").is_file())):
            values["installation"] = detected_install
    if autofill_installation:
        home = _saved_path(values["resolve_home"])
        if home and home.is_file():
            home = home.parent
        if home and (home / "fusionscript.dll").is_file():
            values["resolve_home"] = str(home)
        elif detected_resolve:
            values["resolve_home"] = detected_resolve

    theme = source.get("ui_theme")
    values["ui_theme"] = theme if theme in ("dark", "light") else DEFAULT_THEME
    return values


def probe_environment(installation="", resolve_home=""):
    detected_install = default_installation()
    detected_resolve = default_resolve_home()

    install_text = (installation or "").strip().strip('"')
    resolve_text = (resolve_home or "").strip().strip('"')

    has_asr = False
    has_bundled_model = False
    bundled_label = ""
    bundled_issue = ""
    if install_text:
        try:
            install_path = application_path(install_text)
            has_asr = (install_path / RUNTIME_PATH).is_file()
            try:
                profile_data = checked_bundled_profile(install_path)
            except ValueError as error:
                bundled_issue = str(error)
            else:
                if profile_data:
                    has_bundled_model = True
                    bundled_label = f"{profile_data['label']} (内置)"
        except (OSError, RuntimeError, ValueError):
            has_asr = False

    has_resolve = False
    if resolve_text:
        try:
            resolve_path = application_path(resolve_text)
            has_resolve = (resolve_path / "fusionscript.dll").is_file()
        except (OSError, RuntimeError, ValueError):
            has_resolve = False

    return {
        "installationDetected": detected_install,
        "resolveDetected": detected_resolve,
        "hasAsrRuntime": has_asr,
        "hasResolve": has_resolve,
        "hasBundledModel": has_bundled_model,
        "bundledModelLabel": bundled_label,
        "bundledModelError": bundled_issue,
        "modelApi": model_api.status(APP_DIR),
        "jobScriptExists": JOB_SCRIPT.is_file(),
    }


def validated_settings(values):
    settings = {}
    for key, default in DEFAULT_VALUES.items():
        raw_value = values.get(key, default) if isinstance(values, dict) else default
        if key == "analysis_mode":
            settings[key] = raw_value if raw_value in ("balanced", "thorough", "ultra") else "balanced"
        elif key == "plan_only":
            settings[key] = raw_value is True
        else:
            text = raw_value.strip() if isinstance(raw_value, str) else ""
            if key in PATH_TYPES:
                text = text.strip('"')
            settings[key] = text

    if profile := model_api.active_profile(APP_DIR):
        settings["model_api"] = profile
        # Retain dormant local preferences, but do not validate them for API jobs.
        settings["model_profile_file"] = ""
    elif settings["analysis_mode"] == "ultra":
        raise ValueError("超精细模式仅用于外接模型。请启用模型 API，或选择均衡、精细。")
    if not settings["episode_selection"]:
        raise ValueError("请填写集数，例如 1-5 或 1、3、5。")

    required = {"installation", "script", "media_root", "output_root"}
    if not settings["plan_only"]:
        required.add("resolve_home")

    for key, (label, path_type) in PATH_TYPES.items():
        value = settings[key]
        if not value:
            if key in required:
                raise ValueError(f"请填写{label}。")
            continue
        if key in ("music_file", "sfx_file"):
            # Preserve the app-relative fallback without probing an offline drive.
            # The worker validates it only if this role needs the manual source.
            settings[key] = str(APP_DIR / os.path.expanduser(value))
            continue
        try:
            path = application_path(value)
            if key == "picture_fixes_file" and not Path(value).expanduser().is_absolute() and not path.is_file():
                portable_path = Path(settings["installation"]) / value
                if portable_path.is_file():
                    path = portable_path.resolve()
            if key == "resolve_home" and settings["plan_only"]:
                settings[key] = str(path)
                continue
            valid = {
                "dir": path.is_dir,
                "file": path.is_file,
                "either": path.exists,
                "create": lambda: not path.exists() or path.is_dir(),
            }
            if not valid[path_type]():
                raise ValueError(f"请检查{label}的路径。\n{path}")
        except (OSError, RuntimeError) as error:
            raise ValueError(f"无法访问{label}。\n{error}") from error
        settings[key] = str(path)

    runtime = Path(settings["installation"]) / RUNTIME_PATH
    if not runtime.is_file():
        raise ValueError(f"设置中的本地组件目录缺少语音识别运行环境。\n{runtime}")
    if not JOB_SCRIPT.is_file():
        raise ValueError(f"当前目录缺少剪辑程序。\n{JOB_SCRIPT}")
    if not settings.get("model_api") and not settings.get("model_profile_file"):
        if issue := bundled_error(Path(settings["installation"])):
            raise ValueError(issue)
    if not settings["plan_only"] and not (Path(settings["resolve_home"]) / "fusionscript.dll").is_file():
        raise ValueError("请在运行环境中选择包含 fusionscript.dll 的 Resolve 安装目录。")
    if Path(settings["output_root"]).is_relative_to(settings["media_root"]):
        raise ValueError("请选择分集素材目录之外的位置保存任务。")
    return settings, runtime


def allocate_job(output_root):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job = Path(output_root) / f"自动剪辑_{stamp}_{uuid4().hex[:10]}"
    job.mkdir(parents=True, exist_ok=False)
    return job


def _recovery_for_status(job_dir, previous):
    status_path = job_dir / "status.json"
    settings = read_json(job_dir / SNAPSHOT_PATH)
    job = read_json(job_dir / WORK_DIR / "job.json")
    if not previous.get("id") or previous["id"] != job.get("id"):
        return None
    try:
        if Path(settings["job_dir"]).resolve() != job_dir or Path(job["status_file"]).resolve() != status_path:
            return None
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        return None
    flag = resume_flag(previous, job)
    return (flag, settings, job) if flag else None


def recovery_options(job_dir):
    if job_dir is None:
        return None
    job_dir = Path(job_dir).resolve()
    previous = read_json(job_dir / "status.json")
    if previous.get("state") == "running":
        # A stale status alone does not prove a worker has exited. Re-read
        # while owning exactly the lock the writer holds throughout the job.
        try:
            with own_worker(job_dir / WORK_DIR, existing_only=True):
                return _recovery_for_status(job_dir, read_json(job_dir / "status.json"))
        except (OSError, ValueError, RuntimeError):
            return None
    if previous.get("state") in FINAL_STATES:
        return _recovery_for_status(job_dir, previous)
    return None


def _load_task_status(job_dir):
    """Show an interrupted task without rewriting its saved progress."""
    status = read_json(job_dir / "status.json")
    if status.get("state") == "running" and recovery_options(job_dir):
        status = read_json(job_dir / "status.json")
        if status.get("state") == "running":
            return dict(status, state="failed", message="上次任务意外中断。可继续处理，已保存的剪辑决定会保留。")
    return status


def line_for(episode):
    number = episode.get("episode", episode.get("number", episode.get("episode_number", "")))
    try:
        name = f"第 {int(number)} 集"
    except (TypeError, ValueError, OverflowError):
        name = str(episode.get("label") or number)
    raw_state = episode.get("state", "queued")
    state = STATE_LABELS.get(raw_state, raw_state) if isinstance(raw_state, str) else STATE_LABELS["queued"]
    detail = episode.get("message") or episode.get("error") or episode.get("detail") or ""
    return name, state, str(detail)


def episode_entry(index, episode):
    name, state_label, detail = line_for(episode)
    raw_state = episode.get("state", "queued")
    if not isinstance(raw_state, str):
        raw_state = "queued"
    raw_ep = episode.get("episode", episode.get("number", episode.get("episode_number", str(index + 1))))
    binding = episode.get("binding") if isinstance(episode.get("binding"), dict) else None
    return {
        "index": index,
        "episode": str(raw_ep),
        "name": name,
        "rawState": raw_state,
        "stateLabel": state_label,
        "detail": detail,
        **({"modelDetail": episode["model_detail"][:300]} if isinstance(episode.get("model_detail"), str) else {}),
        "binding": binding,
    }


class IncrementalLogReader:
    """Read growing UTF-8 log files incrementally without corrupting multi-byte characters."""

    def __init__(self, chunk_bytes=256 * 1024):
        self.chunk_bytes = chunk_bytes
        self.path = None
        self.identity = None
        self.offset = 0
        self.decoder = self._new_decoder()
        self._reset_pending = False

    @staticmethod
    def _new_decoder():
        return io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8-sig")(errors="replace"),
            True,
        )

    def reset(self):
        self.path = None
        self.identity = None
        self.offset = 0
        self.decoder = self._new_decoder()
        self._reset_pending = True

    def read_chunk(self, path, requested_offset=None, max_bytes=None):
        if path is None:
            reset_needed = self._reset_pending or self.path is not None or self.offset > 0
            if reset_needed:
                self.reset()
                self._reset_pending = False
            return {"reset": reset_needed, "chunk": "", "offset": 0, "totalSize": 0, "hasMore": False}

        target = Path(path)
        limit = max_bytes if max_bytes is not None else self.chunk_bytes
        try:
            with target.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                total_size = stat.st_size
                reset_needed = (
                    self._reset_pending
                    or self.path != target
                    or self.identity != identity
                    or total_size < self.offset
                    or (requested_offset is not None and requested_offset == 0 and self.offset > 0)
                    or (requested_offset is not None and requested_offset < self.offset)
                )
                if reset_needed:
                    self.decoder = self._new_decoder()
                    self.offset = 0
                stream.seek(self.offset)
                block = stream.read(limit)
        except OSError:
            reset_needed = self._reset_pending or (self.path is not None and self.path != target)
            if reset_needed:
                self.reset()
                self._reset_pending = False
                return {
                    "reset": True,
                    "chunk": "",
                    "offset": 0,
                    "totalSize": 0,
                    "hasMore": False,
                }
            return {
                "reset": False,
                "chunk": "",
                "offset": self.offset,
                "totalSize": self.offset,
                "hasMore": False,
            }

        self.path = target
        self.identity = identity
        self._reset_pending = False
        self.offset += len(block)
        added = self.decoder.decode(block, final=False) if block else ""
        return {
            "reset": reset_needed,
            "chunk": added,
            "offset": self.offset,
            "totalSize": total_size,
            "hasMore": self.offset < total_size,
        }


def resolve_app_icon():
    for candidate in (UI_DIST / "app_icon.ico", APP_DIR / "launcher" / "app_icon.ico"):
        if candidate.is_file():
            return str(candidate)
    return None


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


_WMSZ_BY_EDGE = {
    "w": 1,   # WMSZ_LEFT
    "e": 2,   # WMSZ_RIGHT
    "n": 3,   # WMSZ_TOP
    "nw": 4,  # WMSZ_TOPLEFT
    "ne": 5,  # WMSZ_TOPRIGHT
    "s": 6,   # WMSZ_BOTTOM
    "sw": 7,  # WMSZ_BOTTOMLEFT
    "se": 8,  # WMSZ_BOTTOMRIGHT
}


def _configure_win32_user32():
    if sys.platform != "win32":
        return None
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    u32.GetCursorPos.restype = wintypes.BOOL
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.ReleaseCapture.argtypes = []
    u32.ReleaseCapture.restype = wintypes.BOOL
    u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.PostMessageW.restype = wintypes.BOOL
    u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    u32.GetAsyncKeyState.restype = ctypes.c_short
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    try:
        u32.GetDpiForWindow.argtypes = [wintypes.HWND]
        u32.GetDpiForWindow.restype = wintypes.UINT
    except AttributeError:
        pass
    return u32


_USER32 = _configure_win32_user32()


def _primary_mouse_button_down():
    if _USER32 is None:
        return False
    swapped = bool(_USER32.GetSystemMetrics(23))  # SM_SWAPBUTTON = 23
    vk = 0x02 if swapped else 0x01  # VK_RBUTTON vs VK_LBUTTON
    return bool(_USER32.GetAsyncKeyState(vk) & 0x8000)


def _fallback_dialog_dir():
    try:
        home = Path.home()
        if home.is_dir():
            return str(home)
    except Exception:
        pass
    return str(APP_DIR)


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_byte),
        ("BlendFlags", ctypes.c_byte),
        ("SourceConstantAlpha", ctypes.c_byte),
        ("AlphaFormat", ctypes.c_byte),
    ]


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


class _ACCENT_POLICY(ctypes.Structure):
    _fields_ = [
        ("AccentState", ctypes.c_int),
        ("AccentFlags", ctypes.c_int),
        ("GradientColor", ctypes.c_uint32),
        ("AnimationId", ctypes.c_int),
    ]


class _WINDOWCOMPOSITIONATTRIBDATA(ctypes.Structure):
    _fields_ = [
        ("Attribute", ctypes.c_int),
        ("Data", ctypes.c_void_p),
        ("SizeOfData", ctypes.c_size_t),
    ]


_WCA_ACCENT_POLICY = 19
_ACCENT_DISABLED = 0
_ACCENT_ENABLE_BLURBEHIND = 3
_ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
_ACCENT_FLAG_RESPECT_RGN = 0x10
_ACCENT_FLAG_COLOR_AND_RGN = 0x12  # 0x02 (use GradientColor) | 0x10 (IsGdiRegionRespected fallback)
_GWL_EXSTYLE = -20
# The legacy Win10 accent is nearly untinted. The frontend supplies the theme tint.
_ACRYLIC_TINT_DARK = 0x01201410   # R=16, G=20, B=32, A=1 (~0.4%)
_ACRYLIC_TINT_LIGHT = 0x01FFFAF6  # R=246, G=250, B=255, A=1 (~0.4%)


_WUC_CS_SOURCE = r"""
using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading;
using System.Windows.Forms;
using Windows.Foundation;
using Windows.Graphics.Effects;
using Windows.System;
using Windows.UI.Composition;
using Windows.UI.Composition.Desktop;

namespace AutoEditWinComp {
    // Direct2D lets Windows.UI.Composition read the effect graph through this interface.
    [ComVisible(true), Guid("2FC57384-A068-44D7-A331-30982FCF7177")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IGraphicsEffectInterop {
        [PreserveSig] int GetEffectId(out Guid id);
        [PreserveSig] int GetNamedPropertyMapping(IntPtr name, out uint index, out int mapping);
        [PreserveSig] int GetPropertyCount(out uint count);
        [PreserveSig] int GetProperty(uint index, out IntPtr value);
        [PreserveSig] int GetSource(uint index, out IntPtr source);
        [PreserveSig] int GetSourceCount(out uint count);
    }

    [ComVisible(true), ClassInterface(ClassInterfaceType.None)]
    public sealed class BackdropEffect : IGraphicsEffect, IGraphicsEffectSource, IGraphicsEffectInterop {
        private static readonly Guid GaussianBlurId = new Guid("1FEB6D69-2FE6-4AC9-8C58-1D7F93E7A6A5");
        private static readonly Guid ColorMatrixId = new Guid("921F03D6-641C-47DF-852D-B4BB6153AE11");
        private static readonly Guid PropertyValueId = new Guid("4BD682DD-7554-40E9-9A9B-82654EDE7E62");
        private const int InvalidArgument = unchecked((int)0x80070057);
        private const int CreateSingleArraySlot = 33; // IPropertyValueStatics in windows.foundation.h
        private const string BackdropSource = "DesktopBackdrop";

        [ComImport, Guid("629BDBC8-D932-4FF4-96B9-8D96C5C1E858")]
        [InterfaceType(ComInterfaceType.InterfaceIsIInspectable)]
        private interface IPropertyValueStatics {
            IntPtr CreateEmpty();
            IntPtr CreateUInt8(byte value);
            IntPtr CreateInt16(short value);
            IntPtr CreateUInt16(ushort value);
            IntPtr CreateInt32(int value);
            IntPtr CreateUInt32(uint value);
            IntPtr CreateInt64(long value);
            IntPtr CreateUInt64(ulong value);
            IntPtr CreateSingle(float value);
            IntPtr CreateDouble(double value);
            IntPtr CreateChar16(ushort value);
            IntPtr CreateBoolean([MarshalAs(UnmanagedType.U1)] bool value);
        }

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int CreateSingleArray(
            IntPtr factory, uint count,
            [In, MarshalAs(UnmanagedType.LPArray, SizeParamIndex = 1)] float[] values,
            out IntPtr result);

        private readonly Guid _id;
        private readonly IGraphicsEffectSource _source;
        private readonly IPropertyValueStatics _factory;
        private readonly object[] _properties;

        private BackdropEffect(
            Guid id, string name, IGraphicsEffectSource source, IPropertyValueStatics factory,
            params object[] properties) {
            _id = id;
            Name = name;
            _source = source;
            _factory = factory;
            _properties = properties;
        }

        public static CompositionEffectFactory MakeFactory(Compositor compositor) {
            var box = (IPropertyValueStatics)WindowsRuntimeMarshal.GetActivationFactory(typeof(PropertyValue));
            var source = new CompositionEffectSourceParameter(BackdropSource);
            // Gaussian sigma, balanced optimization, and hard edges to avoid dimming the clip.
            var blur = new BackdropEffect(GaussianBlurId, "GaussianBlur", source, box, 23f, 1u, 1u);
            const float saturation = 2.15f;
            float red = 0.213f * (1f - saturation);
            float green = 0.715f * (1f - saturation);
            float blue = 0.072f * (1f - saturation);
            var matrix = new[] {
                red + saturation, red, red, 0f,
                green, green + saturation, green, 0f,
                blue, blue, blue + saturation, 0f,
                0f, 0f, 0f, 1f,
                0f, 0f, 0f, 0f,
            };
            // Premultiplied alpha and output clamping.
            var color = new BackdropEffect(ColorMatrixId, "Saturation", blur, box, matrix, 1u, true);
            return compositor.CreateEffectFactory(color);
        }

        public static CompositionEffectBrush AttachBackdrop(
            CompositionEffectFactory factory, CompositionBackdropBrush backdrop) {
            var brush = factory.CreateBrush();
            try {
                brush.SetSourceParameter(BackdropSource, backdrop);
                return brush;
            } catch {
                brush.Dispose();
                throw;
            }
        }

        public string Name { get; set; }

        public int GetEffectId(out Guid id) {
            id = _id;
            return 0;
        }

        public int GetNamedPropertyMapping(IntPtr name, out uint index, out int mapping) {
            index = 0;
            mapping = 0;
            return InvalidArgument;
        }

        public int GetPropertyCount(out uint count) {
            count = (uint)_properties.Length;
            return 0;
        }

        private IntPtr BoxMatrix(float[] matrix) {
            var factoryPtr = Marshal.GetComInterfaceForObject(_factory, typeof(IPropertyValueStatics));
            try {
                var vtable = Marshal.ReadIntPtr(factoryPtr);
                var address = Marshal.ReadIntPtr(vtable, CreateSingleArraySlot * IntPtr.Size);
                var create = (CreateSingleArray)Marshal.GetDelegateForFunctionPointer(
                    address, typeof(CreateSingleArray));
                IntPtr value;
                Marshal.ThrowExceptionForHR(create(factoryPtr, (uint)matrix.Length, matrix, out value));
                return value;
            } finally {
                Marshal.Release(factoryPtr);
            }
        }

        public int GetProperty(uint index, out IntPtr value) {
            value = IntPtr.Zero;
            if (index >= _properties.Length) {
                return InvalidArgument;
            }
            var input = _properties[index];
            IntPtr boxed;
            if (input is float) {
                boxed = _factory.CreateSingle((float)input);
            } else if (input is uint) {
                boxed = _factory.CreateUInt32((uint)input);
            } else if (input is bool) {
                boxed = _factory.CreateBoolean((bool)input);
            } else {
                boxed = BoxMatrix((float[])input);
            }
            try {
                var iid = PropertyValueId;
                return Marshal.QueryInterface(boxed, ref iid, out value);
            } finally {
                Marshal.Release(boxed);
            }
        }

        public int GetSource(uint index, out IntPtr source) {
            source = IntPtr.Zero;
            if (index != 0) {
                return InvalidArgument;
            }
            source = Marshal.GetComInterfaceForObject(_source, typeof(IGraphicsEffectSource));
            return 0;
        }

        public int GetSourceCount(out uint count) {
            count = 1;
            return 0;
        }
    }

    public class NoRedirForm : Form {
        private const int WsExNoActivate = 0x08000000;
        private bool _keepNoActivate;
        public bool UseRedirectionBitmap { get; private set; }

        [DllImport("user32.dll")]
        private static extern int GetWindowLongW(IntPtr hwnd, int index);

        protected override CreateParams CreateParams {
            get {
                var cp = base.CreateParams;
                if (!UseRedirectionBitmap) {
                    cp.ExStyle |= 0x00200000; // WS_EX_NOREDIRECTIONBITMAP
                }
                if (_keepNoActivate) {
                    cp.ExStyle |= WsExNoActivate;
                }
                return cp;
            }
        }

        public void RestoreRedirectionBitmap() {
            if (UseRedirectionBitmap) {
                return;
            }
            UseRedirectionBitmap = true;
            if (IsHandleCreated) {
                // Windows fixes WS_EX_NOREDIRECTIONBITMAP at creation. Preserve
                // the BrowserForm and its controls while rebuilding the HWND.
                _keepNoActivate = (GetWindowLongW(Handle, -20) & WsExNoActivate) != 0;
                RecreateHandle();
            }
        }
    }

    public sealed class AppBackdropTarget : IDisposable {
        [StructLayout(LayoutKind.Sequential)]
        private struct DispatcherQueueOptions {
            public int dwSize;
            public int threadType;
            public int apartmentType;
        }

        [DllImport("CoreMessaging.dll")]
        private static extern int CreateDispatcherQueueController(
            DispatcherQueueOptions options,
            out IntPtr controller);

        [ComImport, Guid("29E691FA-4567-4DCA-B319-D0F207EB6807"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface ICompositorDesktopInterop {
            void CreateDesktopWindowTarget(
                IntPtr hwndTarget,
                [MarshalAs(UnmanagedType.Bool)] bool isTopmost,
                [MarshalAs(UnmanagedType.IInspectable)] out object result);
            void EnsureOnThread(int threadId);
        }

        [ThreadStatic]
        private static DispatcherQueueController s_dispatcherQueueController;

        private Compositor _compositor;
        private DesktopWindowTarget _target;
        private ContainerVisual _root;
        private SpriteVisual _sprite;
        private CompositionBackdropBrush _backdropSource;
        private CompositionEffectFactory _effectFactory;
        private CompositionEffectBrush _effectBrush;
        private CompositionRoundedRectangleGeometry _roundGeom;
        private CompositionGeometricClip _geoClip;
        private bool _disposed;

        private static void EnsureDispatcherQueue() {
            if (s_dispatcherQueueController != null || DispatcherQueue.GetForCurrentThread() != null) {
                return;
            }
            var opts = new DispatcherQueueOptions {
                dwSize = Marshal.SizeOf(typeof(DispatcherQueueOptions)),
                threadType = 2,    // DQTYPE_THREAD_CURRENT
                apartmentType = 2  // DQTAT_COM_STA
            };
            IntPtr controller;
            Marshal.ThrowExceptionForHR(CreateDispatcherQueueController(opts, out controller));
            try {
                s_dispatcherQueueController =
                    (DispatcherQueueController)Marshal.GetObjectForIUnknown(controller);
            } finally {
                Marshal.Release(controller);
            }
        }

        public static void ShutdownDispatcherQueue() {
            var controller = s_dispatcherQueueController;
            if (controller == null) {
                return;
            }
            s_dispatcherQueueController = null;
            try {
                var shutdown = controller.ShutdownQueueAsync();
                var elapsed = Stopwatch.StartNew();
                while (shutdown.Status == AsyncStatus.Started) {
                    Application.DoEvents();
                    if (elapsed.ElapsedMilliseconds >= 2000) {
                        throw new TimeoutException("Composition dispatcher queue did not shut down");
                    }
                    Thread.Sleep(1);
                }
                try {
                    shutdown.GetResults();
                } finally {
                    shutdown.Close();
                }
            } finally {
                Marshal.ReleaseComObject(controller);
            }
        }

        public AppBackdropTarget(IntPtr hwnd) {
            if (hwnd == IntPtr.Zero) {
                throw new ArgumentException("Invalid HWND");
            }
            try {
                EnsureDispatcherQueue();
                _compositor = new Compositor();
                var interop = (ICompositorDesktopInterop)(object)_compositor;
                object desktopTarget;
                interop.CreateDesktopWindowTarget(hwnd, false, out desktopTarget);
                _target = (DesktopWindowTarget)desktopTarget;

                _root = _compositor.CreateContainerVisual();
                _backdropSource = _compositor.CreateBackdropBrush();
                _effectFactory = BackdropEffect.MakeFactory(_compositor);
                _effectBrush = BackdropEffect.AttachBackdrop(_effectFactory, _backdropSource);
                _roundGeom = _compositor.CreateRoundedRectangleGeometry();
                _geoClip = _compositor.CreateGeometricClip(_roundGeom);
                _sprite = _compositor.CreateSpriteVisual();
                _sprite.Clip = _geoClip;
                _sprite.Brush = _effectBrush;
                _root.Children.InsertAtTop(_sprite);
                _target.Root = _root;
            } catch {
                Dispose();
                throw;
            }
        }

        public void Sync(int width, int height, float radiusPx, bool maximized) {
            if (_disposed) {
                return;
            }
            float fw = Math.Max(1f, (float)width);
            float fh = Math.Max(1f, (float)height);
            _root.Size = new Vector2(fw, fh);
            _sprite.Offset = Vector3.Zero;
            _sprite.Size = new Vector2(fw, fh);

            if (maximized || radiusPx <= 0f) {
                _roundGeom.Offset = Vector2.Zero;
                _roundGeom.Size = new Vector2(fw, fh);
                _roundGeom.CornerRadius = Vector2.Zero;
            } else {
                float gw = Math.Max(1f, fw - 1.0f);
                float gh = Math.Max(1f, fh - 1.0f);
                float cr = Math.Max(0f, Math.Min(radiusPx - 0.5f, Math.Min(gw, gh) * 0.5f));
                _roundGeom.Offset = new Vector2(0.5f, 0.5f);
                _roundGeom.Size = new Vector2(gw, gh);
                _roundGeom.CornerRadius = new Vector2(cr, cr);
            }

        }

        public bool IsDisposed { get { return _disposed; } }
        public float OffsetX { get { return _roundGeom != null ? _roundGeom.Offset.X : 0f; } }
        public float OffsetY { get { return _roundGeom != null ? _roundGeom.Offset.Y : 0f; } }
        public float GeomWidth { get { return _roundGeom != null ? _roundGeom.Size.X : 0f; } }
        public float GeomHeight { get { return _roundGeom != null ? _roundGeom.Size.Y : 0f; } }
        public float CornerRadiusX { get { return _roundGeom != null ? _roundGeom.CornerRadius.X : 0f; } }
        public float CornerRadiusY { get { return _roundGeom != null ? _roundGeom.CornerRadius.Y : 0f; } }

        public void Dispose() {
            if (_disposed) {
                return;
            }
            _disposed = true;
            try { if (_target != null) _target.Root = null; } catch { }
            try { if (_sprite != null) _sprite.Dispose(); } catch { }
            try { if (_geoClip != null) _geoClip.Dispose(); } catch { }
            try { if (_roundGeom != null) _roundGeom.Dispose(); } catch { }
            try { if (_effectBrush != null) _effectBrush.Dispose(); } catch { }
            try { if (_effectFactory != null) _effectFactory.Dispose(); } catch { }
            try { if (_backdropSource != null) _backdropSource.Dispose(); } catch { }
            try { if (_root != null) _root.Dispose(); } catch { }
            try { if (_target != null) _target.Dispose(); } catch { }
            try { if (_compositor != null) _compositor.Dispose(); } catch { }
            _sprite = null;
            _geoClip = null;
            _roundGeom = null;
            _effectBrush = null;
            _effectFactory = null;
            _backdropSource = null;
            _root = null;
            _target = null;
            _compositor = null;
        }
    }
}
"""

_WUC_LOCK = threading.RLock()
_WUC_STATE = {"attempted": False, "module": None, "error": None, "origin": None}
_LOGGER = logging.getLogger(__name__)


def _load_packaged_wuc():
    """Use the exact bytes built for this host, or let the original compiler handle it."""
    key = "runtime/AutoEditWinComp.dll"
    path = APP_DIR / key
    if not path.is_file():
        return None
    import hashlib

    entry = read_json(APP_DIR / "主要文件校验.json").get(key)
    if not isinstance(entry, dict) or not 0 < path.stat().st_size <= 1024 * 1024:
        return None
    data = path.read_bytes()
    marker = "sha256:" + hashlib.sha256(_WUC_CS_SOURCE.encode("utf-8")).hexdigest()
    if (entry.get("bytes") != len(data) or entry.get("sha256") != hashlib.sha256(data).hexdigest()
            or marker.encode("ascii") not in data):
        return None
    from System.Reflection import Assembly

    # Loading the checked bytes also avoids locking the portable DLL during an upgrade.
    assembly = Assembly.Load(data)
    if assembly.GetName().Name != "AutoEditWinComp":
        raise ValueError("Unexpected Windows composition assembly")
    import AutoEditWinComp  # type: ignore

    if not (hasattr(AutoEditWinComp.NoRedirForm, "RestoreRedirectionBitmap")
            and hasattr(AutoEditWinComp.AppBackdropTarget, "Sync")):
        raise ValueError("Incomplete Windows composition bridge")
    return AutoEditWinComp


def _ensure_wuc_types():
    """Load once, falling back to in-memory compilation with .NET 4.8 and WinMetadata."""
    if sys.platform != "win32":
        return None
    with _WUC_LOCK:
        if _WUC_STATE["attempted"]:
            return _WUC_STATE["module"]
        _WUC_STATE["attempted"] = True
        try:
            import clr

            try:
                packaged = _load_packaged_wuc()
            except Exception:
                _LOGGER.debug("Packaged composition bridge unavailable, compiling locally", exc_info=True)
                packaged = None
            if packaged is not None:
                _WUC_STATE.update(module=packaged, origin="packaged")
                return packaged

            sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
            winmd_dir = sys_root / "System32" / "WinMetadata"
            framework = "Framework64" if ctypes.sizeof(ctypes.c_void_p) == 8 else "Framework"
            fw_dir = sys_root / "Microsoft.NET" / framework / "v4.0.30319"
            metadata = [
                winmd_dir / name
                for name in (
                    "Windows.Foundation.winmd",
                    "Windows.Graphics.winmd",
                    "Windows.System.winmd",
                    "Windows.UI.winmd",
                )
            ]
            for path in metadata:
                if not path.is_file():
                    raise FileNotFoundError(path)

            clr.AddReference("System")
            clr.AddReference("System.Windows.Forms")
            from Microsoft.CSharp import CSharpCodeProvider
            from System.CodeDom.Compiler import CompilerParameters

            cp = CompilerParameters()
            cp.GenerateInMemory = True
            cp.TreatWarningsAsErrors = False
            for std_asm in (
                "System.dll",
                "System.Core.dll",
                "System.Numerics.dll",
                "System.Windows.Forms.dll",
            ):
                cp.ReferencedAssemblies.Add(std_asm)
            for opt_asm in (
                fw_dir / "System.Runtime.dll",
                fw_dir / "System.Runtime.WindowsRuntime.dll",
                fw_dir / "System.Runtime.InteropServices.WindowsRuntime.dll",
                fw_dir / "System.Numerics.Vectors.dll",
                *metadata,
            ):
                if opt_asm.is_file():
                    cp.ReferencedAssemblies.Add(str(opt_asm))

            provider = CSharpCodeProvider()
            try:
                res = provider.CompileAssemblyFromSource(cp, _WUC_CS_SOURCE)
            finally:
                provider.Dispose()
            if res.Errors.HasErrors:
                errs = "; ".join(str(err) for err in res.Errors)
                raise RuntimeError(errs)

            import AutoEditWinComp  # type: ignore

            _WUC_STATE.update(module=AutoEditWinComp, origin="compiled")
            return AutoEditWinComp
        except Exception as exc:
            _WUC_STATE["error"] = str(exc)
            _LOGGER.debug("Windows composition bridge is unavailable", exc_info=True)
            return None


def _rebind_class_closure_methods(base_cs_form, orig_cls):
    """Clone pywebview BrowserForm onto NoRedirForm while rebinding Python zero-arg super() __class__ cells."""
    import types

    patch_cells = []

    def _rebind_fn(fn):
        if not isinstance(fn, types.FunctionType) or not fn.__closure__:
            return fn
        new_cells = []
        changed = False
        for cell in fn.__closure__:
            if cell.cell_contents is orig_cls:
                placeholder = types.CellType(None)
                new_cells.append(placeholder)
                patch_cells.append(placeholder)
                changed = True
            else:
                new_cells.append(cell)
        if not changed:
            return fn
        cloned = types.FunctionType(
            fn.__code__,
            fn.__globals__,
            fn.__name__,
            fn.__defaults__,
            tuple(new_cells),
        )
        cloned.__kwdefaults__ = fn.__kwdefaults__
        cloned.__annotations__ = dict(getattr(fn, "__annotations__", {}) or {})
        cloned.__doc__ = fn.__doc__
        return cloned

    ns = {}
    for key, val in orig_cls.__dict__.items():
        if key in ("__dict__", "__weakref__", "__doc__", "__slotnames__"):
            continue
        if isinstance(val, types.FunctionType):
            ns[key] = _rebind_fn(val)
        elif isinstance(val, property):
            ns[key] = property(
                _rebind_fn(val.fget) if val.fget else None,
                _rebind_fn(val.fset) if val.fset else None,
                _rebind_fn(val.fdel) if val.fdel else None,
                val.__doc__,
            )
        elif isinstance(val, staticmethod):
            ns[key] = staticmethod(_rebind_fn(val.__func__))
        elif isinstance(val, classmethod):
            ns[key] = classmethod(_rebind_fn(val.__func__))
        else:
            ns[key] = val

    new_cls = type(orig_cls.__name__, (base_cs_form,), ns)
    new_cls.__module__ = orig_cls.__module__
    for cell in patch_cells:
        cell.cell_contents = new_cls
    return new_cls


def _install_noredir_browser_form():
    """Use the non-redirected WinForms base needed by the desktop composition target."""
    if sys.platform != "win32":
        return False
    build = _win_build_number()
    if build < 17763:
        return False
    try:
        from webview.platforms import winforms as wv_winforms

        if not wv_winforms.is_chromium:
            return False
        wuc_mod = _ensure_wuc_types()
        if wuc_mod is None:
            return False
        orig_cls = wv_winforms.BrowserView.BrowserForm
        if issubclass(orig_cls, wuc_mod.NoRedirForm):
            return True
        wv_winforms.BrowserView.BrowserForm = _rebind_class_closure_methods(
            wuc_mod.NoRedirForm,
            orig_cls,
        )
        return True
    except Exception:
        _LOGGER.debug("Could not prepare the composition BrowserForm", exc_info=True)
        return False


def _configure_win32_glass_apis():
    if sys.platform != "win32":
        return None, None
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    g32 = ctypes.WinDLL("gdi32", use_last_error=True)
    u32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HRGN, wintypes.BOOL]
    u32.SetWindowRgn.restype = ctypes.c_int
    u32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    u32.SetWindowPos.restype = wintypes.BOOL
    u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.ShowWindow.restype = wintypes.BOOL
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.GetWindowLongW.restype = ctypes.c_long
    u32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    u32.SetWindowLongW.restype = ctypes.c_long
    u32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(_POINT),
        ctypes.POINTER(_SIZE),
        wintypes.HDC,
        ctypes.POINTER(_POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION),
        wintypes.DWORD,
    ]
    u32.UpdateLayeredWindow.restype = wintypes.BOOL
    try:
        u32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        u32.GetWindowLongPtrW.restype = ctypes.c_void_p
        u32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        u32.SetWindowLongPtrW.restype = ctypes.c_void_p
    except AttributeError:
        pass
    g32.CreateRoundRectRgn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    g32.CreateRoundRectRgn.restype = wintypes.HRGN
    g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    g32.CreateCompatibleDC.restype = wintypes.HDC
    g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    g32.SelectObject.restype = wintypes.HGDIOBJ
    g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    g32.DeleteObject.restype = wintypes.BOOL
    g32.DeleteDC.argtypes = [wintypes.HDC]
    g32.DeleteDC.restype = wintypes.BOOL
    return u32, g32


_GLASS_USER32, _GLASS_GDI32 = _configure_win32_glass_apis()


def _win_build_number():
    if sys.platform != "win32":
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return 0


def _set_per_monitor_dpi_awareness():
    if _USER32 is None:
        return
    try:
        set_awareness = _USER32.SetProcessDpiAwarenessContext
        set_awareness.argtypes = [ctypes.c_void_p]
        set_awareness.restype = wintypes.BOOL
        set_awareness(ctypes.c_void_p(-4))  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    except AttributeError:
        pass


def _apply_win10_round_rgn(hwnd, width, height, *, radius_px, maximized=False):
    """Clip Windows 10 live Acrylic HWND cleanly to rounded corners (cleared when maximized)."""
    if sys.platform != "win32" or not hwnd or _GLASS_USER32 is None or _GLASS_GDI32 is None:
        return False
    if _win_build_number() >= 22000:
        return False
    if maximized or width <= 0 or height <= 0 or radius_px <= 0:
        return bool(_GLASS_USER32.SetWindowRgn(hwnd, None, True))
    diameter = max(2, int(round(radius_px * 2)))
    rgn = _GLASS_GDI32.CreateRoundRectRgn(0, 0, int(width) + 1, int(height) + 1, diameter, diameter)
    if not rgn:
        return False
    if _GLASS_USER32.SetWindowRgn(hwnd, rgn, True):
        return True  # The HWND owns the region once the call succeeds.
    _GLASS_GDI32.DeleteObject(rgn)
    return False


def _build_rounded_shadow_bitmap(inner_w, inner_h, radius, pad, *, dark=True):
    """Build 9-slice analytical Gaussian SDF shadow halo (32-bit premultiplied ARGB, alpha=0 interior & outer edges)."""
    import math
    from System.Drawing import Bitmap, Rectangle
    from System.Drawing.Imaging import ImageLockMode, PixelFormat

    inner_w = max(4, int(inner_w))
    inner_h = max(4, int(inner_h))
    pad = max(8, int(pad))
    r = max(2.0, min(float(radius), inner_w * 0.45, inner_h * 0.45))

    tw = inner_w + pad * 2
    th = inner_h + pad * 2
    scale = pad / float(SHADOW_HALO_PAD)

    # Overhead studio elevation: whisper-soft top (~4%), airy sides (~10%), grounded bottom (~14%)
    base_r, base_g, base_b = (4, 8, 18) if dark else (15, 23, 42)
    peak_a = 38.0 if dark else 22.0
    sigma = max(4.0, 11.5 * scale)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    y_off = 7.0 * scale
    inset = 3.0 * scale

    cx = tw * 0.5
    cy = th * 0.5
    half_w = inner_w * 0.5
    half_h = inner_h * 0.5
    bx = half_w - r
    by = half_h - r

    sh_cy = cy + y_off
    sh_r = max(2.0, r - inset)
    sh_bx = max(1.0, half_w - inset - sh_r)
    sh_by = max(1.0, half_h - inset - sh_r)

    max_dist = float(pad) - 1.0
    taper_start = max_dist * 0.52
    taper_span = max(1.0, max_dist - taper_start)
    rim_lo = -1.2 * scale
    rim_hi = 0.4 * scale
    rim_span = max(1e-6, rim_hi - rim_lo)

    def _eval_bgra(px, py):
        # Smooth outer-boundary taper to guaranteed 0/255 at bitmap edges
        edge_clear = min(px, py, tw - 1 - px, th - 1 - py)
        if edge_clear <= 0:
            return 0, 0, 0, 0

        x = px + 0.5
        y = py + 0.5
        # True rounded-window SDF (exact 0/255 deep interior; smooth [-1.2, 0.4] support ramp under 8-bit AA rim)
        qx = abs(x - cx) - bx
        qy = abs(y - cy) - by
        if qx > 0.0 and qy > 0.0:
            d_true = math.hypot(qx, qy) - r
        else:
            d_true = (qx if qx > qy else qy) - r
        if d_true <= rim_lo:
            return 0, 0, 0, 0

        # Shifted elevation-source SDF for natural downward studio drop shadow
        sqx = abs(x - cx) - sh_bx
        sqy = abs(y - sh_cy) - sh_by
        if sqx > 0.0 and sqy > 0.0:
            d_sh = math.hypot(sqx, sqy) - sh_r
        else:
            d_sh = (sqx if sqx > sqy else sqy) - sh_r
        if d_sh < 0.0:
            d_sh = 0.0

        val = peak_a * math.exp(-(d_sh * d_sh) * inv_2sig2)
        if d_true < rim_hi:
            u = (d_true - rim_lo) / rim_span
            val *= u * u * (3.0 - 2.0 * u)
        if d_true > taper_start:
            t = (max_dist - d_true) / taper_span
            if t <= 0.0:
                return 0, 0, 0, 0
            val *= t * t * (3.0 - 2.0 * t)
        if edge_clear < 4:
            val *= edge_clear * 0.25

        a = int(val + 0.5)
        if a <= 0:
            return 0, 0, 0, 0
        if a > 255:
            a = 255
        # Premultiplied BGRA for PixelFormat.Format32bppPArgb
        return (base_b * a + 127) // 255, (base_g * a + 127) // 255, (base_r * a + 127) // 255, a

    buf = bytearray(tw * th * 4)
    stride = tw * 4

    # 9-slice bounds (include inner [-1.2*scale, 0] ramp span in straight strips so 9-slice seams are exact 0 diff)
    inner_bleed = int(math.ceil(abs(rim_lo))) + 2
    strip_span = min(tw // 2, th // 2, pad + inner_bleed)
    cw = min(tw // 2, max(strip_span, int(math.ceil(pad + r + inset + inner_bleed + 2))))
    ch = min(th // 2, max(strip_span, int(math.ceil(pad + r + y_off + inset + inner_bleed + 2))))

    # 1. Top-left + mirrored top-right corners
    for py in range(ch):
        row_off = py * stride
        for px in range(cw):
            b, g, rr, a = _eval_bgra(px, py)
            if a:
                i = row_off + px * 4
                buf[i] = b
                buf[i + 1] = g
                buf[i + 2] = rr
                buf[i + 3] = a
                rx = tw - 1 - px
                if rx >= cw:
                    j = row_off + rx * 4
                    buf[j] = b
                    buf[j + 1] = g
                    buf[j + 2] = rr
                    buf[j + 3] = a

    # 2. Bottom-left + mirrored bottom-right corners
    bot_start = max(ch, th - ch)
    for py in range(bot_start, th):
        row_off = py * stride
        for px in range(cw):
            b, g, rr, a = _eval_bgra(px, py)
            if a:
                i = row_off + px * 4
                buf[i] = b
                buf[i + 1] = g
                buf[i + 2] = rr
                buf[i + 3] = a
                rx = tw - 1 - px
                if rx >= cw:
                    j = row_off + rx * 4
                    buf[j] = b
                    buf[j + 1] = g
                    buf[j + 2] = rr
                    buf[j + 3] = a

    # 3. Straight top & bottom horizontal strips (constant along x)
    mid_w = tw - cw * 2
    if mid_w > 0:
        top_span = min(ch, strip_span)
        for py in range(top_span):
            b, g, rr, a = _eval_bgra(cw, py)
            if a:
                chunk = bytes((b, g, rr, a)) * mid_w
                start = py * stride + cw * 4
                buf[start : start + mid_w * 4] = chunk
        bot_strip_start = max(bot_start, th - strip_span)
        for py in range(bot_strip_start, th):
            b, g, rr, a = _eval_bgra(cw, py)
            if a:
                chunk = bytes((b, g, rr, a)) * mid_w
                start = py * stride + cw * 4
                buf[start : start + mid_w * 4] = chunk

    # 4. Straight left & right vertical strips (constant along y)
    if bot_start > ch:
        v_span = min(cw, strip_span)
        left_row = bytearray(v_span * 4)
        right_row = bytearray(v_span * 4)
        for px in range(v_span):
            b, g, rr, a = _eval_bgra(px, ch)
            left_row[px * 4 : px * 4 + 4] = bytes((b, g, rr, a))
            rx_local = v_span - 1 - px
            right_row[rx_local * 4 : rx_local * 4 + 4] = bytes((b, g, rr, a))
        left_bytes = bytes(left_row)
        right_bytes = bytes(right_row)
        right_col_off = (tw - v_span) * 4
        for py in range(ch, bot_start):
            row_off = py * stride
            buf[row_off : row_off + v_span * 4] = left_bytes
            buf[row_off + right_col_off : row_off + right_col_off + v_span * 4] = right_bytes

    bmp = Bitmap(tw, th, PixelFormat.Format32bppPArgb)
    try:
        bmp_data = bmp.LockBits(Rectangle(0, 0, tw, th), ImageLockMode.WriteOnly, PixelFormat.Format32bppPArgb)
        try:
            scan0 = bmp_data.Scan0.ToInt64()
            if bmp_data.Stride == stride:
                src = (ctypes.c_char * len(buf)).from_buffer(buf)
                ctypes.memmove(ctypes.c_void_p(scan0), src, len(buf))
            else:
                row_type = ctypes.c_char * stride
                for py in range(th):
                    row_view = row_type.from_buffer(buf, py * stride)
                    ctypes.memmove(ctypes.c_void_p(scan0 + py * bmp_data.Stride), row_view, stride)
        finally:
            bmp.UnlockBits(bmp_data)
    except Exception:
        bmp.Dispose()
        raise
    return bmp


class _RoundedShadowHalo:
    """Click-through layered shadow window synced behind the Win10 rounded window."""

    _SWP_NOACTIVATE = 0x0010
    _SWP_NOOWNERZORDER = 0x0200
    _SWP_SHOWWINDOW = 0x0040
    _SWP_NOMOVE = 0x0002
    _SWP_NOSIZE = 0x0001
    _SW_HIDE = 0
    _EX_STYLE = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080  # LAYERED | TRANSPARENT | NOACTIVATE | TOOLWINDOW

    def __init__(self):
        self._form = None
        self._hwnd = None
        self._visible = False
        self._rendered_key = None
        self._last_size = None

    def _ensure_form(self):
        if self._form is not None and not getattr(self._form, "IsDisposed", False):
            return True
        if sys.platform != "win32" or _GLASS_USER32 is None:
            return False
        form = None
        try:
            import System.Windows.Forms as WinForms

            form = WinForms.Form()
            form.FormBorderStyle = getattr(WinForms.FormBorderStyle, "None")
            form.ShowInTaskbar = False
            form.StartPosition = WinForms.FormStartPosition.Manual
            form.Enabled = False
            hwnd = form.Handle.ToInt64()
            ex = _GLASS_USER32.GetWindowLongW(hwnd, _GWL_EXSTYLE) | self._EX_STYLE
            _GLASS_USER32.SetWindowLongW(hwnd, _GWL_EXSTYLE, ex)
            if _GLASS_USER32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & self._EX_STYLE != self._EX_STYLE:
                form.Dispose()
                return False
            self._form = form
            self._hwnd = hwnd
            self._visible = False
            self._rendered_key = None
            return True
        except Exception:
            if form is not None:
                form.Dispose()
            _LOGGER.debug("Could not prepare the shadow window", exc_info=True)
            return False

    def hide(self):
        if self._hwnd and self._visible and _GLASS_USER32 is not None:
            try:
                _GLASS_USER32.ShowWindow(self._hwnd, self._SW_HIDE)
            except Exception:
                pass
        self._visible = False

    def _upload_bitmap(self, bmp, x, y):
        from System.Drawing import Color

        mem_dc = _GLASS_GDI32.CreateCompatibleDC(None)
        if not mem_dc:
            return False
        hbitmap = None
        old_obj = None
        try:
            hbitmap = bmp.GetHbitmap(Color.FromArgb(0, 0, 0, 0)).ToInt64()
            old_obj = _GLASS_GDI32.SelectObject(mem_dc, hbitmap)
            if not old_obj:
                return False
            pt_dst = _POINT(int(x), int(y))
            sz = _SIZE(int(bmp.Width), int(bmp.Height))
            pt_src = _POINT(0, 0)
            blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, alpha=255, AC_SRC_ALPHA
            return bool(
                _GLASS_USER32.UpdateLayeredWindow(
                    self._hwnd,
                    None,
                    ctypes.byref(pt_dst),
                    ctypes.byref(sz),
                    mem_dc,
                    ctypes.byref(pt_src),
                    0,
                    ctypes.byref(blend),
                    2,  # ULW_ALPHA
                )
            )
        finally:
            if old_obj:
                _GLASS_GDI32.SelectObject(mem_dc, old_obj)
            if hbitmap is not None:
                _GLASS_GDI32.DeleteObject(hbitmap)
            _GLASS_GDI32.DeleteDC(mem_dc)

    def sync(self, main_form, *, scale, dark, maximized, dragging=False):
        if sys.platform != "win32" or _GLASS_USER32 is None:
            return
        if main_form is None or getattr(main_form, "IsDisposed", False):
            self.hide()
            return
        try:
            main_hwnd = main_form.Handle.ToInt64()
            if maximized or not main_form.Visible or _GLASS_USER32.IsIconic(main_hwnd):
                self.hide()
                return
            w = int(main_form.Width)
            h = int(main_form.Height)
            if w <= 20 or h <= 20:
                self.hide()
                return
            if not self._ensure_form():
                return

            pad = max(16, int(round(SHADOW_HALO_PAD * scale)))
            radius = WINDOW_CORNER_RADIUS * scale
            sx = int(main_form.Left) - pad
            sy = int(main_form.Top) - pad
            tw = w + pad * 2
            th = h + pad * 2

            # During active resize drag (size changing rapidly), hide shadow to keep 60fps zero-hitch;
            # during window move drag (size unchanged), glide cached layered shadow in lockstep at 0.02ms!
            if dragging and self._last_size is not None and (w, h) != self._last_size:
                self.hide()
                return

            key = (w, h, radius, pad, bool(dark))
            if key != self._rendered_key:
                bmp = _build_rounded_shadow_bitmap(w, h, radius, pad, dark=bool(dark))
                try:
                    if not self._upload_bitmap(bmp, sx, sy):
                        self.hide()
                        return
                finally:
                    bmp.Dispose()
                self._rendered_key = key
                self._last_size = (w, h)

            flags = self._SWP_NOACTIVATE | self._SWP_NOOWNERZORDER | self._SWP_SHOWWINDOW
            if _GLASS_USER32.SetWindowPos(self._hwnd, main_hwnd, sx, sy, tw, th, flags):
                self._visible = True
        except Exception:
            self.hide()
            _LOGGER.debug("Could not update the shadow window", exc_info=True)

    def restack(self, main_form):
        if not self._visible or not self._hwnd or main_form is None or getattr(main_form, "IsDisposed", False):
            return
        try:
            main_hwnd = main_form.Handle.ToInt64()
            flags = self._SWP_NOMOVE | self._SWP_NOSIZE | self._SWP_NOACTIVATE | self._SWP_NOOWNERZORDER
            _GLASS_USER32.SetWindowPos(self._hwnd, main_hwnd, 0, 0, 0, 0, flags)
        except Exception:
            pass

    def dispose(self):
        self.hide()
        form = self._form
        self._form = None
        self._hwnd = None
        self._rendered_key = None
        self._last_size = None
        if form is not None:
            try:
                if not getattr(form, "IsDisposed", False):
                    form.Dispose()
            except Exception:
                pass


def _apply_acrylic_backdrop(
    form,
    hwnd,
    *,
    dark=True,
    dragging=False,
    maximized=False,
    use_app_backdrop=False,
    transparency_enabled=True,
):
    """Prepare the composition window or configure its compatible DWM backdrop."""
    if sys.platform != "win32" or not hwnd:
        return False
    is_win11 = _win_build_number() >= 22000
    solid_backing = not (use_app_backdrop or transparency_enabled)
    if form is not None and not getattr(form, "IsDisposed", False):
        try:
            from System.Drawing import Color, ColorTranslator

            if solid_backing:
                backing = ColorTranslator.FromHtml(THEME_BACKGROUNDS["dark" if dark else "light"])
                form.BackColor = backing
                webview_color = backing
            else:
                # The transparent WebView2 surface sits above the native backdrop.
                form.BackColor = Color.Black
                webview_color = Color.Transparent
            wv = getattr(form, "webview", None)
            if wv is not None:
                wv.DefaultBackgroundColor = webview_color
        except Exception:
            _LOGGER.debug("Could not set the WebView2 backdrop color", exc_info=True)
    try:
        dwmapi = ctypes.windll.dwmapi
        set_attr = dwmapi.DwmSetWindowAttribute
        set_attr.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        set_attr.restype = ctypes.c_long

        # Disable the opaque non-client sheet for the app composition surface.
        ncrp = ctypes.c_int(2 if is_win11 and not use_app_backdrop else 1)
        nc_ok = set_attr(hwnd, 2, ctypes.byref(ncrp), 4) >= 0

        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        dark_val = ctypes.c_int(1 if dark else 0)
        set_attr(hwnd, 20, ctypes.byref(dark_val), 4)

        if is_win11:
            # DWMWCP_ROUND = 2, DWMWCP_DONOTROUND = 1.
            corner_val = ctypes.c_int(1 if maximized else 2)
            set_attr(hwnd, 33, ctypes.byref(corner_val), 4)
            # Clear the system material set by pywebview when using the app brush.
            backdrop_val = ctypes.c_int(1 if use_app_backdrop or solid_backing else 3)
            system_ok = set_attr(hwnd, 38, ctypes.byref(backdrop_val), 4) >= 0

        if use_app_backdrop:
            # A standard CompositionBackdropBrush samples below the sprite in DWM.
            # The no-redirection window does not need extended frame margins or WCA.
            return nc_ok

        extend = dwmapi.DwmExtendFrameIntoClientArea
        extend.argtypes = [wintypes.HWND, ctypes.POINTER(_MARGINS)]
        extend.restype = ctypes.c_long
        margin = 0 if solid_backing else -1
        margins = _MARGINS(margin, margin, margin, margin)
        extend_ok = extend(hwnd, ctypes.byref(margins)) >= 0

        if is_win11:
            return extend_ok and system_ok

        set_wca = ctypes.windll.user32.SetWindowCompositionAttribute
        set_wca.argtypes = [wintypes.HWND, ctypes.POINTER(_WINDOWCOMPOSITIONATTRIBDATA)]
        set_wca.restype = wintypes.BOOL
        if solid_backing:
            policy = _ACCENT_POLICY(_ACCENT_DISABLED, 0, 0, 0)
        elif dragging:
            policy = _ACCENT_POLICY(_ACCENT_ENABLE_BLURBEHIND, _ACCENT_FLAG_RESPECT_RGN, 0, 0)
        else:
            tint = _ACRYLIC_TINT_DARK if dark else _ACRYLIC_TINT_LIGHT
            policy = _ACCENT_POLICY(_ACCENT_ENABLE_ACRYLICBLURBEHIND, _ACCENT_FLAG_COLOR_AND_RGN, tint, 0)
        data = _WINDOWCOMPOSITIONATTRIBDATA(
            _WCA_ACCENT_POLICY,
            ctypes.addressof(policy),
            ctypes.sizeof(policy),
        )
        wca_ok = bool(set_wca(hwnd, ctypes.byref(data)))
        return nc_ok and extend_ok and wca_ok
    except Exception:
        _LOGGER.debug("Could not configure the native backdrop", exc_info=True)
        return False


class _CompositionBackdrop:
    """Own the application composition target for the current HWND."""

    def __init__(self):
        self._target = None
        self._hwnd = None
        self._sync_key = None
        self._module = None
        self._failed = False

    @property
    def active(self):
        return self._target is not None and not getattr(self._target, "IsDisposed", True)

    def ensure_and_sync(self, hwnd, width, height, *, radius_px, maximized):
        if sys.platform != "win32" or not hwnd or self._failed:
            return False
        if width <= 0 or height <= 0:
            return self.active
        wuc_mod = _ensure_wuc_types()
        if wuc_mod is None:
            self._failed = True
            return False
        self._module = wuc_mod
        try:
            from System import IntPtr

            if self._target is None or getattr(self._target, "IsDisposed", True) or self._hwnd != int(hwnd):
                self.dispose()
                self._target = wuc_mod.AppBackdropTarget(IntPtr(int(hwnd)))
                self._hwnd = int(hwnd)
            sync_key = (
                int(width),
                int(height),
                float(radius_px),
                bool(maximized),
            )
            if sync_key != self._sync_key:
                self._target.Sync(*sync_key)
                self._sync_key = sync_key
            return True
        except Exception:
            _LOGGER.debug("Could not update the application composition target", exc_info=True)
            self.dispose()
            self._failed = True
            return False

    def dispose(self):
        target = self._target
        self._target = None
        self._hwnd = None
        self._sync_key = None
        if target is not None:
            try:
                target.Dispose()
            except Exception:
                pass

    def shutdown(self):
        self.dispose()
        module = self._module
        self._module = None
        if module is not None:
            try:
                module.AppBackdropTarget.ShutdownDispatcherQueue()
            except Exception:
                _LOGGER.debug("Could not shut down the composition dispatcher", exc_info=True)


class DesktopApi:
    """Bridge API exposed to the React frontend via window.pywebview.api."""

    def __init__(self):
        self._lock = threading.RLock()
        self._task_lock = None
        self._testing_model = False
        self._window = None
        self._allow_close = False
        self._is_maximized = False
        self._saved_normal_bounds = None
        self._is_dragging = False
        self._drag_guard_bound = False
        self._backdrop_closed = False
        self._syncing_backdrop = False
        self._last_rgn_key = None
        self._last_dpi_scale = None
        self._native_material = "pending"
        self._user_pref_handler = None
        self._wuc_backdrop = _CompositionBackdrop()
        self._shadow_halo = _RoundedShadowHalo()

        self.process = None
        self._subtitle_workspace = None
        self._score_workspace = None
        self._catalog_reads = 0
        self._library_bridge = None
        self.job_dir = None
        self.cancel_requested = False
        self.close_when_finished = False
        self.status_before_run = None
        self.waiting_for_resume_status = False
        self.last_status = None
        self._recovery_cache = None
        self.footer_notice = "每次运行会在输出目录创建独立的任务文件夹。"
        self.log_reader = IncrementalLogReader()

        try:
            self._load_preferences()
        except OSError:
            # Keep a usable window frame while the frontend offers to retry.
            self._preferences = normalize_preferences()
            self._saved_preferences = None
            self._library_bridge = VirtualLibraryBridge(APP_DIR, "")

    def _load_preferences(self):
        saved, damaged = _read_preferences()
        self._preferences = normalize_preferences(saved, autofill_installation=True)
        if self._library_bridge is not None:
            self._library_bridge.close()
        self._library_bridge = VirtualLibraryBridge(APP_DIR, self._preferences.get("installation"))
        if damaged is not None:
            self.footer_notice = "界面设置文件已损坏。本次先用默认设置，更改设置时将备份原文件。"
        last_job = saved.get("last_job")
        if isinstance(last_job, str) and last_job:
            try:
                previous = Path(last_job).resolve()
                status = _load_task_status(previous)
                if status.get("state") in FINAL_STATES:
                    self.job_dir = previous
                    self.last_status = status
                    self.footer_notice = f"任务文件夹  {previous.name}"
            except (OSError, RuntimeError, ValueError):
                pass
        self._saved_preferences = self._preference_snapshot()

    def attach_window(self, window):
        self._window = window

    @property
    def log_path(self):
        return (self.job_dir / WORK_DIR / LOG_NAME) if self.job_dir is not None else None

    def _result_directory(self):
        if self.job_dir is None:
            return None
        verified = (self.last_status or {}).get("drp")
        if not isinstance(verified, str) or not verified:
            return None
        output = self.job_dir / "成品"
        try:
            file = Path(verified)
            if file.suffix.lower() == ".drp" and file.is_relative_to(output) and file.is_file():
                return output
        except (OSError, ValueError):
            return None
        return None

    def _recovery_action(self):
        # Polling must not repeatedly parse a many-episode input manifest.
        # A real resume always calls recovery_options again under the lock.
        files = (self.job_dir / "status.json", self.job_dir / SNAPSHOT_PATH,
                 self.job_dir / WORK_DIR / "job.json")
        try:
            identity = (self.job_dir, tuple((s.st_ino, s.st_mtime_ns, s.st_size)
                                           for s in (p.stat() for p in files)))
        except OSError:
            self._recovery_cache = None
            return None
        if self._recovery_cache and self._recovery_cache[0] == identity:
            return self._recovery_cache[1]
        recovery = recovery_options(self.job_dir)
        action = {"flag": recovery[0], "label": RECOVERY_LABELS[recovery[0]]} if recovery else None
        self._recovery_cache = (identity, action)
        return action

    def _build_snapshot(self, *, include_log=False, log_offset=None):
        busy = self.process is not None
        has_job = self.job_dir is not None and self.job_dir.is_dir()
        status = self.last_status if isinstance(self.last_status, dict) else {}

        raw_state = status.get("state") if status else "idle"
        if not isinstance(raw_state, str) or not raw_state:
            raw_state = "running" if busy else "idle"

        if self.cancel_requested and raw_state not in FINAL_STATES:
            state_label = "正在安全停止"
        else:
            state_label = STATE_LABELS.get(raw_state, raw_state)

        message = str(status.get("message") or ("完成任务设置后即可运行。" if raw_state == "idle" else ""))
        ratio = status.get("progress", 0)
        progress = float(min(100, max(0, ratio))) if type(ratio) in (int, float) else 0.0

        raw_episodes = status.get("episodes")
        episodes = (
            [episode_entry(idx, item) for idx, item in enumerate(raw_episodes) if isinstance(item, dict)]
            if isinstance(raw_episodes, list)
            else []
        )

        result_dir = self._result_directory() if has_job else None
        recovery_action = self._recovery_action() if has_job and not busy else None

        snapshot = {
            "busy": busy,
            "cancelRequested": self.cancel_requested,
            "waitingForResumeStatus": self.waiting_for_resume_status,
            "closeWhenFinished": self.close_when_finished,
            "jobDir": str(self.job_dir) if self.job_dir is not None else None,
            "jobDirName": self.job_dir.name if self.job_dir is not None else None,
            "state": raw_state,
            "stateLabel": state_label,
            "message": message,
            "progress": progress,
            "episodes": episodes,
            "hasResultDir": result_dir is not None,
            "hasLogFile": bool(has_job and self.log_path is not None and self.log_path.is_file()),
            "drpPath": status.get("drp") if isinstance(status.get("drp"), str) else None,
            "recoveryAction": recovery_action,
            "footerNotice": self.footer_notice,
        }
        if include_log:
            snapshot["log"] = self.log_reader.read_chunk(self.log_path, requested_offset=log_offset)
        return snapshot

    def _preference_snapshot(self):
        payload = dict(self._preferences)
        if self.job_dir is not None:
            payload["last_job"] = str(self.job_dir)
        return payload

    def _persist_preferences(self, values=None):
        if self._saved_preferences is None:
            return "尚未读到原有设置，请重试加载。原文件已保留。"
        if isinstance(values, dict):
            self._preferences = normalize_preferences({**self._preferences, **values})
        current = self._preference_snapshot()
        changes = {k: v for k, v in current.items() if self._saved_preferences.get(k) != v}
        if not changes:
            return ""
        try:
            # Settings are replaced atomically. Lock a stable, separate file.
            with _desktop_lock("界面设置.lock", retries=15):
                saved, damaged = _read_preferences()
                if damaged is not None:
                    backup = SETTINGS_PATH.with_name(f"{SETTINGS_PATH.stem}.损坏-{uuid4().hex}.bak")
                    with backup.open("xb") as stream:
                        stream.write(damaged)
                        stream.flush()
                        os.fsync(stream.fileno())
                # Only overlay values this window actually changed. Keep other
                # windows' newer edits and last task even after repeated saves.
                payload = normalize_preferences({**self._preferences, **saved})
                last = saved.get("last_job")
                if isinstance(last, str) and _saved_path(last):
                    payload["last_job"] = last
                write_json(SETTINGS_PATH, {**payload, **changes})
                self._saved_preferences = current
        except (OSError, UnicodeError) as error:
            return f"无法保存界面设置。{error}"
        return ""

    # === Core State & Settings API ===

    def _current_environment(self):
        return probe_environment(
            self._preferences.get("installation", ""),
            self._preferences.get("resolve_home", ""),
        )

    def get_initial_state(self):
        with self._lock:
            if self._saved_preferences is None:
                try:
                    self._load_preferences()
                except OSError as error:
                    raise RuntimeError(f"暂时无法读取界面设置，请检查文件权限后重试。{error}") from error
            self.log_reader.reset()
            env = self._current_environment()
            return {
                "version": APP_VERSION,
                "preferences": dict(self._preferences),
                "environment": env,
                "runtime": self._build_snapshot(include_log=True, log_offset=0),
                "windowState": {"isMaximized": self._is_maximized},
            }

    def save_preferences(self, values):
        with self._lock:
            if self._allow_close:
                return {"ok": True}
            err = self._persist_preferences(values)
            env = self._current_environment()
            if err:
                return {"ok": False, "error": err, "environment": env}
            return {"ok": True, "environment": env}

    def probe_environment(self, installation="", resolve_home=""):
        return probe_environment(installation, resolve_home)

    def test_model_api(self, payload):
        """Probe only the form the user submitted, without persisting a key or locking the UI."""
        with self._lock:
            if self._allow_close or self.close_when_finished:
                return {"ok": False, "error": "工作台正在关闭。"}
            if self._testing_model:
                return {"ok": False, "error": "正在测试模型连接，请稍候。"}
            if self.process is not None or self._request_score("status")["busy"]:
                return {"ok": False, "error": "请等剪辑或配乐音效任务完成后再测试模型 API。"}
            self._testing_model = True
        try:
            return model_api.test_connection(APP_DIR, payload)
        except Exception:
            # A transport exception can include the submitted URL, headers or key.
            return {"ok": False, "error": "连接测试未完成，请检查协议、服务地址、模型和密钥。"}
        finally:
            with self._lock:
                self._testing_model = False

    def save_model_api(self, payload):
        with self._lock:
            if self._testing_model:
                return {"ok": False, "error": "正在测试模型连接，请稍后再保存。"}
            if self._allow_close or self.close_when_finished:
                return {"ok": False, "error": "工作台正在关闭。"}
            if self.process is not None or self._request_score("status")["busy"]:
                return {"ok": False, "error": "请等剪辑或配乐音效任务完成后再更改模型 API。"}
            try:
                model_api.save(APP_DIR, payload)
            except ValueError as error:
                return {"ok": False, "error": str(error)}
            except OSError:
                return {"ok": False, "error": "无法保存模型 API 配置，请检查便携目录的写入权限。"}
            return {"ok": True, "environment": self._current_environment()}

    # === Native File / Folder Pickers ===

    def _run_on_ui_thread(self, fn):
        form = getattr(self._window, "native", None)
        if form is None or getattr(form, "IsDisposed", False) or not getattr(form, "IsHandleCreated", True):
            return None
        if not getattr(form, "InvokeRequired", False):
            return fn()
        from System import Func, Object

        box = {}

        def _wrapped():
            try:
                box["value"] = fn()
            except Exception as exc:
                box["error"] = exc
            return None

        form.Invoke(Func[Object](_wrapped))
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def pick_path(self, field_key, picker, current_value=""):
        if field_key not in PATH_TYPES:
            return {"ok": False, "error": f"未知字段：{field_key}"}
        if self._window is None:
            return {"ok": False, "error": "窗口尚未就绪。"}

        import webview

        prior = (current_value or "").strip().strip('"')
        initial_dir = ""
        if prior:
            try:
                candidate = Path(prior)
                folder = candidate if candidate.is_dir() else candidate.parent
                if folder.is_dir():
                    initial_dir = str(folder)
            except OSError:
                initial_dir = ""
        if not initial_dir:
            initial_dir = _fallback_dialog_dir()

        dialog_type = webview.FileDialog.FOLDER if picker == "directory" else webview.FileDialog.OPEN
        file_types = ()
        if picker != "directory":
            file_types = FILE_TYPES.get(field_key, ()) + ("所有文件 (*.*)",)

        try:
            selected = self._run_on_ui_thread(
                lambda: self._window.create_file_dialog(
                    dialog_type,
                    directory=initial_dir,
                    allow_multiple=False,
                    file_types=file_types,
                )
            )
        except Exception as error:
            return {"ok": False, "error": str(error)}

        if not selected:
            return {"ok": True, "path": None, "cancelled": True}

        picked = selected[0] if isinstance(selected, (list, tuple)) else str(selected)
        return {"ok": True, "path": str(Path(picked)), "cancelled": False}

    # === Job Execution, Recovery, Safe Stop & Polling ===

    def _release_idle_lock(self):
        if self._task_lock is not None and self.process is None and not self._subtitle_busy():
            self._task_lock.close()
            self._task_lock = None

    @contextmanager
    def _submission(self, acquire=True):
        """Serialize starts across windows. Score has its own durable registration."""
        if acquire and self._task_lock is None:
            try:
                self._task_lock = _desktop_lock("工作台提交.lock")
            except OSError as error:
                yield f"无法提交任务。请确认其他工作台窗口没有正在运行的任务，且数据目录可写。{error}"
                return
        try:
            yield ""
        finally:
            self._release_idle_lock()

    def start_job(self, values):
        with self._lock, self._submission() as blocked:
            if blocked:
                return {"ok": False, "error": blocked}
            if self._catalog_reads:
                return {"ok": False, "error": "正在核对达芬奇时间线，请稍后再开始剪辑。"}
            if self._testing_model:
                return {"ok": False, "error": "正在测试模型连接，请稍后再开始剪辑。"}
            if self._allow_close or self.close_when_finished:
                return {"ok": False, "error": "工作台正在关闭。"}
            if self._subtitle_busy():
                return {"ok": False, "error": "字幕尾帧任务正在运行，请等它结束后再开始剪辑。"}
            if self.process is not None:
                return {
                    "ok": False,
                    "error": "当前已有剪辑任务正在运行。",
                    "environment": self._current_environment(),
                }
            score = self._request_score("status")
            if score["busy"]:
                return {"ok": False, "error": score.get("error") or "自动配乐音效任务正在运行，请等它结束后再开始剪辑。"}
            self._persist_preferences(values)
            env = self._current_environment()
            try:
                settings, runtime = validated_settings(self._preferences)
            except (OSError, ValueError) as error:
                return {"ok": False, "error": str(error), "environment": env}

            new_job = None
            try:
                new_job = allocate_job(settings["output_root"])
                (new_job / WORK_DIR).mkdir()
                settings["job_dir"] = str(new_job)
                write_json(new_job / SNAPSHOT_PATH, settings)
                self._start_worker(new_job, runtime)
            except OSError as error:
                if new_job:
                    self.job_dir = new_job
                    self.last_status = {"state": "failed", "progress": 0, "message": str(error), "episodes": []}
                    self.log_reader.reset()
                return {
                    "ok": False,
                    "error": str(error),
                    "environment": env,
                    "runtime": self._build_snapshot(include_log=True, log_offset=0),
                }
            return {
                "ok": True,
                "environment": env,
                "runtime": self._build_snapshot(include_log=True, log_offset=0),
            }

    def resume_job(self, values):
        with self._lock, self._submission() as blocked:
            if blocked:
                return {"ok": False, "error": blocked}
            if self._catalog_reads:
                return {"ok": False, "error": "正在核对达芬奇时间线，请稍后再继续剪辑。"}
            if self._testing_model:
                return {"ok": False, "error": "正在测试模型连接，请稍后再继续剪辑。"}
            if self._allow_close or self.close_when_finished:
                return {"ok": False, "error": "工作台正在关闭。"}
            if self._subtitle_busy():
                return {"ok": False, "error": "字幕尾帧任务正在运行，请等它结束后再继续剪辑。"}
            if self.process is not None:
                return {
                    "ok": False,
                    "error": "当前已有剪辑任务正在运行。",
                    "environment": self._current_environment(),
                }
            score = self._request_score("status")
            if score["busy"]:
                return {"ok": False, "error": score.get("error") or "自动配乐音效任务正在运行，请等它结束后再继续剪辑。"}
            if isinstance(values, dict):
                self._persist_preferences(values)
            env = self._current_environment()

            recovery = recovery_options(self.job_dir)
            if recovery is None:
                return {
                    "ok": False,
                    "error": "请重新载入有可续跑状态和完整记录的任务。",
                    "environment": env,
                    "runtime": self._build_snapshot(include_log=False),
                }

            flag, settings, job = recovery
            args = [flag]
            try:
                installation = settings.get("installation")
                if not isinstance(installation, str) or not installation:
                    raise ValueError("该任务缺少保存的本地组件目录。")
                runtime = application_path(installation) / RUNTIME_PATH
                if not runtime.is_file():
                    raise ValueError(f"该任务保存的语音识别运行环境不可用。\n{runtime}")
                if not JOB_SCRIPT.is_file():
                    raise ValueError(f"当前目录缺少剪辑程序。\n{JOB_SCRIPT}")

                if flag == "--resume-native" or not job.get("plan_only"):
                    saved_resolve = str(job.get("resolve_home") or "")
                    resolve = application_path(saved_resolve) if saved_resolve and flag == "--resume" else None
                    if resolve is None or not (resolve / "fusionscript.dll").is_file():
                        resolve_value = (self._preferences.get("resolve_home") or "").strip().strip('"')
                        if not resolve_value:
                            raise ValueError("请在运行环境中填写 Resolve 安装目录。")
                        resolve = application_path(resolve_value)
                    if not (resolve / "fusionscript.dll").is_file():
                        raise ValueError(f"请选择包含 fusionscript.dll 的 Resolve 安装目录。\n{resolve}")
                    args.extend(("--resolve-home", str(resolve)))
                self._start_worker(self.job_dir, runtime, args)
            except (OSError, ValueError, RuntimeError) as error:
                return {"ok": False, "error": str(error), "environment": env}

            return {
                "ok": True,
                "environment": env,
                "runtime": self._build_snapshot(include_log=True, log_offset=0),
            }

    def _start_worker(self, job_dir, runtime, recovery_args=()):
        previous_revision = read_json_version(job_dir / "status.json")[1] if recovery_args else None
        if recovery_args and previous_revision is None:
            raise OSError("当前无法确认任务状态。请重新载入任务后继续。")

        child_args = [
            str(runtime),
            "-E",
            "-s",
            "-B",
            "-X",
            "utf8",
            "-u",
            str(JOB_SCRIPT),
            "--settings",
            str(job_dir / SNAPSHOT_PATH),
            *recovery_args,
        ]
        log_file = job_dir / WORK_DIR / LOG_NAME
        with log_file.open("ab") as log:
            if recovery_args:
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log.write(f"\n[{stamp}] {RECOVERY_LABELS[recovery_args[0]]}\n".encode("utf-8"))
                log.flush()
            child = subprocess.Popen(
                child_args,
                cwd=APP_DIR,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        self.process = child
        self._recovery_cache = None
        self.job_dir = job_dir
        self.cancel_requested = False
        self.close_when_finished = False
        self.status_before_run = previous_revision
        self.waiting_for_resume_status = bool(recovery_args)
        self.log_reader.reset()

        message = "正在读取保存的任务记录。" if recovery_args else "正在读取任务设置和运行环境。"
        self.last_status = {"state": "starting", "progress": 0, "message": message, "episodes": []}
        save_error = self._persist_preferences()
        self.footer_notice = save_error or f"当前任务文件夹  {job_dir.name}"

    def _send_stop_request(self):
        try:
            (self.job_dir / WORK_DIR / "cancel.requested").touch(exist_ok=True)
        except OSError as error:
            return str(error)
        self.footer_notice = "已提交停止请求。当前步骤会先结束并保存工作记录。"
        return ""

    def request_stop(self):
        with self._lock:
            if self.process is None or self.cancel_requested:
                return {"ok": True, "runtime": self._build_snapshot(include_log=False)}
            if not self.waiting_for_resume_status:
                error = self._send_stop_request()
                if error:
                    return {"ok": False, "error": error}
            else:
                self.footer_notice = "收到本次启动状态后会提交停止请求。"
            self.cancel_requested = True
            return {"ok": True, "runtime": self._build_snapshot(include_log=False)}

    def poll_runtime(self, log_offset=0):
        should_close_now = False
        with self._lock:
            if self.process is not None and self.job_dir is not None:
                exit_code = self.process.poll()
                status, revision = read_json_version(self.job_dir / "status.json")
                if revision == self.status_before_run:
                    status = {}

                if exit_code is None:
                    if status:
                        if self.waiting_for_resume_status:
                            self.waiting_for_resume_status = False
                            if self.cancel_requested and status.get("state") not in FINAL_STATES:
                                err = self._send_stop_request()
                                if err:
                                    self.cancel_requested = False
                                    self.close_when_finished = False
                        self.last_status = status
                else:
                    self.process = None
                    self._release_idle_lock()
                    self.cancel_requested = False
                    self.waiting_for_resume_status = False
                    if status.get("state") not in FINAL_STATES:
                        message = f"剪辑程序已退出，退出码为 {exit_code}。请打开运行日志查看详细信息。"
                        status = {**status, "state": "failed", "message": message}
                    self.last_status = status
                    self.footer_notice = f"任务文件夹  {self.job_dir.name}"
                    if self.close_when_finished:
                        should_close_now = True

            snapshot = self._build_snapshot(include_log=True, log_offset=log_offset)

        if should_close_now:
            self._close_window_now()
        return snapshot

    # === Load Historical Task & Open Folder / Log ===

    def load_existing_task_path(self, folder_path):
        with self._lock:
            if self.process is not None or self._request_score("status")["busy"]:
                return {"ok": False, "error": "任务运行期间无法载入其他任务。"}
            if not folder_path:
                return {"ok": True, "cancelled": True}
            try:
                job_dir = Path(folder_path).resolve()
            except (OSError, RuntimeError) as error:
                return {"ok": False, "error": str(error)}
            status = _load_task_status(job_dir)
            if status.get("state") not in FINAL_STATES:
                return {"ok": False, "error": "任务仍在运行或记录不完整，请选择已结束或可安全续跑的任务目录。"}

            self.job_dir = job_dir
            self._recovery_cache = None
            self.last_status = status
            self.cancel_requested = False
            self.waiting_for_resume_status = False
            self.log_reader.reset()
            save_error = self._persist_preferences()
            self.footer_notice = save_error or f"已载入任务文件夹  {job_dir.name}"
            return {
                "ok": True,
                "cancelled": False,
                "runtime": self._build_snapshot(include_log=True, log_offset=0),
            }

    def load_existing_task(self, current_output_root=""):
        with self._lock:
            if self.process is not None or self._request_score("status")["busy"]:
                return {"ok": False, "error": "任务运行期间无法载入其他任务。"}
            if self._window is None:
                return {"ok": False, "error": "窗口尚未就绪。"}

            initial_dir = ""
            candidate = None
            if self.job_dir is not None:
                candidate = self.job_dir.parent
            elif current_output_root and current_output_root.strip():
                candidate = Path(current_output_root.strip().strip('"'))
            if candidate is not None:
                try:
                    if candidate.is_dir():
                        initial_dir = str(candidate)
                except OSError:
                    initial_dir = ""
            if not initial_dir:
                initial_dir = _fallback_dialog_dir()

        import webview

        try:
            selected = self._run_on_ui_thread(
                lambda: self._window.create_file_dialog(
                    webview.FileDialog.FOLDER,
                    directory=initial_dir,
                    allow_multiple=False,
                )
            )
        except Exception as error:
            return {"ok": False, "error": str(error)}

        if not selected:
            return {"ok": True, "cancelled": True}

        folder = selected[0] if isinstance(selected, (list, tuple)) else str(selected)
        return self.load_existing_task_path(folder)

    def _open_path(self, path):
        if path is None:
            return {"ok": False, "error": "当前没有可打开的任务目录或文件。"}
        try:
            os.startfile(str(path))
            return {"ok": True, "path": str(path)}
        except OSError as error:
            return {"ok": False, "error": f"{path}\n{error}"}

    def open_folder(self):
        with self._lock:
            target = self._result_directory() or self.job_dir
        return self._open_path(target)

    def open_log_file(self):
        with self._lock:
            target = self.log_path
        if target is None or not target.is_file():
            return {"ok": False, "error": "当前任务尚未生成运行日志文件。"}
        return self._open_path(target)

    def workspace_script_request(self, action, payload=None):
        from engine.workspace_scripts import request
        return request(APP_DIR, action, payload)

    # === Real Drag-and-Drop Absolute Path Dispatch ===

    def handle_file_drop(self, event):
        if self._window is None or not isinstance(event, dict):
            return
        data_transfer = event.get("dataTransfer") or {}
        raw_files = data_transfer.get("files") or []
        items = []
        for entry in raw_files:
            if not isinstance(entry, dict):
                continue
            full_path = entry.get("pywebviewFullPath")
            if not isinstance(full_path, str) or not full_path:
                continue
            path_obj = Path(full_path)
            items.append(
                {
                    "path": str(path_obj),
                    "name": path_obj.name or full_path,
                    "isDir": path_obj.is_dir(),
                    "isFile": path_obj.is_file(),
                    "exists": path_obj.exists(),
                }
            )
        if not items:
            return

        client_x = event.get("clientX")
        client_y = event.get("clientY")
        payload = json.dumps(items, ensure_ascii=False)
        js = (
            f"window.__autoeditOnFileDrop && window.__autoeditOnFileDrop("
            f"{payload}, {json.dumps(client_x)}, {json.dumps(client_y)});"
        )
        try:
            self._window.run_js(js)
        except Exception:
            pass

    # === Frameless Window Controls & Windows 11 Native Polish ===

    def _hwnd(self):
        form = getattr(self._window, "native", None)
        if form is None or getattr(form, "IsDisposed", False):
            return None
        try:
            return form.Handle.ToInt64()
        except Exception:
            try:
                return form.Handle.ToInt32()
            except Exception:
                return None

    def _dpi_scale(self):
        hwnd = self._hwnd()
        if _USER32 is None or not hwnd:
            return 1.0
        try:
            return _USER32.GetDpiForWindow(hwnd) / 96.0
        except Exception:
            return 1.0

    def _sync_window_backdrop_and_shape(self, form, *, force_rgn=False, refresh_wca=False):
        """Update the backdrop on the native window's UI thread."""
        if (
            self._backdrop_closed
            or self._syncing_backdrop
            or form is None
            or form.IsDisposed
            or not form.IsHandleCreated
        ):
            return
        hwnd = self._hwnd()
        if not hwnd:
            return

        # SetWindowPos and SetWindowRgn can synchronously send more window messages.
        self._syncing_backdrop = True
        try:
            self._update_window_backdrop(form, hwnd, force_rgn=force_rgn, refresh_wca=refresh_wca)
        finally:
            self._syncing_backdrop = False

    def _update_window_backdrop(self, form, hwnd, *, force_rgn, refresh_wca):
        if _GLASS_USER32 is None or _GLASS_USER32.IsIconic(hwnd):
            self._shadow_halo.hide()
            return
        with self._lock:
            dark = self._preferences.get("ui_theme") != "light"
        scale = self._dpi_scale() or 1.0
        dpi_changed = scale != self._last_dpi_scale
        self._last_dpi_scale = scale
        is_win11 = _win_build_number() >= 22000
        radius = WINDOW_CORNER_RADIUS * scale
        client = form.ClientSize
        if client.Width <= 0 or client.Height <= 0:
            self._shadow_halo.hide()
            return

        wuc_ok = False
        if not getattr(form, "UseRedirectionBitmap", True):
            was_active = self._wuc_backdrop.active
            wuc_ok = self._wuc_backdrop.ensure_and_sync(
                hwnd,
                client.Width,
                client.Height,
                radius_px=radius,
                maximized=self._is_maximized,
            )
            if wuc_ok and (refresh_wca or dpi_changed or not was_active):
                wuc_ok = _apply_acrylic_backdrop(
                    form,
                    hwnd,
                    dark=dark,
                    maximized=self._is_maximized,
                    use_app_backdrop=True,
                )
            if not wuc_ok:
                self._wuc_backdrop.dispose()
                form.RestoreRedirectionBitmap()
                hwnd = self._hwnd()
                if not hwnd:
                    return
                refresh_wca = True

        if wuc_ok:
            self._native_material = "app-composition"
        elif is_win11:
            if refresh_wca or dpi_changed or self._native_material == "pending":
                acrylic_ok = _apply_acrylic_backdrop(
                    form, hwnd, dark=dark, maximized=self._is_maximized
                )
                self._native_material = "system-acrylic" if acrylic_ok else "solid"
                if not acrylic_ok:
                    _apply_acrylic_backdrop(
                        form, hwnd, dark=dark, maximized=self._is_maximized, transparency_enabled=False
                    )
            self._shadow_halo.hide()
            return
        else:
            width, height = form.Width, form.Height
            rgn_key = (hwnd, width, height, radius, self._is_maximized)
            rgn_changed = force_rgn or rgn_key != self._last_rgn_key
            if rgn_changed:
                rgn_ok = _apply_win10_round_rgn(
                    hwnd,
                    width,
                    height,
                    radius_px=radius,
                    maximized=self._is_maximized,
                )
                self._last_rgn_key = rgn_key if rgn_ok else None
            if refresh_wca or rgn_changed or dpi_changed:
                # The region must be in place before WCA so the accent follows the rounded HWND.
                translucent = self._last_rgn_key == rgn_key or self._is_maximized
                accent_ok = _apply_acrylic_backdrop(
                    form,
                    hwnd,
                    dark=dark,
                    dragging=self._is_dragging,
                    maximized=self._is_maximized,
                    transparency_enabled=translucent,
                )
                if translucent and not accent_ok:
                    _apply_acrylic_backdrop(form, hwnd, dark=dark, transparency_enabled=False)
                if not translucent or not accent_ok:
                    self._native_material = "solid"
                else:
                    self._native_material = "legacy-blur" if self._is_dragging else "legacy-acrylic"

        self._shadow_halo.sync(
            form,
            scale=scale,
            dark=dark,
            maximized=self._is_maximized,
            dragging=self._is_dragging,
        )

    def _sync_rounded_shape_and_shadow(self, form, *, force_rgn=False):
        self._sync_window_backdrop_and_shape(form, force_rgn=force_rgn, refresh_wca=False)

    def _unbind_system_events(self):
        handler = self._user_pref_handler
        self._user_pref_handler = None
        if handler is not None:
            try:
                from Microsoft.Win32 import SystemEvents

                SystemEvents.UserPreferenceChanged -= handler
            except Exception:
                pass

    def _bind_drag_guard(self, form):
        if self._drag_guard_bound or form is None or getattr(form, "IsDisposed", False):
            return
        self._drag_guard_bound = True

        def _on_resize_begin(_sender, _args):
            self._is_dragging = True
            if not self._wuc_backdrop.active and _win_build_number() < 22000:
                self._sync_window_backdrop_and_shape(form, refresh_wca=True)

        def _on_resize_end(_sender, _args):
            self._is_dragging = False
            refresh_fallback = not self._wuc_backdrop.active and _win_build_number() < 22000
            self._sync_window_backdrop_and_shape(form, refresh_wca=refresh_fallback)

        def _on_location_or_size(_sender, _args):
            self._sync_window_backdrop_and_shape(form, refresh_wca=False)

        def _on_activated(_sender, _args):
            self._shadow_halo.restack(form)

        def _on_user_preference_changed(_sender, _args):
            if self._backdrop_closed or form.IsDisposed or not form.IsHandleCreated:
                return

            def _refresh_on_ui():
                if self._backdrop_closed or form.IsDisposed or not form.IsHandleCreated:
                    return
                self._sync_window_backdrop_and_shape(form, refresh_wca=True)

            try:
                from System import Action

                form.BeginInvoke(Action(_refresh_on_ui))
            except Exception:
                pass

        def _on_handle_created(_sender, _args):
            self._sync_window_backdrop_and_shape(form, refresh_wca=True)

        def _on_handle_destroyed(_sender, _args):
            self._last_rgn_key = None
            self._last_dpi_scale = None
            self._native_material = "pending"
            self._wuc_backdrop.dispose()
            self._shadow_halo.dispose()

        def _on_closed(_sender, _args):
            if self._backdrop_closed:
                return
            self._backdrop_closed = True
            self._unbind_system_events()
            self._wuc_backdrop.shutdown()
            self._shadow_halo.dispose()

        for name, handler in (
            ("ResizeBegin", _on_resize_begin),
            ("ResizeEnd", _on_resize_end),
            ("LocationChanged", _on_location_or_size),
            ("SizeChanged", _on_location_or_size),
            ("DpiChanged", _on_location_or_size),
            ("VisibleChanged", _on_location_or_size),
            ("Activated", _on_activated),
            ("HandleCreated", _on_handle_created),
            ("HandleDestroyed", _on_handle_destroyed),
            ("FormClosed", _on_closed),
            ("Disposed", _on_closed),
        ):
            try:
                event = getattr(form, name)
                event += handler
            except Exception:
                _LOGGER.debug("Could not bind the native window event %s", name, exc_info=True)

        if sys.platform == "win32":
            try:
                from Microsoft.Win32 import SystemEvents, UserPreferenceChangedEventHandler

                handler = UserPreferenceChangedEventHandler(_on_user_preference_changed)
                SystemEvents.UserPreferenceChanged += handler
                self._user_pref_handler = handler
            except Exception:
                self._user_pref_handler = None

    def get_desktop_backdrop(self):
        return {
            "ok": True,
            "mode": "acrylic",
            "nativeMaterial": self._native_material,
            "osBuild": _win_build_number(),
        }

    def apply_initial_window_geometry(self):
        """Restore exact frameless bounds (1180x760), apply 24px rounded live glass, and attach feathered SDF shadow halo."""
        if self._window is None:
            return

        def _configure():
            import System.Windows.Forms as WinForms
            from System.Drawing import Rectangle, Size

            form = getattr(self._window, "native", None)
            if form is None or getattr(form, "IsDisposed", False):
                return
            scale = self._dpi_scale()
            work = WinForms.Screen.FromControl(form).WorkingArea
            min_w = min(work.Width, int(MIN_WINDOW_SIZE[0] * scale))
            min_h = min(work.Height, int(MIN_WINDOW_SIZE[1] * scale))
            target_w = min(work.Width, max(min_w, int(DEFAULT_WINDOW_SIZE[0] * scale)))
            target_h = min(work.Height, max(min_h, int(DEFAULT_WINDOW_SIZE[1] * scale)))
            x = work.X + max(0, (work.Width - target_w) // 2)
            y = work.Y + max(0, (work.Height - target_h) // 2)
            form.MinimumSize = Size(min_w, min_h)
            form.Bounds = Rectangle(x, y, target_w, target_h)
            self._saved_normal_bounds = (x, y, target_w, target_h)
            self._bind_drag_guard(form)
            self._sync_window_backdrop_and_shape(form, force_rgn=True, refresh_wca=True)

        try:
            self._run_on_ui_thread(_configure)
        except Exception:
            pass

    def window_set_theme(self, theme):
        mode = "light" if theme == "light" else "dark"
        with self._lock:
            if self._allow_close:
                return {"ok": True}
            self._preferences["ui_theme"] = mode
            window = self._window
        if window is None:
            return {"ok": True}
        form = getattr(window, "native", None)
        if form is not None:
            def _apply():
                self._sync_window_backdrop_and_shape(form, refresh_wca=True)

            try:
                self._run_on_ui_thread(_apply)
            except Exception:
                pass
        return {"ok": True}

    def window_minimize(self):
        if self._window is not None:
            self._window.minimize()
        return {"ok": True}

    def window_toggle_maximize(self):
        if self._window is None:
            return {"ok": True, "isMaximized": False}
        form = getattr(self._window, "native", None)
        if form is None:
            return {"ok": True, "isMaximized": self._is_maximized}

        def _toggle():
            import System.Windows.Forms as WinForms
            from System.Drawing import Rectangle, Size

            if not self._is_maximized:
                self._saved_normal_bounds = (form.Left, form.Top, form.Width, form.Height)
                work = WinForms.Screen.FromControl(form).WorkingArea
                self._is_maximized = True
                try:
                    form.Bounds = work
                except Exception:
                    self._is_maximized = False
                    raise
            else:
                self._is_maximized = False
                try:
                    if self._saved_normal_bounds is not None:
                        x, y, w, h = self._saved_normal_bounds
                        form.Bounds = Rectangle(x, y, w, h)
                    else:
                        scale = self._dpi_scale()
                        form.Size = Size(
                            int(DEFAULT_WINDOW_SIZE[0] * scale), int(DEFAULT_WINDOW_SIZE[1] * scale)
                        )
                        form.CenterToScreen()
                except Exception:
                    self._is_maximized = True
                    raise

            self._sync_window_backdrop_and_shape(form, force_rgn=True, refresh_wca=True)
            return self._is_maximized

        try:
            state = bool(self._run_on_ui_thread(_toggle))
            return {"ok": True, "isMaximized": state}
        except Exception as error:
            return {"ok": False, "error": str(error), "isMaximized": self._is_maximized}

    def window_start_drag(self):
        if _USER32 is None or self._window is None:
            return {"ok": True, "isMaximized": self._is_maximized}
        form = getattr(self._window, "native", None)
        if form is None:
            return {"ok": True, "isMaximized": self._is_maximized}

        def _begin_drag():
            if not _primary_mouse_button_down():
                return self._is_maximized

            pt = _POINT()
            _USER32.GetCursorPos(ctypes.byref(pt))
            if self._is_maximized:
                import System.Windows.Forms as WinForms
                from System.Drawing import Rectangle

                work = WinForms.Screen.FromControl(form).WorkingArea
                old_width = max(1, form.Width)
                ratio = max(0.1, min(0.9, (pt.x - form.Left) / old_width))
                scale = self._dpi_scale()
                if self._saved_normal_bounds is not None:
                    _, _, w, h = self._saved_normal_bounds
                else:
                    w = min(work.Width, int(DEFAULT_WINDOW_SIZE[0] * scale))
                    h = min(work.Height, int(DEFAULT_WINDOW_SIZE[1] * scale))
                min_x = work.Left - w + int(120 * scale)
                max_x = work.Right - int(120 * scale)
                new_x = max(min_x, min(max_x, int(pt.x - w * ratio)))
                new_y = max(
                    work.Top - int(WINDOW_SHADOW_PAD * scale),
                    int(pt.y - int((22 + WINDOW_SHADOW_PAD) * scale)),
                )

                self._is_maximized = False
                try:
                    form.Bounds = Rectangle(new_x, new_y, w, h)
                except Exception:
                    self._is_maximized = True
                    raise
                self._sync_window_backdrop_and_shape(form, force_rgn=True, refresh_wca=True)

            hwnd = form.Handle.ToInt64()
            _USER32.ReleaseCapture()
            lparam = ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)
            # WM_SYSCOMMAND = 0x0112, SC_MOVE | HTCAPTION = 0xF012 (avoids double DragDetect lag)
            _USER32.PostMessageW(hwnd, 0x0112, 0xF012, lparam)
            return self._is_maximized

        try:
            state = bool(self._run_on_ui_thread(_begin_drag))
            return {"ok": True, "isMaximized": state}
        except Exception:
            return {"ok": True, "isMaximized": self._is_maximized}

    def window_start_resize(self, edge):
        if _USER32 is None or self._window is None or self._is_maximized:
            return {"ok": True}
        wmsz = _WMSZ_BY_EDGE.get(edge)
        if wmsz is None:
            return {"ok": False, "error": "无效缩放方向"}
        form = getattr(self._window, "native", None)
        if form is None:
            return {"ok": True}

        def _begin_resize():
            # Guard against micro-click release before IPC arrives (avoids sticky keyboard-resize mode)
            if not _primary_mouse_button_down():
                return
            pt = _POINT()
            _USER32.GetCursorPos(ctypes.byref(pt))
            hwnd = form.Handle.ToInt64()
            _USER32.ReleaseCapture()
            lparam = ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)
            # Native DWM/Win32 modal resize loop: atomic opposite-edge anchoring + WinForms MinimumSize
            _USER32.PostMessageW(hwnd, 0x0112, 0xF000 | wmsz, lparam)

        try:
            self._run_on_ui_thread(_begin_resize)
        except Exception:
            pass
        return {"ok": True}

    def _subtitle_busy(self):
        client = self._subtitle_workspace
        return bool(client and client.busy and client.process and client.process.poll() is None)

    def _subtitle_client(self):
        if self._subtitle_workspace is None:
            app_path = str(APP_DIR)
            if app_path not in sys.path:
                sys.path.insert(0, app_path)
            from engine.subtitle_workspace import SubtitleWorkspace
            self._subtitle_workspace = SubtitleWorkspace(APP_DIR)
        return self._subtitle_workspace

    def _shared_score_context(self, component, home, refresh):
        with self._lock:
            if self._allow_close or self.close_when_finished:
                raise RuntimeError("工作台正在关闭。")
            client = self._subtitle_client()
        result = client.request("score_context", {"refresh": refresh}, str(component), str(home))
        if not result.get("ok"):
            raise RuntimeError(result.get("error") or "无法读取达芬奇时间线。")
        return result["data"]

    def _finish_catalog_read(self):
        with self._lock:
            self._catalog_reads -= 1
            if self._allow_close and not self._catalog_reads and self._subtitle_workspace:
                self._subtitle_workspace.close()

    @staticmethod
    def _score_error(message, activity=None):
        activity = activity or {}
        return {"ok": False, "error": message, "busy": bool(activity.get("busy")),
                "active_job_id": activity.get("active_job_id"),
                **({"status_unknown": True} if activity.get("status_unknown") else {})}

    def _score_needs_stop(self):
        status = self._request_score("status")
        # Never offer to cancel a process we could not identify. Closing this
        # idle window leaves any independently running worker untouched.
        return status["busy"] and not (status.get("status_unknown") and not status.get("active_job_id"))

    def _request_score(self, action, payload=None, installation="", resolve_home=""):
        try:
            with self._lock:
                if self._score_workspace is None:
                    app_path = str(APP_DIR)
                    if app_path not in sys.path:
                        sys.path.insert(0, app_path)
                    from engine.score_workspace import ScoreWorkspace
                    self._score_workspace = ScoreWorkspace(APP_DIR)
                    if (APP_DIR / "subtitle_kit/app/resolve_kit/service.py").is_file():
                        self._score_workspace.context_reader = self._shared_score_context
                workspace = self._score_workspace
            return workspace.request(action, payload, installation, resolve_home)
        except ImportError:
            return self._score_error("自动配乐音效组件缺失，请完整合入当前更新包。")
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            return self._score_error(str(error), {"busy": True, "status_unknown": True})

    def score_workspace_request(self, action, payload=None):
        with self._lock:
            if action not in ("context", "overview", "start"):
                return self._request_score(action, payload)
            if self._allow_close or self.close_when_finished:
                return self._score_error("工作台正在关闭。", self._request_score("status"))
            if self.process is not None:
                return self._score_error("请等当前剪辑任务结束后再使用自动配乐音效。", self._request_score("status"))
            if self._subtitle_busy():
                return self._score_error("请等字幕尾帧任务结束后再使用自动配乐音效。", self._request_score("status"))
            if payload is not None and not isinstance(payload, dict):
                return self._score_error("配乐音效操作参数无效。", self._request_score("status"))
            options = dict(payload or {})
            installation = options.pop("installation", self._preferences.get("installation"))
            resolve_home = options.pop("resolve_home", self._preferences.get("resolve_home"))
            if any(value is not None and not isinstance(value, str) for value in (installation, resolve_home)):
                return self._score_error("请用路径文本设置本地组件和 Resolve 安装目录。", self._request_score("status"))
            installation = (installation or "").strip().strip('"').strip() or default_installation()
            resolve_home = (resolve_home or "").strip().strip('"').strip() or default_resolve_home()
            if action == "start":
                if self._catalog_reads:
                    return self._score_error("正在核对达芬奇时间线，请稍后再开始配乐音效。")
                if self._testing_model:
                    return self._score_error("正在测试模型连接，请稍后再开始配乐音效。", self._request_score("status"))
                with self._submission() as blocked:
                    if blocked:
                        return self._score_error(blocked)
                    return self._request_score(action, options, installation, resolve_home)
            self._catalog_reads += 1
        # Resolve context can wait on a subprocess. Keep the host responsive to other views and window controls.
        try:
            return self._request_score(action, options, installation, resolve_home)
        finally:
            self._finish_catalog_read()

    def virtual_library_request(self, action, payload=None):
        if self._allow_close or self.close_when_finished:
            return self._library_bridge.error("工作台正在关闭。")
        # Never hold the desktop lock over a native dialog or library I/O.
        return self._library_bridge.request(action, payload, self._window, self._run_on_ui_thread)

    def subtitle_workspace(self, action, payload=None):
        browsing = {"overview", "timeline_details", "parse_script"}
        writes = {"start", "commit", "retry", "adjust_tail", "acknowledge_save"}
        actions = browsing | writes | {"poll", "recent", "cancel", "cues", "save_cue", "thumb"}
        if action not in actions or (payload is not None and not isinstance(payload, dict)):
            return {"ok": False, "busy": self._subtitle_busy(), "error": "字幕尾帧操作参数无效。"}
        with self._lock, self._submission(action in writes) as blocked:
            if blocked:
                return {"ok": False, "busy": self._subtitle_busy(), "error": blocked}
            if self._allow_close or self.close_when_finished:
                return {"ok": False, "busy": self._subtitle_busy(), "error": "工作台正在关闭。"}
            if action in browsing or action in writes:
                if self._catalog_reads and action not in browsing:
                    return {"ok": False, "busy": False, "error": "正在核对达芬奇时间线，请稍后再提交。"}
                if self.process is not None:
                    return {"ok": False, "busy": False, "error": "请等当前剪辑任务结束后再使用达芬奇。"}
                score = self._request_score("status")
                if score["busy"]:
                    return {"ok": False, "busy": self._subtitle_busy(),
                            "error": score.get("error") or "请等自动配乐音效任务结束后再使用达芬奇。"}
            try:
                client = self._subtitle_client()
                args = action, payload or {}, self._preferences.get("installation"), self._preferences.get("resolve_home")
                if action not in browsing:
                    return client.request(*args)
                self._catalog_reads += 1
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                return {"ok": False, "busy": self._subtitle_busy(), "error": str(error)}
        try:
            return client.request(*args)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            return {"ok": False, "busy": self._subtitle_busy(), "error": str(error)}
        finally:
            self._finish_catalog_read()

    def window_request_close(self, values=None):
        with self._lock:
            if self._allow_close:
                return {"ok": True, "needsConfirm": False}
            if (self.close_when_finished or self.process is not None or self._subtitle_busy()
                    or self._score_needs_stop()):
                if isinstance(values, dict):
                    self._persist_preferences(values)
                if self.close_when_finished:
                    return {"ok": True, "needsConfirm": False, "alreadyStopping": True}
                return {"ok": True, "needsConfirm": True}
            self._close_window_now(values)
        return {"ok": True, "needsConfirm": False}

    def window_confirm_stop_and_close(self):
        with self._lock:
            if self._allow_close or self.close_when_finished:
                return {"ok": True, "runtime": self._build_snapshot(include_log=False)}
            if self._subtitle_busy():
                self.close_when_finished = True
                proc = self._subtitle_workspace.close()
                threading.Thread(target=self._watch_and_close, args=(proc,), daemon=True).start()
                return {"ok": True, "runtime": self._build_snapshot(include_log=False)}
            proc = self.process
            if proc is None:
                active_job_id = self._request_score("status")["active_job_id"]
                if active_job_id is not None:
                    result = self._request_score("cancel", {"job_id": active_job_id})
                    if not result["ok"]:
                        return result
                    if result["active_job_id"] == active_job_id:
                        self.close_when_finished = True
                        threading.Thread(target=self._watch_score_and_close, args=(active_job_id,),
                                         daemon=True).start()
                        return {"ok": True, "runtime": self._build_snapshot(include_log=False)}
            result = self.request_stop()
            if not result["ok"]:
                return result
            self.close_when_finished = True
            snapshot = self._build_snapshot(include_log=False)
            if proc is None:
                self._close_window_now()
            else:
                threading.Thread(target=self._watch_and_close, args=(proc,), daemon=True).start()
            return {"ok": True, "runtime": snapshot}

    def _watch_score_and_close(self, job_id):
        while True:
            with self._lock:
                if not self.close_when_finished or self._allow_close:
                    return
                activity = self._request_score("status")
                if activity["ok"] and activity["active_job_id"] != job_id:
                    self._close_window_now()
                    return
            time.sleep(0.25)

    def _watch_and_close(self, proc):
        try:
            proc.wait()
        except Exception:
            pass
        should_close = False
        with self._lock:
            if self.close_when_finished and (self.process is None or self.process is proc):
                self.process = None
                should_close = True
        if should_close:
            self._close_window_now()

    def _close_window_now(self, values=None):
        with self._lock:
            if self._allow_close:
                return
            self._allow_close = True
            self.close_when_finished = False
            self._library_bridge.close()
            if self._subtitle_workspace and not self._catalog_reads:
                self._subtitle_workspace.close()
            self._release_idle_lock()
            self._persist_preferences(values)
            window = self._window
        if window is not None:
            threading.Thread(target=self._safe_destroy, args=(window,), daemon=True).start()

    @staticmethod
    def _safe_destroy(window):
        try:
            window.destroy()
        except Exception:
            pass

    def handle_native_closing(self):
        with self._lock:
            if self._allow_close:
                return True
            if self.close_when_finished:
                return False
            busy = self.process is not None or self._subtitle_busy() or self._score_needs_stop()
            window = self._window
            if not busy:
                self._allow_close = True
                self._library_bridge.close()
                if self._subtitle_workspace and not self._catalog_reads:
                    self._subtitle_workspace.close()
                self._release_idle_lock()
                self._persist_preferences()
                return True
        if window is not None:
            threading.Thread(
                target=lambda: window.run_js(
                    "window.__autoeditRequestClose && window.__autoeditRequestClose();"
                ),
                daemon=True,
            ).start()
        return False


def _check_ui_files():
    """Check the entry page's actual Vite assets. Older updates can leave stale files beside them."""
    import hashlib
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlsplit

    class Entry(HTMLParser):
        def handle_starttag(self, tag, attrs):
            data = dict(attrs)
            if tag == "script" and "src" in data:
                scripts.append(data["src"])
            if tag == "link" and data.get("rel") in ("stylesheet", "modulepreload"):
                links.append(data.get("href"))

    index_html = UI_DIST / "index.html"
    if not index_html.is_file():
        raise FileNotFoundError(f"缺少前端页面文件：{index_html}")
    inventory_path = APP_DIR / "主要文件校验.json"
    inventory = read_json(inventory_path) if inventory_path.exists() else None
    base = UI_DIST.resolve()

    def verify(asset):
        if inventory is None:
            return
        key = "ui_dist/" + asset.relative_to(base).as_posix()
        row = inventory.get(key)
        if (not isinstance(row, dict) or row.get("bytes") != asset.stat().st_size
                or row.get("sha256") != hashlib.sha256(asset.read_bytes()).hexdigest()):
            raise ValueError(f"界面文件与本版校验清单不一致：{asset.name}")

    verify(index_html.resolve())
    scripts, links = [], []
    entry = Entry()
    entry.feed(index_html.read_text(encoding="utf-8-sig"))
    entry.close()
    if not scripts:
        raise ValueError("工作台页面缺少入口脚本。")
    for reference in scripts + links:
        parsed = urlsplit(reference or "")
        relative = Path(unquote(parsed.path))
        if parsed.scheme or parsed.netloc or relative.anchor or ".." in relative.parts:
            raise ValueError("工作台页面包含无效资源路径。")
        asset = (base / relative).resolve()
        if not asset.is_relative_to(base):
            raise ValueError("工作台页面包含无效资源路径。")
        if not asset.is_file() or not asset.stat().st_size:
            raise FileNotFoundError(f"缺失或损坏的界面资源：{asset.name}")
        verify(asset)
    if not JOB_SCRIPT.is_file():
        raise FileNotFoundError(f"缺少剪辑程序：{JOB_SCRIPT}")
    return index_html


def _prepare_webview_environment():
    if sys.platform == "win32":
        # WebView reads py2app's macOS override at import time. A stale
        # value on Windows can break startup before a window even exists.
        os.environ.pop("RESOURCEPATH", None)


def _ui_entry_path(index_html):
    # BottleServer treats '#' in an absolute directory name as a URL fragment
    # before selecting its web root. Resolve ui_dist relative to this entry script.
    return index_html.relative_to(APP_DIR).as_posix()


def run_startup_check():
    import webview  # noqa: F401

    _check_ui_files()
    api = DesktopApi()
    try:
        api.get_initial_state()
    finally:
        api._library_bridge.close()
    return 0


def run_webview_check():
    """Verify the packaged React page and WebView2 bridge without a visible window."""
    _prepare_webview_environment()
    from engine import webview2_runtime, workbench_check

    if sys.platform != "win32" or not webview2_runtime.runtime_version():
        return 1
    index_html = _ui_entry_path(_check_ui_files())
    _set_per_monitor_dpi_awareness()
    _install_noredir_browser_form()
    api = DesktopApi()
    try:
        return 0 if workbench_check.check(index_html, api) else 1
    finally:
        api._library_bridge.close()


def main(*, check_startup=False):
    _prepare_webview_environment()
    if check_startup:
        return run_startup_check()

    if sys.platform == "win32":
        _set_per_monitor_dpi_awareness()
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
        # pywebview chooses its Windows renderer when winforms is imported.
        # Finish provisioning before any GUI backend or user preferences load.
        from engine import webview2_runtime
        try:
            if not webview2_runtime.ready_to_open(
                __file__, restarted=sys.argv[1:] == [webview2_runtime.RESTART_FLAG]
            ):
                return 0
            try:
                index_html = _check_ui_files()
            except (OSError, RuntimeError, ValueError) as error:
                raise webview2_runtime.SetupError(
                    f"{error}\n请将本版更新包完整合入工作台目录，保留原来的任务和设置后再试。"
                ) from error
            from webview.platforms import winforms
            if not winforms.is_chromium:
                raise webview2_runtime.SetupError(
                    "已检测到 WebView2，但系统无法启用它。请检查 .NET Framework 4.6.2 或更高版本，"
                    "并在系统中修复 Microsoft Edge WebView2 运行时。"
                )
        except Exception as error:
            return webview2_runtime.startup_error(error)
    else:
        index_html = _check_ui_files()

    import webview
    from webview.dom import DOMEventHandler

    _install_noredir_browser_form()

    api = DesktopApi()
    initial_theme = api._preferences.get("ui_theme", DEFAULT_THEME)
    initial_bg = THEME_BACKGROUNDS.get(initial_theme, THEME_BACKGROUNDS["dark"])

    window = webview.create_window(
        APP_TITLE,
        url=_ui_entry_path(index_html),
        js_api=api,
        width=DEFAULT_WINDOW_SIZE[0],
        height=DEFAULT_WINDOW_SIZE[1],
        min_size=MIN_WINDOW_SIZE,
        frameless=True,
        transparent=True,
        easy_drag=False,
        shadow=False,
        text_select=True,
        background_color=initial_bg,
    )
    api.attach_window(window)

    def on_before_show():
        api.apply_initial_window_geometry()

    def on_loaded():
        api._library_bridge.start_once()
        try:
            window.dom.document.events.drop += DOMEventHandler(
                api.handle_file_drop,
                prevent_default=True,
                stop_propagation=False,
            )
        except Exception:
            pass

    window.events.before_show += on_before_show
    window.events.loaded += on_loaded
    window.events.closing += api.handle_native_closing

    icon_path = resolve_app_icon()
    try:
        webview.start(gui="edgechromium", http_server=True, icon=icon_path)
    finally:
        api._library_bridge.close()
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-ui"]:
        raise SystemExit(run_webview_check())
    raise SystemExit(main(check_startup=sys.argv[1:] == ["--check-startup"]))
