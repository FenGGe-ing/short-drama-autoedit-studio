"""Windows startup gate, before pywebview caches the choice of browser engine."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
from importlib.util import find_spec
from pathlib import Path
import re
import subprocess
import sys
import time


INSTALLER_PATH = Path('runtime/webview2/MicrosoftEdgeWebView2RuntimeInstallerX64.exe')
INSTALLER_SHA256 = '00e9d4b9a1fc262393234092f4aa5ec565479caed2801d2df01634a7429674eb'
RESTART_FLAG = '--after-webview2-install'
_LOADER = Path('lib/runtimes/win-x64/native/WebView2Loader.dll')
_SETUP_MUTEX = r'Local\AutoEditStudio.WebView2.Evergreen.Install'
_INSTALL_TIMEOUT = 600
_REGISTRATION_TIMEOUT = 10


class SetupError(RuntimeError):
    """Only user-facing, local diagnostics go to the native error dialog."""


def _browser_version(loader_path):
    # Use the same Microsoft loader as the packaged renderer. It checks both
    # per-user and machine installations without starting a browser process.
    try:
        query = ctypes.WinDLL(str(loader_path)).GetAvailableCoreWebView2BrowserVersionString
    except (OSError, AttributeError) as error:
        raise SetupError('无法加载 WebView2 检测组件。请从原始完整包补齐 runtime\\python 目录，'
                         '再合并本次更新。') from error
    query.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPWSTR))
    query.restype = wintypes.LONG
    free = ctypes.WinDLL('ole32').CoTaskMemFree
    free.argtypes = (ctypes.c_void_p,)
    free.restype = None
    version = wintypes.LPWSTR()
    try:
        status = query(None, ctypes.byref(version)) & 0xffffffff
        if status in (0x80070002, 0x80070003):  # ERROR_FILE_NOT_FOUND / PATH_NOT_FOUND
            return ''
        if status:
            raise SetupError(f'无法检查 WebView2，错误代码 0x{status:08X}。'
                             '请检查系统权限或安全软件的拦截记录。')
        return (version.value or '').strip()
    finally:
        if version:
            free(version)


def runtime_version():
    spec = find_spec('webview')
    if not spec or not spec.origin or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise SetupError('缺少工作台的 64 位界面组件，请从原始完整包补齐 runtime\\python 目录。')
    version = _browser_version(Path(spec.origin).resolve().parent / _LOADER)
    # The loader can also report preview Edge channels ("... beta/dev/canary").
    # A normal Edge browser alone is not the installed Evergreen runtime.
    if not re.fullmatch(r'[0-9]+(?:\.[0-9]+){3}', version):
        return ''
    return version if tuple(map(int, version.split('.'))) >= (86, 0, 622, 0) else ''


@contextmanager
def _single_setup():
    # A named handle is released on process exit. No machine-specific marker
    # is ever copied along with the portable app.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    handle = create(None, False, _SETUP_MUTEX)
    status = ctypes.get_last_error()
    if not handle:
        raise SetupError(f'无法建立安装保护，Windows 错误 {status}。请关闭其他工作台窗口后重试。')
    try:
        yield status != 183  # ERROR_ALREADY_EXISTS
    finally:
        close(handle)


@contextmanager
def _setup_window(root):
    """Native, short-lived progress independent of the missing browser."""
    try:
        import clr
        clr.AddReference('System.Windows.Forms')
        clr.AddReference('System.Drawing')
        from System.Drawing import Font, Icon, Point, Size, SizeF
        from System.Windows.Forms import (Application, AutoScaleMode, Form, FormBorderStyle,
                                          FormStartPosition, Label, ProgressBar, ProgressBarStyle)
        Application.EnableVisualStyles()
        form = Form()
    except Exception as error:
        raise SetupError('无法打开系统安装提示。请检查完整包中的 runtime\\python 和 Windows 的 '
                         '.NET Framework 4.6.2 或更高版本。') from error
    try:
        form.Text = '自动剪辑工作台'
        form.AutoScaleDimensions = SizeF(96, 96)
        form.AutoScaleMode = AutoScaleMode.Dpi
        form.FormBorderStyle = FormBorderStyle.FixedDialog
        form.StartPosition = FormStartPosition.CenterScreen
        form.MaximizeBox = False
        form.ControlBox = False
        form.ClientSize = Size(444, 132)
        icon = root / 'ui_dist/app_icon.ico'
        if icon.is_file():
            form.Icon = Icon(str(icon))
        status = Label()
        status.Location, status.Size = Point(20, 16), Size(405, 28)
        status.Font = Font('Microsoft YaHei UI', 11)
        bar = ProgressBar()
        bar.Location, bar.Size = Point(22, 54), Size(400, 12)
        bar.Style = ProgressBarStyle.Marquee
        bar.MarqueeAnimationSpeed = 23
        note = Label()
        note.Location, note.Size = Point(20, 82), Size(405, 38)
        note.Font = Font('Microsoft YaHei UI', 9)
        note.Text = '将使用内置离线安装包。完成后工作台会自动重新打开。'
        for item in (status, bar, note):
            form.Controls.Add(item)
        status.Text = '正在准备 Microsoft Edge WebView2…'

        def update(message=None):
            if message is not None:
                status.Text = message
            Application.DoEvents()

        yield form, update
    finally:
        form.Dispose()


@contextmanager
def _progress(root):
    with _setup_window(root) as (form, update):
        form.Show()
        yield update


def _start(argv, folder):
    return subprocess.Popen(argv, cwd=str(folder), shell=False, creationflags=subprocess.CREATE_NO_WINDOW,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _start_installer(root):
    path = root / INSTALLER_PATH
    if not path.is_file() or path.resolve() != path:
        raise SetupError('找不到内置 WebView2 安装包。请将增量包内的 runtime 文件夹完整合并到'
                         f'工作台目录后重试。\n\n所需文件\n{path}')
    # Verify the pinned Microsoft-signed release, even when the folder was
    # copied from removable media. Never run a replacement by filename alone.
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != INSTALLER_SHA256:
            raise SetupError('WebView2 安装包校验失败，已停止安装。请重新复制本版增量包中的 '
                             'runtime\\webview2 文件夹。')
        return _start([str(path), '/silent', '/install'], path.parent)


def _install(root, update):
    update('正在校验 Microsoft Edge WebView2 安装包…')
    process = _start_installer(root)
    update('正在安装 Microsoft Edge WebView2…')
    deadline = time.monotonic() + _INSTALL_TIMEOUT
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise SetupError('WebView2 安装仍在进行。请等待系统安装程序结束，再打开工作台。')
        update()
        time.sleep(0.1)
    update('正在确认 WebView2 是否可用…')
    # The updater may finish before the new runtime is visible to this user.
    deadline = time.monotonic() + _REGISTRATION_TIMEOUT
    while not runtime_version():
        if time.monotonic() >= deadline:
            code = process.returncode & 0xffffffff
            reason = ('系统提示需要重新启动电脑，请保存工作后自行重启。' if code in (1641, 3010) else
                      '请检查系统安装权限和安全软件的拦截记录，或手动运行随包安装程序。')
            raise SetupError(f'安装后仍未检测到可用的 WebView2。安装程序返回 {code}（0x{code:08X}）。'
                             f'\n{reason}\n\n{root / INSTALLER_PATH}')
        update()
        time.sleep(0.25)


def ready_to_open(script, *, restarted=False):
    """Return True in the one process that should actually create the UI."""
    if runtime_version():
        return True
    if restarted:
        raise SetupError('重新启动工作台后仍无法使用 WebView2，已停止自动安装。'
                         '请在系统中修复 Microsoft Edge WebView2 运行时。')
    script = Path(script).resolve()
    root = script.parent
    with _single_setup() as owner:
        if not owner:
            return False
        if runtime_version():  # Another launch may have completed before we acquired the handle.
            return True
        with _progress(root) as update:
            _install(root, update)
            update('安装成功，正在重新打开工作台…')
        # Fresh process only: pywebview selects its rendering backend on import.
        # Never replay a job, pass unrelated arguments or request an OS restart.
        try:
            _start([sys.executable, '-I', '-B', '-X', 'utf8', str(script), RESTART_FLAG], root)
        except OSError as error:
            raise SetupError('WebView2 已安装，但工作台自动重启失败。请重新双击工作台 EXE。') from error
        return False


def startup_error(error):
    if isinstance(error, SetupError):
        detail = str(error)
    else:
        detail = ('工作台的 WebView2 启动检查未完成。请检查 runtime 文件夹是否完整，'
                  '并确认系统未阻止应用启动。\n\n' + str(error)[:350])
    ctypes.windll.user32.MessageBoxW(None, detail, '自动剪辑工作台 · 界面启动失败', 0x10)
    return 1
