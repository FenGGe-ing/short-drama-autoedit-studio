"""Build the optional Windows composition bridge from the exact desktop host being shipped."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


OUTPUT = Path('runtime/AutoEditWinComp.dll')
HOST = Path('edit_ui.py')


def _source(host):
    # Extract a literal without importing the GUI or executing the release candidate.
    values = [node.value for node in ast.parse(host).body
              if isinstance(node, ast.Assign) and any(
                  isinstance(target, ast.Name) and target.id == '_WUC_CS_SOURCE'
                  for target in node.targets)]
    if len(values) != 1 or not isinstance(values[0], ast.Constant) or not isinstance(values[0].value, str):
        raise ValueError('找不到唯一的 Windows 界面桥接源码常量。')
    return values[0].value.encode('utf-8')


def _marker(source):
    return 'sha256:' + hashlib.sha256(source).hexdigest()


def verify_bridge(dll_bytes, ui_source_bytes):
    """Cross-check a frozen candidate against its host without compiling a different binary."""
    if (not dll_bytes.startswith(b'MZ') or len(dll_bytes) > 1024 * 1024 or
            any(name not in dll_bytes for name in (b'AutoEditWinComp.dll', b'NoRedirForm',
                                                    b'AppBackdropTarget', b'RestoreRedirectionBitmap')) or
            _marker(_source(ui_source_bytes)).encode('ascii') not in dll_bytes):
        raise ValueError('Windows 界面桥接程序集不完整或与桌面源码不一致。')


def _compile(source):
    windows = Path(os.environ['SystemRoot'])
    framework = windows/'Microsoft.NET/Framework64/v4.0.30319'
    winmd = windows/'System32/WinMetadata'
    refs = ['System.dll', 'System.Core.dll', 'System.Numerics.dll', 'System.Windows.Forms.dll']
    for name in ('System.Runtime.dll', 'System.Runtime.WindowsRuntime.dll',
                 'System.Runtime.InteropServices.WindowsRuntime.dll', 'System.Numerics.Vectors.dll'):
        if (framework/name).is_file():
            refs.append(str(framework/name))
    refs.extend(str(winmd/f'Windows.{name}.winmd') for name in ('Foundation', 'Graphics', 'System', 'UI'))
    with tempfile.TemporaryDirectory(prefix='autoedit_wuc_') as scratch:
        folder = Path(scratch)
        (folder/'Bridge.cs').write_bytes(source)
        (folder/'SourceInfo.cs').write_text(
            '[assembly: System.Reflection.AssemblyMetadata("AutoEditWucSource", "' + _marker(source) + '")]\n',
            encoding='ascii')
        subprocess.run([str(framework/'csc.exe'), '/nologo', '/utf8output', '/codepage:65001',
                        '/target:library', '/platform:x64', '/optimize+', f'/out:{OUTPUT.name}',
                        *(f'/reference:{ref}' for ref in refs), 'Bridge.cs', 'SourceInfo.cs'],
                       cwd=folder, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        return (folder/OUTPUT.name).read_bytes()


def add_bridge(files):
    """Freeze both inputs. Never reuse an old DLL from a runtime overlay."""
    host = files[HOST]
    if not isinstance(host, bytes):
        host = host.read_bytes()
    bridge = _compile(_source(host))
    verify_bridge(bridge, host)
    files[HOST] = host
    files[OUTPUT] = bridge
