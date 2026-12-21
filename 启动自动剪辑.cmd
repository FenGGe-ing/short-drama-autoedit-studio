@echo off
setlocal
set "XZ_PORTABLE_PY=%~dp0runtime\python\pythonw.exe"
if not exist "%XZ_PORTABLE_PY%" (
  echo Open this launcher from the packaged portable folder.
  pause
  exit /b 1
)
start "" "%XZ_PORTABLE_PY%" -B -X utf8 "%~dp0edit_ui.py"
