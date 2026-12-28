@echo off
setlocal
cd /d "%~dp0"
if defined PYTHON (
  "%PYTHON%" start.py %*
) else (
  python start.py %*
)
