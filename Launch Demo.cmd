@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m ntd.serve
) else (
  py -3.13 -m ntd.serve
)
if errorlevel 1 pause
