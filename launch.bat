@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe main.py %*
) else (
  echo Run setup.bat first, or install requirements.txt in a compatible Python environment.
  python main.py %*
)
if errorlevel 1 pause
