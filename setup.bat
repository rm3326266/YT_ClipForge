@echo off
cd /d "%~dp0"
where py >nul 2>&1 || (echo Install Python 3.12 or 3.13 from python.org first. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || py -3.13 -m venv .venv || (echo Python 3.12 or 3.13 is required. & pause & exit /b 1)
) else (
  echo Reusing existing virtual environment.
)
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
if /i "%~1"=="--gpu" (
  .venv\Scripts\python.exe -m pip install -r requirements-gpu.txt || goto fail
)
.venv\Scripts\python.exe -m pip check || goto fail
where ffmpeg >nul 2>&1 || (echo FFmpeg not found on PATH. Install FFmpeg and restart CMD. & pause & exit /b 1)
where ffprobe >nul 2>&1 || (echo FFprobe not found on PATH. Install FFmpeg and restart CMD. & pause & exit /b 1)
 echo Installation complete. Run launch.bat.
pause
exit /b 0
:fail
echo Installation failed. Review the errors above.
pause
exit /b 1
