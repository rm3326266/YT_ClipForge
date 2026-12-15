@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  where py >nul 2>&1 || (echo Install Python 3.12 or 3.13 from python.org first. & pause & exit /b 1)
  py -3.12 -m venv .venv || py -3.13 -m venv .venv || (echo Python 3.12 or 3.13 is required. & pause & exit /b 1)
) else (
  echo Reusing existing virtual environment.
)
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
set "GPU_ARG="
set "REPAIR_ARG="
:args
if "%~1"=="" goto install_gpu
if /i "%~1"=="--gpu" set "GPU_ARG=--gpu"
if /i "%~1"=="--repair-speaker" set "REPAIR_ARG=--repair"
shift
goto args
:install_gpu
if defined GPU_ARG (
  .venv\Scripts\python.exe -m pip install -r requirements-gpu.txt || goto fail
)
.venv\Scripts\python.exe -m app.setup_speaker %GPU_ARG% %REPAIR_ARG% || goto fail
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
