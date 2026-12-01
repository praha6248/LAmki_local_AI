@echo off
REM Run the desktop app natively on Windows (drag & drop works, NPU available on Core Ultra).
REM First run: installs uv (if missing), Python 3.12 + all dependencies (uv sync) and exports the models.
REM Usage: double-click, or drop an MP4 file onto this .bat
setlocal
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 (
  echo [setup] Installing uv ...
  powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 goto fail

echo [setup] uv sync ...
uv sync
if errorlevel 1 goto fail

if not exist models\yolo26s_openvino_model (
  echo [setup] Exporting models to OpenVINO ...
  uv run python tools\export_ov.py
  if errorlevel 1 goto fail
)

uv run python -m src.evd.app %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong - see the messages above.
pause
exit /b 1
