@echo off
REM Run the desktop app natively on Windows (drag & drop works, NPU available on Core Ultra).
REM First run: creates .venv, installs requirements and exports models (needs internet).
REM Usage: double-click, or drop an MP4 file onto this .bat
setlocal
cd /d "%~dp0.."

if not exist .venv\Scripts\python.exe (
  echo [setup] Creating virtual environment .venv ...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  if not exist .venv\Scripts\python.exe goto fail
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)

if not exist models\yolo26s_openvino_model (
  echo [setup] Exporting models to OpenVINO ...
  .venv\Scripts\python scripts\export_models.py
  if errorlevel 1 goto fail
)

.venv\Scripts\python -m src.evd.app %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong - see the messages above.
pause
exit /b 1
