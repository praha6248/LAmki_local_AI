@echo off
REM Run the desktop app inside Docker (window via WSLg). Docker Desktop must be running.
REM Drag & drop from Explorer into a WSLg window is not supported by Windows, so either
REM drop an MP4 file onto this .bat, or use "Open video" in the app (dataset is under /app/dataset).
setlocal
cd /d "%~dp0.."
set "DC=docker compose -f docker-compose.evd.yml -f docker-compose.wsl.yml -f docker-compose.gui-windows.yml"

docker compose build
if errorlevel 1 goto fail

if not exist models\yolo26s_openvino_model (
  echo [setup] Exporting models to OpenVINO ...
  %DC% run --rm evd python3 scripts/export_models.py
  if errorlevel 1 goto fail
)

if "%~1"=="" (
  %DC% run --rm evd python3 -m src.evd.app
  goto done
)
set "IN_DIR=%~dp1"
set "IN_DIR=%IN_DIR:~0,-1%"
%DC% run --rm -v "%IN_DIR%:/app/input:ro" evd python3 -m src.evd.app "/app/input/%~nx1"

:done
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong - see the messages above.
pause
exit /b 1
