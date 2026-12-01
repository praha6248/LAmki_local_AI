@echo off
REM Run the desktop app natively on Windows (drag & drop works, NPU available on Core Ultra).
REM First run: creates .venv from pyproject.toml + uv.lock via uv (needs internet).
REM Usage: double-click, or drop an MP4 file onto this .bat
setlocal
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 (
  echo [setup] Installing uv ...
  powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
  if errorlevel 1 goto fail
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

echo [setup] Syncing .venv from uv.lock ...
uv sync --frozen --extra cpu
if errorlevel 1 goto fail


.venv\Scripts\python -m src.evd.app %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong - see the messages above.
pause
exit /b 1
