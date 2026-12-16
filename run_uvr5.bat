@echo off
setlocal
title Voice Studio - UVR5 dataset prep

echo ============================================
echo   Voice Studio - UVR5 dataset prep
echo   vocal extract ^> dereverb ^> de-echo
echo ============================================
echo.

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  echo Please make sure the GPT-SoVITS environment is installed.
  pause
  exit /b 1
)

:ask
set "INP="
set /p "INP=Input audio folder (drag a folder here): "
if "%INP%"=="" goto ask
set "INP=%INP:"=%"
if not exist "%INP%" (
  echo [ERROR] Path not found: %INP%
  goto ask
)

echo.
echo Input : %INP%
echo Output: %ROOT%output\uvr5_opt\final
echo.
echo Processing... keep this window open.
echo.

cd /d "%ROOT%"
"%PY%" uvr5_pipeline.py "%INP%"
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
  echo [DONE] Vocal files are in: %ROOT%output\uvr5_opt\final
) else (
  echo [FAILED] exit code %RC%, see errors above.
)
echo.
pause
exit /b %RC%
