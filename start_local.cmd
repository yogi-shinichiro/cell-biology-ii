@echo off
setlocal
cd /d "%~dp0"
set "LOCAL_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not exist "%LOCAL_PYTHON%" (
  echo Python 3 was not found at: %LOCAL_PYTHON%
  echo Please run actomyosin_local.py with Python 3.10 or newer.
  pause
  exit /b 1
)
"%LOCAL_PYTHON%" "%~dp0actomyosin_local.py"
if errorlevel 1 pause
