@echo off
setlocal
cd /d "%~dp0"
set "LOCAL_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not exist "%LOCAL_PYTHON%" (
  echo Python 3 was not found at: %LOCAL_PYTHON%
  pause
  exit /b 1
)
"%LOCAL_PYTHON%" "%~dp0learning_labeler.py"
if errorlevel 1 pause
