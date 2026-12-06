@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0tmp\python_deps"
"%USERPROFILE%\anaconda3\python.exe" -S -u "%~dp0batch_saved_areas.py" "%~dp0local_results"
pause
