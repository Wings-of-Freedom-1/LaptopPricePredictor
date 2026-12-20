@echo off
title Laptop Price Predictor - predict
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run run.bat once first, so the Python environment gets installed.
  pause
  exit /b 1
)
echo Reloading the saved Pipeline and predicting a new laptop...
echo.
".venv\Scripts\python.exe" predict.py --ask --check %*
echo.
pause
