@echo off
title Laptop Price Predictor
cd /d "%~dp0"
set PYCMD=
where py >nul 2>nul && set PYCMD=py -3
if not defined PYCMD where python >nul 2>nul && set PYCMD=python
if not defined PYCMD (
  echo Python is not installed. Get Python 3.11+ from https://www.python.org/downloads/
  echo and tick "Add Python to PATH" in the installer, then double-click run.bat again.
  pause
  exit /b 1
)
%PYCMD% run.py %*
if errorlevel 1 pause
