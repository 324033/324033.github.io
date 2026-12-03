@echo off
setlocal
cd /d "%~dp0"
title Hand Music - Fingerzeichen-Test

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment with Python 3.12...
    py -3.12 -m venv .venv || (
        echo ERROR: Python 3.12 not found. Please install Python 3.12.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import mediapipe, cv2, pygame, tinysoundfont, pedalboard" 2>nul || (
    echo Installing dependencies, please wait...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (
        echo ERROR: Installation failed.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" finger_test.py
if errorlevel 1 pause
endlocal
