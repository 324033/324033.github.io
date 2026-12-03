@echo off
setlocal
cd /d "%~dp0"
title MediaPipe Two-Hand Gesture Recognizer

REM --- Virtuelle Umgebung mit Python 3.12 anlegen (MediaPipe unterstuetzt 3.14 noch nicht) ---
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment with Python 3.12...
    py -3.12 -m venv .venv || (
        echo ERROR: Python 3.12 not found. Please install Python 3.12.
        pause
        exit /b 1
    )
)

REM --- Pakete nur beim ersten Start installieren ---
".venv\Scripts\python.exe" -c "import mediapipe, cv2" 2>nul || (
    echo Installing dependencies, please wait...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (
        echo ERROR: Installation failed.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" gesture_recognizer.py
if errorlevel 1 pause
endlocal
