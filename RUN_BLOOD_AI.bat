@echo off
title BLOOD-AI
cd /d "%~dp0"

echo ==============================================
echo   BLOOD-AI  -  automatic setup and launch
echo ==============================================

set PY=python
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if errorlevel 1 (
        echo.
        echo [ERROR] Python is not installed.
        echo Install Python 3.11 from https://www.python.org/downloads/
        echo IMPORTANT: tick "Add python.exe to PATH" during install.
        echo Then double-click this file again.
        start https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set PY=py
)

if not exist venv (
    echo Creating virtual environment...
    %PY% -m venv venv
    if errorlevel 1 ( echo [ERROR] Could not create venv. & pause & exit /b 1 )
)

call venv\Scripts\activate.bat

if not exist venv\.packages_installed (
    echo Installing packages. This can take 5-15 minutes the first time...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Package installation failed. Take a screenshot of this window and send it.
        pause
        exit /b 1
    )
    echo done> venv\.packages_installed
)

echo.
echo Starting BLOOD-AI. Your browser will open at http://127.0.0.1:7860
echo (Close this window to stop the app.)
echo.
python app.py
pause
