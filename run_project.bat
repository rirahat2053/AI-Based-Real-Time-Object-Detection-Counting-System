@echo off
REM One-click setup + test + dashboard for Windows.
cd /d "%~dp0"
title AI Object Counter - setup and run

echo ============================================
echo   AI Object Detection and Counting System
echo ============================================
echo.

REM Prefer Python 3.11 (best library support); fall back to "python".
set "PY=python"
py -3.11 --version >nul 2>nul && set "PY=py -3.11"
%PY% --version >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.11 from python.org
    echo         and tick "Add Python to PATH" during setup.
    pause
    exit /b 1
)
%PY% --version

if not exist venv (
    echo.
    echo [1/4] Creating virtual environment...
    %PY% -m venv venv
)
call venv\Scripts\activate.bat

echo.
echo [2/4] Installing libraries (first time can take 5-15 minutes)...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Installing libraries failed. See the message above.
    pause
    exit /b 1
)

echo.
echo [3/4] Running tests...
python -m pytest -q
if errorlevel 1 (
    echo [WARNING] Some tests failed. See the message above.
)

echo.
echo [4/4] Starting the dashboard... a browser tab will open.
echo       Close this window to stop the app.
python -m streamlit run app.py
pause
