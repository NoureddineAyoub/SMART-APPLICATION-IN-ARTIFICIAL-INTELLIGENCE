@echo off
title SmartAI ML App - AYOUB NOUREDDINE
cd /d "%~dp0"

echo =====================================================
echo   Smart Application in AI and Machine Learning
echo   Student  : AYOUB NOUREDDINE
echo   Professor: Dr. EL MKHALET MOUNA - EMSI
echo =====================================================
echo.

IF NOT EXIST venv (
    echo [1/3] Creating virtual environment...
    python -m venv venv
)

echo [2/3] Activating environment and installing packages...
call venv\Scripts\activate
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

echo [3/3] Launching application...
echo.
python main.py
pause
