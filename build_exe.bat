@echo off
title Build EXE - SmartAI ML App - AYOUB NOUREDDINE
cd /d "%~dp0"

echo =====================================================
echo   Building SmartAI_ML_App.exe
echo   Student  : AYOUB NOUREDDINE
echo   Professor: Dr. EL MKHALET MOUNA - EMSI
echo =====================================================
echo.

IF NOT EXIST venv (
    echo [1/4] Creating virtual environment...
    python -m venv venv
)

echo [2/4] Installing dependencies...
call venv\Scripts\activate
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

echo [3/4] Running PyInstaller...
pyinstaller --noconfirm --clean --onefile --windowed ^
    --name "SmartAI_ML_App_AyoubNoureddine" ^
    --icon=assets\icon.ico ^
    --add-data "assets;assets" ^
    --add-data "config.json;." ^
    main.py

echo.
echo [4/4] Done!
echo =====================================================
echo  EXE location: dist\SmartAI_ML_App_AyoubNoureddine.exe
echo =====================================================
echo.
pause
