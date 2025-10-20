@echo off
REM Quick start script for Windows - Just double-click this file!

echo ======================================================================
echo ANDROID MODEL EXPORT - ONE-CLICK SETUP
echo ======================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8 or higher.
    pause
    exit /b 1
)

echo [Step 1/3] Setting up environment...
echo.

REM Set UTF-8 encoding
chcp 65001 >nul 2>&1

REM Activate venv if it exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo Virtual environment not found. Creating one...
    python -m venv venv
    call venv\Scripts\activate.bat
)

echo.
echo [Step 2/3] Checking dependencies...
echo.

REM Check if critical packages are installed
python -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies (this may take a few minutes)...
    pip install "numpy<2.0" --quiet
    pip install torch==2.9.0 torchvision==0.20.0 --quiet
    pip install timm transformers executorch --quiet
)

echo.
echo [Step 3/3] Exporting models for Android...
echo.

REM Run the export script
python export_for_android.py

echo.
echo ======================================================================
echo.
echo Done! Check Model Deploy folder for:
echo   - mobilevit_s.pt
echo   - projector.pt
echo   - ANDROID_INTEGRATION.md
echo.
echo Next: Copy .pt files to your Android app's assets folder
echo.
echo ======================================================================
pause

