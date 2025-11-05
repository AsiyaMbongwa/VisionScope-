@echo off
echo Real-time Object Detection System Setup
echo ======================================
echo.

echo Checking Python installation...
python --version
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.7 or higher from https://python.org
    pause
    exit /b 1
)

echo.
echo Running setup script...
python setup.py

echo.
echo Setup complete! You can now run the system with:
echo   python main.py
echo.
echo Or test with demo:
echo   python demo.py
echo.
pause
