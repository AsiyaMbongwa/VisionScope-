@echo off
echo Starting Real-time Object Detection System...
echo ============================================
echo.
echo Make sure your camera is connected and not being used by other applications.
echo.
echo Controls:
echo   'q' - Quit
echo   's' - Save current frame
echo   'r' - Reset
echo.
echo Press any key to start...
pause >nul

python main.py

echo.
echo Application closed.
pause
