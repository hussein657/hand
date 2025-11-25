@echo off
echo.
echo ================================================================================
echo    Downloading Real ASL Videos from SignASL.org
echo ================================================================================
echo.

cd /d "%~dp0"

echo [1/2] Starting download with Python virtual environment...
echo.

.venv\Scripts\python.exe download_from_signasl.py

echo.
echo ================================================================================
echo    Download Complete
echo ================================================================================
echo.

pause
