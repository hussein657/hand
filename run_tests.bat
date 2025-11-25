@echo off
echo.
echo ================================================================================
echo    ASL Word Recognition - Testing All Interfaces
echo ================================================================================
echo.

cd /d "%~dp0"

call .venv\Scripts\activate.bat

python test_interfaces.py

echo.
echo ================================================================================
echo    Test Complete
echo ================================================================================
echo.

pause
