@echo off
echo.
echo ================================================================================
echo    ASL Word Recognition - Starting Flask API
echo ================================================================================
echo.

cd /d "%~dp0"

echo [1/2] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [2/2] Launching Flask API server...
echo.
echo ================================================================================
echo    API running at: http://localhost:5000
echo    Documentation: http://localhost:5000
echo    Press Ctrl+C to stop the server
echo ================================================================================
echo.

python app_flask.py

pause
