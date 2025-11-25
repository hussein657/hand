@echo off
echo.
echo ================================================================================
echo    ASL Word Recognition - Starting Gradio Interface
echo ================================================================================
echo.

cd /d "%~dp0"

echo [1/2] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [2/2] Launching Gradio interface...
echo.
echo ================================================================================
echo    Your browser will open automatically at: http://127.0.0.1:7860
echo    Press Ctrl+C to stop the server
echo ================================================================================
echo.

python app_gradio.py

pause
