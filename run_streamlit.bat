@echo off
echo.
echo ================================================================================
echo    ASL Word Recognition - Starting Streamlit Interface
echo ================================================================================
echo.

cd /d "%~dp0"

echo [1/2] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [2/2] Launching Streamlit interface...
echo.
echo ================================================================================
echo    Your browser will open automatically at: http://localhost:8501
echo    Press Ctrl+C to stop the server
echo ================================================================================
echo.

streamlit run app_streamlit.py

pause
