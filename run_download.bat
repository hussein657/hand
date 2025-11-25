@echo off
chcp 65001 >nul
cls
echo.
echo ================================================================================
echo    تحميل فيديوهات ASL من SignASL.org
echo ================================================================================
echo.
cd /d %~dp0
C:\Users\HP\OneDrive\Desktop\hand\.venv\Scripts\python.exe C:\Users\HP\OneDrive\Desktop\hand\download_from_signasl.py
echo.
echo ================================================================================
echo    اكتمل التحميل!
echo ================================================================================
pause
