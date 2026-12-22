@echo off
title AstroMind - Astronomy SLM Launcher
cd /d "c:\Users\Abhinav Kumar\OneDrive\Desktop\AstroMind"

set "ENV_DIR=C:\Users\Abhinav Kumar\.conda\envs\astromind"
set "PATH=%ENV_DIR%;%ENV_DIR%\Scripts;%ENV_DIR%\Library\bin;%PATH%"

echo ===================================================
echo   Launching AstroMind (Astronomy SLM + Offline RAG)
echo   URL: http://localhost:8501
echo ===================================================
echo.

start "" "http://localhost:8501"
"%ENV_DIR%\python.exe" -m streamlit run "src\app\streamlit_app.py" --server.port 8501 --server.headless true

if errorlevel 1 (
    echo.
    echo [ERROR] AstroMind exited with an error. See message above.
    pause
)
