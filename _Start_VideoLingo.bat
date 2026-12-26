@echo off
title VideoLingo Launcher
cd /d "%~dp0"

:: Start Ollama in the background if it isn't already running
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe">NUL
if "%ERRORLEVEL%"=="1" (
    echo Starting Ollama...
    start "" /B ollama serve
    timeout /t 3 /nobreak >NUL
)

:: Launch VideoLingo Streamlit Web UI using the .venv directly
echo Launching VideoLingo...
".venv\Scripts\streamlit.exe" run st.py

pause
