@echo off
title VideoLingo New PC Environment Setup
cd /d "%~dp0"

echo ========================================================
echo   VideoLingo Portable Environment Setup
echo   Folder: %~dp0
echo ========================================================
echo.

:: 1. Install uv, FFmpeg, Deno, and Ollama if missing
echo [1/6] Checking system tools (uv, FFmpeg, Deno, Ollama)...
where uv >nul 2>&1 || winget install --id=astral-sh.uv -e --accept-package-agreements --accept-source-agreements
where ffmpeg >nul 2>&1 || winget install --id=Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
where deno >nul 2>&1 || winget install --id=DenoLand.Deno -e --accept-package-agreements --accept-source-agreements
where ollama >nul 2>&1 || winget install --id=Ollama.Ollama -e --accept-package-agreements --accept-source-agreements

:: 2. Rebuild portable .venv cleanly for this PC
echo.
echo [2/6] Rebuilding .venv Python 3.12 environment...
if exist ".venv" rmdir /s /q ".venv"
uv venv --python 3.12

:: 3. Install base requirements + PyTorch CUDA 12.8
echo.
echo [3/6] Installing VideoLingo requirements and CUDA PyTorch...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
uv pip install --python ".venv\Scripts\python.exe" torch torchvision torchaudio --index-url https://pytorch.org

:: 4. Install WhisperX + Kokoro GPU TTS + Mandarin phonemizers
echo.
echo [4/6] Installing WhisperX and Kokoro GPU TTS...
uv pip install --python ".venv\Scripts\python.exe" whisperx kokoro soundfile "misaki[zh]" ordered-set pypinyin jieba

:: 5. Copy deno.exe into .venv\Scripts so yt-dlp always finds it immediately
echo.
echo [5/6] Linking deno.exe into .venv\Scripts...
for /r "%LOCALAPPDATA%\Microsoft\WinGet" %%D in (deno.exe) do copy /Y "%%D" ".venv\Scripts\" >nul 2>&1

:: 6. Start Ollama and build qwen3-8b-fast (/no_think)
echo.
echo [6/6] Pulling qwen3:8b-q8_0 and building qwen3-8b-fast...
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe">NUL
if "%ERRORLEVEL%"=="1" (
    start "" /B ollama serve
    timeout /t 4 /nobreak >NUL
)
ollama pull qwen3:8b-q8_0
(
    echo FROM qwen3:8b-q8_0
    echo SYSTEM "/no_think"
) > Modelfile_8b_fast
ollama create qwen3-8b-fast -f Modelfile_8b_fast

echo.
echo ========================================================
echo   Setup Complete! Update drive paths in Start_VideoLingo.bat
echo   if this folder is not on D:\VideoLingo.
echo ========================================================
pause
