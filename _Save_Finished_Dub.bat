@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0output"
for %%F in (*.mp4) do if /I not "%%~nF"=="output_dub" if /I not "%%~nF"=="output_sub" set "TITLE=%%~nF"
set "DEST=%~dp0Finished_Dubs\%TITLE%"
mkdir "%DEST%" 2>nul
copy /Y "output_dub.mp4" "%DEST%\%TITLE% [EN Dub].mp4"
copy /Y "dub.srt" "%DEST%\%TITLE% [EN Dub].srt"
copy /Y "dub_src.srt" "%DEST%\%TITLE% [Bilingual].srt"
echo Saved cleanly to: %DEST%
pause
