@echo off
cd /d "%~dp0"
echo Installing AI Studio Engine (Demucs + PyTorch CPU)...
echo This may download ~300-800 MB depending on cached wheels.
..\python311\python.exe -m pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cpu
..\python311\python.exe -m pip install --upgrade demucs
echo.
echo Done! Restart Launch_Karaoke_Track_Maker.bat to use AI Studio mode.
pause
