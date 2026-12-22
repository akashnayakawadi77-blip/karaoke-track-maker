@echo off
cd /d "%~dp0"
echo Starting Karaoke Track Maker on http://127.0.0.1:8088 ...
start "" http://127.0.0.1:8088
..\python311\python.exe -m backend.server
pause
