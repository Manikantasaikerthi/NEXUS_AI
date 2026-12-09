@echo off
cd /d "%~dp0"
echo Starting NEXUS AI (Backend Listener + Studio UI)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_nexus_background.ps1"
ping -n 5 127.0.0.1 >nul
start "" "http://127.0.0.1:5173/"
