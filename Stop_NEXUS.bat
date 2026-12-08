@echo off
echo Stopping NEXUS AI (ports 8000 and 5173)...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000,5173 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
echo NEXUS AI stopped. Double-click Start_NEXUS.bat anytime to start again.
timeout /t 2 /nobreak >nul
