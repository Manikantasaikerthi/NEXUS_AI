@echo off
echo Stopping all NEXUS AI tasks (backend, listener, and frontend)...
powershell -NoProfile -Command ^
  "Get-NetTCPConnection -LocalPort 8000,5173 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }; " ^
  "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { ($_.Name -eq 'python.exe' -and $_.CommandLine -like '*NEXUS_AI*api*main.py*') -or ($_.Name -eq 'node.exe' -and $_.CommandLine -like '*NEXUS_AI*frontend*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo All NEXUS AI tasks stopped. Laptop memory freed.
timeout /t 2 /nobreak >nul
