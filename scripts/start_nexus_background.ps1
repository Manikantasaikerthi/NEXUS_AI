# Launches NEXUS Studio backend (with auto-listening) + frontend in the background.
$Root = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $BackendDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$env:PYTHONPATH = $BackendDir

Start-Process -FilePath $VenvPy `
  -ArgumentList "api\main.py", "--autostart-listener" `
  -WorkingDirectory $BackendDir `
  -RedirectStandardOutput (Join-Path $LogDir "startup_backend.log") `
  -RedirectStandardError (Join-Path $LogDir "startup_backend_err.log") `
  -WindowStyle Hidden

Start-Process -FilePath "npm.cmd" `
  -ArgumentList "run", "dev" `
  -WorkingDirectory (Join-Path $Root "frontend") `
  -RedirectStandardOutput (Join-Path $LogDir "startup_frontend.log") `
  -RedirectStandardError (Join-Path $LogDir "startup_frontend_err.log") `
  -WindowStyle Hidden
