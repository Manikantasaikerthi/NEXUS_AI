# Registers NEXUS AI in your Windows Startup folder (no admin rights needed).
$Root = Split-Path -Parent $PSScriptRoot
$StartupDir = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $StartupDir "NEXUS_AI.lnk"
$BgScript = Join-Path $Root "scripts\start_nexus_background.ps1"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = "powershell.exe"
$Shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$BgScript`""
$Shortcut.WorkingDirectory = $Root
$Shortcut.Description = "Start NEXUS AI background listener & Studio"
$Shortcut.Save()

Write-Output "Startup shortcut created at: $ShortcutPath"
