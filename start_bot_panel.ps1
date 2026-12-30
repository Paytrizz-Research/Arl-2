# One-click PowerShell launcher for Arl-2 Pro Lichess Control Panel
$ErrorActionPreference = "Stop"

$ProjectDir = $PSScriptRoot
$Url = "http://127.0.0.1:8020"

$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$SiblingVenvPython = Join-Path (Split-Path $ProjectDir -Parent) "Chess\.venv\Scripts\python.exe"
if ($env:ARL2_PYTHON -and (Test-Path $env:ARL2_PYTHON)) {
    $PythonExe = $env:ARL2_PYTHON
} elseif (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
} elseif (Test-Path $SiblingVenvPython) {
    $PythonExe = $SiblingVenvPython
} else {
    $PythonExe = "python"
}

Write-Host "========================================" -ForegroundColor Yellow
Write-Host "  Arl-2 Pro Lichess Control Panel" -ForegroundColor Yellow
Write-Host "  URL: $Url" -ForegroundColor Cyan
Write-Host "  Python: $PythonExe" -ForegroundColor Gray
Write-Host "  Tekan Ctrl+C untuk mematikan server." -ForegroundColor Gray
Write-Host "========================================" -ForegroundColor Yellow

Start-Job -ScriptBlock {
    param($u)
    Start-Sleep -Milliseconds 1200
    Start-Process $u
} -ArgumentList $Url | Out-Null

& $PythonExe -m uvicorn bot_panel.app:app --app-dir $ProjectDir --host 127.0.0.1 --port 8020
