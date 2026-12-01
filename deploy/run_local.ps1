# Words Before Default - local demo launcher (Windows). Double-click run_demo.bat or run:
#   powershell -ExecutionPolicy Bypass -File deploy\run_local.ps1
# Starts the API (port 8000) and the reviewer console (port 8765), works OFFLINE (no internet needed
# once the models are on disk), and stops both when you press Enter.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = "$root\src;$root"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:WBD_REVIEW_LOG = Join-Path $env:TEMP "wbd_review_log.jsonl"
if (Test-Path $env:WBD_REVIEW_LOG) { Remove-Item $env:WBD_REVIEW_LOG }      # fresh review log per demo

Write-Host "Starting the API..."
$api = Start-Process $py -ArgumentList "-m", "uvicorn", "app.api:app", "--port", "8000", "--log-level", "warning" `
       -PassThru -WindowStyle Minimized
$up = $false
foreach ($i in 1..90) {
    try { Invoke-RestMethod http://127.0.0.1:8000/health | Out-Null; $up = $true; break } catch { Start-Sleep 1 }
}
if (-not $up) { Stop-Process -Id $api.Id -ErrorAction SilentlyContinue; throw "API did not start" }
Write-Host "Loading the models (first request, ~20 s)..."
Invoke-RestMethod -Method Post http://127.0.0.1:8000/triage -ContentType "application/json" `
    -Body '{"text": "warm-up message"}' -TimeoutSec 300 | Out-Null

Write-Host "Starting the reviewer console..."
$ui = Start-Process $py -ArgumentList "-m", "streamlit", "run", "app/ui.py", "--server.port", "8765", "--server.address", "127.0.0.1", "--client.toolbarMode", "viewer", `
      "--browser.gatherUsageStats", "false", "--server.headless", "true" -PassThru -WindowStyle Minimized
Start-Sleep 4
Start-Process "http://localhost:8765"
Write-Host ""
Write-Host "Demo running at http://localhost:8765  (API docs: http://127.0.0.1:8000/docs)"
Read-Host "Press Enter to stop the demo"
Stop-Process -Id $ui.Id, $api.Id -ErrorAction SilentlyContinue
Write-Host "Stopped."
