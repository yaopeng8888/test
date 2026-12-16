param(
  [string]$Engine = "auto"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backend = Join-Path $root "backend"
Set-Location $backend

$venv = Join-Path $backend ".venv"
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
  Write-Host "Creating venv..."
  py -3.12 -m venv .venv
}
$py = Join-Path $venv "Scripts\python.exe"

$marker = Join-Path $venv ".deps-installed"
if (-not (Test-Path $marker)) {
  Write-Host "Installing backend dependencies..."
  & $py -m pip install --no-cache-dir -r requirements.txt
  New-Item -ItemType File -Path $marker -Force | Out-Null
}

$env:VOICE_STUDIO_ENGINE = $Engine
Write-Host "Starting backend on http://127.0.0.1:8765 (engine=$Engine)"
& $py -m uvicorn app:app --host 127.0.0.1 --port 8765
