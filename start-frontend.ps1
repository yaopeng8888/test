$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$frontend = Join-Path $root "frontend"
Set-Location $frontend

if (-not (Test-Path (Join-Path $frontend "node_modules"))) {
  Write-Host "Installing frontend dependencies..."
  npm install --no-audit --no-fund
}

Write-Host "Starting frontend on http://127.0.0.1:5173"
npx vite --host 127.0.0.1 --port 5173
