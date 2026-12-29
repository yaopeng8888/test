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

$req = Join-Path $backend "requirements.txt"
$reqHash = (Get-FileHash $req -Algorithm SHA256).Hash
$marker = Join-Path $venv ".deps-installed"
$installedHash = if (Test-Path $marker) { (Get-Content $marker -Raw -ErrorAction SilentlyContinue).Trim() } else { "" }
if (-not (Test-Path $marker) -or $installedHash -ne $reqHash) {
  Write-Host "Installing backend dependencies..."
  & $py -m pip install --no-cache-dir -r $req
  if ($LASTEXITCODE -ne 0) { throw "backend dependency installation failed" }
  Set-Content -Path $marker -Value $reqHash -Encoding ascii
}

$env:VOICE_STUDIO_ENGINE = $Engine
Write-Host "Starting backend on http://127.0.0.1:8765 (engine=$Engine)"
& $py -m uvicorn app:app --host 127.0.0.1 --port 8765
