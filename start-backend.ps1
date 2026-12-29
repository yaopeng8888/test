param(
  [string]$Engine = "auto",
  [switch]$NoTts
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

function Test-Port([int]$Port) {
  try {
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop)
  } catch {
    return $false
  }
}

# Optionally start the GPT-SoVITS api_v2 service in this same console. If
# 9880 is already listening (for example the user started serve.py manually in
# another window), leave it alone and reuse it.
$ttsProc = $null
if ($Engine -ne "mock" -and -not $NoTts) {
  if (Test-Port 9880) {
    Write-Host "GPT-SoVITS api_v2 already listening on http://127.0.0.1:9880"
  } else {
    $cfgPath = Join-Path $backend "data\gsv_config.json"
    $gsvRoot = ""
    $gsvPy = ""
    if (Test-Path $cfgPath) {
      try {
        $cfg = Get-Content $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $gsvRoot = [string]$cfg.root
        $gsvPy = [string]$cfg.python_exe
      } catch {
        Write-Host "Warning: could not read gsv_config.json: $($_.Exception.Message)"
      }
    }
    if (-not $gsvRoot) { $gsvRoot = Join-Path (Split-Path -Parent $root) "gpt-sovits" }
    if (-not $gsvPy) { $gsvPy = Join-Path $gsvRoot ".venv\Scripts\python.exe" }
    if (-not (Test-Path $gsvPy)) { $gsvPy = Join-Path $gsvRoot ".venv\Scripts\python.exe" }

    if ((Test-Path $gsvPy) -and (Test-Path (Join-Path $gsvRoot "serve.py"))) {
      Write-Host "Starting GPT-SoVITS api_v2 on http://127.0.0.1:9880 ..."
      try {
        $ttsProc = Start-Process -FilePath $gsvPy -ArgumentList @("serve.py", "-p", "9880") `
          -WorkingDirectory $gsvRoot -NoNewWindow -PassThru
        $ready = $false
        for ($i = 0; $i -lt 120; $i++) {
          Start-Sleep -Milliseconds 500
          if ($ttsProc.HasExited) {
            Write-Host "GPT-SoVITS api_v2 exited early (code $($ttsProc.ExitCode))."
            break
          }
          if (Test-Port 9880) { $ready = $true; break }
        }
        if ($ready) {
          Write-Host "GPT-SoVITS api_v2 is ready."
        } else {
          Write-Host "Warning: GPT-SoVITS api_v2 did not become ready; backend will fall back to Mock."
        }
      } catch {
        Write-Host "Warning: failed to start GPT-SoVITS api_v2: $($_.Exception.Message)"
      }
    } else {
      Write-Host "Warning: GPT-SoVITS not found at '$gsvRoot' (or python missing); skipping api_v2."
    }
  }
}

$env:VOICE_STUDIO_ENGINE = $Engine
Write-Host "Starting backend on http://127.0.0.1:8765 (engine=$Engine)"
try {
  & $py -m uvicorn app:app --host 127.0.0.1 --port 8765
} finally {
  if ($ttsProc -and -not $ttsProc.HasExited) {
    Write-Host "Stopping GPT-SoVITS api_v2..."
    & taskkill /PID $ttsProc.Id /T /F 2>&1 | Out-Null
  }
}
