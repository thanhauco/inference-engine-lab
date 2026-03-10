<#
.SYNOPSIS
  Bootstrap the Inference Engine Laboratory (mock path, no GPU) on Windows.
#>
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "==> Building and starting the local stack (mock engine + gateway + observability)"
docker compose up --build -d

Write-Host "==> Waiting for the gateway to become healthy..."
for ($i = 0; $i -lt 30; $i++) {
  try {
    Invoke-WebRequest -UseBasicParsing http://localhost:8000/health | Out-Null
    Write-Host "    gateway is up."
    break
  } catch { Start-Sleep -Seconds 2 }
}

@"

Stack is up:
  Chat UI        -> http://localhost:8080
  Benchmark UI   -> http://localhost:8081
  Admin console  -> http://localhost:8082
  Gateway (API)  -> http://localhost:8000/docs
  Prometheus     -> http://localhost:9090
  Grafana        -> http://localhost:3000  (admin / admin)
"@ | Write-Host
