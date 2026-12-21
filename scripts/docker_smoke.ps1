$ErrorActionPreference = 'Stop'

try {
    docker compose up -d --build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $deadline = (Get-Date).AddSeconds(120)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3
            if ($resp.status -eq 'ok') {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    if (-not $healthy) {
        throw 'API did not become healthy within 120 seconds.'
    }

    $body = @{ text = 'Great battery life, but the screen is dim.' } | ConvertTo-Json
    $analysis = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/analyze' -Method Post -ContentType 'application/json' -Body $body
    Write-Output '=== /analyze response ==='
    Write-Output ($analysis | ConvertTo-Json -Depth 5)

    $dash = Invoke-WebRequest -Uri 'http://127.0.0.1:8501' -TimeoutSec 10
    Write-Output "=== Dashboard HTTP status: $($dash.StatusCode) ==="
} finally {
    docker compose down
}
