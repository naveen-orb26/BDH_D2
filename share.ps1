# share.ps1 - start the LogPulse dashboard on this laptop and share it through a Cloudflare quick tunnel.
#
#   powershell -ExecutionPolicy Bypass -File share.ps1            (port 8501)
#   powershell -ExecutionPolicy Bypass -File share.ps1 -Port 8502
#
# The app itself still listens only on 127.0.0.1. cloudflared makes an outgoing connection to Cloudflare
# and prints a public https://....trycloudflare.com link. Anyone with the link can VIEW the dashboard
# (read-only: the "Run agents now" button is hidden). Press Ctrl+C to stop both.
param([int]$Port = 8501)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

# ---- checks ----
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"
if (-not (Test-Path $streamlit)) {
    Write-Host "No .venv found. Create it first:" -ForegroundColor Red
    Write-Host "  python -m venv .venv"
    Write-Host "  .venv\Scripts\pip install -r requirements.txt"
    exit 1
}
$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) {
    foreach ($p in @("C:\Program Files (x86)\cloudflared\cloudflared.exe", "C:\Program Files\cloudflared\cloudflared.exe")) {
        if (Test-Path $p) { $cf = $p }
    }
}
if (-not $cf) {
    Write-Host "cloudflared is not installed. Install it once, then run this script again:" -ForegroundColor Red
    Write-Host "  winget install --id Cloudflare.cloudflared"
    exit 1
}

$logDir = Join-Path $root "runs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$appLog = Join-Path $logDir "share_streamlit.log"
$appErr = Join-Path $logDir "share_streamlit.err.log"
$cfLog = Join-Path $logDir "share_cloudflared.log"
$cfOut = Join-Path $logDir "share_cloudflared.out.log"
if (Test-Path $cfLog) { Remove-Item $cfLog }

$app = $null
$tunnel = $null
try {
    # ---- 1. dashboard (read-only share mode, bound to 127.0.0.1) ----
    $env:LOGPULSE_SHARE = "1"
    Write-Host "Starting dashboard on http://127.0.0.1:$Port ..."
    $app = Start-Process -FilePath $streamlit -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $appLog -RedirectStandardError $appErr `
        -ArgumentList @("run", "logpulse/ui/app.py", "--server.address", "127.0.0.1", "--server.port", "$Port", "--server.headless", "true")
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/_stcore/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ready = $true; break }
        } catch { }
        if ($app.HasExited) { break }
    }
    if (-not $ready) {
        Write-Host "Dashboard did not start. See $appErr (is port $Port already in use? try -Port 8502)" -ForegroundColor Red
        exit 1
    }
    Write-Host "Dashboard is up." -ForegroundColor Green

    # ---- 2. tunnel ----
    Write-Host "Opening Cloudflare tunnel ..."
    $tunnel = Start-Process -FilePath $cf -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $cfOut -RedirectStandardError $cfLog `
        -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port")
    $url = $null
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Path $cfLog) {
            $m = Select-String -Path $cfLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { $url = $m.Matches[0].Value; break }
        }
        if ($tunnel.HasExited) { break }
    }
    if (-not $url) {
        Write-Host "Tunnel did not start. See $cfLog" -ForegroundColor Red
        exit 1
    }

    Write-Host ""
    Write-Host "  Share this link:  $url" -ForegroundColor Cyan
    Write-Host "  Local view:       http://127.0.0.1:$Port"
    Write-Host ""
    Write-Host "  Read-only view. Anyone with the link can see it. The link changes every time you restart."
    Write-Host "  Keep this window open; press Ctrl+C to stop sharing."
    while (-not $app.HasExited -and -not $tunnel.HasExited) { Start-Sleep -Seconds 2 }
    Write-Host "A process stopped (see the logs in runs\share_*.log)." -ForegroundColor Yellow
}
finally {
    foreach ($p in @($tunnel, $app)) {
        # /T = the whole process tree (streamlit.exe starts a python child)
        if ($p -and -not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null }
    }
    Remove-Item Env:\LOGPULSE_SHARE -ErrorAction SilentlyContinue
    Write-Host "Stopped dashboard and tunnel."
}
