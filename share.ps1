# share.ps1 - start the LogPulse dashboard on this laptop and share it through a tunnel.
#
#   powershell -ExecutionPolicy Bypass -File share.ps1                      (port 8501, ngrok)
#   powershell -ExecutionPolicy Bypass -File share.ps1 -Port 8502
#   powershell -ExecutionPolicy Bypass -File share.ps1 -Tunnel cloudflare   (free quick tunnel, no account)
#
# The app itself still listens only on 127.0.0.1. The tunnel makes an outgoing connection and prints a
# public https link. Anyone with the link can VIEW the dashboard (read-only: the "Run agents now" button
# is hidden). Press Ctrl+C to stop both.
#   ngrok      = needs ngrok (winget install --id Ngrok.Ngrok) and NGROK_AUTHTOKEN=... in .env (free account)
#   cloudflare = needs cloudflared (winget install --id Cloudflare.cloudflared); can fail with HTTP 429
#                when Cloudflare rate-limits free tunnels from your network
param([int]$Port = 8501, [ValidateSet("ngrok", "cloudflare")][string]$Tunnel = "ngrok")

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

# Find an exe on PATH, else in the usual install folders (winget does not refresh PATH in an open window).
function Find-Exe($name, $globs) {
    $c = Get-Command $name -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($g in $globs) {
        $hit = Get-ChildItem -Path $g -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

# ---- checks ----
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"
if (-not (Test-Path $streamlit)) {
    Write-Host "No .venv found. Create it first:" -ForegroundColor Red
    Write-Host "  python -m venv .venv"
    Write-Host "  .venv\Scripts\pip install -r requirements.txt"
    exit 1
}
if ($Tunnel -eq "ngrok") {
    $exe = Find-Exe "ngrok" @("$env:LOCALAPPDATA\Microsoft\WinGet\Links\ngrok.exe",
                              "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ngrok.Ngrok*\ngrok.exe")
    if (-not $exe) {
        Write-Host "ngrok is not installed. Install it once:  winget install --id Ngrok.Ngrok" -ForegroundColor Red
        exit 1
    }
    # The token lives only in .env (gitignored). ngrok reads it from the NGROK_AUTHTOKEN variable.
    $envFile = Join-Path $root ".env"
    if (Test-Path $envFile) {
        $line = Select-String -Path $envFile -Pattern "^\s*NGROK_AUTHTOKEN\s*=\s*(\S+)" | Select-Object -First 1
        if ($line) { $env:NGROK_AUTHTOKEN = $line.Matches[0].Groups[1].Value.Trim('"', "'") }
    }
    if (-not $env:NGROK_AUTHTOKEN) {
        Write-Host "No ngrok token. Put this line in .env (token from https://dashboard.ngrok.com/get-started/your-authtoken):" -ForegroundColor Red
        Write-Host "  NGROK_AUTHTOKEN=your-token"
        exit 1
    }
} else {
    $exe = Find-Exe "cloudflared" @("C:\Program Files (x86)\cloudflared\cloudflared.exe", "C:\Program Files\cloudflared\cloudflared.exe")
    if (-not $exe) {
        Write-Host "cloudflared is not installed. Install it once:  winget install --id Cloudflare.cloudflared" -ForegroundColor Red
        exit 1
    }
}

$logDir = Join-Path $root "runs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$appLog = Join-Path $logDir "share_streamlit.log"
$appErr = Join-Path $logDir "share_streamlit.err.log"
$tunLog = Join-Path $logDir "share_$Tunnel.log"
$tunErr = Join-Path $logDir "share_$Tunnel.err.log"

# Start the tunnel process and wait up to 45 s for its public link to appear in $logFile.
# Returns @{proc=...; url=...}; url is $null if it failed (the process is then stopped).
function Start-ShareTunnel($exe, $argList, $outFile, $errFile, $logFile, $pattern) {
    foreach ($f in @($outFile, $errFile)) { if (Test-Path $f) { Remove-Item $f } }
    $proc = Start-Process -FilePath $exe -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $outFile -RedirectStandardError $errFile -ArgumentList $argList
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Path $logFile) {
            $m = Select-String -Path $logFile -Pattern $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { return @{ proc = $proc; url = $m.Matches[0].Value } }
        }
        if ($proc.HasExited) { break }
    }
    if (-not $proc.HasExited) { taskkill /PID $proc.Id /T /F | Out-Null }
    return @{ proc = $null; url = $null }
}

$app = $null
$tunnelProc = $null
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
    Write-Host "Opening $Tunnel tunnel ..."
    if ($Tunnel -eq "ngrok") {
        # --log stdout writes "url=https://....ngrok-free.app" (or .dev) once the tunnel is up
        $r = Start-ShareTunnel $exe @("http", "http://127.0.0.1:$Port", "--log", "stdout", "--log-format", "logfmt") `
            $tunLog $tunErr $tunLog "https://[a-z0-9.-]+\.ngrok(-free)?\.(app|dev|io)"
        $errPattern = "ERROR:|lvl=(eror|crit)|ERR_NGROK"
    } else {
        # cloudflared logs to stderr
        $r = Start-ShareTunnel $exe @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port") `
            $tunErr $tunLog $tunLog "https://[a-z0-9-]+\.trycloudflare\.com"
        $errPattern = "failed|ERR"
    }
    $tunnelProc = $r.proc; $url = $r.url
    if (-not $url) {
        # first real error line (ngrok prints "ERROR:  <message>" to stderr, then a bare code line)
        $why = Select-String -Path $tunErr, $tunLog -Pattern $errPattern -ErrorAction SilentlyContinue |
            Where-Object { $_.Line.Trim() -notmatch "^ERROR:\s*$" } | Select-Object -First 1
        if ($why) { Write-Host "  $Tunnel says: $($why.Line.Trim())" -ForegroundColor Yellow }
        if ($why -and $why.Line -match "too old") { Write-Host "  Fix: update ngrok once with:  & `"$exe`" update" -ForegroundColor Yellow }
        Write-Host "Tunnel did not start. Full logs: $tunErr, $tunLog" -ForegroundColor Red
        Write-Host "The dashboard itself works locally: http://127.0.0.1:$Port (stopping it now)."
        exit 1
    }

    Write-Host ""
    Write-Host "  Share this link:  $url" -ForegroundColor Cyan
    Write-Host "  Local view:       http://127.0.0.1:$Port"
    Write-Host ""
    Write-Host "  Read-only view. Anyone with the link can see it. The link changes every time you restart."
    if ($Tunnel -eq "ngrok") { Write-Host "  (ngrok free shows visitors a one-time warning page first: they click Visit Site.)" }
    Write-Host "  Keep this window open; press Ctrl+C to stop sharing."
    while (-not $app.HasExited -and -not $tunnelProc.HasExited) { Start-Sleep -Seconds 2 }
    Write-Host "A process stopped (see the logs in runs\share_*.log)." -ForegroundColor Yellow
}
finally {
    foreach ($p in @($tunnelProc, $app)) {
        # /T = the whole process tree (streamlit.exe starts a python child)
        if ($p -and -not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null }
    }
    Remove-Item Env:\LOGPULSE_SHARE -ErrorAction SilentlyContinue
    Write-Host "Stopped dashboard and tunnel."
}
