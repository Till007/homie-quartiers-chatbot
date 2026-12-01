# start_robot_server.ps1
# Startet den HOMIE-Server für den Navel-Roboter in EINEM Fenster.
#
#   .\start_robot_server.ps1             Server für den Roboter (im WLAN erreichbar)
#   .\start_robot_server.ps1 -Simulate   Test am Laptop mit dessen Mikrofon (nur lokal erreichbar)
#
# Ollama und die Dienste aus start_dev_stack.ps1 werden dafür nicht benötigt.

param(
    [switch]$Simulate,
    [ValidateRange(1, 65535)]
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$EnvFile = Join-Path $ProjectRoot ".env"
$EnvExample = Join-Path $ProjectRoot ".env.example"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Get-Setting([string]$Name) {
    # Wie im Server: Umgebungsvariablen haben Vorrang vor der .env.
    $FromProcess = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ($FromProcess) { return $FromProcess.Trim() }

    $Value = ""
    foreach ($Line in [System.IO.File]::ReadAllLines($EnvFile)) {
        if ($Line -match "^\s*$Name\s*=(.*)$") {
            $Value = $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return $Value
}

function Install-MissingPackages([string[]]$Modules, [string[]]$PipArguments) {
    $ModuleList = $Modules -join ","
    $Check = "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in '$ModuleList'.split(',')))"
    & $VenvPython -c $Check
    if ($LASTEXITCODE -eq 0) { return }

    Write-Host "Installiere fehlende Pakete (nur beim ersten Start)..." -ForegroundColor Yellow
    & $VenvPython -m pip install @PipArguments
    if ($LASTEXITCODE -ne 0) { throw "Die Paketinstallation ist fehlgeschlagen (siehe Meldung oben)." }
}

function Initialize-Configuration {
    if (-not (Test-Path $EnvFile)) {
        Copy-Item $EnvExample $EnvFile
        Write-Host "Neue Konfigurationsdatei .env angelegt." -ForegroundColor Yellow
    }

    if (-not (Get-Setting "ROBOT_API_KEY")) {
        $Bytes = New-Object byte[] 24
        $Random = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $Random.GetBytes($Bytes) } finally { $Random.Dispose() }
        $NewKey = -join ($Bytes | ForEach-Object { $_.ToString("x2") })

        $Content = [System.IO.File]::ReadAllText($EnvFile)
        $EmptyEntry = '(?m)^[ \t]*ROBOT_API_KEY[ \t]*=[^\r\n]*'
        if ($Content -match $EmptyEntry) {
            $Content = $Content -replace $EmptyEntry, "ROBOT_API_KEY=$NewKey"
        }
        else {
            $Content = $Content.TrimEnd() + "`r`nROBOT_API_KEY=$NewKey`r`n"
        }
        [System.IO.File]::WriteAllText($EnvFile, $Content, $Utf8NoBom)
        Write-Host "Zufälligen ROBOT_API_KEY erzeugt und in .env gespeichert." -ForegroundColor Yellow
    }

    $GroqKey = Get-Setting "GROQ_API_KEY"
    if (-not $GroqKey -or $GroqKey -eq "gsk_hier_deinen_key_einfuegen") {
        throw "GROQ_API_KEY fehlt. Bitte in .env eintragen (öffnen mit: notepad .env) und das Skript neu starten."
    }
}

function Show-RobotInstructions {
    $Addresses = @(
        Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object {
                $_.AddressState -eq "Preferred" -and
                $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and
                $_.InterfaceAlias -notmatch 'vEthernet|VirtualBox|VMware|Loopback'
            }
    )

    Write-Host ""
    Write-Host "Mögliche Adressen dieses Laptops (die aus dem gemeinsamen WLAN verwenden):" -ForegroundColor Cyan
    if ($Addresses.Count -eq 0) {
        Write-Host "  Keine gefunden. Ist der Laptop mit dem WLAN verbunden?" -ForegroundColor Yellow
    }
    foreach ($Address in $Addresses) {
        Write-Host ("  http://{0}:{1}   ({2})" -f $Address.IPAddress, $Port, $Address.InterfaceAlias)
    }
    Write-Host ""
    Write-Host "Auf dem Roboter in robot_client/robot.env eintragen:" -ForegroundColor Cyan
    Write-Host "  HOMIE_SERVER_URL = passende Adresse von oben"
    Write-Host "  ROBOT_API_KEY    = derselbe Wert wie hier in der .env"
    Write-Host "Danach auf dem Roboter: bash run_on_navel.sh --check"
    Write-Host "Beenden mit Strg+C. Hilfe: docs/robot-test.md"
    Write-Host ""
}

function Wait-ForServer([System.Diagnostics.Process]$Process) {
    $HealthUrl = "http://127.0.0.1:$Port/health"
    for ($Attempt = 0; $Attempt -lt 60; $Attempt++) {
        if ($Process.HasExited) { throw "Der Server wurde unerwartet beendet (siehe Meldung oben)." }
        try {
            Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2 | Out-Null
            return
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    throw "Der Server antwortet nicht auf $HealthUrl."
}

# Geänderte Umgebungsvariablen am Ende zurücksetzen, weil sie sonst im Fenster bestehen bleiben.
$SavedEnvironment = @{}
foreach ($Name in "PYTHONUTF8", "HOMIE_SERVER_URL", "ROBOT_API_KEY") {
    $SavedEnvironment[$Name] = [Environment]::GetEnvironmentVariable($Name, "Process")
}
$ServerProcess = $null
$ExitCode = 0
Push-Location $ProjectRoot

try {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "Lege virtuelle Umgebung .venv an..." -ForegroundColor Yellow
        & python -m venv (Join-Path $ProjectRoot ".venv")
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
            throw "Die virtuelle Umgebung konnte nicht angelegt werden. Ist Python 3.10 bis 3.12 installiert?"
        }
    }

    Install-MissingPackages `
        -Modules "fastapi", "uvicorn", "httpx", "multipart", "pydantic", "numpy", "rank_bm25", "edge_tts", "langdetect", "dotenv" `
        -PipArguments "-r", "server_runtime/requirements-server.txt"
    if ($Simulate) {
        Install-MissingPackages -Modules "pyaudio" -PipArguments "-r", "robot_client/requirements-navel.txt"
    }

    Initialize-Configuration

    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port ist schon belegt. Läuft der Server bereits in einem anderen Fenster?"
    }

    $env:PYTHONUTF8 = "1"

    if ($Simulate) {
        $env:ROBOT_API_KEY = Get-Setting "ROBOT_API_KEY"
        $env:HOMIE_SERVER_URL = "http://127.0.0.1:$Port"

        Write-Host "Starte Server und Client am Laptop. Beenden mit Strg+C." -ForegroundColor Green
        $ServerProcess = Start-Process -FilePath $VenvPython -WorkingDirectory $ProjectRoot -NoNewWindow -PassThru `
            -ArgumentList "-m", "uvicorn", "server_runtime.app:app", "--host", "127.0.0.1", "--port", "$Port", "--no-access-log"
        Wait-ForServer $ServerProcess

        & $VenvPython "robot_client/homie_navel_app.py" --simulate
        $ExitCode = $LASTEXITCODE
    }
    else {
        Show-RobotInstructions
        & $VenvPython -m uvicorn server_runtime.app:app --host 0.0.0.0 --port $Port
        $ExitCode = $LASTEXITCODE
    }
}
catch {
    Write-Host "FEHLER: $($_.Exception.Message)" -ForegroundColor Red
    $ExitCode = 1
}
finally {
    if ($ServerProcess -and -not $ServerProcess.HasExited) {
        Stop-Process -Id $ServerProcess.Id -Force -ErrorAction SilentlyContinue
    }
    foreach ($Name in $SavedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $SavedEnvironment[$Name], "Process")
    }
    Pop-Location
}

exit $ExitCode
