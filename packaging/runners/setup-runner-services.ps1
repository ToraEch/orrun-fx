# Turns the GitHub Actions runners on Tora's PC into Windows services.
#
#   * "obelisk"   (C:\actions-runner)    labels: self-hosted, Windows, X64, local-gpu   (GPU jobs)
#   * "obelisk-2" (C:\actions-runner-2)  labels: self-hosted, Windows, X64, pc-ci       (CPU CI jobs)
#
# Services start at boot without anyone signing in, Windows restarts them if they crash, and a
# SYSTEM watchdog task starts any runner service that has stopped (checked every 5 minutes).
# The old per-user logon task "GitHubRunner-obelisk" is removed once the services are running.
#
# Start it as yourself (NOT as administrator): double-click "Set up PC runners.cmd", or
#   powershell -ExecutionPolicy Bypass -File setup-runner-services.ps1
# It fetches runner tokens with your gh sign-in, then asks for admin and continues.
# Safe to run again: runners that are already services are left alone (only recovery settings,
# the watchdog task and PATH are refreshed).
#
# Security: the repo is public. Self-hosted runners must never run code from fork pull requests;
# gpu-tests only sends same-repo PRs here, but a fork PR can edit workflows, so the repo's
# Actions setting must ask for approval before every outside contributor's run (or the repo
# must be private). See docs/CLOUD_GPU.md.
#
# Undo: in an admin prompt, run each runner folder's  config.cmd remove --token <removal token>
# and  Unregister-ScheduledTask GitHubRunners-watchdog -Confirm:$false

param(
    [string]$Repo = "ToraEch/orrun-fx",
    [string]$Gh = "$env:USERPROFILE\gh-cli\bin\gh.exe",
    [string]$GitBin = "C:\Program Files\Git\bin",
    [string]$TokenFile = ""
)

$ErrorActionPreference = "Stop"
$log = Join-Path $env:PUBLIC "orrunfx-runner-setup.log"
Start-Transcript -Path $log -Append | Out-Null

function Say($msg) { Write-Host ""; Write-Host "== $msg" -ForegroundColor Cyan }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)

# Step 0 runs WITHOUT admin: gh's sign-in lives in the normal user's session and an elevated shell
# can't see it. Fetch the short-lived (1 hour) runner tokens here, save them to a file only this
# user can read, then restart this script elevated. The elevated run reads and deletes the file.
if (-not $admin) {
    if (-not (Test-Path $Gh)) { $Gh = (Get-Command gh -ErrorAction Stop).Source }
    Say "Getting runner tokens from GitHub"
    $tokens = @{}
    foreach ($kind in "registration-token", "remove-token") {
        $t = & $Gh api -X POST "repos/$Repo/actions/runners/$kind" --jq .token
        if ($LASTEXITCODE -or -not $t) { throw "gh could not get a $kind. Is gh signed in? (gh auth status)" }
        $tokens[$kind] = $t.Trim()
    }
    $TokenFile = Join-Path $env:LOCALAPPDATA "orrunfx-runner-tokens.json"
    $tokens | ConvertTo-Json | Set-Content -Encoding UTF8 $TokenFile
    icacls $TokenFile /inheritance:r /grant:r "${env:USERDOMAIN}\${env:USERNAME}:F" "*S-1-5-32-544:F" | Out-Null
    Stop-Transcript | Out-Null
    Start-Process powershell -Verb RunAs -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", "`"$PSCommandPath`"",
        "-Repo", $Repo, "-TokenFile", "`"$TokenFile`"")
    exit
}
if (-not $TokenFile -or -not (Test-Path $TokenFile)) {
    throw "No runner tokens. Start this from 'Set up PC runners.cmd' (not as administrator); it fetches them first."
}
$tokens = Get-Content -Raw $TokenFile | ConvertFrom-Json
Remove-Item $TokenFile -Force

$runners = @(
    @{ Name = "obelisk";   Dir = "C:\actions-runner";   Labels = "local-gpu" },
    @{ Name = "obelisk-2"; Dir = "C:\actions-runner-2"; Labels = "pc-ci" }
)
$owner, $repoName = $Repo.Split("/")
function ServiceName($r) { "actions.runner.$owner-$repoName.$($r.Name)" }
function Token($kind) { $tokens.$kind }

# 1. Git's bash on the machine PATH, so jobs running as a service find it.
Say "Machine PATH"
$machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
if (($machinePath -split ";") -notcontains $GitBin) {
    [Environment]::SetEnvironmentVariable("Path", "$machinePath;$GitBin", "Machine")
    Write-Host "Added $GitBin"
} else { Write-Host "Already has $GitBin" }

# 2. Which Windows account the services run as. Tora's own account keeps the GPU jobs' Python,
#    caches and Blender working exactly as they do now.
Say "Service account"
$account = "$env:USERDOMAIN\$env:USERNAME"
$needNew = $runners | Where-Object { -not (Get-Service (ServiceName $_) -ErrorAction SilentlyContinue) }
$password = $null
if ($needNew) {
    Write-Host "The runners will run as $account so GPU jobs keep your Python, caches and drivers."
    Write-Host "Type your Windows sign-in password (not your PIN). Windows stores it for the service."
    $sec = Read-Host -AsSecureString "Password for $account"
    $password = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
        [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
}
# Blank password: fall back to the built-in NETWORK SERVICE account (GPU and UI jobs may then fail).
$logon = if ($password) { @("--windowslogonaccount", $account, "--windowslogonpassword", $password) } else { @() }

# 3. Stop the old logon-started runner so its folder can be re-registered as a service.
$oldTask = "GitHubRunner-obelisk"
if ($needNew) {
    Say "Stopping the logon-started runner"
    Stop-ScheduledTask -TaskName $oldTask -ErrorAction SilentlyContinue
    # Every runner process on this PC belongs to these runners; stop them all and wait until they
    # are gone, or their DLLs stay locked and the folder can't be updated.
    $names = "Runner.Listener", "Runner.Worker", "Runner.PluginHost"
    for ($i = 0; $i -lt 30; $i++) {
        $procs = Get-Process $names -ErrorAction SilentlyContinue
        if (-not $procs) { break }
        $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
    }
    if (Get-Process $names -ErrorAction SilentlyContinue) { throw "A runner process would not stop." }
}

# 4. Register each runner as a service.
# Runner v2.339.0 shipped a stub ServiceController, so "config.cmd --runasservice" crashes on it
# (github.com/actions/runner/issues/4929). Install the service with v2.338.2; the runner may update
# itself afterwards, which doesn't touch the already-installed service.
$RunnerVersion = "2.338.2"
$RunnerSha256 = "a1f17aa987fc8158bc7521d284912267a0d01b7c2c4684b33c86783b5e8221cc"
$zip = $null
function RunnerZip {
    if ($script:zip) { return $script:zip }
    $z = Join-Path $env:TEMP "actions-runner-win-x64-$RunnerVersion.zip"
    if (-not (Test-Path $z) -or (Get-FileHash $z -Algorithm SHA256).Hash -ne $RunnerSha256) {
        Write-Host "Downloading runner $RunnerVersion"
        Invoke-WebRequest "https://github.com/actions/runner/releases/download/v$RunnerVersion/actions-runner-win-x64-$RunnerVersion.zip" -OutFile $z
    }
    if ((Get-FileHash $z -Algorithm SHA256).Hash -ne $RunnerSha256) { Remove-Item $z; throw "Runner download failed its SHA-256 check." }
    $script:zip = $z
    return $z
}
function UseRunnerVersion($dir) {
    # Swap in the pinned binaries; keeps the registration (.runner, .credentials) and _work.
    $z = RunnerZip  # download and check first, so a failed download never leaves the old runner broken
    New-Item -ItemType Directory -Force $dir | Out-Null
    foreach ($sub in "bin", "externals") {
        $path = Join-Path $dir $sub
        for ($i = 0; (Test-Path $path) -and $i -lt 10; $i++) {  # a just-stopped process can hold a file briefly
            Remove-Item -Recurse -Force $path -ErrorAction SilentlyContinue
            if (Test-Path $path) { Start-Sleep -Seconds 2 }
        }
        if (Test-Path $path) { throw "Could not replace $path (a file is still in use)." }
    }
    Expand-Archive $z -DestinationPath $dir -Force
}
function RestartOldRunner {
    # Whatever failed, put the GPU runner back the way it was (logon task) so CI isn't stuck.
    if (-not (Get-Service (ServiceName $runners[0]) -ErrorAction SilentlyContinue) -and
        (Test-Path "C:\actions-runner\.runner")) {
        Start-ScheduledTask -TaskName $oldTask -ErrorAction SilentlyContinue
        Write-Host "Restarted the old GPU runner ($oldTask)." -ForegroundColor Yellow
    }
}

try {
    foreach ($r in $runners) {
        $svc = ServiceName $r
        Say "$($r.Name) -> service $svc"
        if (Get-Service $svc -ErrorAction SilentlyContinue) { Write-Host "Already a service."; continue }

        UseRunnerVersion $r.Dir
        Push-Location $r.Dir
        try {
            if (Test-Path ".runner") {
                Write-Host "Removing the old (non-service) registration"
                & .\config.cmd remove --token (Token "remove-token")
                if ($LASTEXITCODE) { throw "config.cmd remove failed ($LASTEXITCODE)" }
            }
            & .\config.cmd --unattended --url "https://github.com/$Repo" --token (Token "registration-token") `
                --name $r.Name --labels $r.Labels --work _work --replace `
                --runasservice @logon
            if ($LASTEXITCODE) { throw "config.cmd failed for $($r.Name) ($LASTEXITCODE). See the newest file in $($r.Dir)\_diag" }
        } finally { Pop-Location }
    }
} catch {
    RestartOldRunner
    throw
}
$password = $null; $logon = $null

# 5. Restart on crash, start at boot.
Say "Crash recovery"
foreach ($r in $runners) {
    $svc = ServiceName $r
    sc.exe config $svc start= delayed-auto | Out-Null
    sc.exe failure $svc reset= 3600 actions= restart/30000/restart/60000/restart/120000 | Out-Null
    sc.exe failureflag $svc 1 | Out-Null
    if ((Get-Service $svc).Status -ne "Running") { Start-Service $svc }
    Write-Host "$svc : $((Get-Service $svc).Status)"
}

# 6. Watchdog: catches a runner that exits cleanly (which service recovery ignores).
Say "Watchdog task"
# The watchdog runs as SYSTEM, so it lives where only administrators and SYSTEM can write:
# a runner job (running as Tora) must not be able to edit what SYSTEM runs.
$wdDir = Join-Path $env:ProgramFiles "orrun-fx-runners"
New-Item -ItemType Directory -Force $wdDir | Out-Null
icacls $wdDir /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-32-545:(OI)(CI)RX" | Out-Null
$wd = Join-Path $wdDir "watchdog.ps1"
@'
Get-Service "actions.runner.*" | Where-Object { $_.Status -eq "Stopped" -and $_.StartType -ne "Disabled" } |
    ForEach-Object {
        Add-Content "$env:PUBLIC\orrunfx-runner-watchdog.log" "$(Get-Date -Format s) starting $($_.Name)"
        Start-Service $_.Name
    }
'@ | Set-Content -Encoding UTF8 $wd
# Job guard: refuses any job a stranger could start (fork pull requests), before its first step. It sits in
# the same admin-only folder, so a job cannot edit it, and each runner's .env points its job hook at it.
Say "Job guard (no fork pull requests on this PC)"
$guard = Join-Path $wdDir "job-guard.ps1"
Copy-Item -Force (Join-Path $PSScriptRoot "job-guard.ps1") $guard
foreach ($r in $runners) {
    $envFile = Join-Path $r.Dir ".env"
    $lines = @(if (Test-Path $envFile) { Get-Content $envFile | Where-Object { $_ -notmatch '^ACTIONS_RUNNER_HOOK_JOB_STARTED=' } })
    $lines += "ACTIONS_RUNNER_HOOK_JOB_STARTED=$guard"
    Set-Content -Encoding ASCII $envFile $lines
    Restart-Service (ServiceName $r)  # the runner reads .env when it starts
    Write-Host "$($r.Name): job hook -> $guard"
}

# Scheduled-task cmdlets take the path as one argument, so the space in "Program Files" is safe.
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$wd`""
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5)
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName "GitHubRunners-watchdog" -Action $action -Trigger $trigger `
    -Principal $principal -Force | Out-Null
if (-not (Get-ScheduledTask -TaskName "GitHubRunners-watchdog" -ErrorAction SilentlyContinue)) {
    throw "The watchdog task was not created."
}
Write-Host "GitHubRunners-watchdog: every 5 minutes as SYSTEM"

# 7. Old logon task is no longer needed once both services run.
$allUp = -not ($runners | Where-Object { (Get-Service (ServiceName $_)).Status -ne "Running" })
if ($allUp) {
    Unregister-ScheduledTask -TaskName $oldTask -Confirm:$false -ErrorAction SilentlyContinue
    Say "Done. Both runners are services and restart themselves."
} else {
    Say "A runner service is not running yet; kept $oldTask. See $log"
}
Stop-Transcript | Out-Null
