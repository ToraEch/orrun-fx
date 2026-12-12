# Runs on Tora's PC before every job (the runner's ACTIONS_RUNNER_HOOK_JOB_STARTED hook), before any step
# of the job. orrun-fx is public, and a pull request from a fork brings its own workflow files, so it could
# ask for these runners by label. This check lives on the PC, not in the repository, so no pull request can
# change it. A job runs here only if someone with write access to orrun-fx started it:
#   push, schedule, workflow_dispatch, or a pull request whose branch is in orrun-fx itself (not a fork).
# Everything else (forks, pull_request_target, comments, other repositories) fails before it starts.
param([string]$EventName = $env:GITHUB_EVENT_NAME, [string]$EventPath = $env:GITHUB_EVENT_PATH,
      [string]$Repository = $env:GITHUB_REPOSITORY)
$AllowedRepository = "ToraEch/orrun-fx"

function Refuse($why) {
    Write-Host "::error::This PC runner only runs orrun-fx's own jobs. Refused: $why"
    exit 1
}

if ($Repository -ne $AllowedRepository) { Refuse "repository '$Repository'" }
if ($EventName -in @("push", "schedule", "workflow_dispatch")) { exit 0 }
if ($EventName -ne "pull_request") { Refuse "event '$EventName'" }
try {
    $payload = Get-Content -Raw -LiteralPath $EventPath | ConvertFrom-Json
    $head = [string]$payload.pull_request.head.repo.full_name
} catch {
    Refuse "unreadable event file"
}
if ($head -ne $AllowedRepository) { Refuse "pull request from '$head' (a fork)" }
exit 0
