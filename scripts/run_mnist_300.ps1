param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$runtime = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1204-861-0_26.1204.861.0_x64__3k8sg7r9htsxt\dependencies'
$pythonExe = Join-Path $runtime 'python/python.exe'
$runRoot = Join-Path $workspace 'outputs/mnist_300_12h/seed7_10clients_22000train_lr1024'
$previousRuntime = $env:CODEX_PRIMARY_RUNTIME
$env:CODEX_PRIMARY_RUNTIME = $runtime
Push-Location $workspace
try {
    New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
    $arguments = @('-u','scripts/run_with_time_budget.py','--hours','12','--output-dir',$runRoot,'--',
        'run_mnist_study.py','--output-dir',$runRoot,'--rounds','300','--training-samples','22000',
        '--validation-samples','5000','--test-samples','10000','--sampling','stratified',
        '--simulate-proof-costs','--excel','--report-interval','10','--learning-denominator','1024')
    if ($Resume) { $arguments += '--resume' }
    $log = Join-Path $runRoot ('console-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
    & $pythonExe @arguments 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "Study exited with code $LASTEXITCODE. Inspect checkpoints and logs before resuming." }
} finally {
    Pop-Location
    $env:CODEX_PRIMARY_RUNTIME = $previousRuntime
}
