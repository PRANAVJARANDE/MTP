param([switch]$Resume)
$ErrorActionPreference='Stop'
$workspace=Split-Path -Parent $PSScriptRoot
$runtime='C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1204-861-0_26.1204.861.0_x64__3k8sg7r9htsxt\dependencies'
$env:CODEX_PRIMARY_RUNTIME=$runtime
Push-Location $workspace
try {
    $root='outputs/mnist_bounded_300/seed7_22000train'
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    $arguments=@('-u','scripts/run_with_time_budget.py','--hours','12','--output-dir',$root,'--',
        'run_mnist_study.py','--output-dir',$root,'--rounds','300','--training-samples','22000',
        '--validation-samples','5000','--test-samples','10000','--sampling','stratified',
        '--simulate-proof-costs','--excel','--report-interval','10','--learning-denominator','1024','--bounded-training')
    if($Resume){$arguments+='--resume'}
    & (Join-Path $runtime 'python/python.exe') @arguments 2>&1 | Tee-Object -FilePath (Join-Path $root 'console.log') -Append
} finally {Pop-Location}
