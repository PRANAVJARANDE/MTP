param(
    [string]$Config = '',
    [string]$StatusFile = '',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
if (-not $Config) { $Config = Join-Path $workspace 'configs\vgg11_zk_40.json' }
$Config = (Resolve-Path -LiteralPath $Config).Path
if (-not ('VggRunPower' -as [type])) {
    Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class VggRunPower {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
}
$previousThreads = $env:RAYON_NUM_THREADS
$runExitCode = 1
$runFailure = $null
$startedAt = [DateTimeOffset]::Now.ToString('o')
if ($StatusFile) {
    @{state='running';process_id=$PID;started_at=$startedAt;config=$Config} |
        ConvertTo-Json | Set-Content -LiteralPath $StatusFile -Encoding utf8
}
try {
    $settings = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
    $env:RAYON_NUM_THREADS = [string]$settings.cpu_threads
    if ([VggRunPower]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Could not prevent idle sleep for the run.' }
    $arguments = @((Join-Path $workspace 'run_vgg11_zk.py'), '--config', $Config)
    if ($Resume) { $arguments += '--resume' }
    Push-Location -LiteralPath $workspace
    try { & python @arguments; $runExitCode = $LASTEXITCODE } finally { Pop-Location }
} catch {
    $runFailure = $_.Exception.Message
    [Console]::Error.WriteLine($runFailure)
} finally {
    [void][VggRunPower]::SetThreadExecutionState([uint32]2147483648)
    $env:RAYON_NUM_THREADS = $previousThreads
    if ($StatusFile) {
        @{state=$(if ($runExitCode -eq 0) {'completed'} else {'failed'});process_id=$PID;
          started_at=$startedAt;finished_at=[DateTimeOffset]::Now.ToString('o');config=$Config;
          exit_code=$runExitCode;error=$runFailure} |
            ConvertTo-Json | Set-Content -LiteralPath $StatusFile -Encoding utf8
    }
}
exit $runExitCode
