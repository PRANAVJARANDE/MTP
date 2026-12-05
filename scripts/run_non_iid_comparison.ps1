param(
    [string]$Config = '',
    [string]$RuntimeDirectory = $env:CODEX_PRIMARY_RUNTIME,
    [switch]$Study,
    [switch]$Resume,
    [switch]$ListRuns,
    [ValidateRange(0, 100000)]
    [double]$MaxHours = 0
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
if (-not $Config) {
    $Config = if ($Study) { 'configs/non_iid_study.json' } else { 'configs/non_iid_per_round.json' }
}
if ($ListRuns -and -not $Study) { throw '-ListRuns requires -Study.' }
if (-not $RuntimeDirectory) {
    $cachedRuntime = Join-Path $workspace '.tools/non_iid_runtime.json'
    if (Test-Path -LiteralPath $cachedRuntime) {
        $candidate = (Get-Content -LiteralPath $cachedRuntime -Raw | ConvertFrom-Json).directory
        if ($candidate -and (Test-Path -LiteralPath (Join-Path $candidate 'python/python.exe'))) {
            $RuntimeDirectory = $candidate
        }
    }
}
if (-not $RuntimeDirectory) {
    $packages = Get-ChildItem -LiteralPath (Join-Path $env:ProgramFiles 'WindowsApps') `
        -Directory -Filter 'OpenAI.CodexPrimaryRuntime*' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    foreach ($package in $packages) {
        $candidate = Join-Path $package.FullName 'dependencies'
        if ((Test-Path -LiteralPath (Join-Path $candidate 'python/python.exe')) -and
            (Test-Path -LiteralPath (Join-Path $candidate 'node/bin/node.exe'))) {
            $RuntimeDirectory = $candidate
            break
        }
    }
}
if (-not $RuntimeDirectory) { throw 'Pass -RuntimeDirectory with the bundled dependencies directory.' }
$python = Join-Path $RuntimeDirectory 'python/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Bundled Python was not found.' }
$configPath = if ([IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $workspace $Config }
$resolvedConfig = (Resolve-Path -LiteralPath $configPath).Path
$settings = Get-Content -LiteralPath $resolvedConfig -Raw | ConvertFrom-Json
$entry = if ($Study) { 'run_non_iid_study.py' } else { 'run_non_iid_comparison.py' }
$arguments = @('-u', (Join-Path $workspace $entry), '--config', $resolvedConfig)
if ($Resume) { $arguments += '--resume' }
if ($ListRuns) { $arguments += '--list-runs' }
$previousRuntime = $env:CODEX_PRIMARY_RUNTIME
$previousUnbuffered = $env:PYTHONUNBUFFERED
$runExitCode = 1
Push-Location -LiteralPath $workspace
try {
    $env:CODEX_PRIMARY_RUNTIME = $RuntimeDirectory
    $env:PYTHONUNBUFFERED = '1'
    if ($ListRuns) {
        & $python @arguments
        $runExitCode = $LASTEXITCODE
    } else {
        $directory = if ([IO.Path]::IsPathRooted($settings.output_dir)) { $settings.output_dir } else { Join-Path $workspace $settings.output_dir }
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
        if ($MaxHours -gt 0) {
            $hoursText = $MaxHours.ToString([Globalization.CultureInfo]::InvariantCulture)
            $arguments = @('-u', (Join-Path $workspace 'scripts/run_with_time_budget.py'),
                '--hours', $hoursText, '--output-dir', $directory, '--') + $arguments[1..($arguments.Length - 1)]
        }
        $log = Join-Path $directory ((Get-Date -Format 'yyyyMMdd-HHmmss') + '.console.log')
        Write-Host "Foreground run. Console output is also saved to $log"
        Write-Host 'Ctrl+C stops the run. -Resume continues from the last completed rounds.'
        # Native Rust progress is written on stderr; it is ordinary log output.
        $ErrorActionPreference = 'Continue'
        & $python @arguments 2>&1 | Tee-Object -FilePath $log
        $runExitCode = $LASTEXITCODE
    }
} finally {
    $ErrorActionPreference = 'Stop'
    $env:CODEX_PRIMARY_RUNTIME = $previousRuntime
    $env:PYTHONUNBUFFERED = $previousUnbuffered
    Pop-Location
}
if ($runExitCode -ne 0) { throw "Experiment stopped with exit code $runExitCode. See the console log and status.json." }
