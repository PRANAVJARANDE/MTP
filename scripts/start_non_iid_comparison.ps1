param(
    [string]$Config = 'configs/non_iid_comparison.json',
    [string]$RuntimeDirectory = $env:CODEX_PRIMARY_RUNTIME,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$resolvedConfig = (Resolve-Path -LiteralPath (Join-Path $workspace $Config)).Path
if (-not $RuntimeDirectory) { throw 'Pass -RuntimeDirectory using the bundled dependency path from load_workspace_dependencies.' }
$python = Join-Path $RuntimeDirectory 'python/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Bundled Python was not found in RuntimeDirectory.' }
$settings = Get-Content -LiteralPath $resolvedConfig -Raw | ConvertFrom-Json
$directory = Join-Path $workspace $settings.output_dir
New-Item -ItemType Directory -Force -Path $directory | Out-Null
$lock = Join-Path $directory 'run.lock'
if (Test-Path -LiteralPath $lock) {
    $workerId = [int](Get-Content -LiteralPath $lock)
    if (Get-Process -Id $workerId -ErrorAction SilentlyContinue) { throw 'The experiment worker is already running.' }
    throw 'A stale run.lock exists. Inspect the saved process and checkpoint before resuming.'
}
$env:CODEX_PRIMARY_RUNTIME = $RuntimeDirectory
$arguments = @('-u', ('"' + (Join-Path $workspace 'run_non_iid_comparison.py') + '"'), '--config', ('"' + $resolvedConfig + '"'))
if ($Resume) { $arguments += '--resume' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $directory "$stamp.stdout.log"
$stderr = Join-Path $directory "$stamp.stderr.log"
$process = Start-Process -FilePath $python -ArgumentList $arguments -WindowStyle Hidden -WorkingDirectory $workspace `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$launch = @{process_id=$process.Id; config=$resolvedConfig; output_directory=$directory;
    stdout_log=$stdout; stderr_log=$stderr; started_at=[DateTimeOffset]::Now.ToString('o')}
$launch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $directory 'launch.json') -Encoding utf8
$launch | ConvertTo-Json
