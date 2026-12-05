param(
    [string]$Config = '',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
if (-not $Config) { $Config = Join-Path $workspace 'configs\vgg11_zk_40.json' }
$resolvedConfig = (Resolve-Path -LiteralPath $Config).Path
$settings = Get-Content -LiteralPath $resolvedConfig -Raw | ConvertFrom-Json
$configuredOutput = [string]$settings.output_dir
$runDirectory = if ([IO.Path]::IsPathRooted($configuredOutput)) {
    [IO.Path]::GetFullPath($configuredOutput)
} else { [IO.Path]::GetFullPath((Join-Path $workspace $configuredOutput)) }
if ((Test-Path -LiteralPath $runDirectory) -and (Get-ChildItem -LiteralPath $runDirectory -Force | Select-Object -First 1) -and -not $Resume) {
    throw "Run directory is not empty: $runDirectory. Use -Resume or choose a new configuration output_dir."
}
$controlDirectory = $runDirectory + '_control'
New-Item -ItemType Directory -Force -Path $controlDirectory | Out-Null
$latest = Join-Path $controlDirectory 'latest.json'
if (Test-Path -LiteralPath $latest) {
    $prior = Get-Content -LiteralPath $latest -Raw | ConvertFrom-Json
    if (Get-Process -Id $prior.process_id -ErrorAction SilentlyContinue) { throw 'The previous wrapper PID is still running; inspect it before starting another job.' }
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $controlDirectory "$stamp.stdout.log"
$stderr = Join-Path $controlDirectory "$stamp.stderr.log"
$status = Join-Path $controlDirectory "$stamp.status.json"
$worker = Join-Path $PSScriptRoot 'run_vgg11_cpu.ps1'
$powerShell = (Get-Process -Id $PID).Path
$workerArguments = @('-NoLogo','-NoProfile','-File',('"'+$worker+'"'),'-Config',('"'+$resolvedConfig+'"'),'-StatusFile',('"'+$status+'"'))
if ($Resume) { $workerArguments += '-Resume' }
$process = Start-Process -FilePath $powerShell -ArgumentList $workerArguments -WindowStyle Hidden `
    -WorkingDirectory $workspace -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$launch = @{process_id=$process.Id;config=$resolvedConfig;output_directory=$runDirectory;
    stdout_log=$stdout;stderr_log=$stderr;status_file=$status;training_status=(Join-Path $runDirectory 'status.json');
    started_at=[DateTimeOffset]::Now.ToString('o')}
$launch | ConvertTo-Json | Set-Content -LiteralPath $latest -Encoding utf8
$launch | ConvertTo-Json
