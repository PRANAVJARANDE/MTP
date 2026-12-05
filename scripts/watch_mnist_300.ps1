param([string]$OutputDirectory = 'outputs/mnist_bounded_300/seed7_22000train')
$workspace = Split-Path -Parent $PSScriptRoot
$directory = if ([IO.Path]::IsPathRooted($OutputDirectory)) { $OutputDirectory } else { Join-Path $workspace $OutputDirectory }
$log = Join-Path $directory 'console.log'
if (-not (Test-Path -LiteralPath $log)) { throw "Console log not found: $log" }
Write-Host 'Displaying measured validation accuracy and threshold selections. Proof times are simulated. Ctrl+C stops viewing only.'
Get-Content -LiteralPath $log -Wait | Select-String 'ROUND \d|START iid|START non_iid|Excel refreshed|STUDY |Time limit|failed'
