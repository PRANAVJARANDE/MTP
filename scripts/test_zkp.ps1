$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'setup_zk_toolchain.ps1') -SkipBuild
& (Join-Path $workspace '.tools\cargo\bin\cargo.exe') +stable-x86_64-pc-windows-gnu test --release --locked --manifest-path (Join-Path $workspace 'native\zkvfl-prover\Cargo.toml') --bin vgg11-prover
if ($LASTEXITCODE -ne 0) { throw 'Native VGG11 constraint tests failed.' }
Push-Location -LiteralPath $workspace
try {
    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Python tests failed.' }
} finally {
    Pop-Location
}
