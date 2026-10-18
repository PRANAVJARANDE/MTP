$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot 'setup_zk_toolchain.ps1') -SkipBuild
if ($LASTEXITCODE -ne 0) { throw 'ZK toolchain setup failed.' }
& (Join-Path $workspace '.tools\cargo\bin\cargo.exe') +stable-x86_64-pc-windows-gnu test --release --locked --manifest-path (Join-Path $workspace 'native\zkvfl-prover\Cargo.toml') -- --include-ignored
if ($LASTEXITCODE -ne 0) { throw 'Native constraint or ZK proof tests failed.' }
$previousZkTestFlag = $env:ZKVFL_RUN_ZK_TESTS
try {
    $env:ZKVFL_RUN_ZK_TESTS = '1'
    Push-Location -LiteralPath $workspace
    try {
        python -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { throw 'Python ZK tests failed.' }
    } finally {
        Pop-Location
    }
} finally {
    $env:ZKVFL_RUN_ZK_TESTS = $previousZkTestFlag
}
