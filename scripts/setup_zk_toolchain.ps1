param(
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$toolsDirectory = Join-Path $workspace '.tools'
New-Item -ItemType Directory -Force -Path $toolsDirectory | Out-Null
# These variables affect this process and its children only. The user's global
# PATH, Rust installation and Windows registry are never modified.
$env:RUSTUP_HOME = Join-Path $toolsDirectory 'rustup'
$env:CARGO_HOME = Join-Path $toolsDirectory 'cargo'
$cargo = Join-Path $env:CARGO_HOME 'bin\cargo.exe'
$rustup = Join-Path $env:CARGO_HOME 'bin\rustup.exe'
if (-not (Test-Path -LiteralPath $rustup)) {
    $installer = Join-Path $toolsDirectory 'rustup-init.exe'
    Invoke-WebRequest 'https://win.rustup.rs/x86_64' -OutFile $installer
    & $installer -y --no-modify-path --profile minimal --default-toolchain stable-x86_64-pc-windows-gnu
    if ($LASTEXITCODE -ne 0) { throw 'Workspace Rust installation failed.' }
}
# rustup run checks the local installation without syncing the remote channel.
# Repeated setup and -SkipBuild calls therefore work without network access.
$sysroot = $null
try {
    $installedSysroot = & $rustup run stable-x86_64-pc-windows-gnu rustc --print sysroot 2>$null
    if ($LASTEXITCODE -eq 0) { $sysroot = $installedSysroot }
} catch {
    # An unavailable or incomplete local toolchain is installed below.
}
if (-not $sysroot) {
    & $rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
    if ($LASTEXITCODE -ne 0) { throw 'Workspace Rust toolchain installation failed.' }
    $sysroot = & $rustup run stable-x86_64-pc-windows-gnu rustc --print sysroot
    if ($LASTEXITCODE -ne 0) { throw 'Could not locate the workspace Rust sysroot.' }
}
$linkerDirectory = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained'
$env:PATH = "$linkerDirectory;$(Join-Path $env:CARGO_HOME 'bin');$env:PATH"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = Join-Path $linkerDirectory 'x86_64-w64-mingw32-gcc.exe'
$env:CC = $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER
if (-not $SkipBuild) {
    & $cargo +stable-x86_64-pc-windows-gnu build --release --locked --manifest-path (Join-Path $workspace 'native\zkvfl-prover\Cargo.toml') --bins
    if ($LASTEXITCODE -ne 0) { throw 'Native ZKP backend build failed.' }
    Write-Output (Join-Path $workspace 'native\zkvfl-prover\target\release\vgg11-prover.exe')
}
