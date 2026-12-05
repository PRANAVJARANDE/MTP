# Native VGG11 prover

`vgg11-prover` is the JSON Lines worker for the compact VGG11 CIFAR-10
training circuit (`cifar10-vgg11-compact-q65536-v1`). It reads requests on
stdin, writes responses on stdout, and sends diagnostics to stderr.
The prover uses `nova-snark` 0.76.0, Pallas/Vesta, recursive Nova folding,
and Spartan compression with IPA commitments. See the
[VGG11 experiment guide](../../docs/vgg11_zk.md) for the training relation,
public statement, and proof validation commands.

## Build and test

From the repository root on Windows:

```powershell
.\scripts\setup_zk_toolchain.ps1
.\scripts\test_zkp.ps1
```

The setup script installs the Rust toolchain in `.tools/` and builds
`native/zkvfl-prover/target/release/vgg11-prover.exe`. The test script runs
the Rust constraint tests and the Python unit tests.

On other platforms with Rust 1.88 or later:

```sh
cargo build --release --locked --manifest-path native/zkvfl-prover/Cargo.toml --bin vgg11-prover
cargo test --release --locked --manifest-path native/zkvfl-prover/Cargo.toml --bin vgg11-prover
```

Run `python check_vgg11_zk.py --prove` after building to exercise recursive
proving, independent verification, and tampering checks.
