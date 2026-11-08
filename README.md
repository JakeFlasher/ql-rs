# ql-rs

A Rust quantitative-finance workspace with scalar-generic pricing, automatic
differentiation, curve calibration, simulation, portfolio risk and a terminal
workstation.

## Build, test and run

Use the toolchain in [rust-toolchain.toml](rust-toolchain.toml), Python 3.11+ and
Git. Clone the two Cargo path dependencies at the revisions in
[local_dependencies.toml](scripts/local_dependencies.toml):

```sh
bash scripts/restore_local_dependencies.sh
cargo test --workspace --locked
cargo run -p ql-terminal --release --locked -- --frames 1 --plain
```

Restoration leaves existing directories untouched, including local edits and
incomplete clones. Adjust those manually when needed. `books/`, `papers/` and
other reference checkouts are optional research assets, not build inputs.

For a focused development cycle, use `cargo test -p <crate> --locked`.
Numerical tests cover identities, boundary/error cases, convergence and
AD/finite-difference comparisons. Restoration tests use temporary local repositories:

```sh
python3 -B -m unittest discover -s scripts -p test_restore_local_dependencies.py
```

## Architecture and numerical scope

- [Architecture and crate map](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
- [API failure and compatibility contracts](docs/API_FAILURE_CONTRACTS.md)
- [Numerical methods and assumptions](knowledge_base/04_SOTA_QUANT_COMPUTING_PARADIGMS.md)
- [Cross-domain approximation formulas](docs/ANALYTICAL_APPROXIMATIONS.md)
- [Research navigation and references](knowledge_base/README.md)

Some literature-inspired kernels are simplified proxies. AD agreement tests
differentiation of the implemented function; independent identities and limiting
cases test its mathematical behavior.

## Benchmarks

The [scorecard](crates/ql-benches/BENCHMARK_RESULTS.md) compares Rust baselines
with optimized Rust implementations. See the
[methodology](knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md) for workloads
and interpretation.

```sh
# Print measurements without changing the scorecard:
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Publish a new scorecard explicitly:
cargo run -p ql-benches --release --locked -- --write-report --scale 5
```
