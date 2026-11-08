# ql-rs

A Rust quantitative-finance workspace with scalar-generic pricing, automatic
differentiation, curve calibration, simulation, portfolio risk and a terminal
workstation. It is not a drop-in replacement for C++ QuantLib or a certification
of financial-model validity.

## Build and run

Use the toolchain pinned in [rust-toolchain.toml](rust-toolchain.toml), Python
3.11+ and Git. Restore the two ignored Cargo path dependencies at the revisions
in [local_dependencies.toml](scripts/local_dependencies.toml):

```sh
bash scripts/restore_local_dependencies.sh
cargo test --workspace --locked
cargo run -p ql-terminal --release --locked -- --frames 1 --plain
```

Restoration handles absent/empty directories and clean checkouts. It refuses
local modifications rather than resetting them. Symlinked dependency containers
and `.git` entries are refused. Gitfiles must identify this working tree through
a linked-worktree backpointer or a direct `core.worktree` setting in its Git config.
Unassociated separate-Git-directory layouts are refused rather than repaired.
`books/`, `papers/` and other reference checkouts are optional local research
assets, not build inputs.

## Development checks

```sh
python3 -B scripts/verify_workspace.py
python3 -B scripts/verify_workspace.py --full
# After an authorized commit:
python3 -B scripts/verify_workspace.py --full --clean
```

Default checks include Python tests, locked metadata/dependency graph, formatting,
workspace tests, all-target/all-feature Clippy, rustdoc with warnings denied and
canonical-report validation. `cargo-deny` runs when installed; the full gate and
CI require it (CI pins 0.19.9). Full verification also runs release tests, all
numerical benchmark workloads and terminal smoke. All modes are read-only for
tracked content; `--clean` asserts status and never deletes anything.

## Architecture and numerical scope

- [Architecture and crate map](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
- [API failure and compatibility contracts](docs/API_FAILURE_CONTRACTS.md)
- [Numerical methods and assumptions](knowledge_base/04_SOTA_QUANT_COMPUTING_PARADIGMS.md)
- [Cross-domain approximation formulas](docs/QUANT_FINANCE_THEORY_AND_LITERATURE_AUDIT.md)
- [Research navigation and references](knowledge_base/00_INDEX_AND_VERDICT.md)

The numerical tests mix independent identities, boundary/error cases, convergence
checks and AD/finite-difference comparisons. Some named literature-inspired
kernels are simplified proxies. AD agreement validates differentiation of the
implemented function, not its suitability for a financial decision.

## Benchmarks

The [canonical scorecard](crates/ql-benches/BENCHMARK_RESULTS.md) contains the
source-owned workloads, Rust baselines, optimized timings and parity differences.
It does not measure external QuantLib or other languages. See the
[methodology](knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md) for interpretation.

```sh
# Stdout only; omit QL_WRITE_BENCH_REPORT from the environment:
cargo run -p ql-benches --release --locked -- --scale 1
python3 -B scripts/sync_benchmarks.py --check
# Deliberate publication, including timing changes for review:
python3 -B scripts/sync_benchmarks.py --execute --scale 5
```

Project code uses the [MIT](LICENSE-MIT) / [Apache-2.0](LICENSE-APACHE) licenses. Third-party dependencies,
books and papers retain their own licenses; the project license does not grant
rights to local research-library contents.
