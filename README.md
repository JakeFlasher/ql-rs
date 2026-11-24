# ql-rs

A 24-crate Rust quantitative-finance workspace with scalar-generic pricing (`f64`,
SIMD, forward `Dual`/`Dual2`, reverse `ArenaTape`), implicit-differentiation (`IFT`)
calibration, PDE/COS/FFT/Monte Carlo engines, Chinese convertible and exchangeable
bond (`ccb`) analytics, counterparty and regulatory capital engines, branch-and-bound
portfolio optimization, a terminal desk workstation, and a 167-suite benchmark harness.

## Scope

- **Core pricing and calibration:** multi-curve OIS/IBOR/RFR discounting, SVI/eSSVI/SABR
  volatility surfaces, Heston/Bates/rough-volatility/Lévy/Cheyette/G2++ models, ADI PDEs,
  Longstaff–Schwartz and primal-dual Monte Carlo, and cross-asset exotics across rates,
  credit, inflation, FX, commodities, equities, and structured fixed income.
- **Chinese convertible and exchangeable bonds (`ccb`):** immutable SSE/SZSE contract and
  calendar resolution, Tsiveriotis–Fernandes / CRR trees, AFV PDE, LSMC, continuous-time
  jump/VWAP-reset/halt-queue/price-cage PIDE and panel IFT calibration, bondholder
  governance (cliff locks, M&A compensation, A-H Connect, buybacks, CSRC Orders 180 and
  219), and statutory restructuring / insolvency (EBL reorganization, EB trust margin,
  substantive consolidation, capital-reserve conversion, SPC 2022 misrepresentation).
- **Counterparty risk, regulatory capital, and portfolio optimization:** bilateral XVA,
  ISDA SIMM and Chebyshev dynamic IM/MVA, `SA-CCR`, `BA-CVA`, `SA-CVA`, `FRTB-SbM + RRAO`,
  Basel `MAR22` `FRTB-DRC`, and Basel `CRE54` / NFRA `QCCP` central-clearing capital,
  paired with `PortfolioDag` caching, coherent risk/allocation engines, and certified
  outward-rounded interval branch-and-bound (`BnB`) co-optimizing `SA-CCR`, `SA-CVA`, and
  full `FRTB-SA` (`SbM + RRAO + MAR22 DRC`, including option-stripped convertible JTD and
  seniority-ordered DRC overlays) alongside `CRE54` / NFRA `QCCP` clearing capital with
  `Dual2` quote sensitivities.
- **Workstation and benchmarks:** `ql-terminal` renders a 148-tab Braille/ANSI risk
  workstation and live regulatory quote-jet panels (`FrtbQccpWorkstation`,
  `FrtbDrcWorkstation`); `ql-benches` runs 167 statistical timing and numerical-parity
  suites.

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

- [Architecture and 24-crate map](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
- [API failure and compatibility contracts](docs/API_FAILURE_CONTRACTS.md)
- [Numerical methods and assumptions](knowledge_base/04_SOTA_QUANT_COMPUTING_PARADIGMS.md)
- [Cross-domain approximation formulas](docs/ANALYTICAL_APPROXIMATIONS.md)
- [Research navigation and references](knowledge_base/README.md)

Some literature-inspired kernels are simplified proxies. AD agreement tests
differentiation of the implemented function; independent identities and limiting
cases test its mathematical behavior.

## Benchmarks

The [scorecard](crates/ql-benches/BENCHMARK_RESULTS.md) compares Rust baselines
with optimized Rust implementations across 167 suites. See the
[methodology](knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md) for workloads
and interpretation.

```sh
# Print measurements without changing the scorecard:
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Publish a new scorecard explicitly:
cargo run -p ql-benches --release --locked -- --write-report --scale 5
```
