# Architectural Debt Remediation Plan

This plan governs the post-review hardening loop. Each stage is independently
committed and verified; a completed stage is replaced by the next active goal.
Financial formulas, calibration algorithms, random streams, and model outputs
are explicitly out of scope.

## Stage 1 — Reproducibility and CI provenance

**Objective:** make a clean clone reproducibly restore every non-registry input
and run the same warning/error gates used locally.

**Work:**

- pin local dependency URLs and commits in one machine-readable manifest;
- restore exact checkouts without overwriting tracked local edits;
- add hosted CI with the pinned nightly, formatting, clippy, rustdoc, tests,
  benchmark parity, and dependency-policy gates;
- keep generated benchmark reports isolated from the clean-tree gate.

**Acceptance evidence:** a clean CI checkout can execute the restore script,
`cargo metadata --locked`, `cargo deny`, and `scripts/verify_workspace.py`.

Stage 1 is complete in commits `c868b80`, `5a0f5ef`, and `5818a62`.

## Stage 2 — Cache correctness and verification policy

**Objective:** remove ambiguity between incremental dependency caching and
audit-grade recomputation.

**Work:** exact structural dependency comparisons, explicit cache policy in the
API, and parity checks between cached and uncached paths. Preserve the current
fast path unless an owner-approved performance review authorizes a behavioral
change.

Stage 2 implementation is complete: cache hits use exact bit-level and
structural dependency comparisons, and the uncached verification path is
retained. Relevant portfolio tests and Suite 8 benchmark parity passed before
replacing this goal with Stage 3.

## Stage 3 — Failure contracts and error taxonomy

**Objective:** make fallible APIs the default integration boundary without
breaking compatibility wrappers.

**Work:** crate-local typed errors, `try_*` promotion in service-facing docs,
validated bytecode/market inputs, and documented panic contracts.

Stage 3 implementation is complete for the safe compatibility-preserving
surface: `PortfolioError`, typed portfolio/context/curve and uncached evaluators,
validated bytecode, strict market context, typed script/interpolation/curve construction, and
`docs/API_FAILURE_CONTRACTS.md` are available. A future breaking-release pass
may promote strict methods to the primary names.

## Stage 4 — Maintainability and registry simplification

**Objective:** reduce large source-owned monoliths and manual parallel registries without
editing formulas.

**Work:** mechanically split benchmark/domain/terminal modules, generate or
validate registries from one source, preserve public re-exports, and compare
symbol inventories before and after each split.

Stage 4 is complete for this safe pass with Suite 149 and Suite 150 folded into
the consolidated source-owned benchmark catalog (`catalog.rs`), the
ordered registry and catalog now share one flat implementation surface, terminal
tests (compact integration suites), and preserved
`pub use` surfaces. Portfolio, XVA, models, DML, fixed-income, credit, rates, FX, exotics, and
math integration tests are each consolidated into one crate-level test target.
Production model re-exports remain stable, and all source files are flat under
each crate `src/` directory. Production modules for
models, DML econometrics, fixed-income MBS/callable/convertible books, credit
CDO/CDS options, volatility variance/smile, curves, commodities, FX, exotics,
and portfolio allocation/execution/risk/factor books are now split into focused
submodules as well. The terminal workstation keeps tabs, canvas, scenario/frame data, live metrics,
and workstation state in flat source-owned files. Remaining
benchmark implementation code is intentionally source-owned/internal and is
covered by registry/parity checks.

## Stage 5 — Verification signal and performance discipline

**Objective:** keep only high-signal checks while reducing compile and runtime
overhead.

**Work:** measure duplicate test targets, consolidate only when coverage is
proven equivalent, separate parity from timing gates, and document benchmark
noise/host assumptions.

Stage 5 benchmark-test simplification is complete: duplicate harness
tests were replaced by three high-signal checks while the full runner still
executes all 150 parity workloads. Timing gates remain opt-in.

## Stage 6 — Final adversarial audit

Run the full review again from a clean checkout. Search for stale counts,
unvalidated public inputs, panic-bearing service paths, dirty dependency trees,
registry drift, warning regressions, and benchmark/report inconsistencies.
Stop only when no actionable debt remains within the no-algorithm-change
constraint; any owner-approved design debt must be explicitly recorded.

Stage 6 acceptance passed on the pinned toolchain: full release tests, clippy,
rustdoc, cargo-deny, benchmark parity, submodule provenance, and clean-tree
verification all passed. Remaining items are explicitly owner-approved future
refactors rather than unverified defects.

## Stage 7 — Final modular and failure-contract audit

Stage 7 is complete after the modular workstation split, typed scripting/tape/
interpolation/curve boundaries, benchmark implementation rename, full release
verification, benchmark synchronization, and clean-tree review. No ql-rs
algorithm or pricing behavior was changed.

## Stage 8 — Independent clean-tree re-audit

Stage 8 is complete: the Python verification cache artifact was made
non-actionable via `.gitignore`, clean-tree verification passed, and registry,
report, script, provenance, formatting, clippy, rustdoc, and dependency-policy
checks found no remaining ql-rs source debt.

## Stage 9 — Dependency graph and policy remediation

Stage 9 is complete: exact workspace pins for `serde = 1.0.228` and
`thiserror = 2.0.18` unify all proc-macro dependencies on `syn` 2. The
duplicate dependency warning is gone from `cargo tree -d` and cargo-deny;
release tests, benchmark parity, strict warning gates, and report
synchronization remain green in commit `0a8ee5f`.
The verification runner now enforces `cargo tree -d -e normal` as a direct
compile-graph invariant so future lockfile updates cannot silently regress
this result. Typed service adapters now cover DML matrices, exotic
autocallables, commodity/rates calibration, fixed-income spread solves, and
American implied-volatility solves while preserving textual compatibility
wrappers.


## Stage 10 — Round 4 lint and sidecar cleanup

Round 4 is complete for the no-algorithm-change scope. All module-level
`assign_op_pattern` and `needless_range_loop` suppressions were removed and the
code was rewritten with compound assignments and iterator-based loops. The
remaining sidecar-folded helper symbols were normalized to descriptive
module-private names without the generated `__`/`_module_` markers. The current
workspace census is 171 Rust files, 213,513 LOC, 130 `#[test]` functions, and
23 integration targets across 23 crates; zero nested directories remain under
`src/`.

The required sequential gates are the acceptance evidence for this stage:
`cargo test --workspace --quiet`, strict all-targets/all-features Clippy,
warning-as-error rustdoc, and `cargo fmt --all -- --check`. Residual work is limited to explicit panic-contract review and profiling of
allocations in AD/curve/model/rates/vol/credit/XVA/portfolio hot paths; no
pricing formula or calibration algorithm is to be changed.


## Stage 11 — Round 5 cache and topology closure

Round 5 is complete. `CurveCacheKey` and `ExposureCacheKey` are copy-only,
zero-allocation dependency keys; full snapshot comparisons are allocation-free
on cache hits. The benchmark catalog is `crates/ql-benches/src/catalog.rs` and
the terminal metrics file is `crates/ql-terminal/src/workstation_metrics.rs`.
There are 23 integration-test binaries (one per crate), 130 tests, 171 Rust
files, 213,513 Rust LOC, and zero nested `src/` directories.
All 23 library manifests set `test = false` and `doctest = false` because no
crate-local unit/doctest targets remain; this removes empty link/startup work
without weakening integration coverage.

`scripts/verify_workspace.py` now performs fast architectural checks for zero
hashing, zero lint hacks, zero sidecar identifiers, registry parity, and source
topology, and the default clippy gate includes `--all-features`. Benchmark
parity tests use one pass; release benchmarks retain scaled timing samples.
All changes are non-numerical and preserve the documented strict versus
compatibility failure contracts.

## Stage 12 — Round 6 adversarial closure

Round 6 is complete. The workstation frame/chart cache now keys every canvas
by the frame market snapshot, scenario, and selected chart mode; bounded-ring
eviction recomputes missing canvases, and cached frame hits report zero DAG
work while restoring the corresponding risk summary. Mutable `base_market`
changes invalidate market caches. Credit, inflation, XVA, and MVA telemetry
have copy-key interior caches, and the shared seasonality builder is used by
both inflation paths.

The terminal metrics source is a flat sibling module with zero `include!`
usage. The verifier rejects include macros and orphan source files. Typed
market-context AD curves are protected from detached named-curve overwrite,
with a reverse-gradient regression test. Fallback market-context vectors are
lazy. GBM and Hull--White hot loops now hoist invariant terms and reuse
Philox draws without changing path order or numerical results, including the
Chebyshev-DIM short-rate helper; SA-CCR and the
benchmark harness shed avoidable cloning, mutex, and formatting allocations.
The prelude's explicit model exports are consolidated and marked
`doc(no_inline)`, and all 23 manifests are cargo-machete clean.

Round 6 final census is 171 Rust files, 213,728 LOC, 131 tests, 23
integration targets, zero nested source directories, and 23 audited manifests.
The cold warning-as-error workspace rustdoc gate is 6.05 s (Round 5 recorded
169.77 s). Serial gate timings were: workspace tests 6.69 s; strict clippy
0.68 s; cold rustdoc 6.05 s; fmt check 1.59 s; `verify_workspace.py` 7.45 s;
release workspace tests 18.82 s. Round 7 then remediated the independent
Brain-audit findings under the no-algorithm-change constraint.

## Stage 13 — Round 7 adversarial remediation

Round 7 closes the eleven Brain-audit defects and the follow-up workspace
sweep. Structural verification now tokenizes forbidden lint names and dummy
crate imports, so formatting cannot bypass the zero-hash/zero-hack contract.
The curve IFT fallback, Sobol slice bounds, terminal workstation visibility and
purity, CLI mode semantics, Chebyshev tensor hot path, solver closure bounds,
credit/inflation bootstrap allocations, Heston ADI scratch storage, portfolio
closure setup, and TapeVar erf implementation are all remediated with strict
algorithmic invariance.

The sweep additionally reuses scratch vectors in one-dimensional PDE stepping,
LMM simulation, rough-volatility paths, exotics MC paths, commodity trees, and
convertible trees. No hashing, path/include module tricks, forbidden lint
suppression, or dummy crate import remains; `cargo machete` is clean. Round 7
starts from 171 Rust files / 213,728 LOC / 131 tests and ends at 171 files /
214,000 LOC / 134 tests, with 23 integration targets and zero nested source
directories. The final six serial gate timings are recorded in the engineering review and
all passed: workspace tests 5.01 s; strict clippy 0.72 s; cold rustdoc 6.12 s;
format check 1.61 s; `verify_workspace.py` 6.94 s; release tests 19.59 s.

## Stage 14 — Round 8 adversarial remediation and final target census

Round 8 is complete. The terminal workstation's scenario bump is now shared
by frame and live metrics (including `StagflationPlus150Bp`), and the frame/live
BCBS metric equality is asserted across every built-in scenario. CLI parsing
is exposed from the library and the executable's private unit tests are gone;
both executable manifests explicitly disable test harnesses. The verifier
now enforces zero source `#[test]` attributes, `test = false` for every lib/bin
target, and exactly one integration root in every crate.

The Heston and Levy COS/FFT hot paths, LMM path simulation, AFV convertible
PDE, SLV calibration, IFT Jacobian/Hessian builders, one-dimensional PDE,
rough/Bergomi, and selected lattice/commodity kernels were tightened by
hoisting invariant work and reusing scratch buffers without changing formulas,
AD semantics, iteration order, or random streams. The exact live census is
**171 Rust files**, **214,194 Rust LOC**, **134 tests**, **23 integration-test
binaries**, **0 library/binary unit-test binaries**, and **0 nested `src/`
directories** across the 23 crates.

The six serial Round 8 gates all passed: workspace tests **3.77 s**, strict
Clippy **0.14 s**, cold warning-as-error rustdoc **5.66 s**, format check
**1.54 s**, `verify_workspace.py` **6.90 s**, and release workspace tests
**23.07 s**. These timings and census values are synchronized with the live
workspace before the final post-document verification.

## Stage 15 — Round 9 adversarial remediation and census automation

Round 9 closes the lifted-Heston and COS hot-path audit, removes calibration
curve and wide-Hessian scratch allocations, purifies terminal CLI parsing, and
normalizes all integration-test root names. The verifier now checks both latest
review sections against the live source census.

Live census (verify_workspace): 171 Rust files; 134 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six serial Round 9 gates passed with these wall times: workspace tests
**4.84 s**, strict Clippy **1.58 s**, cold warning-as-error rustdoc **6.85 s**,
format check **1.58 s**, verifier **6.93 s**, and release tests **23.12 s**.

## Stage 16 — Round 10 closure

Round 10 closes the spline, curve, COS, Hull--White/XVA, ADI, and iterative
scratch-remediation goals while preserving formulas, AD semantics, summation
order, and RNG streams. The adversarial sweep also added safe bounds for
autocallable, AMC, LMM, XCCS, portfolio, and coupon-leg inputs.

Live census (verify_workspace): 171 Rust files; 135 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six Round 10 gates were run strictly serially:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 7.54 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.13 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.11 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.63 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.91 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 24.21 s |

## Stage 17 — Round 11 closure

Round 11 hardens the verifier against every Rust hashing form, fixes the
Act/Act ICMA weekly/daily divide-by-zero path and mismatched-tenor LMM panic,
and reduces the monotone-convex bootstrap and calibration/MC hot paths to
their required scratch-reuse bounds.  Public curve, credit, inflation, PDE,
commodity, fixed-income, portfolio, and SIMM paths now guard empty/ragged
inputs without changing valid-input mathematics.

Live census (verify_workspace): 171 Rust files; 137 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

Serial Round 11 gate timings:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 6.58 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.38 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.64 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.59 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.86 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 21.50 s |

## Stage 18 — Round 12 closure

Round 12 closes the cat-bond factorial overflow, ragged multi-asset matrix,
quadrature-cache, curve-bootstrap allocation, lattice/MC invariant, and XVA
scratch-remediation goals. Valid numerical algorithms remain unchanged while
malformed public inputs are guarded at service boundaries.

Live census (verify_workspace): 174 Rust files; 140 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six Round 12 gates passed strictly serially; the final wall times are
recorded in the engineering review closure.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.56 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.13 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.75 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.65 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 7.66 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.68 s |
## Stage 19 — Chinese CB domain and resolver boundary

`ccb` is a separate dependency-direction-safe crate.  The resolver consumes
validated terms and an explicit calendar/historical snapshot, returns typed
errors, and compiles one event ledger for later models.  The verifier derives
the integration-root count from the live workspace and requires the CB crate.

Live census (verify_workspace): 184 Rust files; 143 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 20 — CB pricing, calibration, and structural risk boundary

The first CB numerical slice is available behind typed capability statuses:
mandatory-time TF rollback, an AFV/PDE fixed-coupon subset, calibration/risk
reports, and a dedicated structural cache.  No provider SDK or generic
portfolio churn was introduced.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 21 — CB lifecycle eligibility hardening

Strict market provenance is now separated from model approval. A
`HistoricalReplayValidated` report carries an independent-review warning and
cannot set `production_eligible`; only an explicitly promoted
`ProductionCandidate` or `ProductionApproved` capability may do so.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 22 — CB theta risk hardening

The CB risk report no longer returns a placeholder zero theta.  A declared
positive whole-day horizon rolls the resolved event/cashflow grid and the
discount, credit, borrow, and volatility horizons together before repricing;
invalid or post-maturity horizons return typed errors.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 23 — CB key-rate risk hardening

Key-rate DV01 now bumps and reprices each discount-curve pillar independently
instead of repeating the parallel rho.  The strict risk regression confirms a
finite, pillar-specific vector while the existing parallel rate sensitivity is
retained separately.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 24 — CB request-boundary validation

Risk bump magnitudes, calendar-day theta horizons, and investor cost/tax/
borrow/carry overlays are now validated before any model evaluation. NaNs,
negative costs, invalid rates, and fractional or out-of-range theta horizons
return typed `InvalidRequest` errors.

Live census (verify_workspace): 189 Rust files; 160 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 25 — Round 19 algorithmic-invariance remediation

Close the stale caplet trial synchronization, ragged differential-PCA
projection, repeated CDO inverse-normal, and workstation inflation/credit
cache dependencies.  Keep the projection and execution hot paths linear in
the stated dimensions, reuse preallocated scratch, and hoist only terms that
are mathematically step-invariant.  Add only high-signal regressions and keep
the zero-hash, one-test-root, and no-nested-source invariants enforced.

Live census (verify_workspace): 188 Rust files; 193 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates were run strictly sequentially; exact wall times are
recorded below.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 7.73 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.19 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 13.88 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.70 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 7.67 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.49 s |

## Stage 26 — Round 20 algorithmic-invariance remediation

Restore the authorized caplet solver tolerance and scale-aware regression,
single-source the Bachelier kernel, correct the eSSVI hoisted-buffer reset,
and complete the non-CB math/AD/time/instrument/volatility/terminal/benchmark
sweep with finite ragged-input guards.  Keep all valid-input algorithms,
AD semantics, summation order, and RNG streams unchanged; retain the zero-hash
and one-test-root invariants and leave `ccb` under its dedicated follow-up.

Live census (verify_workspace): 188 Rust files; 193 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially with these exact wall times:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.56 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.16 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.19 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.69 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.94 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 24.23 s |

## Stage 27 — CCB rename and numerical-boundary hardening

Rename the prototype Chinese convertible-bond crate to `ccb` and complete the
first hardening pass: reject unrepresentable exact trigger windows and
non-finite thresholds, include conversion lock-up in resolved cache flags,
hoist terminal lattice invariants, linearize dividend jumps, and validate
public make-whole, forward-curve, and market inputs at numerical boundaries.  Preserve all
valid-input arithmetic and the zero-hash/one-test-root/no-nested-source
invariants.

Live census (verify_workspace): 188 Rust files; 194 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times are
recorded below.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 4.13 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.55 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.58 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.61 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 8.42 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.63 s |

## Stage 28 — adversarial cache and resource-boundary remediation

Audit optimized cache keys and public numerical helpers for stale dependency
reuse and attacker-controlled allocations.  Exact inflation quote vectors
now participate in terminal cache identity; impossible K-th-to-default ranks
and overflowing loss-unit sums are rejected before dynamic-programming
allocation.  Preserve valid-input arithmetic, AD semantics, RNG streams, and
the zero-hash/one-test-root/no-nested-source invariants.

Live census (verify_workspace): 188 Rust files; 195 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times are
recorded below.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.53 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.11 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.36 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.67 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.98 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 19.38 s |

## Stage 29 — Phase 0 conformance-harness foundation

The pure `ccb` baseline now has a reusable, immutable conformance report that
checks model prices with scale-aware tolerances and compares the canonical
ordered event/action trace and event-ledger version. The first fixture is
explicit and preserves all valid-input pricing arithmetic; independent
hand-computable cases are the next implementation milestone.

Live census (verify_workspace): 189 Rust files; 196 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.37 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.95 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.36 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.47 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.81 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.75 s |

## Stage 30 — Phase 0 hand-computable fixture set

Five independent hand-computable TF cases now run through the immutable
conformance report: no-conversion redemption, mandatory conversion, certain
default/recovery, zero-volatility conversion, and one-period coupon.  These
fixtures lock discounted cashflow and terminal-payoff invariants without
changing valid-input model formulas; QuantLib-style parity cases are next.

Live census (verify_workspace): 189 Rust files; 201 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.47 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.05 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.96 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.45 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.58 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 1.14 s |

## Stage 31 — Phase 0 QuantLib-style parity matrix

The first external parity slice is now explicit in `ccb`: OTM fixed-coupon
bond-floor parity, zero-credit conversion parity, terminal conversion bounds,
settlement-spanning discrete dividends, and typed floating-coupon rejection.
No valid-input pricing arithmetic changed; the next stage adds call/put/
soft-call, clean/dirty, and convergence parity.

Live census (verify_workspace): 189 Rust files; 202 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.51 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.08 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.07 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.51 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.82 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 1.18 s |

## Stage 32 — Phase 0 exercise and convergence closure

The conformance suite now records hard-call, holder-put, same-date legal
priority, future soft-call capability modes, clean/dirty boundaries, and
TF/AFV grid-convergence behavior.  No valid-input formula changed; the next
stage begins Phase 1 restricted-transfer semantics.

Live census (verify_workspace): 189 Rust files; 204 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 4.42 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.12 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.37 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.53 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.78 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 1.24 s |

## Stage 33 — Phase 1 restricted-transfer semantics

`ConversionEligibility` is now the single pure numerical boundary for
conversion availability. Restricted transfer is an explicit ineligible state,
propagated into resolver flags, settlement validation, theta reconstruction,
and deterministic terminal exercise; a typed capability marker and regression
protect the behavior.

Live census (verify_workspace): 189 Rust files; 205 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.49 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.11 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.33 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.54 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.69 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.77 s |

## Stage 34 — Phase 1 canonical corporate-action ordering

Corporate actions now carry stable canonical ranks/source identities for event
lowering and historical replay. Empty IDs, duplicates, and same-date ratio or
reset conflicts are typed errors; distinct cash actions remain valid and
reversed inputs produce identical event versions/state.

Live census (verify_workspace): 189 Rust files; 206 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.49 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.65 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.31 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.48 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.88 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.80 s |

## Stage 35 — Phase 1 reset floor semantics

Reset event lowering now applies `floor_ratio` relative to the initial
conversion price, rejects a legal floor above the declared upper bound, and
marks the resolved capability.  The regression set checks the helper,
resolved event price, capability, and terminal price while leaving other
valid-input arithmetic unchanged.

Live census (verify_workspace): 189 Rust files; 207 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.51 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.19 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.45 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.49 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.74 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.93 s |

## Stage 36 — Phase 1 delayed exercise schedules

Resolved issuer calls and holder puts now carry explicit decision,
announcement, exercise, settlement, and notice-day schedules.  Out-of-life
notice dates are typed chronology failures; deterministic backends reject
non-zero notice periods instead of silently pricing immediate exercise.

Live census (verify_workspace): 189 Rust files; 208 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.38 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.16 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.13 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.43 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.77 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 2.88 s |

## Stage 37 — Phase 1 clean/dirty exercise settlement

Clean issuer-call and holder-put quotes are resolved into dirty settlement
cash using accrued interest before ex-coupon and no accrued add-on after
ex-coupon.  Event price/cash consistency and boundary regressions are now
explicit in the pure engine.

Live census (verify_workspace): 189 Rust files; 209 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.49 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.76 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.23 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.86 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.01 s |

## Stage 38 — Phase 1 floating fixing conventions

Floating coupons now carry optional explicit fixing dates, validate index and
chronology, and use the declared fixing time for forward-curve resolution.
Curve-less and malformed fixing behavior remains typed and non-silent.

Live census (verify_workspace): 189 Rust files; 210 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.50 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.03 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.57 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.73 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.00 s |

## Stage 39 — Phase 1 default/recovery policy boundary

Deterministic default settlement now has an explicit capability boundary:
bond-recovery and cash-settlement policies use the implemented recovery cash
path, while equity-and-bond/stock settlement and secured/guaranteed support
are typed unsupported.  Recovery and accrued-default cash are no longer
silently applied to unsupported policies.

Live census (verify_workspace): 189 Rust files; 211 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.40 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.33 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.09 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.49 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.84 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.02 s |

## Stage 40 — Phase 2 released-calendar validity

The embedded China exchange calendar now advertises only its released
2024–2025 interval.  `released_for_date` rejects 2026+ without silently
extrapolating holidays; metadata and selector regressions protect the pure
calendar boundary.

Live census (verify_workspace): 189 Rust files; 211 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.51 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.97 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.31 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.52 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.78 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.04 s |






## Stage 41 — Phase 2 data-driven 2026 calendar snapshot

The calendar boundary now accepts released holiday and working-weekend masks
through `from_released_snapshot`, validates their ranges/overlaps, and ships
explicit SSE/SZSE 2026 snapshots.  Selection covers 2024–2026 without
guessing dates beyond the supplied release data.

Live census (verify_workspace): 189 Rust files; 211 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.47 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.49 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.38 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.53 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.72 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.00 s |


## Stage 42 — Phase 2 session and conversion-suspension metadata

Released calendar construction now validates session intervals/lunch breaks/
settlement lag, while resolved contracts carry conversion suspension windows
through eligibility and event-grid flags.  Invalid metadata is typed and no
unknown schedule is inferred.

Live census (verify_workspace): 189 Rust files; 212 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.40 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.53 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.09 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.49 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.84 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.02 s |


## Stage 43 — Phase 2 session and conversion-suspension metadata

Released calendar sessions and conversion suspension windows are now explicit,
validated pure values. The resolver and eligibility state consume them without
holiday extrapolation; all workspace gates pass.

Live census (verify_workspace): 189 Rust files; 212 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 44 — Phase 3 deterministic tree strategy boundary

The deterministic lattice boundary now separates TF strategy selection from
rollback plumbing. The default TF-binomial strategy is explicit, diagnostic,
and bit-for-bit baseline preserving.

Live census (verify_workspace): 189 Rust files; 213 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.47 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.20 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.33 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.72 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.12 s |
## Stage 45 — Phase 3 CRR deterministic tree strategy

CRR is implemented behind the deterministic tree strategy boundary with
risk-neutral transitions and explicit node spots; TF defaults and retains its
baseline outputs. The cross-strategy fixture is finite and convergent.

Live census (verify_workspace): 189 Rust files; 214 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.42 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.59 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.33 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.81 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.15 s |
## Stage 46 — Phase 3 cross-strategy monotonicity and replay

TF/CRR replay and spot-monotonicity invariants now protect the shared
deterministic tree boundary, event-ledger version, and strategy identity.

Live census (verify_workspace): 189 Rust files; 215 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.42 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.09 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.24 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.74 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 1.51 s |
## Stage 47 — Phase 3 shared model action trace

`ModelDiagnostics` now exposes a bounded cross-backend action trace summary
with event version/count and bounded action probabilities, populated by both
TF and AFV reports.

Live census (verify_workspace): 189 Rust files; 216 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.44 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.14 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.29 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.55 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.71 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.16 s |
## Stage 48 — Phase 4 AFV/PDE capability derivation

The AFV/PDE capability matrix is now a derived pure function of resolved
clauses/configuration, and unsupported combinations are rejected before grid
allocation or numerical solving.

Live census (verify_workspace): 189 Rust files; 217 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.38 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.72 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.19 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.76 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.08 s |
## Stage 49 — Phase 4 AFV/PDE scheme selector

The AFV/PDE solver now exposes explicit scheme selection with implicit Euler
as the stable default and a typed boundary for unimplemented
Crank–Nicolson/Rannacher requests.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.44 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.16 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.18 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.74 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.41 s |



## Stage 50 — Phase 4 Crank–Nicolson/Rannacher AFV/PDE

AFV/PDE now has a real Crank–Nicolson path with two implicit startup steps,
while implicit Euler remains a stable fallback/default.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 51 — Phase 4 PDE obstacle diagnostics

AFV/PDE diagnostics now expose complementarity residual and fallback-used
fields, with obstacle residuals integrated into convergence stability.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 52 — Phase 4 PDE boundary/recovery diagnostics

Model diagnostics now report finite PDE boundary values and recovery
conservation error, with scheme-parity regression coverage.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 53 — Phase 4 PDE boundary policies

AFV/PDE rollback assembly now applies explicit absorbing, reflecting, and
asymptotic boundary policies with cross-scheme parity coverage.

Live census (verify_workspace): 189 Rust files; 219 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.44 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.17 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.15 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.50 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.73 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 3.43 s |
## Stage 54 — Phase 4 policy-specific boundary diagnostics

Model diagnostics now expose the selected PDE boundary policy together with
finite boundary values and recovery-conservation error, with cross-scheme
coverage.

Live census (verify_workspace): 189 Rust files; 219 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 55 — Chinese CB domain mechanics, realized vol, and LSMC engine

The phase-2 repairs are reconciled through one deterministic contract/event
representation, with no new external dependencies or source-layout exceptions.

Live census (verify_workspace): 191 Rust files; 227 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 56 — Math solver, interpolation, bivariate AD, and cross-tape non-panic hardening

The math and AD core now has non-panicking boundaries for invalid solver
inputs, domain-safe finite-difference probes, non-positive log nodes, zero-
correlation sensitivities, wrapping Philox counters, and invalid tape outputs.

Live census (verify_workspace): 191 Rust files; 233 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 57 — Term-structure, NSS, option Greeks, realized-vol, and time boundary hardening

Validated constructors and boundary-safe evaluation now cover term structures,
NSS least-squares fitting, option Greeks, realized volatility, credit curves,
and schedules/calendars without changing valid benchmark paths.

Live census (verify_workspace): 191 Rust files; 241 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 58 — Pure CCB zero-hash state key, compact event version, chronology, and SSE/SZSE holiday table

The pure convertible-bond core now uses collision-free structural trigger
state, opt-in replay audit allocation, compact lossless event-book versions,
UTC chronology, valuation-relative floating fixings, waiver cooldown/reset
semantics, partial-redemption exercise scaling, and complete released
2012–2026 SSE/SZSE weekday closures.

Live census (verify_workspace): 191 Rust files; 248 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 59 — Pure CCB deterministic lattice and AFV PDE trigger, corporate-action, dividend, and borrow-carry parity

The pure `ccb` numerical engines now consume event-book triggers directly,
share CSRC conversion-price/ratio evolution with historical state replay,
model off-grid standalone dividends in both rollback schemes, keep AFV bond
floors consistent at interior obstacles, and apply borrow curves exclusively
to equity drift with typed extrapolation errors.

Live census (verify_workspace): 191 Rust files; 253 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 60 — Pure CCB LSMC, bond-yield analytics, OAS/vol calibration, and theta-roll hardening

Close the PE-091 numerical hardening round without widening the pure-engine
boundary. LSMC now rejects unsupported credit/instrument clauses, carries
historical trigger windows, borrow/dividend/corporate-action state, exact
cashflow steps, pre-default regression, discounted recovery floors, and
mutually exclusive stopping actions. Analytics use a log-gross yield root,
partial-redemption-safe tax buckets, dirty event-book put yields, and
outstanding-principal parity/floors. Calibration uses continuous clean quote
semantics, explicit bracket checks, per-quote raw residuals, and selectable
parallel-rate/credit versus credit-only OAS shifts. Theta state rolls preserve
corporate actions and remove crossed ex-dividends; empty future curve pillars
receive a flat continuation node.

The `ccb` suite has **103 tests passing**, and the downstream `ccb_etl`
workspace remains source-compatible.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.


## Stage 61 — Stage 19 summary: Round 13 hot-path and cache closure

The Round 13 follow-up closes the stale caplet trial buffer, ragged DML and
econometrics inputs, quadratic projection loop, repeated CDO inverse-normal
work, and remaining workstation cache-coherence paths.  Loop-invariant
transcendentals and scratch storage were hoisted across rates, credit,
exotics, portfolio, XVA, models, Monte Carlo, and Levy/PDE tails while valid
math, AD, IEEE-754 recurrence, and RNG behavior remain unchanged.  The added
regressions are intentionally minimal and high-signal.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.88 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 2.32 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 7.71 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.70 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 7.33 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.34 s |

## Stage 62 — Round 14 comprehensive post-evolution simplification and hot-path hardening

Complete the shared-helper deduplication, numerical boundary guards,
precomputation, portfolio/XVA cache tightening, terminal/benchmark reuse, and
live documentation census for the post-evolution workspace while preserving
algorithmic and RNG invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 63 — Round 15 adversarial remediation, engine deduplication, and live closure

Round 15 (`Round 57`) closes the post-Round-14 debt: the TF lattice and AFV/PDE now call one
shared contract/state/trigger/recovery helper set; LSMC terminal invariants and
stack regression scratch remove backward-step heap churn while retaining exact
summation order; analytics, calibration, risk, theta shifts, and borrow curves
avoid duplicate work; and CGMY, Chebyshev, Schwartz--Smith, and workstation
exposure paths reuse immutable precomputation or shared ownership. No valid
pricing formulas, AD rules, or RNG streams changed.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates ran strictly sequentially; exact wall times were:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `python3 scripts/verify_workspace.py` | pass | 6.964 s |
| 2 | `cargo check --workspace --all-targets` | pass | 0.057 s |
| 3 | `cargo test --workspace --tests -- --test-threads=1` | pass | 5.103 s |
| 4 | `cargo clippy --workspace --all-targets -- -D warnings` | pass | 0.118 s |
| 5 | `cargo doc --workspace --no-deps` | pass | 0.149 s |
| 6 | `cargo machete` | pass | 0.127 s |

## Stage 64

Round 16 (`Round 58` closure) tightens CCB lattice/PDE hot paths, removes
unneeded probability and summary allocations from convergence, risk, and
calibration calls, and hoists invariant event and tridiagonal work.  Event
ledger formatting, historical replay, and calendar membership now avoid
repeated scans and transient allocations.  Meeting-jump OIS bootstrap,
IRRBB/RKHS curve analytics, credit IFT Jacobians, autocallable AAD chunk
scratch, and MOT IFT refreshes reuse mutable/precomputed state while retaining
exact numerical, AD, and RNG behavior.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 65

Round 17 (`Round 59` closure) completes deep hot-path hoisting, zero-clone XVA
allocation, and structural simplification across XVA/FRTB, rough/SLV/local-vol
models, volatility and rates engines, and PDE/bond/swap instruments.  Shared
scratch buffers and cached interpolation, discount, collateral, correlation,
and quadrature terms remove redundant allocations and evaluations without
changing valid-input formulas, AD behavior, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 66

Round 18 (`Round 60` closure) completes deep XVA survival/CIR and netting-set
hoisting, rough/SLV Monte Carlo cache tightening, volatility-surface polynomial
and calibration-grid reuse, and exotics state-transition deduplication.  The
changes preserve all valid-input numerical formulas, AD differentiation,
summation order, and RNG consumption while removing redundant evaluations and
temporary allocations.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 67

Round 19 (`Round 61` closure) completes invariant hoisting and temporary
buffer reuse across `ql-exotics`, `ql-vol`, `ql-portfolio`, commodities,
inflation, execution, and factor analytics.  Monte Carlo and quadrature
kernels reuse per-asset and per-step terms; barrier and chooser helpers share
discount/normalization work; variance and portfolio routines eliminate
avoidable heap churn while preserving formulas, AD differentiation,
summation order, and RNG consumption.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 68

Round 20 (`Round 62 closure`) closes the tree-DP flattening, allocation
elimination, and AD-tape tightening work in `ql-commodities`, `ql-inflation`,
and `ql-fx`.  Dynamic-programming values, transitions, spots, and continuation
states now use reusable flat buffers; futures, spread, inflation, smile,
barrier, TARF, accumulator, and XCCS routines hoist immutable terms and avoid
duplicate pricing/tape construction.  Mathematical formulas, AD
differentiation rules, summation order, and RNG consumption remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 69

Round 21 (`Round 63 closure`) completes the `ql-credit` allocation-elimination,
complexity-reduction, and hot-path/AD-tape tightening pass.  Flat JLT scratch,
linear pillar-prefix construction, cached tranche and copula probabilities,
CMCDS drift prefixes, and invariant loop hoisting remove avoidable heap churn
and repeated transcendental work while preserving pricing equations,
differentiation rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 70

Round 22 (`Round 64 closure`) completes the `ql-rates` invariant-hoisting,
AD-tape reduction, quadrature reuse, and allocation-elimination pass across
cap/floor, Cheyette, CMS, G2++, LMM, RFR, and swaption hot paths.  The work
retains exact formulas, differentiation behavior, summation topology, and
random-number streams while removing duplicate curve/transcendental calls and
per-node allocations.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 71

Round 23 (`Round 65 closure`) completes hot-path and AD-tape tightening for
`ql-instruments` and `ql-models`.  Invariant discount, drift, volatility,
quadrature, kernel, and PDE coefficients are carried or cached without
altering pricing equations, differentiation rules, summation topology, or RNG
streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 72

Round 24 (`Round 66 closure`) completes the `ql-xva` and `ql-fixed-income`
complexity, allocation, and hot-path tightening pass.  Chebyshev/XVA, FRTB,
SACCR, SIMM, Gregory allocation, wrong-way-risk, contingent-CDS, and
Brigo--Vrins paths reuse scratch state and hoist time-step invariants.
Callable, catastrophe, CoCo, convertible, MBS/CPI, and NSS engines remove
avoidable allocations and duplicate transcendental work while preserving
valid-input formulas, AD rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 73

Round 25 (`Round 67 closure`) completes cross-crate allocation elimination,
invariant hoisting, scratch-buffer reuse, and AD-tape tightening across
`ql-portfolio`, `ql-dml`, `ql-levy`, and `ql-exotics`.  The simplifications
retain all valid-input formulas, differentiation behavior, IEEE-754
accumulation order, and RNG consumption while removing redundant exponentials,
matrix allocations, quadrature-node vectors, and repeated log/square-root work.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 74

Round 26 (`Round 68 closure`) tightens the inflation, FX, commodity,
scripting, and convertible-bond hot paths.  Strike-independent smile pillars,
discount factors, commodity covariance tables, partial-redemption schedules,
lattice recovery terms, and LSMC stopping counts are carried or reused while
all valid-input formulas, AD differentiation, summation topology, and RNG
consumption remain invariant.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 75

Round 27 (`Round 69 closure` / `Stage 75`) closes the deep simplification and
hot-path tightening pass for `ql-fx`, `ql-commodities`, and `ccb`.  Invariant
normal-CDF, logarithm, square-root, discount, and exponential terms are shared;
matching and source-id paths avoid temporary allocations while preserving every
pricing formula, AD rule, summation order, and RNG stream.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 76

Round 28 (`Round 70 closure`) completes the curve-evaluation, event-search,
calendar-mask, AFV tridiagonal, chart-cache, and direct-telemetry cleanup.
The implementation shares immutable factors and bounded cache logic while
retaining all pricing/calibration formulas, differentiation behavior,
summation topology, and random-number streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Stage 77

Round 29 (`Round 71 closure`) completes the cross-crate hot-path and AD-tape
deduplication pass.  AMC calibration, Andersen--Broadie bounds, MC path
simulators, Heston ADI sweeps, Rannacher stepping, civil-calendar routines,
30/360 day counts, and AD primitives now share invariant state and avoid dead
work while preserving all pricing/calibration equations, sensitivities,
summation topology, and random-number streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 78

Round 30 (`Round 72 closure`) completes the deep adversarial refactoring of
`ql-math`, `ql-curves` (`bootstrap`, `curves`), and `ql-vol` (`black`,
`bachelier`, `sabr`, `surface`).  The pass removes redundant interpolation,
solver, copula, distribution, and matrix work; carries bootstrap annuities and
secants; centralizes curve-helper classification; and reuses meeting-jump,
forward, Kalman, greek, SABR/SVI, characteristic-function, and corridor
invariants.  All pricing/calibration formulas, AD differentiation rules,
IEEE-754 summation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 79

Round 31 (`Round 73 closure`) closes the `ql-vol`, `ql-instruments`, and
`ql-models` adversarial refactoring targets.  `ql-vol` now performs one-pass
close validation, precomputes rolling Parkinson/Garman--Klass terms, shares a
Yang--Zhang finalizer, and removes dead ZABR AD work while carrying the forward
power invariant.  `ql-instruments` resolves bond schedules with one date clone
and uses first-order AD for yield root steps and modified duration.  Heston
calibration derives residual/Jacobian/Hessian data in one Dual2 pass, while
short-rate caplet and rough-Heston routines reuse direct squares, standard
deviations, log-moneyness, and volatility-time products.  All pricing and
calibration equations, AD rules, IEEE-754 summation order, and RNG streams are
preserved.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 80

Round 32 (`Round 74 closure` / `Stage 80`) completes the targeted hot-path,
allocation, transcendental, and AD-tape deduplication pass for `ql-models`,
`ql-curves`, and `ql-vol`.  The remediation carries shared factors and
quadrature weights, removes duplicate CDF/exp/sqrt/powf work, and reuses
in-place key-rate storage while retaining every public API, pricing/calibration
equation, AD rule, IEEE-754 summation order, and RNG stream.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 81

Round 33 (`Round 75 closure` / `Stage 81`) completes the hot-path common-
subexpression, loop-invariant, transcendental, and AD-tape tightening pass for
`ql-models`, `ql-rates`, `ql-levy`, `ql-exotics`, `ql-xva`, and `ql-dml` while
retaining all algorithmic and numerical invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 82

Round 34 (`Round 76 closure` / `Stage 82`) completes the deep simplification
and AD-tape hot-path tightening pass for `ql-xva::csa_and_wwr` and
`ql-dml::econometrics`, retaining all algorithmic and numerical invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 83

Round 35 (`Round 77 closure` / `Stage 83`) closes the targeted `ql-portfolio`
`factor_and_shrinkage` and `ql-fixed-income` `mbs_and_cpi` hot-path review.
Loop-invariant factor, risk-parity, style, CPI, MBS, CMO, and mortgage
contingent-claim terms now share precomputed arithmetic and transcendental
values, with consolidated imports and no changes to pricing/calibration
formulas, AD rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 84

Round 36 (`Round 78 closure` / `Stage 84`) closes the targeted
`ql-fx::barriers_and_prdc`, `ql-commodities::schwartz_smith`, `ql-inflation`,
and `ql-terminal` review.  Loop-invariant FX and commodity terms, shared BVN
quadrature nodes, inflation powers/logs, one-pass terminal canvas extrema, and
deterministic workstation helpers now avoid duplicate hot-path work while
preserving pricing/calibration formulas, AD rules, IEEE-754 summation order,
and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 85

Round 37 (`Round 79 closure` / `Stage 85`) closes the targeted `ql-credit`
and `ql-fixed-income` deep audit. Shared discount factors, CDFs, roots,
lattice multipliers, and AD-tape terms are reused on hot paths without
changing pricing/calibration formulas, AD rules, summation order, or RNG
streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 86

Round 38 (`Round 80 closure` / `Stage 86`) completes the `ql-rates`
Cheyette, CMS, G2++, RFR, and swaption hot-path and AD-tape remediation.
Loop-invariant decay, discount, exponential, SABR-power, root-function,
conditional-bond, and quadrature terms are reused while preserving all
algorithmic and numerical invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 87

Round 39 (`Round 81 closure` / `Stage 87`) completes the `ql-exotics`
hot-path and AD-tape tightening pass. Asian, barrier, lookback, basket/rainbow,
cliquet/extensible, double-barrier, quanto-chooser, and discrete-dividend/timer
engines reuse invariant transcendentals and discount factors, avoid redundant
AD divisions and exponentials, and retain pricing equations, AD semantics,
summation order, and RNG consumption exactly.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 88

Round 40 (`Round 82 closure` / `Stage 88`) completes the adversarial
hot-path, allocation, and AD-tape simplification pass for `ql-xva`, `ql-dml`,
and `ql-portfolio` while retaining all algorithmic and numerical invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 89

Round 41 (`Round 83 closure` / `Stage 89`) completes the `ql-portfolio`
execution and risk-measure hot-path and AD-tape tightening pass. Shared
transcendentals, likelihood factors, spectral increments, scratch storage,
and cached calibration basis rows are hoisted or reused while preserving all
algorithmic and numerical invariants.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 90

Round 42 (`Round 84 closure` / `Stage 90`) completes the deep hot-path and
AD-node tightening review for `ql-portfolio::allocation` and the
`ql-fixed-income` callable/convertible bond modules. Upper-triangle symmetry,
cached view products and Hessians, multiplicative discount stepping, and
shared lattice/CDF terms reduce complexity and allocation churn without
changing valid-input formulas, calibration equations, AD rules, summation
order where observable, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 91

Round 43 (`Round 85 closure` / `Stage 91`) completes the targeted
`ql-credit` and `ql-rates` hot-path and loop-invariant remediation. Shared
matrix builders, quadrature nodes/weights, normal terms, covariance
symmetry, simulation constants, and short-rate lattice coefficients are
hoisted or deduplicated without changing valid-input formulas, calibration
equations, AD differentiation rules, summation order where observable, or
RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 92

Round 44 (`Round 86 closure` / `Stage 92`) completes the targeted
`ql-exotics`, `ql-xva`, and `ql-dml` simplification and allocation-remediation
pass. Shared basket symmetry, normal-distribution helpers, discount/log/root
terms, scratch storage, and AD-tape quadrature intermediates are hoisted or
reused while preserving all valid-input formulas, calibration equations, AD
rules, summation order where observable, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 93

Round 45 (`Round 87 closure` / `Stage 93`) completes the targeted
`ql-curves` and `ql-vol` hot-path AD/transcendental deduplication pass. Pure
scalar/fixed-array Bauer--Hamilton, Crump--Eusepi--Moench, and Todorov data
structures now share `Copy`/`PartialEq`; loop-invariant products, exponentials,
normal densities, moment strips, and variance-swap terms are computed once and
reused without altering formulas, AD derivatives, or numerical behavior.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 94

Round 46 (`Round 88 closure` / `Stage 94`) completes the targeted deep-slice
audit and hoisting pass across the FX, instrument, and Lévy modules. Shared
constants, finite-difference steps, discount/forward legs, PDE coefficients,
barrier factors, cumulant moments, and AD intermediates are reused without
changing valid-input numerical output or any algorithmic, calibration,
summation-order, or RNG contract.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 95

Round 47 (`Round 89 closure` / `Stage 95`) completes the deep-slice
commodity and inflation audit. Copy derivations, shared exponentials, moment
products, spread-volatility intermediates, and inflation loop constants are
hoisted or reused without changing valid-input numerical output, pricing or
calibration equations, AD rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 96

Round 48 (`Round 90 closure` / `Stage 96`) closes the `ccb` deep-slice
line-by-line remediation. The pass makes scalar/config/report value types
explicitly `Copy` where valid, hoists lattice and LSMC invariants, buckets
crossed events once, centralizes conversion eligibility, matches dividends in
one pass, and reuses risk denominators and resolved event indices without
algorithmic or numerical drift.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 97

Round 49 (`Round 91 closure` / `Stage 97`) completes the deep audit and refactoring pass across `ql-scripting` and `ql-benches`. AST, VM, and benchmark value semantics are complete; scripted-product and bytecode buffers are pre-sized; the GBM pricing loop hoists invariant AD terms; and the Dual<4>/central-difference benchmark runners now share allocation-free helper paths without changing public APIs, formulas, AD rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

```text
```
Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

```text
    Checking ql-benches v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-benches)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.78s
```
Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

```text
    Checking ql-benches v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-benches)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.99s
```
Exit status: `0`.

### Gate 4 — `cargo machete`

```text
Analyzing dependencies of crates in this directory...
cargo-machete didn't find any unused dependencies in this directory. Good job!
Done!
```
Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

```text
   Compiling ql-scripting v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-scripting)
   Compiling ql-portfolio v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-portfolio)
   Compiling ql-terminal v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-terminal)
   Compiling ql-benches v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-benches)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 4.54s
────────────
 Nextest run ID 4e7f0cb0-afa8-446d-af2b-a6f69cff8cb3 with nextest profile: default
    Starting 262 tests across 24 binaries
        PASS [   0.008s] (  1/262) ccb::ccb_suite adversarial_contract_values_and_trigger_rules_are_rejected
        PASS [   0.009s] (  2/262) ccb::ccb_suite coupon_accrual_and_ex_coupon_boundaries_are_consistent
        PASS [   0.009s] (  3/262) ccb::ccb_suite compatibility_fixture_manifest_is_pinned_and_typed
        PASS [   0.011s] (  4/262) ccb::ccb_suite contract_validation_and_resolution_are_deterministic
        PASS [   0.011s] (  5/262) ccb::ccb_suite default_recovery_event_is_applied_as_a_bounded_cash_value
        PASS [   0.011s] (  6/262) ccb::ccb_suite accrued_interest_is_zero_at_period_end_and_scales_to_price_points
        PASS [   0.012s] (  7/262) ccb::ccb_suite calibration_rejects_non_finite_and_one_sided_quote_bounds
        PASS [   0.012s] (  8/262) ccb::ccb_suite event_aware_lattice_is_finite_and_reports_limits
        PASS [   0.013s] (  9/262) ccb::ccb_suite bounded_joint_calibration_is_deterministic_and_ranked
        PASS [   0.013s] ( 10/262) ccb::ccb_suite call_waiver_resets_history_and_enforces_post_waiver_cooldown
        PASS [   0.013s] ( 11/262) ccb::ccb_suite conversion_settlement_respects_business_day_lag
        PASS [   0.014s] ( 12/262) ccb::ccb_suite afv_pde_subset_is_finite_and_explicit
        PASS [   0.014s] ( 13/262) ccb::ccb_suite directional_triggers_and_future_state_reset_are_path_safe
        PASS [   0.014s] ( 14/262) ccb::ccb_suite afv_exact_trigger_mode_reuses_event_probabilities_for_multiple_calls
        PASS [   0.017s] ( 15/262) ccb::ccb_suite calibration_rejects_incompatible_conventions_and_quotes_typed
        PASS [   0.017s] ( 16/262) ccb::ccb_suite dirty_and_clean_mid_coupon_calibration_are_equivalent
        PASS [   0.017s] ( 17/262) ccb::ccb_suite call_and_put_windows_lower_to_each_covered_business_date
        PASS [   0.017s] ( 18/262) ccb::ccb_suite calendar_version_handles_china_holidays_and_working_weekends
        PASS [   0.017s] ( 19/262) ccb::ccb_suite afv_pde_event_grid_converges_toward_tf_baseline
        PASS [   0.008s] ( 20/262) ccb::ccb_suite event_book_rejects_unresolved_same_priority_exercises
        PASS [   0.018s] ( 21/262) ccb::ccb_suite corporate_action_terms_replay_and_afv_bond_floor_are_consistent
        PASS [   0.010s] ( 22/262) ccb::ccb_suite event_state_key_keeps_exact_trigger_trajectory_without_hashing
        PASS [   0.020s] ( 23/262) ccb::ccb_suite discrete_dividend_policies_are_explicit_and_finite
        PASS [   0.010s] ( 24/262) ccb::ccb_suite floating_coupon_is_an_explicit_capability_error
        PASS [   0.008s] ( 25/262) ccb::ccb_suite future_trigger_path_state_is_bounded_and_rolls_n_of_m
        PASS [   0.010s] ( 26/262) ccb::ccb_suite exact_trigger_resource_limits_apply_to_tf_and_afv
        PASS [   0.010s] ( 27/262) ccb::ccb_suite forward_curve_interpolation_and_domain_errors_are_typed
        PASS [   0.014s] ( 28/262) ccb::ccb_suite event_transforms_change_tf_value_for_reset_and_corporate_action
        PASS [   0.024s] ( 29/262) ccb::ccb_suite dividend_mapping_converges_within_numerical_bounds_across_engines
        PASS [   0.011s] ( 30/262) ccb::ccb_suite future_soft_call_mode_is_explicit_not_silently_historical
        PASS [   0.010s] ( 31/262) ccb::ccb_suite historical_duplicate_dates_are_conflicting_not_silently_overwritten
        PASS [   0.025s] ( 32/262) ccb::ccb_suite clean_mid_coupon_volatility_and_credit_only_oas_calibrate_with_raw_residuals
        PASS [   0.009s] ( 33/262) ccb::ccb_suite issuer_hard_protection_removes_protected_call_dates
        PASS [   0.009s] ( 34/262) ccb::ccb_suite legacy_joint_entrypoint_reports_typed_migration_error
        PASS [   0.013s] ( 35/262) ccb::ccb_suite interior_soft_call_and_directional_put_activate_on_the_declared_side
        PASS [   0.007s] ( 36/262) ccb::ccb_suite make_whole_table_has_exact_knots_interpolation_and_domain_status
        PASS [   0.014s] ( 37/262) ccb::ccb_suite future_trigger_rejection_ignores_historical_audit_presence
        PASS [   0.007s] ( 38/262) ccb::ccb_suite malformed_contract_returns_typed_error
        PASS [   0.014s] ( 39/262) ccb::ccb_suite historical_replay_applies_actions_without_look_ahead
        PASS [   0.010s] ( 40/262) ccb::ccb_suite make_whole_ratio_cap_is_enforced_at_knots_and_between_knots
        PASS [   0.007s] ( 41/262) ccb::ccb_suite market_snapshot_rejects_misaligned_and_past_inputs
        PASS [   0.018s] ( 42/262) ccb::ccb_suite floating_coupon_resolves_with_explicit_forward_curve
        PASS [   0.018s] ( 43/262) ccb::ccb_suite floating_forward_curve_bump_changes_resolved_price
        PASS [   0.011s] ( 44/262) ccb::ccb_suite mandatory_conversion_date_resolves_to_an_exercise_event
        PASS [   0.009s] ( 45/262) ccb::ccb_suite oas_calibration_honors_weighted_quotes_and_huber_loss
        PASS [   0.009s] ( 46/262) ccb::ccb_suite official_holidays_and_session_validation_are_explicit
        PASS [   0.015s] ( 47/262) ccb::ccb_suite lsmc_is_seed_deterministic_and_reports_exercise_probabilities
        PASS [   0.010s] ( 48/262) ccb::ccb_suite numerical_requests_reject_zero_resource_and_risk_steps
        PASS [   0.007s] ( 49/262) ccb::ccb_suite partial_redemption_replay_reduces_outstanding_principal
        PASS [   0.012s] ( 50/262) ccb::ccb_suite market_credit_recovery_changes_continuous_default_recovery
        PASS [   0.007s] ( 51/262) ccb::ccb_suite partial_redemption_scales_exercise_and_default_cash
        PASS [   0.007s] ( 52/262) ccb::ccb_suite partial_redemption_tax_and_active_window_put_yield_are_supported
        PASS [   0.010s] ( 53/262) ccb::ccb_suite partial_redemption_is_a_cashflow_event_with_bounded_fraction
        PASS [   0.007s] ( 54/262) ccb::ccb_suite phase0_hand_computable_mandatory_conversion_fixture
        PASS [   0.012s] ( 55/262) ccb::ccb_suite one_dimensional_oas_calibration_reports_rank_and_residual
        PASS [   0.007s] ( 56/262) ccb::ccb_suite phase0_hand_computable_zero_volatility_conversion_fixture
        PASS [   0.037s] ( 57/262) ccb::ccb_suite compact_event_version_is_small_and_sensitive_to_event_mutations
        PASS [   0.008s] ( 58/262) ccb::ccb_suite phase0_hand_computable_one_period_coupon_fixture
        PASS [   0.008s] ( 59/262) ccb::ccb_suite phase0_hand_computable_redemption_and_no_conversion_fixture
        PASS [   0.010s] ( 60/262) ccb::ccb_suite phase0_conformance_report_captures_prices_and_canonical_trace
        PASS [   0.010s] ( 61/262) ccb::ccb_suite phase0_hand_computable_certain_default_fixture
        PASS [   0.006s] ( 62/262) ccb::ccb_suite phase1_clean_exercise_prices_are_lowered_to_dirty_cash_settlement
        PASS [   0.009s] ( 63/262) ccb::ccb_suite phase0_quantlib_style_parity_matrix
        PASS [   0.012s] ( 64/262) ccb::ccb_suite phase0_call_put_soft_call_and_clean_dirty_fixtures
        PASS [   0.006s] ( 65/262) ccb::ccb_suite phase1_reset_floor_ratio_becomes_a_legal_resolved_floor_price
        PASS [   0.007s] ( 66/262) ccb::ccb_suite phase1_floating_coupon_fixing_date_is_explicit_and_curve_driven
        PASS [   0.006s] ( 67/262) ccb::ccb_suite phase1_restricted_transfer_is_explicit_conversion_ineligibility
        PASS [   0.007s] ( 68/262) ccb::ccb_suite phase2_session_metadata_and_conversion_suspension_are_resolved
        PASS [   0.008s] ( 69/262) ccb::ccb_suite phase1_corporate_actions_have_canonical_order_and_conflicts
        PASS [   0.008s] ( 70/262) ccb::ccb_suite phase1_default_policy_and_credit_support_capabilities_are_explicit
        PASS [   0.008s] ( 71/262) ccb::ccb_suite phase1_notice_periods_resolve_explicitly_and_are_not_priced_as_immediate
        PASS [   0.009s] ( 72/262) ccb::ccb_suite phase3_crr_tree_strategy_is_finite_and_converges_toward_tf
        PASS [   0.007s] ( 73/262) ccb::ccb_suite phase4_afv_capability_matrix_is_derived_from_contract_and_mode
        PASS [   0.004s] ( 74/262) ccb::ccb_suite schema_is_explicit
        PASS [   0.007s] ( 75/262) ccb::ccb_suite phase3_tf_tree_strategy_boundary_preserves_baseline
        PASS [   0.005s] ( 76/262) ccb::ccb_suite same_date_dividend_equity_distribution_conflict_is_symmetric
        PASS [   0.005s] ( 77/262) ccb::ccb_suite pure_engine_resource_and_capability_limits_are_typed
        PASS [   0.005s] ( 78/262) ccb::ccb_suite statutory_distribution_rounding_and_calendar_horizon_are_deterministic
        PASS [   0.007s] ( 79/262) ccb::ccb_suite same_date_exercise_uses_resolved_priority
        PASS [   0.011s] ( 80/262) ccb::ccb_suite phase3_shared_action_trace_payload_is_present_in_tf_and_afv
        PASS [   0.005s] ( 81/262) ccb::ccb_suite terminal_horizon_is_not_truncated_at_the_last_coupon
        PASS [   0.016s] ( 82/262) ccb::ccb_suite phase0_tf_afv_time_grid_convergence_fixture
        PASS [   0.004s] ( 83/262) ccb::ccb_suite trigger_state_space_transitions_are_exact_and_bounded
        PASS [   0.012s] ( 84/262) ccb::ccb_suite phase3_tree_strategies_preserve_spot_monotonicity_and_replay
        PASS [   0.010s] ( 85/262) ccb::ccb_suite pure_batch_pricer_has_no_portfolio_metadata_dependency
        PASS [   0.005s] ( 86/262) ccb::ccb_suite trigger_state_rejects_unrepresentable_rules_and_lockup_is_in_event_grid
        PASS [   0.005s] ( 87/262) ccb::ccb_suite trigger_state_distribution_preserves_probability_mass
        PASS [   0.005s] ( 88/262) ccb::ccb_suite timestamps_require_explicit_timezone
        PASS [   0.008s] ( 89/262) ccb::ccb_suite tf_and_afv_share_trigger_event_capability_boundary
        PASS [   0.005s] ( 90/262) ccb::ccb_suite timestamp_ordering_uses_utc_not_lexical_spelling
        PASS [   0.012s] ( 91/262) ccb::ccb_suite phase4_afv_scheme_selector_preserves_default_and_rejects_unimplemented_cn
        PASS [   0.011s] ( 92/262) ccb::ccb_suite pricing_report_contains_bump_risk_and_capability_version
        PASS [   0.012s] ( 93/262) ccb::ccb_suite phase4_boundary_policies_are_explicit_and_scheme_parity_is_finite
        PASS [   0.004s] ( 94/262) ccb::ccb_suite ultra_short_bond_yield_uses_log_gross_bracket
        PASS [   0.033s] ( 95/262) ccb::ccb_suite lsmc_default_recovery_is_discounted_and_actions_are_exclusive
        PASS [   0.004s] ( 96/262) ql-ad::ad_suite dual_and_tape_match_central_fd
        PASS [   0.004s] ( 97/262) ccb::ccb_suite unsupported_capabilities_are_typed_and_non_silent
        PASS [   0.033s] ( 98/262) ccb::ccb_suite lsmc_rational_moneyness_distinguishes_itm_paths
        PASS [   0.004s] ( 99/262) ql-ad::ad_suite dual2_hessian_matches_fd
        PASS [   0.004s] (100/262) ql-ad::ad_suite simd_erfc_extreme_tails_are_finite
        PASS [   0.008s] (101/262) ccb::ccb_suite theta_roll_drops_crossed_dividend_and_rolls_split_state
        PASS [   0.004s] (102/262) ql-ad::ad_suite tape_gradient_queries_reject_cross_tape_and_rewound_outputs
        PASS [   0.004s] (103/262) ql-ad::ad_suite tape_checkpoint_mark_and_rewind
        PASS [   0.004s] (104/262) ql-ad::ad_suite simd_exp_matches_scalar
        PASS [   0.003s] (105/262) ql-commodities::commodities_suite schwartz_and_spread_parity
        PASS [   0.005s] (106/262) ql-ad::ad_suite tail_safe_erfc_and_normal_cdf_match_scalar
        PASS [   0.004s] (107/262) ql-commodities::commodities_suite seasonal_curve_and_ift_delta
        PASS [   0.004s] (108/262) ql-commodities::commodities_suite gas_storage_terminal_decisions_have_value
        PASS [   0.004s] (109/262) ql-credit::credit_suite credit_suite::kth_to_default_rejects_impossible_rank_without_sizing_an_unbounded_dp
        PASS [   0.006s] (110/262) ql-benches::benches_suite timing_gates_remain_opt_in
        PASS [   0.005s] (111/262) ql-credit::credit_suite bootstrap_quotes_rejects_non_finite_quotes
        PASS [   0.005s] (112/262) ql-commodities::commodities_suite swing_forward_strip_and_storage_dp_are_tree_based
        PASS [   0.004s] (113/262) ql-credit::credit_suite credit_suite::isda_cds_bootstrap_reprices_benchmarks_and_hazard_intervals
        PASS [   0.007s] (114/262) ql-ad::ad_suite simd_normal_cdf_matches_erfc_tail
        PASS [   0.003s] (115/262) ql-curves::curves_suite market_context_ad_preserves_custom_and_named_curves
        PASS [   0.003s] (116/262) ql-curves::curves_suite curve_nan_and_zero_length_forward_boundaries
        PASS [   0.003s] (117/262) ql-curves::curves_suite hagan_west_rejects_non_finite_or_unbounded_grids
        PASS [   0.004s] (118/262) ql-curves::curves_suite discount_short_end_log_linear_anchor
        PASS [   0.017s] (119/262) ccb::ccb_suite standalone_dividends_and_borrow_carry_are_modelled_across_engines
        PASS [   0.008s] (120/262) ql-benches::benches_suite latest_suite_workload_has_live_forward_partials
        PASS [   0.004s] (121/262) ql-dml::dml_suite cholesky_ad_matches_fd
        PASS [   0.003s] (122/262) ql-dml::dml_suite differential_pca_clamps_ragged_rows
        PASS [   0.003s] (123/262) ql-dml::dml_suite pca_and_regression
        PASS [   0.003s] (124/262) ql-exotics::exotics_suite basket_rainbow_suite::rainbow_min_max_and_spread_limits_are_finite
        PASS [   0.008s] (125/262) ql-credit::credit_suite credit_suite::ift_par_cs01_matches_rebootstrap_central_fd
        PASS [   0.003s] (126/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::compound_put_call_parity_and_complex_chooser_reduction
        PASS [   0.004s] (127/262) ql-dml::dml_suite econometrics_2sls_clamps_ragged_observations
        PASS [   0.003s] (128/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::double_barrier_in_out_parity_and_single_barrier_limits
        PASS [   0.004s] (129/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::compound_and_complex_chooser_dual_greeks_match_fd
        PASS [   0.003s] (130/262) ql-exotics::exotics_suite exotics_suite::asian_and_heston_variance
        PASS [   0.003s] (131/262) ql-exotics::exotics_suite exotics_suite::barrier_dual_greeks_live
        PASS [   0.004s] (132/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::double_barrier_dual_greeks_match_central_fd
        PASS [   0.004s] (133/262) ql-dml::dml_suite differential_pca_finds_spread_risk_axis
        PASS [   0.004s] (134/262) ql-exotics::exotics_suite exotics_suite::autocallable_rejects_ragged_correlation_rows
        PASS [   0.003s] (135/262) ql-exotics::exotics_suite exotics_suite::barrier_in_out_parity_all_branches
        PASS [   0.003s] (136/262) ql-exotics::exotics_suite exotics_suite::bgk_monitoring_and_variance_swap
        PASS [   0.003s] (137/262) ql-exotics::exotics_suite exotics_suite::suite23_variance_and_corridor_replication
        PASS [   0.003s] (138/262) ql-exotics::exotics_suite lookback_suite::bgk_discrete_lookback_converges_monotonically
        PASS [   0.008s] (139/262) ql-dml::dml_suite basket_corr_report
        PASS [   0.003s] (140/262) ql-exotics::exotics_suite lookback_suite::lookback_lambda_limit_and_vanilla_bound
        PASS [   0.003s] (141/262) ql-exotics::exotics_suite lookback_suite::chooser_and_quanto_are_ad_safe
        PASS [   0.024s] (142/262) ccb::ccb_suite pure_report_diagnostics_are_finite_and_bounded
        PASS [   0.004s] (143/262) ql-exotics::exotics_suite lookback_suite::lookback_dual5_greeks_match_fd_including_zero_carry
        PASS [   0.004s] (144/262) ql-exotics::exotics_suite lookback_suite::quantlib_reference_fixed_value
        PASS [   0.003s] (145/262) ql-fixed-income::fixed_income_suite cat_bond_high_severity_threshold_stays_finite_for_f64_and_dual
        PASS [   0.004s] (146/262) ql-fixed-income::fixed_income_suite amortizing_cpi_and_agency_mbs_prepayment_oas
        PASS [   0.011s] (147/262) ql-credit::credit_suite structured_credit_suite::lhp_and_cds_option_front_end_protection
        PASS [   0.003s] (148/262) ql-fx::fx_suite fx_suite::sticky_delta_strikes_and_vanna_volga_pillar_interpolation
        PASS [   0.003s] (149/262) ql-fixed-income::fixed_income_suite nss_short_end_and_ols_recovery
        PASS [   0.003s] (150/262) ql-fx::fx_suite fx_suite::vanna_volga_dual3_quote_sensitivities_match_fd
        PASS [   0.005s] (151/262) ql-fixed-income::fixed_income_suite cat_bond_loss_free_and_zero_intensity_limits
        PASS [   0.005s] (152/262) ql-fixed-income::fixed_income_suite nss_fallible_fit_and_boundary_guards
        PASS [   0.003s] (153/262) ql-inflation::inflation_suite legacy_flat_curve_constructor_remains_valid
        PASS [   0.004s] (154/262) ql-fx::fx_suite xccs_suite::fx_forward_points_and_csa_df_round_trip
        PASS [   0.004s] (155/262) ql-fx::fx_suite xccs_suite::xccs_bootstrap_reprices_and_zero_basis_degenerates_to_ois
        PASS [   0.003s] (156/262) ql-inflation::inflation_suite zciis_bootstrap_seasonality_and_daily_cpi_interpolation
        PASS [   0.004s] (157/262) ql-inflation::inflation_suite yoy_inflation_cap_floor_collar_parity_and_dual_greeks
        PASS [   0.004s] (158/262) ql-fx::fx_suite xccs_suite::xccs_ift_basis_dv01_matches_bump_and_rebootstrap
        PASS [   0.004s] (159/262) ql-instruments::instruments_suite american_suite::american_bounds_and_zero_dividend_call_reduction
        PASS [   0.004s] (160/262) ql-inflation::inflation_suite ift_inflation_delta_matches_rebootstrap_fd
        PASS [   0.010s] (161/262) ql-exotics::exotics_suite exotics_suite::suite24_autocallable_price_greeks_and_life_invariants
        PASS [   0.016s] (162/262) ql-credit::credit_suite structured_credit_suite::cdo_tranche_spread_seniority_and_lhp_convergence
        PASS [   0.015s] (163/262) ql-curves::curves_suite multicurve_bootstrap_and_ift_par_dv01_gamma_parity
        PASS [   0.004s] (164/262) ql-instruments::instruments_suite instruments_suite::bond_ytm_ad_and_simd_leg
        PASS [   0.003s] (165/262) ql-levy::levy_suite zero_jump_models_reduce_to_black_scholes
        PASS [   0.003s] (166/262) ql-levy::levy_suite merton_cos_matches_poisson_series
        PASS [   0.003s] (167/262) ql-math::math_suite copula_and_bvn_suite::bvn_dual_derivatives_match_identities
        PASS [   0.003s] (168/262) ql-levy::levy_suite cumulants_match_char_exponent_derivatives
        PASS [   0.003s] (169/262) ql-math::math_suite copula_and_bvn_suite::bvn_identities_and_bounds
        PASS [   0.003s] (170/262) ql-math::math_suite copula_and_bvn_suite::bvn_high_correlation_diagonal_dual_is_finite_and_exact
        PASS [   0.003s] (171/262) ql-math::math_suite math_suite::brent_ad_clamps_domain_bounded_difference_stencil
        PASS [   0.008s] (172/262) ql-instruments::instruments_suite american_suite::american_implied_vol_round_trip
        PASS [   0.004s] (173/262) ql-math::math_suite copula_and_bvn_suite::copula_boundaries_rectangles_and_conditionals
        PASS [   0.003s] (174/262) ql-math::math_suite math_suite::brent_solve_ad_second_order_cross_derivative
        PASS [   0.003s] (175/262) ql-math::math_suite math_suite::interpolation_domains_and_nan_queries_are_typed
        PASS [   0.003s] (176/262) ql-math::math_suite math_suite::bvn_zero_correlation_dual_has_correlation_sensitivity
        PASS [   0.003s] (177/262) ql-math::math_suite math_suite::interpolators_and_distributions
        PASS [   0.003s] (178/262) ql-math::math_suite math_suite::philox_max_path_is_wrapping_and_finite
        PASS [   0.003s] (179/262) ql-math::math_suite math_suite::root_solvers_reject_non_finite_values_and_false_steps
        PASS [   0.003s] (180/262) ql-math::math_suite math_suite::simd_thomas_matches_8_scalar_systems
        PASS [   0.003s] (181/262) ql-mc::mc_suite amc_policy_pays_at_maturity_when_not_exercised_early
        PASS [   0.007s] (182/262) ql-levy::levy_suite levy_dual_sensitivities_match_fd
        PASS [   0.003s] (183/262) ql-models::models_suite hybrid_suite::hybrid_zero_rate_factor_reduces_to_heston
        PASS [   0.005s] (184/262) ql-mc::mc_suite burley_owen_points_are_stratified
        PASS [   0.015s] (185/262) ql-fixed-income::fixed_income_suite convertible_limits_and_dual_greeks
        PASS [   0.005s] (186/262) ql-models::models_suite models_suite::hull_white_swaption_jamshidian_ad_matches_fd
        PASS [   0.006s] (187/262) ql-models::models_suite models_suite::complex_ad_first_and_second_derivatives_match_fd
        PASS [   0.006s] (188/262) ql-models::models_suite models_suite::suite24_rbergomi_and_slv_particle_invariants
        PASS [   0.004s] (189/262) ql-portfolio::portfolio_suite allocation_suite::box_markowitz_budget_bounds_and_errors
        PASS [   0.007s] (190/262) ql-models::models_suite models_suite::cos_heston_parity_and_dual5_sensitivities_match_fd
        PASS [   0.003s] (191/262) ql-portfolio::portfolio_suite allocation_suite::long_only_markowitz_wrapper_is_budgeted
        PASS [   0.003s] (192/262) ql-portfolio::portfolio_suite allocation_suite::risk_parity_matches_budget_contributions
        PASS [   0.021s] (193/262) ql-fixed-income::fixed_income_suite callable_zero_vol_and_oas
        PASS [   0.009s] (194/262) ql-models::models_suite models_suite::lifted_heston_n1_matches_classical
        PASS [   0.003s] (195/262) ql-portfolio::portfolio_suite portfolio_suite::market_context_typed_named_and_ad_views_share_curves
        PASS [   0.031s] (196/262) ql-credit::credit_suite structured_credit_suite::asb_conservation_and_dual_sensitivity
        PASS [   0.003s] (197/262) ql-portfolio::portfolio_suite portfolio_suite::strict_typed_errors_are_matchable
        PASS [   0.003s] (198/262) ql-portfolio::portfolio_suite risk_measures_suite::acerbi_tasche_properties
        PASS [   0.003s] (199/262) ql-portfolio::portfolio_suite risk_measures_suite::gaussian_and_euler_allocations_match_fd
        PASS [   0.004s] (200/262) ql-rates::rates_suite cms_spread_suite::cms_spread_parity_and_collar
        PASS [   0.007s] (201/262) ql-portfolio::portfolio_suite allocation_suite::suite24_mean_cvar_and_execution_invariants
        PASS [   0.004s] (202/262) ql-rates::rates_suite rates_suite::g2_and_cheyette_and_cms
        PASS [   0.004s] (203/262) ql-rates::rates_suite rates_suite::caplet_price_and_strip_reprice
        PASS [   0.023s] (204/262) ql-instruments::instruments_suite instruments_suite::barrier_rebate_survival_and_breached_short_circuit
        PASS [   0.003s] (205/262) ql-rates::rates_suite rates_suite::lmm_clamps_mismatched_tenor_lengths
        PASS [   0.005s] (206/262) ql-rates::rates_suite rates_suite::g2_swaption_dual_parameters_are_live
        PASS [   0.003s] (207/262) ql-rates::rates_suite rfr_suite::hull_white_rfr_and_futures_are_finite
        PASS [   0.008s] (208/262) ql-rates::rates_suite rates_suite::bermudan_tree_and_fd_are_live_for_payer_and_receiver
        PASS [   0.019s] (209/262) ql-mc::mc_suite rqmc_asian_returns_finite_stderr
        PASS [   0.005s] (210/262) ql-rates::rates_suite rates_suite::suite24_g2_fmm_surface_invariants
        PASS [   0.005s] (211/262) ql-rates::rates_suite rates_suite::swaption_settlement_and_sabr_ad
        PASS [   0.003s] (212/262) ql-rates::rates_suite rfr_suite::rfr_caplet_parity_and_ad
        PASS [   0.005s] (213/262) ql-rates::rates_suite rfr_suite::willems_effective_params_and_limits
        PASS [   0.004s] (214/262) ql-rates::rates_suite rfr_suite::willems_forward_looking_uses_original_sabr_and_limits
        PASS [   0.003s] (215/262) ql-scripting::scripting_suite tarn_target_knocks_out_at_the_cap
        PASS [   0.004s] (216/262) ql-terminal::terminal_suite canvas_and_scalar_renderers_are_deterministic
        PASS [   0.005s] (217/262) ql-scripting::scripting_suite tarn_monotone
        PASS [   0.003s] (218/262) ql-terminal::terminal_suite flags_remain_independent
        PASS [   0.034s] (219/262) ql-instruments::instruments_suite instruments_suite::down_barrier_call_rebate_tolerance_and_parity
        PASS [   0.008s] (220/262) ql-time::time_suite icma_weekly_daily_and_empty_reference_periods_are_finite
        PASS [   0.009s] (221/262) ql-time::time_suite holiday_rules
        PASS [   0.005s] (222/262) ql-time::time_suite popcnt_and_daycounts
        PASS [   0.034s] (223/262) ql-mc::mc_suite tape_checkpoint_pathwise_greeks_and_constant_memory
        PASS [   0.003s] (224/262) ql-vol::vol_suite calibration_and_surface_boundaries_are_fallible
        PASS [   0.005s] (225/262) ql-time::time_suite schedule_anchor
        PASS [   0.005s] (226/262) ql-vol::vol_suite calibrated_smile_quote_vegas_and_svi_density_are_finite
        PASS [   0.003s] (227/262) ql-vol::vol_suite implied_vol_first_and_second_derivatives_match_fd
        PASS [   0.004s] (228/262) ql-vol::vol_suite option_delta_parity_and_bachelier_second_greeks
        PASS [   0.004s] (229/262) ql-vol::vol_suite realized_estimators_are_zero_for_constant_bars
        PASS [   0.009s] (230/262) ql-time::time_suite schedule_and_date_boundary_errors_are_fallible
        PASS [   0.036s] (231/262) ql-portfolio::portfolio_suite portfolio_suite::bermudan_swaption_is_curve_dirty_and_has_par_dv01
        PASS [   0.006s] (232/262) ql-vol::vol_suite svi_and_sabr_sensitivities_match_fd
        PASS [   0.008s] (233/262) ql-vol::vol_suite realized_overnight_and_rolling_boundaries
        PASS [   0.006s] (234/262) ql-vol::vol_suite realized_yang_zhang_captures_overnight_gap
        PASS [   0.006s] (235/262) ql-vol::vol_suite realized_rejects_bad_envelopes_and_aligns_rolling_windows
        PASS [   0.025s] (236/262) ql-time::time_suite civil_round_trip_and_imm
        PASS [   0.005s] (237/262) ql-xva::xva_suite chebyshev_interpolation_and_dim_parity
        PASS [   0.032s] (238/262) ql-scripting::scripting_suite asian_call_single_step_matches_black_scholes
        PASS [   0.044s] (239/262) ql-portfolio::portfolio_suite portfolio_suite::incremental_cache_skips_clean_subgraphs_and_aggregates_risk
        PASS [   0.003s] (240/262) ql-xva::xva_suite wwr_zero_preserves_ad_and_epe
        PASS [   0.004s] (241/262) ql-xva::xva_suite hw1f_cubes_preserve_odd_antithetic_path_counts
        PASS [   0.004s] (242/262) ql-xva::xva_suite isda_simm_dual_sensitivities_match_fd
        PASS [   0.004s] (243/262) ql-xva::xva_suite sa_ccr_empty_classes_and_forward_starting_ir
        PASS [   0.059s] (244/262) ql-instruments::instruments_suite instruments_suite::fd1d_european_american_barrier_and_ad_greeks
        PASS [   0.004s] (245/262) ql-xva::xva_suite suite24_frtb_sa_ima_and_bilateral_xva_invariants
        PASS [   0.004s] (246/262) ql-xva::xva_suite multi_netting_set_cube_keeps_legal_sets_separate
        PASS [   0.038s] (247/262) ql-scripting::scripting_suite autocallable_fuzzy_aad_matches_fd
        PASS [   0.064s] (248/262) ql-mc::mc_suite qmc_sobol_bridge_and_simd_gbm_match_black_scholes
        PASS [   0.025s] (249/262) ql-xva::xva_suite hw1f_exposure_cube_csa_and_xva_sensitivities
        PASS [   0.092s] (250/262) ql-terminal::terminal_suite captured_normal_chart_is_not_contaminated_by_later_scenario
        PASS [   0.197s] (251/262) ccb::ccb_suite tf_lattice_exercise_sampling_preserves_daily_callable_value
        PASS [   0.229s] (252/262) ccb::ccb_suite lsmc_hard_call_caps_value_and_lockup_blocks_terminal_conversion
        PASS [   0.169s] (253/262) ql-terminal::terminal_suite public_market_mutation_invalidates_cached_snapshot
        PASS [   0.249s] (254/262) ccb::ccb_suite lsmc_conditional_put_is_not_unconditionally_active
        PASS [   0.205s] (255/262) ql-models::models_suite models_suite::rough_heston_dual5_sensitivities_match_fd_and_short_dated_skew
        PASS [   0.188s] (256/262) ql-terminal::terminal_suite dashboard_chart_modes_and_ansi_path_render
        PASS [   0.229s] (257/262) ql-mc::mc_suite heston_qe_matches_cos_in_feller_violating_regime
        PASS [   0.272s] (258/262) ql-terminal::terminal_suite workstation_batch_covers_all_tabs_and_scenarios
        PASS [   0.339s] (259/262) ql-models::models_suite models_suite::calibrate_heston_recovers_synthetic_surface
        PASS [   0.549s] (260/262) ql-mc::mc_suite two_pass_amc_matches_1d_pde_american_put
        PASS [   0.587s] (261/262) ql-benches::benches_suite all_benchmark_suites_have_parity_and_registry_alignment
        PASS [   1.241s] (262/262) ql-pde::pde_suite fd2d_heston_mcs_and_hv_match_cos_and_1d_american
────────────
     Summary [   1.316s] 262 tests run: 262 passed, 0 skipped
```
Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

```text

running 103 tests
....................................................................................... 87/103
................
test result: ok. 103 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 3 tests
...
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.51s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 5 tests
.....
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 17 tests
.................
test result: ok. 17 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 5 tests
.....
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 12 tests
............
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.48s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.25s


running 1 test
.
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.18s


running 10 tests
..........
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 12 tests
............
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 9 tests
.........
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s

    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.11s
   Generated /home/jakeshea/rust_quantlib/target/doc/ccb/index.html and 23 other files
advisories ok, bans ok, licenses ok, sources ok
+ cargo metadata --locked --format-version 1 --no-deps
+ cargo fmt --all -- --check
+ cargo test --workspace --quiet
+ cargo clippy --workspace --all-targets --all-features -- -D warnings
+ env RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps
+ cargo deny --workspace check --hide-inclusion-graph all
```
Exit status: `0`.


## Stage 98

Round 50 (`Round 92 closure` / `Stage 98`) completes the deep audit and refactoring pass across `ql-ad::scalar`, `ql-math::{tridiagonal,philox}`, `ql-mc::rng`, `ql-pde::grid2d`, and `ql-benches::main`. The pass preserves all public APIs, mathematical and AD rules, IEEE-754 summation order, and RNG streams while deduplicating scalar/SIMD implementations, completing value semantics, extracting shared Sobol seed construction, and tightening hot-path allocations.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

```text
```
Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
```
Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.07s
```
Exit status: `0`.

### Gate 4 — `cargo machete`

```text
Analyzing dependencies of crates in this directory...
cargo-machete didn't find any unused dependencies in this directory. Good job!
Done!
```
Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

```text
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
────────────
 Nextest run ID cedf6050-cd9d-4e1b-8c09-264f0376eb53 with nextest profile: default
    Starting 262 tests across 24 binaries
        PASS [   0.016s] (  1/262) ccb::ccb_suite adversarial_contract_values_and_trigger_rules_are_rejected
        PASS [   0.017s] (  2/262) ccb::ccb_suite directional_triggers_and_future_state_reset_are_path_safe
        PASS [   0.018s] (  3/262) ccb::ccb_suite compatibility_fixture_manifest_is_pinned_and_typed
        PASS [   0.019s] (  4/262) ccb::ccb_suite call_waiver_resets_history_and_enforces_post_waiver_cooldown
        PASS [   0.020s] (  5/262) ccb::ccb_suite calibration_rejects_non_finite_and_one_sided_quote_bounds
        PASS [   0.020s] (  6/262) ccb::ccb_suite coupon_accrual_and_ex_coupon_boundaries_are_consistent
        PASS [   0.020s] (  7/262) ccb::ccb_suite calendar_version_handles_china_holidays_and_working_weekends
        PASS [   0.020s] (  8/262) ccb::ccb_suite accrued_interest_is_zero_at_period_end_and_scales_to_price_points
        PASS [   0.021s] (  9/262) ccb::ccb_suite call_and_put_windows_lower_to_each_covered_business_date
        PASS [   0.021s] ( 10/262) ccb::ccb_suite contract_validation_and_resolution_are_deterministic
        PASS [   0.024s] ( 11/262) ccb::ccb_suite dirty_and_clean_mid_coupon_calibration_are_equivalent
        PASS [   0.025s] ( 12/262) ccb::ccb_suite event_aware_lattice_is_finite_and_reports_limits
        PASS [   0.025s] ( 13/262) ccb::ccb_suite default_recovery_event_is_applied_as_a_bounded_cash_value
        PASS [   0.026s] ( 14/262) ccb::ccb_suite afv_exact_trigger_mode_reuses_event_probabilities_for_multiple_calls
        PASS [   0.027s] ( 15/262) ccb::ccb_suite bounded_joint_calibration_is_deterministic_and_ranked
        PASS [   0.030s] ( 16/262) ccb::ccb_suite conversion_settlement_respects_business_day_lag
        PASS [   0.030s] ( 17/262) ccb::ccb_suite corporate_action_terms_replay_and_afv_bond_floor_are_consistent
        PASS [   0.031s] ( 18/262) ccb::ccb_suite discrete_dividend_policies_are_explicit_and_finite
        PASS [   0.031s] ( 19/262) ccb::ccb_suite afv_pde_subset_is_finite_and_explicit
        PASS [   0.032s] ( 20/262) ccb::ccb_suite afv_pde_event_grid_converges_toward_tf_baseline
        PASS [   0.032s] ( 21/262) ccb::ccb_suite calibration_rejects_incompatible_conventions_and_quotes_typed
        PASS [   0.017s] ( 22/262) ccb::ccb_suite event_book_rejects_unresolved_same_priority_exercises
        PASS [   0.018s] ( 23/262) ccb::ccb_suite exact_trigger_resource_limits_apply_to_tf_and_afv
        PASS [   0.018s] ( 24/262) ccb::ccb_suite floating_coupon_is_an_explicit_capability_error
        PASS [   0.038s] ( 25/262) ccb::ccb_suite clean_mid_coupon_volatility_and_credit_only_oas_calibrate_with_raw_residuals
        PASS [   0.016s] ( 26/262) ccb::ccb_suite future_trigger_path_state_is_bounded_and_rolls_n_of_m
        PASS [   0.018s] ( 27/262) ccb::ccb_suite forward_curve_interpolation_and_domain_errors_are_typed
        PASS [   0.022s] ( 28/262) ccb::ccb_suite event_state_key_keeps_exact_trigger_trajectory_without_hashing
        PASS [   0.024s] ( 29/262) ccb::ccb_suite event_transforms_change_tf_value_for_reset_and_corporate_action
        PASS [   0.018s] ( 30/262) ccb::ccb_suite future_trigger_rejection_ignores_historical_audit_presence
        PASS [   0.019s] ( 31/262) ccb::ccb_suite historical_duplicate_dates_are_conflicting_not_silently_overwritten
        PASS [   0.023s] ( 32/262) ccb::ccb_suite future_soft_call_mode_is_explicit_not_silently_historical
        PASS [   0.018s] ( 33/262) ccb::ccb_suite historical_replay_applies_actions_without_look_ahead
        PASS [   0.045s] ( 34/262) ccb::ccb_suite dividend_mapping_converges_within_numerical_bounds_across_engines
        PASS [   0.026s] ( 35/262) ccb::ccb_suite floating_coupon_resolves_with_explicit_forward_curve
        PASS [   0.020s] ( 36/262) ccb::ccb_suite issuer_hard_protection_removes_protected_call_dates
        PASS [   0.014s] ( 37/262) ccb::ccb_suite make_whole_ratio_cap_is_enforced_at_knots_and_between_knots
        PASS [   0.012s] ( 38/262) ccb::ccb_suite make_whole_table_has_exact_knots_interpolation_and_domain_status
        PASS [   0.013s] ( 39/262) ccb::ccb_suite market_snapshot_rejects_misaligned_and_past_inputs
        PASS [   0.014s] ( 40/262) ccb::ccb_suite malformed_contract_returns_typed_error
        PASS [   0.023s] ( 41/262) ccb::ccb_suite legacy_joint_entrypoint_reports_typed_migration_error
        PASS [   0.026s] ( 42/262) ccb::ccb_suite interior_soft_call_and_directional_put_activate_on_the_declared_side
        PASS [   0.033s] ( 43/262) ccb::ccb_suite floating_forward_curve_bump_changes_resolved_price
        PASS [   0.015s] ( 44/262) ccb::ccb_suite mandatory_conversion_date_resolves_to_an_exercise_event
        PASS [   0.014s] ( 45/262) ccb::ccb_suite numerical_requests_reject_zero_resource_and_risk_steps
        PASS [   0.022s] ( 46/262) ccb::ccb_suite lsmc_is_seed_deterministic_and_reports_exercise_probabilities
        PASS [   0.017s] ( 47/262) ccb::ccb_suite market_credit_recovery_changes_continuous_default_recovery
        PASS [   0.011s] ( 48/262) ccb::ccb_suite partial_redemption_is_a_cashflow_event_with_bounded_fraction
        PASS [   0.011s] ( 49/262) ccb::ccb_suite partial_redemption_replay_reduces_outstanding_principal
        PASS [   0.014s] ( 50/262) ccb::ccb_suite oas_calibration_honors_weighted_quotes_and_huber_loss
        PASS [   0.011s] ( 51/262) ccb::ccb_suite partial_redemption_tax_and_active_window_put_yield_are_supported
        PASS [   0.012s] ( 52/262) ccb::ccb_suite partial_redemption_scales_exercise_and_default_cash
        PASS [   0.014s] ( 53/262) ccb::ccb_suite official_holidays_and_session_validation_are_explicit
        PASS [   0.008s] ( 54/262) ccb::ccb_suite phase0_hand_computable_mandatory_conversion_fixture
        PASS [   0.016s] ( 55/262) ccb::ccb_suite one_dimensional_oas_calibration_reports_rank_and_residual
        PASS [   0.011s] ( 56/262) ccb::ccb_suite phase0_hand_computable_certain_default_fixture
        PASS [   0.008s] ( 57/262) ccb::ccb_suite phase0_hand_computable_redemption_and_no_conversion_fixture
        PASS [   0.009s] ( 58/262) ccb::ccb_suite phase0_hand_computable_one_period_coupon_fixture
        PASS [   0.008s] ( 59/262) ccb::ccb_suite phase1_corporate_actions_have_canonical_order_and_conflicts
        PASS [   0.010s] ( 60/262) ccb::ccb_suite phase0_hand_computable_zero_volatility_conversion_fixture
        PASS [   0.014s] ( 61/262) ccb::ccb_suite phase0_conformance_report_captures_prices_and_canonical_trace
        PASS [   0.007s] ( 62/262) ccb::ccb_suite phase1_restricted_transfer_is_explicit_conversion_ineligibility
        PASS [   0.008s] ( 63/262) ccb::ccb_suite phase1_floating_coupon_fixing_date_is_explicit_and_curve_driven
        PASS [   0.065s] ( 64/262) ccb::ccb_suite compact_event_version_is_small_and_sensitive_to_event_mutations
        PASS [   0.008s] ( 65/262) ccb::ccb_suite phase1_reset_floor_ratio_becomes_a_legal_resolved_floor_price
        PASS [   0.011s] ( 66/262) ccb::ccb_suite phase1_clean_exercise_prices_are_lowered_to_dirty_cash_settlement
        PASS [   0.017s] ( 67/262) ccb::ccb_suite phase0_call_put_soft_call_and_clean_dirty_fixtures
        PASS [   0.012s] ( 68/262) ccb::ccb_suite phase0_quantlib_style_parity_matrix
        PASS [   0.009s] ( 69/262) ccb::ccb_suite phase2_session_metadata_and_conversion_suspension_are_resolved
        PASS [   0.010s] ( 70/262) ccb::ccb_suite phase1_notice_periods_resolve_explicitly_and_are_not_priced_as_immediate
        PASS [   0.012s] ( 71/262) ccb::ccb_suite phase1_default_policy_and_credit_support_capabilities_are_explicit
        PASS [   0.010s] ( 72/262) ccb::ccb_suite phase3_crr_tree_strategy_is_finite_and_converges_toward_tf
        PASS [   0.007s] ( 73/262) ccb::ccb_suite phase4_afv_capability_matrix_is_derived_from_contract_and_mode
        PASS [   0.006s] ( 74/262) ccb::ccb_suite same_date_dividend_equity_distribution_conflict_is_symmetric
        PASS [   0.007s] ( 75/262) ccb::ccb_suite pure_engine_resource_and_capability_limits_are_typed
        PASS [   0.010s] ( 76/262) ccb::ccb_suite phase3_tf_tree_strategy_boundary_preserves_baseline
        PASS [   0.006s] ( 77/262) ccb::ccb_suite schema_is_explicit
        PASS [   0.006s] ( 78/262) ccb::ccb_suite terminal_horizon_is_not_truncated_at_the_last_coupon
        PASS [   0.006s] ( 79/262) ccb::ccb_suite same_date_exercise_uses_resolved_priority
        PASS [   0.012s] ( 80/262) ccb::ccb_suite phase3_shared_action_trace_payload_is_present_in_tf_and_afv
        PASS [   0.006s] ( 81/262) ccb::ccb_suite statutory_distribution_rounding_and_calendar_horizon_are_deterministic
        PASS [   0.011s] ( 82/262) ccb::ccb_suite phase3_tree_strategies_preserve_spot_monotonicity_and_replay
        PASS [   0.011s] ( 83/262) ccb::ccb_suite phase4_afv_scheme_selector_preserves_default_and_rejects_unimplemented_cn
        PASS [   0.020s] ( 84/262) ccb::ccb_suite phase0_tf_afv_time_grid_convergence_fixture
        PASS [   0.011s] ( 85/262) ccb::ccb_suite pricing_report_contains_bump_risk_and_capability_version
        PASS [   0.011s] ( 86/262) ccb::ccb_suite pure_batch_pricer_has_no_portfolio_metadata_dependency
        PASS [   0.006s] ( 87/262) ccb::ccb_suite timestamp_ordering_uses_utc_not_lexical_spelling
        PASS [   0.008s] ( 88/262) ccb::ccb_suite tf_and_afv_share_trigger_event_capability_boundary
        PASS [   0.004s] ( 89/262) ccb::ccb_suite timestamps_require_explicit_timezone
        PASS [   0.004s] ( 90/262) ccb::ccb_suite trigger_state_distribution_preserves_probability_mass
        PASS [   0.003s] ( 91/262) ccb::ccb_suite trigger_state_space_transitions_are_exact_and_bounded
        PASS [   0.005s] ( 92/262) ql-ad::ad_suite dual2_hessian_matches_fd
        PASS [   0.045s] ( 93/262) ccb::ccb_suite lsmc_rational_moneyness_distinguishes_itm_paths
        PASS [   0.004s] ( 94/262) ql-ad::ad_suite dual_and_tape_match_central_fd
        PASS [   0.005s] ( 95/262) ccb::ccb_suite trigger_state_rejects_unrepresentable_rules_and_lockup_is_in_event_grid
        PASS [   0.009s] ( 96/262) ccb::ccb_suite theta_roll_drops_crossed_dividend_and_rolls_split_state
        PASS [   0.004s] ( 97/262) ql-ad::ad_suite simd_exp_matches_scalar
        PASS [   0.004s] ( 98/262) ql-ad::ad_suite simd_erfc_extreme_tails_are_finite
        PASS [   0.005s] ( 99/262) ccb::ccb_suite ultra_short_bond_yield_uses_log_gross_bracket
        PASS [   0.045s] (100/262) ccb::ccb_suite lsmc_default_recovery_is_discounted_and_actions_are_exclusive
        PASS [   0.014s] (101/262) ccb::ccb_suite phase4_boundary_policies_are_explicit_and_scheme_parity_is_finite
        PASS [   0.004s] (102/262) ql-ad::ad_suite simd_normal_cdf_matches_erfc_tail
        PASS [   0.003s] (103/262) ql-ad::ad_suite tail_safe_erfc_and_normal_cdf_match_scalar
        PASS [   0.003s] (104/262) ql-ad::ad_suite tape_gradient_queries_reject_cross_tape_and_rewound_outputs
        PASS [   0.003s] (105/262) ql-ad::ad_suite tape_checkpoint_mark_and_rewind
        PASS [   0.003s] (106/262) ql-commodities::commodities_suite gas_storage_terminal_decisions_have_value
        PASS [   0.004s] (107/262) ql-benches::benches_suite timing_gates_remain_opt_in
        PASS [   0.007s] (108/262) ccb::ccb_suite unsupported_capabilities_are_typed_and_non_silent
        PASS [   0.005s] (109/262) ql-benches::benches_suite latest_suite_workload_has_live_forward_partials
        PASS [   0.004s] (110/262) ql-commodities::commodities_suite schwartz_and_spread_parity
        PASS [   0.004s] (111/262) ql-credit::credit_suite credit_suite::kth_to_default_rejects_impossible_rank_without_sizing_an_unbounded_dp
        PASS [   0.004s] (112/262) ql-credit::credit_suite bootstrap_quotes_rejects_non_finite_quotes
        PASS [   0.003s] (113/262) ql-curves::curves_suite hagan_west_rejects_non_finite_or_unbounded_grids
        PASS [   0.003s] (114/262) ql-curves::curves_suite discount_short_end_log_linear_anchor
        PASS [   0.005s] (115/262) ql-commodities::commodities_suite seasonal_curve_and_ift_delta
        PASS [   0.004s] (116/262) ql-curves::curves_suite market_context_ad_preserves_custom_and_named_curves
        PASS [   0.005s] (117/262) ql-credit::credit_suite credit_suite::isda_cds_bootstrap_reprices_benchmarks_and_hazard_intervals
        PASS [   0.017s] (118/262) ccb::ccb_suite standalone_dividends_and_borrow_carry_are_modelled_across_engines
        PASS [   0.005s] (119/262) ql-commodities::commodities_suite swing_forward_strip_and_storage_dp_are_tree_based
        PASS [   0.005s] (120/262) ql-curves::curves_suite curve_nan_and_zero_length_forward_boundaries
        PASS [   0.003s] (121/262) ql-dml::dml_suite cholesky_ad_matches_fd
        PASS [   0.003s] (122/262) ql-dml::dml_suite econometrics_2sls_clamps_ragged_observations
        PASS [   0.003s] (123/262) ql-dml::dml_suite differential_pca_clamps_ragged_rows
        PASS [   0.003s] (124/262) ql-exotics::exotics_suite basket_rainbow_suite::rainbow_min_max_and_spread_limits_are_finite
        PASS [   0.009s] (125/262) ql-credit::credit_suite credit_suite::ift_par_cs01_matches_rebootstrap_central_fd
        PASS [   0.004s] (126/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::compound_and_complex_chooser_dual_greeks_match_fd
        PASS [   0.003s] (127/262) ql-exotics::exotics_suite exotics_suite::autocallable_rejects_ragged_correlation_rows
        PASS [   0.005s] (128/262) ql-dml::dml_suite pca_and_regression
        PASS [   0.005s] (129/262) ql-dml::dml_suite differential_pca_finds_spread_risk_axis
        PASS [   0.002s] (130/262) ql-exotics::exotics_suite exotics_suite::barrier_in_out_parity_all_branches
        PASS [   0.003s] (131/262) ql-exotics::exotics_suite exotics_suite::asian_and_heston_variance
        PASS [   0.004s] (132/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::compound_put_call_parity_and_complex_chooser_reduction
        PASS [   0.004s] (133/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::double_barrier_dual_greeks_match_central_fd
        PASS [   0.004s] (134/262) ql-exotics::exotics_suite double_barrier_and_compound_suite::double_barrier_in_out_parity_and_single_barrier_limits
        PASS [   0.003s] (135/262) ql-exotics::exotics_suite exotics_suite::suite23_variance_and_corridor_replication
        PASS [   0.005s] (136/262) ql-exotics::exotics_suite exotics_suite::barrier_dual_greeks_live
        PASS [   0.023s] (137/262) ccb::ccb_suite pure_report_diagnostics_are_finite_and_bounded
        PASS [   0.010s] (138/262) ql-credit::credit_suite structured_credit_suite::lhp_and_cds_option_front_end_protection
        PASS [   0.005s] (139/262) ql-exotics::exotics_suite exotics_suite::bgk_monitoring_and_variance_swap
        PASS [   0.003s] (140/262) ql-exotics::exotics_suite lookback_suite::bgk_discrete_lookback_converges_monotonically
        PASS [   0.003s] (141/262) ql-exotics::exotics_suite lookback_suite::chooser_and_quanto_are_ad_safe
        PASS [   0.003s] (142/262) ql-exotics::exotics_suite lookback_suite::lookback_dual5_greeks_match_fd_including_zero_carry
        PASS [   0.010s] (143/262) ql-dml::dml_suite basket_corr_report
        PASS [   0.003s] (144/262) ql-exotics::exotics_suite lookback_suite::lookback_lambda_limit_and_vanilla_bound
        PASS [   0.004s] (145/262) ql-exotics::exotics_suite lookback_suite::quantlib_reference_fixed_value
        PASS [   0.004s] (146/262) ql-fixed-income::fixed_income_suite cat_bond_loss_free_and_zero_intensity_limits
        PASS [   0.003s] (147/262) ql-fixed-income::fixed_income_suite nss_fallible_fit_and_boundary_guards
        PASS [   0.004s] (148/262) ql-fixed-income::fixed_income_suite cat_bond_high_severity_threshold_stays_finite_for_f64_and_dual
        PASS [   0.004s] (149/262) ql-fixed-income::fixed_income_suite amortizing_cpi_and_agency_mbs_prepayment_oas
        PASS [   0.003s] (150/262) ql-fx::fx_suite fx_suite::vanna_volga_dual3_quote_sensitivities_match_fd
        PASS [   0.003s] (151/262) ql-fx::fx_suite fx_suite::sticky_delta_strikes_and_vanna_volga_pillar_interpolation
        PASS [   0.003s] (152/262) ql-fx::fx_suite xccs_suite::fx_forward_points_and_csa_df_round_trip
        PASS [   0.003s] (153/262) ql-fixed-income::fixed_income_suite nss_short_end_and_ols_recovery
        PASS [   0.014s] (154/262) ql-credit::credit_suite structured_credit_suite::cdo_tranche_spread_seniority_and_lhp_convergence
        PASS [   0.004s] (155/262) ql-fx::fx_suite xccs_suite::xccs_bootstrap_reprices_and_zero_basis_degenerates_to_ois
        PASS [   0.009s] (156/262) ql-exotics::exotics_suite exotics_suite::suite24_autocallable_price_greeks_and_life_invariants
        PASS [   0.003s] (157/262) ql-inflation::inflation_suite legacy_flat_curve_constructor_remains_valid
        PASS [   0.003s] (158/262) ql-instruments::instruments_suite american_suite::american_bounds_and_zero_dividend_call_reduction
        PASS [   0.003s] (159/262) ql-inflation::inflation_suite yoy_inflation_cap_floor_collar_parity_and_dual_greeks
        PASS [   0.004s] (160/262) ql-fx::fx_suite xccs_suite::xccs_ift_basis_dv01_matches_bump_and_rebootstrap
        PASS [   0.004s] (161/262) ql-inflation::inflation_suite zciis_bootstrap_seasonality_and_daily_cpi_interpolation
        PASS [   0.005s] (162/262) ql-inflation::inflation_suite ift_inflation_delta_matches_rebootstrap_fd
        PASS [   0.003s] (163/262) ql-math::math_suite copula_and_bvn_suite::bvn_dual_derivatives_match_identities
        PASS [   0.003s] (164/262) ql-math::math_suite copula_and_bvn_suite::bvn_high_correlation_diagonal_dual_is_finite_and_exact
        PASS [   0.005s] (165/262) ql-instruments::instruments_suite instruments_suite::bond_ytm_ad_and_simd_leg
        PASS [   0.003s] (166/262) ql-math::math_suite copula_and_bvn_suite::copula_boundaries_rectangles_and_conditionals
        PASS [   0.004s] (167/262) ql-levy::levy_suite cumulants_match_char_exponent_derivatives
        PASS [   0.004s] (168/262) ql-levy::levy_suite zero_jump_models_reduce_to_black_scholes
        PASS [   0.004s] (169/262) ql-levy::levy_suite merton_cos_matches_poisson_series
        PASS [   0.003s] (170/262) ql-math::math_suite math_suite::brent_ad_clamps_domain_bounded_difference_stencil
        PASS [   0.017s] (171/262) ql-curves::curves_suite multicurve_bootstrap_and_ift_par_dv01_gamma_parity
        PASS [   0.003s] (172/262) ql-math::math_suite math_suite::brent_solve_ad_second_order_cross_derivative
        PASS [   0.003s] (173/262) ql-math::math_suite copula_and_bvn_suite::bvn_identities_and_bounds
        PASS [   0.003s] (174/262) ql-math::math_suite math_suite::bvn_zero_correlation_dual_has_correlation_sensitivity
        PASS [   0.008s] (175/262) ql-instruments::instruments_suite american_suite::american_implied_vol_round_trip
        PASS [   0.003s] (176/262) ql-math::math_suite math_suite::simd_thomas_matches_8_scalar_systems
        PASS [   0.003s] (177/262) ql-math::math_suite math_suite::interpolators_and_distributions
        PASS [   0.003s] (178/262) ql-math::math_suite math_suite::root_solvers_reject_non_finite_values_and_false_steps
        PASS [   0.003s] (179/262) ql-math::math_suite math_suite::interpolation_domains_and_nan_queries_are_typed
        PASS [   0.007s] (180/262) ql-levy::levy_suite levy_dual_sensitivities_match_fd
        PASS [   0.003s] (181/262) ql-mc::mc_suite amc_policy_pays_at_maturity_when_not_exercised_early
        PASS [   0.004s] (182/262) ql-math::math_suite math_suite::philox_max_path_is_wrapping_and_finite
        PASS [   0.014s] (183/262) ql-fixed-income::fixed_income_suite convertible_limits_and_dual_greeks
        PASS [   0.003s] (184/262) ql-models::models_suite hybrid_suite::hybrid_zero_rate_factor_reduces_to_heston
        PASS [   0.005s] (185/262) ql-mc::mc_suite burley_owen_points_are_stratified
        PASS [   0.003s] (186/262) ql-models::models_suite models_suite::complex_ad_first_and_second_derivatives_match_fd
        PASS [   0.016s] (187/262) ql-fixed-income::fixed_income_suite callable_zero_vol_and_oas
        PASS [   0.003s] (188/262) ql-models::models_suite models_suite::hull_white_swaption_jamshidian_ad_matches_fd
        PASS [   0.004s] (189/262) ql-portfolio::portfolio_suite allocation_suite::box_markowitz_budget_bounds_and_errors
        PASS [   0.003s] (190/262) ql-portfolio::portfolio_suite allocation_suite::long_only_markowitz_wrapper_is_budgeted
        PASS [   0.007s] (191/262) ql-models::models_suite models_suite::suite24_rbergomi_and_slv_particle_invariants
        PASS [   0.004s] (192/262) ql-portfolio::portfolio_suite allocation_suite::suite24_mean_cvar_and_execution_invariants
        PASS [   0.004s] (193/262) ql-portfolio::portfolio_suite allocation_suite::risk_parity_matches_budget_contributions
        PASS [   0.007s] (194/262) ql-models::models_suite models_suite::cos_heston_parity_and_dual5_sensitivities_match_fd
        PASS [   0.008s] (195/262) ql-models::models_suite models_suite::lifted_heston_n1_matches_classical
        PASS [   0.003s] (196/262) ql-portfolio::portfolio_suite portfolio_suite::market_context_typed_named_and_ad_views_share_curves
        PASS [   0.030s] (197/262) ql-credit::credit_suite structured_credit_suite::asb_conservation_and_dual_sensitivity
        PASS [   0.003s] (198/262) ql-portfolio::portfolio_suite risk_measures_suite::gaussian_and_euler_allocations_match_fd
        PASS [   0.003s] (199/262) ql-portfolio::portfolio_suite portfolio_suite::strict_typed_errors_are_matchable
        PASS [   0.003s] (200/262) ql-rates::rates_suite cms_spread_suite::cms_spread_parity_and_collar
        PASS [   0.004s] (201/262) ql-portfolio::portfolio_suite risk_measures_suite::acerbi_tasche_properties
        PASS [   0.004s] (202/262) ql-rates::rates_suite rates_suite::caplet_price_and_strip_reprice
        PASS [   0.005s] (203/262) ql-rates::rates_suite rates_suite::g2_and_cheyette_and_cms
        PASS [   0.003s] (204/262) ql-rates::rates_suite rates_suite::lmm_clamps_mismatched_tenor_lengths
        PASS [   0.023s] (205/262) ql-instruments::instruments_suite instruments_suite::barrier_rebate_survival_and_breached_short_circuit
        PASS [   0.017s] (206/262) ql-mc::mc_suite rqmc_asian_returns_finite_stderr
        PASS [   0.004s] (207/262) ql-rates::rates_suite rates_suite::g2_swaption_dual_parameters_are_live
        PASS [   0.004s] (208/262) ql-rates::rates_suite rates_suite::suite24_g2_fmm_surface_invariants
        PASS [   0.003s] (209/262) ql-rates::rates_suite rfr_suite::hull_white_rfr_and_futures_are_finite
        PASS [   0.008s] (210/262) ql-rates::rates_suite rates_suite::bermudan_tree_and_fd_are_live_for_payer_and_receiver
        PASS [   0.003s] (211/262) ql-rates::rates_suite rfr_suite::willems_effective_params_and_limits
        PASS [   0.003s] (212/262) ql-rates::rates_suite rfr_suite::rfr_caplet_parity_and_ad
        PASS [   0.004s] (213/262) ql-rates::rates_suite rfr_suite::willems_forward_looking_uses_original_sabr_and_limits
        PASS [   0.006s] (214/262) ql-rates::rates_suite rates_suite::swaption_settlement_and_sabr_ad
        PASS [   0.003s] (215/262) ql-scripting::scripting_suite tarn_target_knocks_out_at_the_cap
        PASS [   0.028s] (216/262) ql-instruments::instruments_suite instruments_suite::down_barrier_call_rebate_tolerance_and_parity
        PASS [   0.005s] (217/262) ql-scripting::scripting_suite tarn_monotone
        PASS [   0.005s] (218/262) ql-terminal::terminal_suite canvas_and_scalar_renderers_are_deterministic
        PASS [   0.009s] (219/262) ql-terminal::terminal_suite flags_remain_independent
        PASS [   0.032s] (220/262) ql-mc::mc_suite tape_checkpoint_pathwise_greeks_and_constant_memory
        PASS [   0.012s] (221/262) ql-time::time_suite holiday_rules
        PASS [   0.005s] (222/262) ql-time::time_suite popcnt_and_daycounts
        PASS [   0.029s] (223/262) ql-portfolio::portfolio_suite portfolio_suite::bermudan_swaption_is_curve_dirty_and_has_par_dv01
        PASS [   0.016s] (224/262) ql-time::time_suite icma_weekly_daily_and_empty_reference_periods_are_finite
        PASS [   0.006s] (225/262) ql-vol::vol_suite calibrated_smile_quote_vegas_and_svi_density_are_finite
        PASS [   0.018s] (226/262) ql-time::time_suite civil_round_trip_and_imm
        PASS [   0.006s] (227/262) ql-time::time_suite schedule_and_date_boundary_errors_are_fallible
        PASS [   0.009s] (228/262) ql-time::time_suite schedule_anchor
        PASS [   0.007s] (229/262) ql-vol::vol_suite calibration_and_surface_boundaries_are_fallible
        PASS [   0.003s] (230/262) ql-vol::vol_suite implied_vol_first_and_second_derivatives_match_fd
        PASS [   0.003s] (231/262) ql-vol::vol_suite realized_overnight_and_rolling_boundaries
        PASS [   0.004s] (232/262) ql-vol::vol_suite realized_rejects_bad_envelopes_and_aligns_rolling_windows
        PASS [   0.003s] (233/262) ql-vol::vol_suite realized_yang_zhang_captures_overnight_gap
        PASS [   0.037s] (234/262) ql-portfolio::portfolio_suite portfolio_suite::incremental_cache_skips_clean_subgraphs_and_aggregates_risk
        PASS [   0.046s] (235/262) ql-mc::mc_suite qmc_sobol_bridge_and_simd_gbm_match_black_scholes
        PASS [   0.008s] (236/262) ql-vol::vol_suite realized_estimators_are_zero_for_constant_bars
        PASS [   0.005s] (237/262) ql-xva::xva_suite chebyshev_interpolation_and_dim_parity
        PASS [   0.006s] (238/262) ql-vol::vol_suite svi_and_sabr_sensitivities_match_fd
        PASS [   0.008s] (239/262) ql-vol::vol_suite option_delta_parity_and_bachelier_second_greeks
        PASS [   0.004s] (240/262) ql-xva::xva_suite isda_simm_dual_sensitivities_match_fd
        PASS [   0.032s] (241/262) ql-scripting::scripting_suite asian_call_single_step_matches_black_scholes
        PASS [   0.004s] (242/262) ql-xva::xva_suite hw1f_cubes_preserve_odd_antithetic_path_counts
        PASS [   0.005s] (243/262) ql-xva::xva_suite multi_netting_set_cube_keeps_legal_sets_separate
        PASS [   0.033s] (244/262) ql-scripting::scripting_suite autocallable_fuzzy_aad_matches_fd
        PASS [   0.003s] (245/262) ql-xva::xva_suite sa_ccr_empty_classes_and_forward_starting_ir
        PASS [   0.003s] (246/262) ql-xva::xva_suite wwr_zero_preserves_ad_and_epe
        PASS [   0.003s] (247/262) ql-xva::xva_suite suite24_frtb_sa_ima_and_bilateral_xva_invariants
        PASS [   0.058s] (248/262) ql-instruments::instruments_suite instruments_suite::fd1d_european_american_barrier_and_ad_greeks
        PASS [   0.024s] (249/262) ql-xva::xva_suite hw1f_exposure_cube_csa_and_xva_sensitivities
        PASS [   0.103s] (250/262) ql-terminal::terminal_suite captured_normal_chart_is_not_contaminated_by_later_scenario
        PASS [   0.184s] (251/262) ccb::ccb_suite tf_lattice_exercise_sampling_preserves_daily_callable_value
        PASS [   0.235s] (252/262) ccb::ccb_suite lsmc_conditional_put_is_not_unconditionally_active
        PASS [   0.185s] (253/262) ql-mc::mc_suite heston_qe_matches_cos_in_feller_violating_regime
        PASS [   0.251s] (254/262) ccb::ccb_suite lsmc_hard_call_caps_value_and_lockup_blocks_terminal_conversion
        PASS [   0.186s] (255/262) ql-terminal::terminal_suite public_market_mutation_invalidates_cached_snapshot
        PASS [   0.187s] (256/262) ql-terminal::terminal_suite dashboard_chart_modes_and_ansi_path_render
        PASS [   0.209s] (257/262) ql-models::models_suite models_suite::rough_heston_dual5_sensitivities_match_fd_and_short_dated_skew
        PASS [   0.257s] (258/262) ql-terminal::terminal_suite workstation_batch_covers_all_tabs_and_scenarios
        PASS [   0.316s] (259/262) ql-models::models_suite models_suite::calibrate_heston_recovers_synthetic_surface
        PASS [   0.565s] (260/262) ql-mc::mc_suite two_pass_amc_matches_1d_pde_american_put
        PASS [   0.613s] (261/262) ql-benches::benches_suite all_benchmark_suites_have_parity_and_registry_alignment
        PASS [   1.257s] (262/262) ql-pde::pde_suite fd2d_heston_mcs_and_hv_match_cos_and_1d_american
────────────
     Summary [   1.358s] 262 tests run: 262 passed, 0 skipped
```
Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

```text

running 103 tests
....................................................................................... 87/103
................
test result: ok. 103 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 3 tests
...
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.52s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 5 tests
.....
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 17 tests
.................
test result: ok. 17 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s


running 5 tests
.....
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 12 tests
............
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 7 tests
.......
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.50s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.24s


running 1 test
.
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.19s


running 10 tests
..........
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 12 tests
............
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s


running 6 tests
......
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 9 tests
.........
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 8 tests
........
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.09s
 Documenting ql-models v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-models)
 Documenting ql-xva v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-xva)
 Documenting ql-portfolio v0.2.0 (/home/jakeshea/rust_quantlib/crates/ql-portfolio)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 26.95s
   Generated /home/jakeshea/rust_quantlib/target/doc/ccb/index.html and 23 other files
advisories ok, bans ok, licenses ok, sources ok
+ cargo metadata --locked --format-version 1 --no-deps
+ cargo fmt --all -- --check
+ cargo test --workspace --quiet
+ cargo clippy --workspace --all-targets --all-features -- -D warnings
+ env RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps
+ cargo deny --workspace check --hide-inclusion-graph all
```
Exit status: `0`.

## Stage 99

Round 51 (`Round 93 closure` / `Stage 99`) closes the targeted `ql-rates`, `ql-instruments`, `ql-models`, and `ql-terminal` remediation pass. Value semantics are complete for the requested model/spec/report types; deterministic schedule and covariance helpers remove duplicate code; sticky-ratchet step terms use one cache-friendly allocation; COS/Bergomi quadrature constants are shared; and dashboard rows are rendered without padding allocations. No valid-input pricing, calibration, AD, summation-order, or RNG behavior changes.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262 tests run: 262 passed, 0 skipped.` Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 100

Round 52 (`Round 94 closure` / `Stage 100`) closes the targeted `ql-terminal` and `ql-vol::surface` remediation: concise model-domain re-exports avoid ambiguous symbols, workstation metric implementations use one live-evaluation helper and fixed/borrowed collections, and the audited surface value types expose the requested `Copy`/`PartialEq` traits. Numerical formulas, IEEE-754 evaluation order, AD differentiation, and random streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo test --workspace`

Exit status: `0` (`262` tests passed).

### Gate 3 — `cargo clippy --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 101

Round 53 (`Round 95 closure` / `Stage 101`) closes the `ql-fx::barriers_and_prdc`, `ql-portfolio::factor_and_shrinkage`, and `ql-terminal::scenario` remediation pass. Trait derives, borrowed scenario probabilities, fixed-size array construction, and workstation snapshot equality now follow the requested value-oriented idioms without changing valid-input numerical behavior, AD rules, or random streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo test --workspace`

Exit status: `0` (`262` tests passed).

### Gate 3 — `cargo clippy --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 102

Round 54 (`Round 96 closure` / `Stage 102`) closes the `ql-fixed-income` and `ql-xva` value-semantics and hot-path remediation. Scalar, fixed-array, generic, and collection-bearing public types carry the requested derives; asset-swap cashflow terms are cached once for Newton/IFT passes; PAC waterfall allocations are reduced and fused; and all requested fixed-size arrays are built with `std::array::from_fn`. Numerical equations, AD rules, evaluation order, and RNG behavior remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo test -p ql-fixed-income -p ql-xva`

Exit status: `0` (`15` tests passed).

### Gate 2 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 103

Round 55 (`Round 97 closure` / `Stage 103`) closes the `ql-dml::econometrics` and `ql-models` trait-completeness and functional fixed-array initialization remediation. Public specs, reports, analytics, and scalar/fixed-array value types carry the requested derives; fixed-size calculations use `std::array::from_fn`; and the Alvarez–Jermann return type no longer depends on a redundant private alias. Mathematical equations, IEEE-754 summation order, AD differentiation, and RNG behavior remain invariant.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 104

Round 56 (`Round 98 closure` / `Stage 104`) closes the `ql-vol` `normal_sabr.rs` and `forward_and_varswap.rs` public value-type completeness and hot-path simplification remediation. Requested scalar and fixed-array specs, reports, analytics, and configurations carry complete `Copy`/`PartialEq` or `PartialEq` semantics; repeated normal-CDF/PDF, volatility, drift, moment, and kernel terms are hoisted without changing formulas; and fixed-size profiles use `std::array::from_fn` functional initialization. Mathematical equations, IEEE-754 evaluation order, AD differentiation, and RNG behavior remain invariant.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 105

Round 57 (`Round 99 closure` / `Stage 105`) closes the `ql-curves` `basis_and_ois.rs` and `convexity_and_macro.rs` public value-type completeness and functional-array remediation. Requested scalar and fixed-array specs, reports, analytics, and collection-bearing specifications carry complete `Copy`/`PartialEq` or `PartialEq` semantics; the duplicate Lyashenko–Mercurio local normal-CDF helper is removed in favor of the shared `norm_cdf`; and Bauer–Hamilton, Abrahams–Adrian–Crump–Moench–Yu, Boenkost–Schmidt, Crump–Eusepi–Moench, Bansal–Shaliastovich, and Fontaine–Garcia fixed-size profiles use hoisted loop-invariant terms with `std::array::from_fn` functional initialization. Mathematical equations, IEEE-754 evaluation order, AD differentiation, and RNG behavior remain invariant.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 106

Round 58 (`Round 100 closure` / `Stage 106`) closes the `ql-credit` value-semantics and duplicate-helper remediation. Requested scalar and fixed-array specs, reports, analytics, and configurations carry complete `Copy`/`PartialEq` or `PartialEq` semantics; the Lando–JLT 4×4 matrix product uses `std::array::from_fn`; and duplicate normal-CDF/PDF implementations are replaced by the shared `norm_cdf`/`norm_pdf`. Mathematical equations, IEEE-754 evaluation order, AD differentiation, and RNG behavior remain invariant.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 107

Round 59 (`Round 101 closure` / `Stage 107`) closes the `ql-fixed-income` deep value-semantics and hot-path cleanup pass across callable, convertible, catastrophe, contingent-convertible, and Nelson–Siegel–Svensson bond engines. Requested scalar/fixed-array value types now carry `Copy`/`PartialEq` semantics, collection-bearing specifications carry `PartialEq`, and requested loop-invariant terms are hoisted while preserving mathematical equations, IEEE-754 summation order, AD differentiation, and RNG behavior.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 108

Round 60 (`Round 102 closure` / `Stage 108`) closes the `ql-rates` value-type and quadrature-constant standardization pass across Cheyette, CMS, G2, RFR, swaption, and cap/floor engines. Requested scalar value types now carry `Copy`/`PartialEq` semantics, collection-bearing specifications and reports carry `PartialEq`, and the shared G2 Gauss–Hermite 9-node constants are hoisted for both Brigo–Mercurio and Hunt–Kennedy paths. The caplet-vega tape scope now accumulates adjoints directly, and range-accrual square-root terms use scalar `Mul<f64>` while preserving formulas, IEEE-754 summation order, AD rules, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo fmt --all -- --check`

Exit status: `0`.

### Gate 2 — `cargo check --workspace --all-targets`

Exit status: `0`.

### Gate 3 — `cargo clippy --workspace --all-targets -- -D warnings`

Exit status: `0`.

### Gate 4 — `cargo machete`

Exit status: `0`.

### Gate 5 — `cargo nextest run --workspace`

`262` tests run: `262` passed, `0` skipped. Exit status: `0`.

### Gate 6 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Stage 109

Round 61 (`Round 103 closure` / `Stage 109`) closes the deep `ql-exotics` value-type and hot-path remediation. The requested specifications, analytics, reports, and pure-scalar configurations now expose the prescribed `Copy`/`PartialEq` semantics; path-loop reciprocals, notional scaling, interpolation closures, normal-CDF terms, timer variance squares, and variance-tail log ratios are hoisted while preserving valid-input equations, AD differentiation rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 110

Round 62 (`Round 104 closure` / `Stage 110`) closes the `ql-xva` and `ql-dml` deep value-type, hot-path, and AD-tape remediation. The requested `Copy`/`PartialEq` coverage is complete; Chebyshev, PCA, FRTB, SIMM, kernel-ridge, elastic-net, SA-CCR, and bilateral-XVA loops reuse buffers or exploit symmetry while preserving equations, differentiation rules, summation behavior, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 111

Round 63 (`Round 105 closure` / `Stage 111`) closes the `ql-portfolio` deep value-type, hot-path, and AD-tape remediation across `allocation.rs`, `execution.rs`, `risk_measures.rs`, and `dag.rs`. Pure scalar/fixed-array public value types carry `Copy, PartialEq`, collection-bearing types carry `PartialEq`, symmetric covariance paths compute upper triangles once, and requested direct-squaring, array-construction, invariant-hoisting, and reverse-mode tape reductions are complete without changing formulas, valid-input outputs, differentiation rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 112

Round 64 (`Round 106 closure` / `Stage 112`) completes the `ql-time`, `ql-ad`, and `ql-math` value-type, hot-path, and AD-tape remediation. Equality coverage, schedule capacity planning, scalar AD operators, transcendental reuse, IFT denominator guards, tape checkpointing, copula/interpolator semantics, normal-density reuse, and trust-region matrix construction are tightened without changing formulas, valid-input outputs, differentiation behavior, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 113

Round 65 (`Round 107 closure` / `Stage 113`) completes the `ql-pde`, `ql-mc`, `ql-curves`, and `ql-vol` equality-standardization and hot-path remediation. Value-type derives, loop-invariant hoisting, symmetric Gram/design matrix assembly, and clone elimination are complete without changing formulas, valid-input outputs, AD differentiation, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 114

Round 66 (`Round 108 closure` / `Stage 114`) closes the `ql-instruments`, `ql-levy`, `ql-rates`, and `ql-models` remediation tranche. Value-type equality coverage is standardized, resolution paths transfer day-counter values without redundant clones, American and Lévy kernels hoist loop invariants, the one-dimensional PDE reuses its tridiagonal matrices, LMM path buffers exploit correlation symmetry, and model helpers share COS, Hull–White, and hybrid pricing kernels. No valid-input equations, AD differentiation rules, IEEE-754 summation order, or RNG streams were changed.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 115

Round 67 (`Round 109 closure` / `Stage 115`) closes the second-pass deep-slice hoisting and symmetry remediation across the targeted `ql-models`, `ql-fx`, and `ql-inflation` engines. Repeated powers, square roots, discount factors, covariance products, quadrature terms, and normalized weights are hoisted; symmetric Gram matrices are assembled through their upper triangles and mirrored; and all requested direct-square substitutions preserve valid-input formulas, AD rules, summation behavior, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 116

Round 68 (`Round 110 closure` / `Stage 116`) closes the `ql-commodities` adversarial audit. Calibration Jacobians, Samuelson/MRJD exponentials, storage-tree continuation, weather covariance, spread quadrature, power-stack variance, and VPP/Kirk curvature terms now reuse invariant values; requested commodity scalar/fixed-array value types expose `Copy`; and non-decision storage nodes bypass spot/action work. No valid-input formulas, AD rules, IEEE-754 summation order, or RNG streams were changed.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 117

Round 69 (`Round 111 closure` / `Stage 117`) closes the deep second-pass hot-loop, allocation, and idiom audit across `crates/ccb/src/*`. AFV/PDE step-invariant diffusion and reciprocals, asymptotic boundary multipliers, one-pass dividend aggregation, and cached tridiagonal inverse denominators are complete; TF lattice dividend scans and forward masses avoid redundant work; LSMC regression reuses cached Chebyshev bases and symmetric normal equations; and CCB analytics, calibration, calendar, diagnostics, events, market, resolution, risk, and state value types expose the requested `Copy`/`Default`/`PartialEq` semantics and capacity planning without changing formulas, AD differentiation, IEEE-754 behavior, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 118

Round 70 (`Round 112 closure` / `Stage 118`) completes the `ql-scripting` and `ql-terminal` deep second-pass hot-loop, allocation, and boilerplate remediation. Script MC equality and drift-rate reuse, canvas capacity planning and direct glyph extension, stack-backed workstation/chart grids, exposure-time-grid and swap reuse, allocation-free dashboard borders, and callback-based live metric evaluation are complete without changing formulas, AD behavior, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 119

Round 71 (`Round 113 closure` / `Stage 119`) completes the `ql-benches::catalog` Suite 28–34 runner consolidation and hot-loop allocation-hoisting pass. Shared Dual4 array comparisons replace duplicated finite-difference/AD closures; dead local state and redundant scalar closure wrappers are removed; XCCS AD curve construction and constant Dual strike vectors are hoisted; and the duplicate catalog re-export list is deleted. No valid-input formulas, AD differentiation rules, IEEE-754 evaluation order, or RNG streams changed.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo test --package ql-benches` — `3 tests passed`; exit status `0`.
3. `cargo clippy --all-targets -- -D warnings` — exit status `0`.
4. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 120 — Third-Pass Multi-Crate Audit (`ql-fx`, `ql-portfolio`, `ql-models`, `ql-vol`, `ql-curves`, `ql-fixed-income`, `ql-xva`)

Round 72 (`Round 114 closure`) closes the third-pass multi-crate audit. Requested equality derives, array-map construction, import/helper consolidation, loop-invariant hoisting, and duplicate-helper elimination are complete across the targeted FX, portfolio, models, volatility, curves, fixed-income, and xVA engines without changing valid-input formulas, AD rules, IEEE-754 behavior, or validation behavior.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — `262 tests passed; 0 failed`; exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0` (0 errors/warnings).

## Stage 121

Round 73 (`Round 115 closure` / `Stage 121`) closes the third-pass hot-path and AD-tape hoisting tranche across `ql-fixed-income`, `ql-xva`, `ql-dml`, `ql-models`, `ql-curves`, and `ql-credit`. Loop-invariant discount/compounding factors, collateral and credit scaling products, econometric noise terms, macro-factor loadings, dual-curve state, cross-currency spread differences, and CDS/credit migration products are computed once and reused without changing valid-input equations, AD rules, IEEE-754 evaluation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo check --workspace --all-targets` — exit status `0`, zero warnings/errors.
2. `cargo test --workspace --no-run` — exit status `0`, zero warnings/errors.
3. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`, zero warnings/errors.
4. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`, zero warnings/errors.
5. `cargo machete` — exit status `0`, zero warnings/errors.
6. `python3 scripts/verify_workspace.py` — exit status `0`, zero warnings/errors.

## Stage 122

Round 74 (`Round 116 closure` / `Stage 122`) tightens third-pass hot paths and AD tapes across `ql-fixed-income`, `ql-xva`, and `ql-dml`. Discount, trigger, tree, interpolation, bilateral-XVA, SA-CCR, Cholesky/AAD, PCA, and regression kernels hoist invariant work without changing valid-input equations, AD rules, IEEE-754 behavior, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `python3 scripts/verify_workspace.py` — exit status `0`, zero warnings/errors.
2. `cargo check --workspace --all-targets` — exit status `0`, zero warnings/errors.
3. `cargo test --workspace --tests -- --test-threads=1` — exit status `0`, zero warnings/errors.
4. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`, zero warnings/errors.
5. `cargo fmt --all -- --check` — exit status `0`, zero warnings/errors.
6. `cargo machete` — exit status `0`, zero warnings/errors.

## Stage 123

Round 75 closes the ql-commodities and ql-rates third-pass hot-path and AD-tape remediation tranche. Requested PartialEq derives and import consolidation are complete; commodity analytical evaluators, covariance/jump expansions, storage lattices, cap/floor IFT propagation, Cheyette/CMS/G2 quadrature, RFR GL4 nodes, and swaption finite-difference trees now reuse loop-invariant terms and buffers without changing valid-input equations, AD rules, IEEE-754 evaluation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. cargo fmt --all -- --check — exit status 0.
2. cargo clippy --workspace --all-targets -- -D warnings — exit status 0.
3. cargo check --workspace --all-targets — exit status 0.
4. cargo test --workspace — exit status 0.
5. cargo machete — exit status 0.
6. python3 scripts/verify_workspace.py — exit status 0.

## Stage 124

Round 76 (`Round 118 closure`) closes the foundational `ql-instruments` tranche. Equity forwards now support escrowed cash and proportional dividends, warrant/convertible dilution, and conversion-price corporate actions; bonds support curve discounting, Z-spreads with implicit AD lifts, tax regimes, zero-coupon analytics, and Chinese step-up straight-debt cashflows; and options support dividend-aware American/barrier pricing, Bermudan exercise, and rolling-window M-out-of-N triggers.

Live census (verify_workspace): 192 Rust files; 265 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 125

Round 77 (`Round 119 closure`) closes the core convertible-bond model and extended-clause tranche across `ql-instruments` and `ccb`. Bermudan PDE rollback now preserves lower-boundary exercise projection and backward time-to-maturity mapping; `ccb` now supports JDCEV local volatility and elastic default intensity, partial equity loss on default, spot-aware exact discrete trigger evolution, call/put notice-period payoffs, make-whole table evaluation, and exchangeable-bond proportional dividend adjustments while keeping default-config behavior unchanged.

Live census (verify_workspace): 192 Rust files; 268 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 126

Round 120 (`Round 120 closure`) closes the institutional Chinese convertible-bond safety and risk tranche. `ccb` now models endogenous put-defence reset approvals with the CSRC MA20/previous-close/audited-BPS/par floor, face-value delisting after twenty consecutive trading weekdays, investor-specific coupon tax regimes, three-line safety zones, extended convertible Greeks, break-even and ASCOT valuation metrics, and one-pass smooth-gate `ql-ad::Dual` sensitivities. Existing default configurations retain their serialized defaults and deterministic simulation streams.

Live census (verify_workspace): 192 Rust files; 271 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 127

Round 121 closes Phase C hardening and delivers the reusable generic step-up
convertible lattice in `ql-fixed-income`, plus a statutory six-year Chinese
convertible constructor and call-redemption, downward-reset, and double-low
screener APIs in `ccb`.  Legacy formulas, AD paths, deterministic streams, and
struct-literal compatibility remain unchanged while the LSMC rolling close
state is now stack resident.

Live census (verify_workspace): 192 Rust files; 273 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 128

Round 122 closes the calibration and market-integration tranche.  Yield and
OAS quotes now calibrate through market-aware analytics, JDCEV hazard/equity
elasticity is bracket-calibrated, ql curves/smiles/dividend schedules have a
single convertible-market bridge, and arbitrage backtests report dynamic
delta/gamma/credit/vega attribution with carry and unexplained residuals.

Live census (verify_workspace): 192 Rust files; 275 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 129

Round 123 closes the convertible-arbitrage remediation tranche.  Taylor
attribution now uses contract-unit derivatives without redundant base pricing;
`ccb` exposes a spot/credit stress matrix with volatility overlays and a
three-line compound portfolio allocator with capped rotation weights.

Live census (verify_workspace): 192 Rust files; 276 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 130

Round 124 (`Round 124 closure` / `Stage 130`) closes Phase G.  `MarketContext`
now carries deterministic dividend-yield, borrow-rate, and credit-spread
stores; `ql-instruments` provides floating-rate bond resolution, curve pricing,
and implicit discount-margin AD sensitivities.  Convertible pricing backends
apply endogenous block/competitive dilution and the SZSE treasury-share
offset consistently to conversion and notice-period call payoffs.  `ccb`
analytics now use a single evaluation pass for three-line allocation and
export SSE exact-algorithm placement and SZSE ex-coupon tax-drag reports.

Live census (verify_workspace): 192 Rust files; 278 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 131

Phase H delivers optional cross-currency and quanto parity, volatility, and
carry adjustments across the TF lattice, AFV PDE, and LSMC engines.  Fixed and
step-up straight bonds now share a calibrated callable/putable short-rate tree,
OAS inversion with implicit AD lifting, and effective duration/convexity.
Zhang--Feng GARCH(1,1) forecasts and mean-reverting relative CB mispricing
signals complete the analytics surface without changing default market paths.

Live census (verify_workspace): 192 Rust files; 280 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 132

Round 126 closure completes Phase I with option-implied forward/carry
extraction and American bounds, mandatory PERCS/DECS/PRIDES and
De Spiegeleer--Schoutens CoCo analytics, and deterministic multi-convertible
portfolio risk aggregation with borrow-constrained stock and index-futures
hedging.  All capabilities are additive and retain the established
serialization, AD, summation-order, and default-pricing contracts.

Live census (verify_workspace): 192 Rust files; 282 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.
## Stage 133

Round 127 closes Phase J with a recombining multi-step TF lattice carrying
smoothed first- and second-order AD Greeks, Chinese CB primary-market IPO
subscription and preemptive-placement safety-buffer analytics, and foundational
duration/convexity immunization solvers for fixed and step-up bonds.  The new
surfaces remain additive and preserve legacy formulas, AD rules, summation
order, serialization defaults, and deterministic streams.

Live census (verify_workspace): 192 Rust files; 284 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 134

Stage 134 completes Phase K.  The smooth Tsiveriotis--Fernandes lattice now
uses recovery-adjusted credit discounting without a second recovery cashflow,
and call/put windows and smooth exercise indicators gate debt updates.  New
optional `MandatoryConversionTerms` implement PERCS and DECS variable ratios
consistently in the TF lattice, AFV PDE, and LSMC engines.  Clause lifecycle
analytics expose conversion/call/reset/put boundaries, CSRC statutory-floor
feasibility, and the issuer's deterministic put-defense action.

Live census (verify_workspace): 192 Rust files; 285 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 135

Phase L adds generic fixed-income AD bridges for resolved convertibles,
Merton/Black--Cox structural-to-reduced-form credit calibration with a JDCEV
elasticity report, and deterministic multi-tenor KRD and dedicated
cashflow-matching portfolio solvers.  Mandatory-conversion support is unified
across all three CB pricing engines without changing default paths.

Live census (verify_workspace): 192 Rust files; 287 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo test --workspace --no-fail-fast` — exit status `0`.
4. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
5. `cargo deny --workspace check all` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 136

The recombining tree family now includes Jarrow--Rudd, Trigeorgis, and Tian
with exact one-step martingale checks alongside CRR and Tsiveriotis--Fernandes.
Joint OAS/volatility calibration uses a bounded Levenberg--Marquardt solve with
IFT quote sensitivities and spectral diagnostics.  LSMC path simulation supports
Chinese exchange daily price limits and reports Monte Carlo standard errors and
95% confidence half-widths without changing the default stream.

Live census (verify_workspace): 192 Rust files; 288 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo test --workspace --no-fail-fast` — exit status `0`.
4. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
5. `cargo deny --workspace check all` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 137

Phase N closes smile-consistent volatility-surface wiring for the AFV PDE and
TF lattice, independent-path LSMC stopping evaluation with bond-floor variance
reduction, bucketed credit-curve CS01, and telescopic theta decomposition across
calendar, curve, and discrete-event effects.  All controls are opt-in and retain
legacy deterministic streams and default pricing paths.

Live census (verify_workspace): 192 Rust files; 289 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 138

Phase O closes the time-inhomogeneous CTMC convertible path with a
Padé(1,1) generator, curve-consistent credit and borrow inputs, and explicit
truncation diagnostics.  LSMC now offers deterministic Halton QMC and
Brownian-bridge paths, daily trading-suspension observation states, and
Rogers/Haugh--Kogan/Andersen--Broadie primal--dual reporting.  All new controls
are opt-in and preserve the Philox antithetic default.

Live census (verify_workspace): 192 Rust files; 290 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 139

Phase P adds an exact ordered structural valuation cache with no hash identity,
plus a six-leg telescopic clause attribution report for risk-free, credit,
conversion, holder-put, issuer-call, and reset effects.  CTMC pricing accepts
an opt-in sinh-concentrated log-spot grid and reports the concentration in
capability diagnostics while retaining the uniform default behavior.

Live census (verify_workspace): 192 Rust files; 291 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test -p ccb --test ccb_suite` — exit status `0`.
2. `cargo test --workspace` — exit status `0`.
3. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 140

Typed zero-copy market/calendar views make curve domains and extrapolation
policies explicit.  Common-random-number pathwise/LR LSMC Greeks are checked
against finite-difference bumps, and an offline feature pipeline trains a
certified Chebyshev surrogate with second-order AD and deterministic fallback
to the trusted pricing engine outside its event-state or training domain.

Live census (verify_workspace): 192 Rust files; 292 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test -p ccb --test ccb_suite` — exit status `0`.
2. `cargo test --workspace` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 141

Close the two-factor correlated equity/rate/credit convertible path and add
pure-engine adapters for exposure profiles, workstation tiles, and a
chronological cross-bond persistence baseline.  The adapters preserve the
zero-hash workspace invariant and keep portfolio, XVA, and terminal state
outside the core contract engine.

Live census (verify_workspace): 192 Rust files; 293 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.
## Stage 142

Replace hand-maintained capability declarations with pure computed pre-flight
classification and add cross-engine price/bond-floor/event-state conformance
checks.  The trigger DFA now has a brute-force audit for bounded windows, and
stock-borrow recall risk is available for both scalar and forward-mode AD
analytics without changing legacy defaults.

Live census (verify_workspace): 192 Rust files; 296 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 143

Deliver pure Chinese CB index weighting, constituent caps, rebalancing turnover,
and four-factor attribution alongside SSE/SZSE exchangeable-bond pledge
maintenance analytics.  Add a JLT multi-state rating migration valuation with
continuous-time transition evolution, state credit curves, and recovery-aware
migration P&L while preserving zero hashing and integration-only tests.

Live census (verify_workspace): 192 Rust files; 299 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 144

Phase U closes the CB attribution weighting remediation and introduces a
fixed-width Willow Tree API, McConnell--Schwartz accreting LYON valuation, and
capital-structure/CDS arbitrage hedge equations. All additions retain ordered
hash-free state, finite-domain validation, automatic-differentiation rules,
and integration-only tests.

Live census (verify_workspace): 192 Rust files; 302 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 145

Remediate Willow rollback to a genuine spatial backward induction and enforce
all-or-none beginning weights. Add structural firm-value CB, Chinese CB
microstructure/circuit-breaker, and foundational smile arbitrage repair APIs,
with integration coverage for sensitivities, limits, and convexity.

Live census (verify_workspace): 192 Rust files; 305 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 146

Phase W closes the substantive Chinese CB resolution waterfall, Heston
stochastic-volatility ADI pricing, and foundational bond horizon-return and
barbell-versus-bullet structure-analysis debt items while preserving ordered,
hash-free state and integration-only tests.

Live census (verify_workspace): 192 Rust files; 308 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 147

Phase X delivers the ASCOT/convertible asset-swap recall-option valuation,
Chinese six-month controlling-shareholder placement and collar optimizer, and
the foundational discrete-dividend implied-forward and borrow-term-structure
bootstrapper while preserving AD and hash-free workspace invariants.

Live census (verify_workspace): 192 Rust files; 311 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 148

Close the Chinese convertible-bond investor crowding and liquidity-adjusted
fire-sale analyzer, pre-maturity conversion facilitation and maturity-wall
repayment classifier, and foundational callable/putable step-up sinking-fund
corporate-bond OAS and effective-risk engine.  All additions retain finite
domain validation, ordered hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 314 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 149

Phase Z closes the embedded-option bond calibration with an exact
Arrow--Debreu Ho--Lee multi-substep lattice, adds Chinese convertible-bond
additional-put and repo-haircut deleveraging analytics, and introduces an
automatic-differentiation-compatible Galai--Schneller warrant and rights-issue
valuation engine.

Live census (verify_workspace): 192 Rust files; 317 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 150

Phase AA closes the Chinese convertible-bond listing-day call-auction band and
IPO-flipper supply discount analytics, a standardized multi-factor alpha scorer
with industry-neutral portfolio projection, and a foundational
Demeterfi--Derman--Kamal--Zou model-free variance/volatility-swap replication
engine with forward-mode automatic differentiation.  Inputs remain strictly
validated, portfolio state is ordered without hashing, and coverage remains in
integration tests only.

Live census (verify_workspace): 192 Rust files; 320 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 151

Close the Chinese convertible-bond T-3 final-trading-days and conversion-only
settlement timeline with forced-redemption loss and discount-conversion
arbitrage analytics; add bank convertible-bond dividend-passive conversion
resets and CET1 capital-adequacy conversion capacity; and deliver a
foundational piecewise-hazard CDS bootstrapper with ISDA upfront, risky PV01,
and CDS-bond basis carry decomposition.  Inputs are strictly validated,
ordered hazard state preserves the zero-hashing invariant, and all new
coverage remains in integration tests.

Live census (verify_workspace): 192 Rust files; 323 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 152

Deliver Chinese convertible-bond lifecycle quadrant rotation, conditional
put-protection and reset-game valuation, and foundational key-rate-duration
tent-function immunization with dedicated cashflow matching and Redington
convexity checks.  Preserve finite validation, ordered hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 326 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 153

Deliver Chinese convertible-bond ex-rights placement rounding and safety-cushion
arbitrage, forced-redemption announcement-cliff and non-call commitment
valuation, and foundational horizon carry/rolldown with a cash- and
duration-neutral butterfly analyzer.  Preserve finite validation, deterministic
summation, zero hashing, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 329 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 154

Deliver the Chinese convertible-bond fixed-income-plus CPPI core-satellite and
drawdown-budget allocation engine, prospectus anti-dilution conversion-price
and ex-dividend parity-jump analytics, and foundational equity put-call parity,
box-spread, and implied-repo arbitrage diagnostics.  Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 333 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 155

Deliver targeted merger convertible-bond valuation with statutory pricing-floor,
lock-up discount, and earnout cancellation-clawback mechanics; stock-to-CB
intraday lead-lag and limit-up T+0 statistical-arbitrage signals; and a
foundational floating-rate-note Bachelier cap/floor stripping and zero-
discount-margin risk engine.  Preserve finite validation, deterministic
ordered state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 336 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Stage 156

Deliver the Chinese convertible-bond pre-reset three-stage speculation and
shareholder-meeting recusal voting game, the equity-option cross-market
volatility scissors and gamma-scalping arbitrage analyzer, and a foundational
inflation-linked bond index-ratio, real-YTM, Fisher breakeven, and deflation-
floor option engine.  Preserve finite-domain validation, deterministic
hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 339 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 157

Deliver detachable-warrant convertible-bond pure-bond and warrant stripping
valuation with Galai--Schneller dilution and first-/secondary-market
arbitrage, sub-new convertible-bond post-IPO chip consolidation and pre-unlock
negative-premium convergence, and foundational total-return repo financing,
haircut leverage, and specialness breakeven analytics.  Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 342 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 158

Deliver Chinese convertible-bond credit-enhancement guarantee, collateral
coverage, and Basel double-default pure-bond-floor uplift analytics; step-up
coupon and compensatory maturity-redemption tax-shielded YTM analytics; and a
foundational bond-futures conversion-factor, implied-repo, net-basis, and
cheapest-to-deliver basket engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 345 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 159

Deliver the Chinese convertible-bond CapEx project ramp-up and post-conversion
EPS/ROE dilution analyzer, market-wide par-100 premium and valuation-temperature
barometer, and foundational bond par-ASW, market-value-ASW, and zero-volatility
Z-spread relative-value engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 348 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Stage 160

Deliver Chinese convertible-bond A/H dual-listing and offshore/onshore
relative-value analytics with FX-hedging carry; shareholder equity-pledge
margin-call cascade and major-shareholder forced-reset rescue analytics; and
the foundational corporate-bond rating-migration horizon return, fallen-angel
forced-selling cliff, and credit-VaR engine. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 351 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 161

Deliver Chinese convertible-bond soft-put and hard-put redemption defense,
cash-settlement liquidity stress, equal-weight versus market-cap portfolio
rebalancing turnover, and volatility-harvesting bonus analytics; and the
foundational corporate-bond make-whole Treasury-plus-spread versus fixed-price
call boundary with early-redemption refinancing breakeven. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 354 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 162

Deliver Chinese convertible-bond prospectus conversion-period entry and
pre-unlock negative-premium arbitrage analytics; board reset conversion-price
versus existing-shareholder ownership dilution and wealth-transfer analytics;
and a foundational discrete cash-dividend escrowed-spot, Bos--Vandermark
split-strike, and pseudo-American early-call dividend-capture engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 357 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 163

Deliver Chinese convertible-bond prospectus sovereign/policy-bank versus
corporate credit-spread term-structure bond-floor cushion analytics; board
forced-redemption execution versus dormant unconverted-holder forfeiture and
existing-shareholder anti-dilution wealth-gain analytics; and a foundational
corporate bond/convertible issuer capital-structure priority waterfall with
senior-versus-subordinated recovery diagnostics. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 360 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 164

Deliver Chinese convertible-bond prospectus board downward-reset BPS-floor lock
versus high-dividend ex-dividend passive-reset bypass analytics; micro-cap and
low-float speculative-bubble forced-call notice crash analytics; and a
foundational equity-option Delta-Gamma-Vega-Theta-Vanna-Volga Taylor P&L
attribution with Boyle-Emanuel discrete delta-hedging tracking-error engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 363 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 165

Deliver Chinese convertible-bond prospectus non-reset commitment-window freeze
and expiry-unlock rebound analytics; state-owned and financial-institution
reset-veto with passive dividend conversion-path analytics; and a foundational
duration-neutral barbell-versus-bullet bond butterfly solver with convexity
pick-up and curve twist/curvature scenarios. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 366 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 166

Deliver Chinese convertible-bond prospectus put-avoidance precision reset
versus legal-floor reset analytics with valuation-disappointment and
put-retrigger risk; Chinese convertible-bond ETF IOPV creation/redemption
arbitrage with Avellaneda--Stoikov inventory-skew market-making quotes; and a
foundational equity-option/convertible single-barrier reflection-principle
hitting-probability and Rubinstein--Reiner knock-in/knock-out parity engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 369 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 167

Deliver Chinese convertible-bond prospectus share-buyback cancellation
anti-dilution versus treasury-stock conversion-facilitation analytics;
STAR/ChiNext 20% daily-limit versus main-board 10% limit-up spillover
volatility-regime valuation analytics; and a foundational Margrabe
exchange-option, Stulz two-asset min/max rainbow, and correlation-cega engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 372 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 168

Deliver Chinese convertible-bond double-low plus momentum and positive-carry
rotation with stop-profit/distress bands; prospectus soft-call count-reset and
window-gaming counter-interruption premium-defense analytics; and a
foundational Geske (1979) call-on-call, put-on-call, and two-stage
critical-underlying-spot boundary engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 375 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 169

Deliver Chinese convertible-bond prospectus major-shareholder subscription
placement versus pledge-loan financing and unlock breakeven analytics; the
pure-debt substitute after-tax carry and corporate-bond floor allocation
engine; and a foundational single-name CDS standard-coupon upfront, risky
PV01, credit-triangle, and default-defense hedge-ratio engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 378 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 170

Deliver Chinese convertible-bond speculative-float turnover saturation and
regulatory trading-halt risk analytics; prospectus coupon record-date retail
withholding-tax avoidance versus institutional ex-interest capture analytics;
and a foundational Conze--Viswanathan (1991) / Goldman--Sosin--Gatto (1979)
floating- and fixed-strike lookback-option valuation engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 381 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 171

Deliver Chinese convertible-bond cross-cycle barbell defensive-debt versus
offensive-equity dynamic risk-budget allocation; a prospectus sub-par/deep-
out-of-the-money four-component call, reset, and put-option decomposition;
and foundational Kemna--Vorst (1990) geometric-average and Turnbull--Wakeman
(1991) arithmetic-average Asian-option valuation. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 384 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 172

Deliver Chinese convertible-bond sector-concentration and credit-tiered quota
portfolio construction; prospectus standby-underwriting and online-lottery
forfeiture absorption analytics; and a foundational Jamshidian (1989)
one-factor coupon-bond option decomposition with critical short-rate strike
splitting. Preserve finite-domain validation, deterministic hash-free state,
and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 387 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 173

Deliver the Chinese exchangeable-bond pledge-coverage downward-reset floor and
major-shareholder block-sale replacement analyzer, the convertible-bond
pre-issuance approval-pipeline event-alpha and audited-book-value pricing-floor
analyzer, and a foundational Carr--Madan (1998) / Breeden--Litzenberger (1978)
static option-portfolio power-claim replication engine. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 390 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 174

- Close the intraday convertible-bond carry, issuer endgame liquidity, and foundational SVI/Dupire analytics gaps with deterministic public reports and integration coverage.
- Live census (verify_workspace): 192 Rust files; 393 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 175

Deliver deterministic Chinese convertible-bond delta-neutral hedge-channel
comparison; post-conversion unrestricted-share T+1 float-expansion and
stock-CB feedback-spiral analytics; and a foundational Hull--White (2003) /
Schonbucher (2000) single-name CDS payer/receiver option with front-end
protection and knockout put-call parity diagnostics. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 396 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 176

Deliver deterministic Chinese convertible-bond pre-put-window downward-reset
cash-depletion defense and event-return analytics; multi-factor credit-spread
decomposition with equity-cure bond-floor uplift; and a foundational
Corrado--Su Gram--Charlier skewness and excess-kurtosis option-pricing engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 399 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 177

Deliver deterministic Chinese convertible-bond secondary-market pre-call
forced-conversion premium-collapse and retail forfeiture-loss cliff analytics;
fixed-income-plus fund look-through duration, equity-beta, and scenario
attribution analytics; and a foundational Brace--Gatarek--Musiela (1997) /
Rebonato (1999) LMM swaption volatility and payer/receiver pricing engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 402 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 178

Deliver deterministic Chinese convertible-bond cross-market A+H premium and
offshore-versus-onshore relative-value carry analytics; fundraising-project
ROIC versus conversion-dilution EPS accretion/breakeven analytics; and a
foundational Geske--Johnson (1984) three-date Richardson-extrapolated
Bermudan-to-American put and early-exercise-premium engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 405 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 179

Deliver deterministic Chinese convertible-bond pre-conversion lockup negative-premium box-arbitrage and dividend-reset enhancement analytics; a four-dimensional CB market-valuation thermometer with dynamic target allocation; and a foundational Litterman--Scheinkman (1991) level--slope--curvature decomposition with benchmark hedge neutralization. Preserve finite-domain validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 408 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 180

Deliver deterministic Chinese convertible-bond sub-par delisting and
credit-distress recovery double-hit early-warning analytics; CB ETF/index
sampling-replication tracking drag, forced-redemption exit loss, and primary /
secondary PCF arbitrage analytics; and a foundational Broadie--Glasserman--Kou
(1997) continuity-corrected discrete barrier-monitoring engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 411 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 181

Deliver deterministic Chinese convertible-bond final-year maturity-redemption
versus final-window conversion sprint analytics with the retail tax wedge,
pseudo-parity trap, and reset-induced conversion threshold; quantitative
multi-factor cross-sectional alpha with the Grinold--Kahn fundamental law; and
a foundational Jarrow--Lando--Turnbull (1997) Markov-chain rating-transition
credit-spread term-structure engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 414 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 182

Deliver deterministic Chinese convertible-bond share-repurchase cancellation
adjustments for passive conversion-price and audited book-per-share floors;
margin-short collateral maintenance and stock-squeeze double-hit stress
analytics; and a foundational Hagan SABR implied-volatility with Bartlett
minimum-variance forward-delta engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 417 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 183

Deliver deterministic Chinese convertible-bond conditional-put
consecutive-day counter-reset defense and buffer-extension analytics;
exchange-repo standard-bond conversion-ratio haircut shock, deficit, and
forced-liquidation analytics; and a foundational Heath--Jarrow--Morton (1992)
two-factor no-arbitrage forward-rate drift and bond-volatility engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 420 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 184

Deliver deterministic Chinese convertible-bond cash-dividend versus bonus-share
split parity and trigger-asymmetry analytics; holder-concentration, insider
unsold-overhang, and institutional redemption-stampede stress analytics; and a
foundational Kou (2002) double-exponential jump-diffusion characteristic-
function option-pricing engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 423 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 185

Deliver deterministic Chinese convertible-bond exchange intraday temporary
suspension circuit-breaker and Delta/Gamma hedging-gap analytics; block-trade
off-book discount bridge-arbitrage and T+1 liquidation-pressure analytics; and
a foundational Duffie--Singleton (1999) recovery-of-market-value versus
recovery-of-treasury and recovery-of-face-value credit-risky bond pricing
engine. Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 426 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`
## Stage 186

Deliver deterministic Chinese convertible-bond major-asset restructuring and
M&A event revaluation with EPS accretion, credit-spread compression, and
restart repricing; rating-downgrade, repo-ineligibility, and forced-selling
cliff analytics; and a foundational Barone--Adesi--Whaley quadratic American
option and critical spot-boundary engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 429 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`


## Stage 187

Deliver deterministic Chinese convertible-bond controlling-shareholder
high-pledge margin-call defense and downward-reset urgency analytics, sub-new
listing golden-pit and chip-settlement valuation-reversion analytics, and a
foundational Cox--Ingersoll--Ross (1985) square-root short-rate affine bond and
European zero-coupon-bond option engine. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 432 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 188

Deliver deterministic Chinese convertible-bond registration-system primary-market
standby-underwriting, forfeiture-absorption, and 30% issuance-abort-threshold
analytics; sectoral momentum rotation, equity pass-through efficiency, and
premium-compression analytics; and a foundational Roll--Geske--Whaley exact
American call with a discrete cash dividend. Preserve finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 435 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 189

Deliver deterministic Chinese convertible-bond downward-reset EGM voting and
veto-arbitrage analytics; put-window declaration versus secondary-market sale
net-proceeds analytics; and a foundational Longstaff--Schwartz two-factor
stochastic-volatility and short-rate affine yield-curve engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 438 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 190

Deliver deterministic Chinese convertible-bond exchangeable-bond collateral
and cross-species relative-value analytics; non-reset commitment expiry
countdown and reset-option ambush analytics; and a foundational Carr--Madan
(1999) damped Fourier-transform Heston (1993) stochastic-volatility option
engine. Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 441 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 191

Deliver deterministic Chinese convertible-bond fundraising-purpose-change
additional-put arbitrage and issuer cash-drain analytics; small-cap speculative
daemon-bond bubble, turnover-velocity, and clampdown-crash risk analytics; and
a foundational Leland endogenous-default-boundary, tax-shield versus
bankruptcy-cost optimal capital-structure, and perpetual risky-debt valuation
engine. Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 444 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 192

Deliver deterministic Chinese convertible-bond commercial-bank CET1 capital-
replenishment and price-to-book floor-trap analytics; institutional holding
crowding, herding, and de-crowding stampede-risk analytics; and a foundational
Bjerksund--Stensland (1993) closed-form trigger-boundary American option
approximation engine. Preserve finite-domain validation, deterministic
hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 447 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 193

Deliver deterministic Chinese convertible-bond sub-par credit-distress versus
oversold golden-pit triage, recovery-floor and reset-revaluation payoff
analytics; board-announced non-redemption commitment-window protected-put,
high-parity convexity, and post-expiry recount countdown analytics; and a
foundational Vasicek (1977) Gaussian affine short-rate bond and Jamshidian
(1989) European zero-coupon bond option engine. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 450 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 194

Deliver deterministic Chinese convertible-bond final-two-accrual-year
conditional-put window, annual exercise-quota, accrued-exercise-price, and
discounted protection-floor analytics; low-premium high-elasticity convexity
capture, downside premium-expansion cushion, and soft-call negative-gamma
truncation analytics; and a foundational Gatheral--Jacquier (2014) SSVI
term-structure, butterfly-bound, and calendar no-arbitrage surface engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 453 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 195

Deliver deterministic Chinese convertible-bond fractional-share conversion
rounding leakage and board-lot search analytics; short-sale securities-lending
regime-switch and synthetic-short hedge-cost analytics; and a foundational
Black--Karasinski (1991) log-normal short-rate recombining lattice and
zero-coupon bond engine. Preserve finite-domain validation, deterministic
hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 456 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 196

Deliver deterministic Chinese convertible-bond third-party joint-liability
guarantee, pledged-asset maintenance-coverage top-up, counter-guarantee credit
substitution, pure-bond-floor uplift, and pre-issuance rights-placement
safety-cushion analytics; and a foundational Merton (1976) Poisson log-normal
jump-diffusion exact-series equity-option engine. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 459 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 197

Deliver deterministic Chinese convertible-bond follow-on offering
conversion-price shift, dilution/parity, and anti-upward-adjustment
protection analytics; index-enhancement active-return attribution, transaction
drag, tracking-error budget, and net information-ratio analytics; and a
foundational Black--Cox (1976) first-passage structural-credit barrier,
survival-probability, risky-debt valuation, and credit-spread engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 462 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 198

Deliver deterministic Chinese convertible-bond bondholder-meeting capital-
reduction exemption veto, statutory creditor early-repayment claim,
par-repayment arbitrage, reset-concession payoff, and implied-versus-realized
volatility dispersion analytics; and a foundational Bates (1996)
stochastic-volatility jump-diffusion characteristic-function option engine.
Preserve finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 465 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 199

Deliver deterministic Chinese convertible-bond A-share spin-off subsidiary-
listing SOTP re-rating, parent BPS reset-floor uplift, three-quadrant style
classification, and convexity-efficiency analytics; and a foundational
Hull--White (1990) one-factor exact yield-curve-fit drift and zero-coupon
bond-option engine. Preserve finite-domain validation, deterministic
hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 468 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 200

Deliver deterministic Chinese convertible-bond equity-incentive and ESOP
unlock-to-soft-call catalyst alignment, interest-saving earnings accretion,
and management conversion-resonance analytics; cross-asset bottom-fishing
relative value against matched-maturity corporate credit and high-dividend
equity; and a foundational Kirk (1995) non-zero-strike two-asset spread
option, normal-spread benchmark, and correlation-sensitivity engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 471 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 201

Deliver deterministic Chinese convertible-bond CAS 22/CAS 37 compound-instrument
liability/equity bifurcation, effective-interest amortization, and conversion
capital-reserve analytics; pre-announcement downward-reset propensity,
trigger-counting, and ambush-alpha analytics; and a foundational Bachelier
(1900) versus shifted-Black (1976) caplet/floorlet volatility bridge for
negative-rate pricing. Preserve finite-domain validation, deterministic
hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 474 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 202

Deliver deterministic Chinese convertible-bond CAS 34 if-converted diluted-EPS
accounting, anti-dilution screening, and reported diluted-EPS analytics;
barbell offensive/defensive sleeve drift-triggered rebalancing, turnover-cost,
and volatility-harvesting analytics; and a foundational Levy (1992) /
Gentle (1993) three-asset basket-option moment-matching and geometric
lower-bound engine. Preserve finite-domain validation, deterministic hash-free
state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 477 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 203

Deliver deterministic Chinese convertible-bond refinancing rollover and
capital-structure quota bridge, macro equity-risk-premium and valuation-regime
quadrant rotation, and a foundational Cox–Ingersoll–Ross square-root affine
bond and non-central-chi-square zero-coupon option engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 480 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 204

Deliver deterministic Chinese convertible-bond conversion deleveraging,
interest-coverage, and ROE-impact analytics; newly listed convertible-bond
scarcity premium decay, lock-up supply release, and non-call safety-window
analytics; and a foundational Kou (2002) double-exponential jump-diffusion
characteristic-function option-pricing engine. Preserve finite-domain
validation, deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 483 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 205

Deliver deterministic Chinese convertible-bond put-triggered liquidity
backstop and bank-credit coverage analytics; stock limit-up spillover and T+0
rally elasticity analytics; and a foundational Fong–Vasicek cash-flow
dispersion, volatility-exposure immunization, and non-parallel forward-rate
twist-bound engine. Harden CIR non-central-chi-square and Kou jump-diffusion
quadrature numerics, integer-lot conversion rounding, and sub-new premium
decay while preserving finite-domain validation, deterministic hash-free state,
and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 486 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 206

Deliver deterministic Chinese convertible-bond R-3 call-redemption trading-halt
and R-2--R conversion-only freeze-window loss analytics; CSDC standard-bond
repo conversion-factor haircut, collateral-deficit, and forced-deleveraging
waterfall analytics; and a foundational Fang--Oosterlee (2008) COS
Fourier-cosine option-pricing engine. Harden extreme-correlation bivariate
normal tails, high critical Roll--Geske--Whaley dividend brackets, and
conditional-put maturity horizons while preserving finite-domain validation,
deterministic hash-free state, and integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 489 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 207

Deliver deterministic Chinese convertible-bond board-versus-AGM dual-anchor
reset-ratchet floors and passive under-reset detection; controlling-shareholder
six-month short-swing lockup, block-trade clearing, and unlock-overhang
analytics; and a foundational Brigo--Mercurio G2++ two-factor Gaussian
short-rate zero-coupon bond and European option engine. Harden non-central
chi-square summation tails, CIR intrinsic option bounds, post-evaluation
valuation errors, and rolling-trigger dynamic-programming capacity while
preserving finite-domain validation, deterministic hash-free state, and
integration-only test coverage.

Live census (verify_workspace): 192 Rust files; 492 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Stage 208

Deliver the unified Chinese convertible-bond core-to-analytics contract bridge,
exchangeable-bond two-tier collateral maintenance and excess-release analyzer,
and the foundational Andersen (2008) quadratic-exponential stochastic-
variance step engine. Harden lazy joint-calibration anchors and exact-
discrete-state soft-call conversion-floor protection while preserving
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 495 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Stage 209

Deliver deterministic Chinese convertible-bond 2024 "Nine National Measures"
trading-class delisting and NEEQ Level-3 transfer recovery analytics; SOE
SASAC net-asset-per-share hard-floor and annual-report impairment-reset unlock
analytics; and a foundational Andersen--Sidenius--Basu (2003) recursive loss
convolution and one-factor Gaussian-copula tranche valuation engine. Preserve
finite-domain validation, deterministic hash-free state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 498 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`
