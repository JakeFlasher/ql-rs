# Engineering Adversarial Review

**Review revision:** 2026-10-29 (Round 4)
**Repository:** `JakeFlasher/ql-rs` (`0a8ee5f`, Suite 150)
**Review boundary:** software engineering, framework behavior, verification, maintainability, readability, reproducibility, and performance measurement. Numerical formulas and model implementations were treated as out of scope and were not changed.

## Executive verdict

The workspace is buildable and numerically broad, but it is not yet a low-risk
library release. The strongest engineering risks are reproducibility of the
ignored local path dependencies, panic-bearing public convenience APIs, a
collision-prone portfolio cache contract, and generated monoliths that make
review and ownership difficult. The benchmark and terminal command paths also
had silent argument handling and an ignored `--scale` option; those two defects
are now fixed without changing a pricing formula.

The project’s stated preference for verification over a large test suite is
reasonable for a performance-oriented numerical engine. The useful minimum is
not “many tests”: it is a small number of deterministic checks that cover
registry completeness, finite outputs, domain invariants, AD/FD parity,
dependency reproducibility, and release-toolchain behavior. The existing tree
currently contains **213,513 Rust source lines, 130 `#[test]` functions, and
23 integration-test targets across 23 crates** at the Round 5 baseline; this review therefore treats test volume as a
maintainability cost and does not add broad generated test families.

## Evidence collected

| Check | Result | Interpretation |
|---|---|---|
| `cargo metadata --locked --format-version 1 --no-deps` | pass | Lockfile and manifests resolve in the current checkout. |
| `cargo check --workspace --all-targets` | pass | Default targets compile. |
| `cargo clippy --workspace --all-targets -- -D warnings` | pass after changes | The default warning gate is clean. |
| `cargo clippy --workspace --all-targets --all-features -- -D warnings` | failed before review; pass after changes | The `ql-ad/enzyme` cfg requested the unused nightly `autodiff` feature. The cfg was removed; the compatibility feature remains explicitly documented as a no-op. |
| `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | failed before review; pass after changes | Hidden the internal benchmark harness from generated API pages (avoiding filesystem-long function names) and escaped mathematical square brackets in rustdoc comments. |
| `cargo test --workspace --release --no-fail-fast` | pass after changes | All workspace unit, integration, benchmark-parity, and doc-test targets pass. |
| `cargo deny --workspace check all` | pass with `deny.toml` | Licenses and sources are checked; the transitive unmaintained `paste` advisory is recorded with a reason. |
| `cargo tree -d` | two `syn` versions | `volsurf`/its macro stack prevents immediate unification; this is a tracked dependency cost, not a numerical change. |
| `cargo fmt --all -- --check` | pass before review | Formatting remains a release gate. |
| ignored path dependency audit | **action required** | `repos/implied-vol` and `repos/volsurf` are ignored by `.gitignore`; a clean clone cannot build without an out-of-band restore. |
| CI/config inventory | **gap** | No tracked `.github/workflows`, `deny.toml`, or verification runner existed before this review. |

The source census and command outputs above are intentionally reproducible;
they are not claims that numerical algorithms are correct in every market
regime.

## Findings

### F-01 — Clean-clone reproducibility is incomplete (critical, fixed)

`Cargo.toml` declares `implied-vol = { path = "repos/implied-vol" }` and
`volsurf = { path = "repos/volsurf" }`, while `.gitignore` ignores the entire
`repos/` tree. `Cargo.lock` records these as path packages, not registry
artifacts. A fresh clone containing only tracked files therefore cannot run
`cargo metadata` or compile. This is the most serious framework gap because a
green local build is not transferable to CI, reviewers, or a release archive.

**Safe action taken:** both repositories are now tracked as pinned Git
submodules, and `scripts/restore_local_dependencies.sh` initializes/verifies
their exact commits. `scripts/verify_workspace.py` fails early on missing,
dirty, or mismatched checkouts.

**Required decision outside this review:** track the dependencies as pinned
submodules/vendor snapshots, publish immutable registry versions, or provide a
documented restore script with commit IDs and checksums. Do not replace them
with floating crates.io versions merely to make CI green.

### F-02 — Portfolio invalidation must remain collision-free (high, fixed)

The portfolio DAG now uses exact structural comparisons over canonical IEEE-754
bits, trade fields, scripted opcodes, and market dependencies. Flat vectors
replace keyed containers, so cache decisions do not depend on randomized table
state or a finite digest. `clear_all_caches` and
`try_evaluate_portfolio_uncached` remain available for audit-grade
recomputation.

### F-03 — Public convenience APIs can panic on caller/data errors (high)

The production surface contains panic-bearing wrappers around fallible work:
`build_curve_system`, `PortfolioDag::evaluate_portfolio`, many allocation and
execution convenience functions, and the scripting VM’s `expect` calls for
stack/variable/path invariants. The fallible portfolio and curve functions
exist, but the safe path is not consistently the default. `BytecodeProgram`
also exposes public fields and has no validation phase; a manually constructed
malformed program can reach VM panics.

**Safe action taken:** `BytecodeProgram::validate` and `try_compile` now make
the validated bytecode boundary explicit, and the VM documents its panic
contract. The fast infallible wrappers remain for compatibility. Future API
work should make `try_*`/validated paths primary and reserve `expect` for
proven internal invariants.

### F-04 — Silent fallback can conceal calibration failure (high, mitigated)

`MarketSnapshot::to_market_context` attempts calibration and silently falls
back to exponential discount curves on failure. This keeps a dashboard alive,
but it can turn invalid quotes into apparently valid downstream results. The
fallback is acceptable for a demo-only display, not as a production valuation
contract.

**Safe action taken:** `MarketSnapshot::try_to_market_context_typed` (with the
legacy `String` adapter) exposes calibration errors, while the existing
`to_market_context` method remains the explicitly documented best-effort UI
adapter. Existing behavior is preserved and production callers have a strict
path.

### F-05 — Generated monoliths are the dominant maintainability risk (high, mitigated)

The largest tracked implementation files are the intentionally internal
`ql-benches/src/catalog.rs` (about 28,900 lines), the consolidated terminal
metric module (`ql-terminal/src/workstation_metrics.rs`, about 21,116 lines),
and domain source files in the 4,000--6,200 line range. The source-owned
benchmark registry and long-form suite names still require validation rather
than hand-editing. Without those checks, large diffs make review
difficult and let stale counts/comments survive.

**Safe action taken:** Suites 149 and 150 live in the source-owned flat benchmark
catalog (`catalog.rs`), the terminal metrics live in one flat
`workstation_metrics.rs` module, and terminal unit/integration
tests use compact batch verification. Portfolio, XVA, models, DML, fixed-income,
credit, rates, FX, exotics, and math tests are consolidated into one target per
crate while production model re-exports stay in place. Original
public surfaces and all parity/UI tests pass. The remaining terminal/domain production splits were completed mechanically:
models, DML, fixed-income, credit, volatility, curves, commodities, FX,
exotics, portfolio, and terminal workstation implementation now use focused
submodules with preserved re-exports. The benchmark implementation remains an
internal implementation module; registry, parity, and report checks are the source
of truth for that delivery harness.

### F-06 — Benchmark registration and timing are manually coupled (medium)

`SUITE_NAMES`, the `run_all_benchmarks` vector, generated reports, and tests
must all agree. Existing tests primarily assert the length and selected IDs;
they do not prove that every name is in the same order as its implementation.
`run_comparison` also reports timing and parity in one row, which encourages
consumers to treat host-dependent speedups as correctness evidence.

**Safe action taken:** the benchmark binary now uses `SUITE_COUNT` rather than
another literal, `validate_suite_registry` compares the ordered ID list with
`SUITE_NAMES`, and `--scale` is parsed and forwarded. Parity assertions remain
independent from timing gates.

### F-07 — CLI errors were silently ignored (medium, fixed)

`ql-terminal` previously ignored unknown arguments and malformed `--frames`
values. `scripts/sync_benchmarks.py` accepted `--scale` syntactically but did
not use it, while `ql-benches` had a hard-coded scale of five. These behaviors
make automation report success while running a different workload.

**Safe action taken:** both binaries now reject unknown/malformed options with
exit status 2, expose `--help`, and keep the prior defaults. The sync script
validates `--scale`, invokes Cargo with `--locked`, and forwards the chosen
scale.

### F-08 — Feature and toolchain policy was implicit (medium, fixed)

The workspace requires nightly `portable_simd`, but `rust-toolchain.toml` uses
the floating `nightly` channel. The `enzyme` feature requested an unstable
`autodiff` language feature without using it, so `--all-features -D warnings`
failed. Floating nightly is a reproducibility risk and an accidental toolchain
update can alter code generation or diagnostics.

**Safe action taken:** the dead cfg was removed, the feature is marked as a
reserved no-op, and `rust-toolchain.toml` pins the verified
`nightly-2026-10-20` compiler image.

### F-09 — Supply-chain policy was absent (medium, fixed)

Before this review there was no tracked `deny.toml`. `cargo-deny` found the
unmaintained transitive `paste` crate and could not infer the MIT license from
the ignored `implied-vol` path package. The new policy allows the project’s
permissive licenses, clarifies the local MIT license by file hash, denies
unknown registries/git sources, and records the single transitive advisory
exception with a re-check condition. `workspace = true` dependency inheritance
is explicitly allowed because cargo-deny 0.19 currently reports it as a
wildcard; the locked root manifest remains the version/source authority.

### F-10 — Documentation drift weakens verification (medium)

The release tree had Suite 150/Tab 148, while several permanent knowledge
documents still claimed 149/147 and the historical README described earlier
benchmark counts. Counts are executable release metadata and should not be
hand-maintained in multiple places.

**Safe action taken:** this review updates current-scope counts and links the
verification runner. Historical changelog entries remain historical. The
benchmark report remains generated by `sync_benchmarks.py`.

### F-11 — Error taxonomy is inconsistent (medium, mitigated)

Across crates, fallible APIs use `String`, `&'static str`, crate-local error
enums, and `Result` values with different semantics. This prevents callers
from matching operational failures reliably and makes terminal/portfolio
integration convert errors to text early.

**Safe action taken:** `PortfolioError` and
`try_evaluate_portfolio_typed` provide a typed service boundary without
breaking the existing `String` adapter. Typed variants now also cover curve
calibration, strict market-context materialization, uncached audit valuation,
script validation, reverse-mode tape extraction, interpolation/curve node
construction, DML matrix/risk services, exotic autocallable pricing,
commodity/rates calibration, fixed-income spread solves, and American
implied-volatility solves. The textual functions remain explicit compatibility
adapters; a workspace-wide error enum remains intentionally deferred because
it would touch public APIs and could alter allocation or performance.

### F-12 — Test volume is high but the signal is uneven (medium, mitigated)

The source tree now contains 130 unit tests and 23 integration targets. Remaining domain tests repeat some AD-vs-FD shapes
and large benchmark integration tests rerun broad suites. This raises compile
and review cost without proving coverage of malformed bytecode, cache
invalidation, missing path dependencies, or CLI parsing.

**Safe action taken:** the benchmark integration surface now has three
high-signal tests (complete parity/registry, opt-in timing gates, and latest
suite AD liveness), and the terminal unit/integration surfaces now use compact
batch checks instead of 252 generated workstation tests. Domain-model tests
remain intact; no broad pricing test family was added.

### F-13 — Documentation generation was not a release gate (medium, fixed)

The first full `cargo doc --workspace --no-deps` run emitted broken intra-doc
links for mathematical interval notation and failed on filesystem-long HTML
paths generated from the deliberately descriptive benchmark function names.
The compiler and test gates did not catch either issue.

**Safe action taken:** `ql-benches` is an internal delivery harness and is now
hidden from generated public API pages; the mathematical comments escape their
literal square brackets. A full workspace rustdoc build now completes with zero
warnings. This changes no public pricing implementation.

### F-14 — Declared dual license had no root texts (medium, fixed)

The manifests declared `MIT OR Apache-2.0`, but the tracked repository root
had no `LICENSE-MIT` or `LICENSE-APACHE` text. That is a distribution and
maintainer usability defect even though dependency license checks passed.

**Safe action taken:** canonical MIT and Apache-2.0 texts are now tracked at
the root; no source or dependency behavior changed.

### F-15 — Dynamic AD lane seeding could silently become constant (medium, fixed)

`Dual::variable` historically ignored an out-of-range dynamic lane index and
returned a value with no derivative. That compatibility behavior is useful for
fixed generated kernels but dangerous at integration boundaries because a
caller can silently lose a Greek.

**Safe action taken:** `Dual::try_variable` and `Dual2::try_variable` now
return `Option<Self>` for dynamic callers, while the allocation-free legacy
constructors remain unchanged.

### F-16 — Full verification and clean-tree modes were contradictory (medium, fixed)

The `--full` verification mode intentionally regenerates benchmark reports,
while `--clean` requires no worktree changes. The documentation previously
showed `--full --clean`, which could never succeed reliably.

**Safe action taken:** the verifier now rejects that combination with an
actionable message and documents `--clean` as a separate non-mutating gate.

### F-17 — Generated-report writes were not crash-safe (medium, fixed)

The benchmark generator and synchronization script wrote tracked Markdown files
directly. An interrupted process could leave a partial report or, on systems
with restrictive temporary-file permissions, replace a public document with a
mode that was not readable by collaborators.

**Safe action taken:** both writers now use same-directory atomic replacement;
the Python path preserves the existing file mode. Benchmark report parsing also
rejects non-contiguous suite IDs and non-finite timing/parity values.

## Changes made in this review

These changes are intentionally non-numerical:

1. Added `deny.toml` with license, source, duplicate-version, and advisory
   policy.
2. Added inherited repository metadata to all workspace packages.
3. Removed the unused `enzyme -> feature(autodiff)` cfg and documented the
   compatibility feature as a no-op.
4. Added strict argument parsing/help/error handling to `ql-benches` and
   `ql-terminal`.
5. Made benchmark scale propagation real and locked the Cargo invocation in
   `scripts/sync_benchmarks.py`.
6. Added `scripts/verify_workspace.py` with fast and full verification modes,
   early path-dependency checks, and an optional clean-tree gate.
7. Added pinned local-dependency restoration and root license texts.
8. Added the ordered benchmark registry check, corrected stale benchmark
   comments/current release metadata, and made rustdoc a warning-free gate.
9. Added typed portfolio failures and `docs/API_FAILURE_CONTRACTS.md`.

No pricing formula, calibration iteration, AD rule, random-number stream,
cache key, or model output was changed.

## Minimal high-signal operating gate

Fast local feedback:

```text
python3 scripts/verify_workspace.py
```

Release evidence (the benchmark sync intentionally updates generated reports):

```text
python3 scripts/verify_workspace.py --full
python3 scripts/verify_workspace.py --clean
```

The full gate should be run in an environment where `repos/implied-vol` and
`repos/volsurf` have been restored from known commits. `--clean` is a separate
non-mutating worktree gate because the full benchmark sync intentionally writes
generated reports. `cargo-deny` is optional for the fast script but required
for supply-chain sign-off.

## Research basis

The review follows the Rust project’s primary guidance rather than adding
style for style’s sake:

- [Cargo workspaces and inherited metadata/lints](https://doc.rust-lang.org/cargo/reference/workspaces.html)
- [Cargo profiles and LTO/code-generation trade-offs](https://doc.rust-lang.org/cargo/reference/profiles.html)
- [Clippy continuous-integration guidance](https://doc.rust-lang.org/clippy/continuous_integration/index.html)
- [Clippy lint configuration and warning policy](https://doc.rust-lang.org/clippy/usage.html)
- [Rust API Guidelines: documented errors and panics](https://rust-lang.github.io/api-guidelines/documentation.html)

These sources support explicit failure contracts, reproducible workspace
metadata, and warning-as-error gates; they do not justify changing a financial
algorithm merely to satisfy a lint.

## Stage 7 closure — final modular and failure-contract audit

The post-refactor audit passed on commit `7c12b6a`: workspace formatting,
strict/default/all-features clippy, warning-free rustdoc, release tests,
benchmark parity/report synchronization, cargo-deny, pinned dependency
provenance, and clean-tree checks all passed. The terminal workstation's live
metric methods are kept in one flat source-owned workstation module, benchmark
implementation naming now reflects that it is source-owned internal code, and
strict typed adapters cover portfolio, scripts, reverse-mode tape,
interpolation, and curve construction without changing numerical behavior.

The previously documented duplicate-`syn` warning is resolved: the workspace
pins `serde = 1.0.228` and `thiserror = 2.0.18`, whose derive stacks share the
`syn` 2 line used by nalgebra. `cargo tree -d` is now empty under the pinned
lockfile, so no dependency warning remains in the current graph.

## Stage 8 closure — clean-tree reproducibility re-audit

An independent clean-tree re-audit found one operational gap: running Python
bytecode compilation created an untracked `scripts/__pycache__/` directory.
The repository now ignores Python verification caches, and the same audit was
rerun successfully with `scripts/verify_workspace.py --clean`. Registry IDs,
report IDs, module ownership, script syntax, formatting, clippy, rustdoc,
metadata, cargo-deny, and pinned dependency provenance are all clean. The
duplicate-`syn` warning documented in Stage 7 is now resolved by the pinned
derive-stack versions.

## Stage 9 closure — dependency graph and policy remediation

The remaining duplicate dependency warning was actionable and is resolved in
commit `60d7e35`. The workspace now pins `serde = 1.0.228` and
`thiserror = 2.0.18`, matching the `syn` 2 proc-macro line used by nalgebra;
`cargo tree -d` is empty, `cargo deny` reports no duplicate-version warning,
and the complete release test/parity suite passes. The exact pins prevent a
future lockfile refresh from silently reintroducing the `syn` 3 split.
The full release gate and benchmark synchronization were rerun after the
dependency and typed-boundary changes; all 150 parity suites passed and the
generated reports are committed at `0a8ee5f`.
The verification runner now also fails directly on non-empty
`cargo tree -d -e normal`, preventing a later lockfile refresh from silently
reintroducing duplicate normal dependencies.

## Intentional non-debt design choices

The safe, non-algorithmic remediation loop is complete. The following are
intentional compatibility/performance choices, not actionable unverified debt:

- keep the strict/UI context split in downstream service integrations (F-04);
- retain the pinned toolchain in release images (F-08);
- retain textual compatibility adapters beside strict typed service APIs
  (F-11); benchmark internals remain hidden from public rustdoc (F-05/F-13).

Until then this document deliberately remains an adversarial review, not a
claim that the numerical engine is production-certified.


## Round 4 closure — lint hygiene, helper naming, and current census

Round 4 removed every workspace-level `clippy::assign_op_pattern` and
`clippy::needless_range_loop` suppression. The affected loops now use slice
iterators/enumeration and compound assignments, so the strict all-targets/all-
features clippy gate is genuine rather than suppression-backed. The remaining
module-private helper names are descriptive and no longer carry the legacy
`__` prefix or `_module_` marker.

The current tree has 171 Rust files, 213,513 Rust LOC, 130 `#[test]`
functions, 23 integration-test targets, and zero nested `src/` directories.
Domain coverage remains in compact integration suites and crate-local tests.
The workspace test run
remains deterministic and bounded by the largest numerical suites.

Round 4's remaining adversarial observations are documented as Round 5
follow-ups rather than hidden: public compatibility wrappers intentionally
retain panic contracts around invalid inputs, source-owned benchmark/telemetry
modules remain large internal files, and several calibration/AD hot paths still
allocate vectors by design. None changed pricing mathematics in this round.

Round 4 gate evidence (run sequentially to avoid Cargo lock contention):

| Gate | Result | Wall time |
|---|---|---:|
| `cargo test --workspace --quiet` | pass | 15.00 s |
| strict all-targets/all-features Clippy | pass | 3.39 s |
| `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps` | pass | 121.96 s |
| `cargo fmt --all -- --check` | pass | 1.72 s |

Round 5 started from the Round 4 census and now ends at 171 Rust files /
213,513 LOC / 130 tests / 23 integration targets; test binaries are one per
crate and nested source directories are gone.


## Round 5 closure — cache keys, topology, and architectural invariants

Round 5 completed the cache and topology hardening without changing pricing
algorithms. Curve telemetry now uses the copy-only `CurveCacheKey` (reference
date plus OIS/forward pillars), and exposure telemetry uses the copy-only
`ExposureCacheKey` (reference date, first two OIS pillars, and equity
volatility). Full market snapshots are compared directly for chart/frame
caches, so lookups do not clone inflation strings or allocate fingerprints.
Normal spot drift therefore reuses curve and exposure caches as intended.

The benchmark catalog and workstation metrics are flat source files. Every
crate has zero nested `src/` directories, and each crate has at most one
integration-test target. Benchmark parity tests run with zero warmups, one
sample, and one iteration; benchmark binaries retain their full timing scale.
All 23 library manifests disable empty lib/doctest harnesses, leaving only the
23 meaningful crate integration targets (plus two executable harnesses) in the
workspace test run.
The verifier enforces zero hashing, zero lint-hack attributes, zero sidecar
identifiers, contiguous suite IDs 1..=150, `SUITE_COUNT = 150`, and
`TabId::TAB_COUNT = 148` before Cargo gates run.

The current census is 171 Rust files, 213,513 Rust LOC, 130 `#[test]`
functions, 23 integration-test binaries, zero lib test binaries, and zero nested
source directories. These are maintainability and verification changes only;
financial formulas, calibration algorithms, random streams, and pricing outputs
remain out of scope.

Round 5 sequential gate evidence (warm incremental workspace):

| Gate | Result | Wall time |
|---|---|---:|
| `cargo test --workspace --quiet` | pass | 4.10 s |
| `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.66 s |
| `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass | 169.77 s |
| `cargo fmt --all -- --check` | pass | 1.64 s |
| `python3 scripts/verify_workspace.py` | pass | 3.92 s |

## Round 6 closure — cache correctness, AD integrity, hot-path work, and gate tightening

Round 6 closed the independent Brain-audit findings without changing any
pricing formula, calibration equation, numerical algorithm, or random stream.
The terminal workstation now stores each frame's immutable `MarketSnapshot`,
uses an interior-mutable bounded chart ring keyed by scenario/mode/full market,
recomputes an evicted frame canvas instead of returning a blank plot, and
restores the cached risk summary while clearing DAG recomputation flags on
scenario-frame cache hits.  Market-cache entries include the mutable
`base_market`, and inflation, credit, XVA, and MVA telemetry use narrow
copy-only dependency keys.  Credit cache hits share their bucket vector via
`Arc`; the common twelve-month seasonality builder is now single-source.

The workstation implementation is a real sibling module (`mod
workstation_metrics;`); no `include!` remains.  `verify_workspace.py` now
rejects every `include!` token and scans all crate source files for orphan
`.rs` files.  The AD market-context adapter no longer overwrites typed named
curves with detached lifted trait objects; a regression test proves non-zero
reverse gradients through `discount("Custom(7)")` while preserving custom
named curves.  The market-context fallback vectors and exponentials are now
allocated only on calibration failure.

The scripting GBM engine precomputes per-step terms and reuses one Philox
four-lane block per four paths.  Hull--White exposure cubes and the
Chebyshev-DIM short-rate helper precompute step-only terms and consume one
normal draw per antithetic pair, including odd path counts; final swap ZCB
values are reused.  SA-CCR grouping borrows
`&str` keys and streams one-factor inputs without temporary vectors.  The
benchmark override is thread-local with an unwind-safe RAII guard, and report
formatting writes directly into a pre-sized string.  The terminal prelude has
one sorted explicit ql-models block plus `rough`/`slv`, with `doc(no_inline)`
on every cross-crate re-export.  `cargo-machete` reports no unused dependency
in any of the 23 manifests.

Round 6 census and recorded before/after metrics:

| Metric | Round 5 recorded | Round 6 final |
|---|---:|---:|
| Rust source files | 171 | 171 |
| Rust LOC | 213,513 | 213,728 |
| `#[test]` functions | 130 | 131 |
| integration-test targets | 23 | 23 |
| nested `src/` directories | 0 | 0 |
| manifests audited | 23 | 23 |
| workspace rustdoc wall time | 169.77 s | **6.05 s cold** |

Round 6 sequential gate evidence (run strictly serially):

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 6.69 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.68 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | **6.05 s** |
| 4 | `cargo fmt --all -- --check` | pass | 1.61 s |
| 5 | `python3 scripts/verify_workspace.py` | pass (metadata, invariants, tree, fmt, test, clippy, rustdoc, cargo-deny) | 7.45 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 18.82 s |

## Round 7 closure — adversarial remediation and deep engineering sweep

Round 7 remediated all eleven findings from the independent Brain audit without
changing pricing formulas, calibration equations, differentiation rules,
iteration order, or random streams. The verifier now rejects bare forbidden
lint tokens (including multi-line and combined `allow(...)` attributes) and
dummy `use ql_* as _;` imports. The IFT Hessian fallback uses
`J_theta.transpose()`, oversized Sobol normal buffers preserve their trailing
slots, and the workstation restores public fields and pure frame/chart/cache
inputs (including reference-date cache keys). CLI flags are independent.

Calibration closures now reuse trial curves and solver APIs accept `FnMut`;
credit and inflation Jacobian setup is hoisted. Chebyshev tensor evaluation,
the Heston ADI solver, one-dimensional PDE stepping, and several MC/tree
engines reuse scratch buffers without changing arithmetic. Portfolio setup is
hoisted out of AD closures and `TapeVar::erf` calls `libm::erf` directly.
Targeted regressions cover oversized Sobol buffers, workstation cache
invalidation, captured-frame chart purity, and CLI flag independence. A
workspace-wide follow-up sweep also removed remaining solver-closure clones and
path/step scratch allocations found in rates, exotics, commodities,
fixed-income, and rough-volatility kernels. `cargo machete` reports no unused
dependencies.

Round 7 census (Round 6 → final):

| Metric | Before | After |
|---|---:|---:|
| Rust source files | 171 | 171 |
| Rust LOC | 213,728 | 214,000 |
| `#[test]` functions | 131 | 134 |
| integration-test targets | 23 | 23 |
| nested `src/` directories | 0 | 0 |

The six required gates were run strictly serially; exact wall times are
recorded below.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 5.01 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.72 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.12 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.61 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.94 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 19.59 s |

## Round 8 closure — hot-path tightening, target consolidation, and census lock

Round 8 closed the independent Brain audit without changing pricing formulas,
calibration equations, AD rules, numerical iteration order, or random streams.
The workstation now passes one shared scenario credit bump through every frame
metric (including stagflation), and its regression suite compares the cached
BCBS frame metric with the public live wrapper across all scenarios. The
terminal CLI parser is a public library API, so the binary has no unit-test
harness; explicit `test = false` declarations on both executable targets keep
the workspace at exactly one integration executable per crate.

The Heston COS single-strike path now accumulates directly without Fourier or
strike-vector allocations, while multi-strike discount factors and Fourier
coefficients are hoisted. Levy COS/FFT paths hoist compensators, discounts,
and reusable twiddles. LMM simulation streams terminal paths through one
callback with a precomputed tau-correlation table; convertible AFV, SLV,
one-dimensional PDE, rough-volatility, Bergomi, callable/exotic trees, and
selected commodity/fixed-income kernels reuse invariant values and scratch
storage. Curve, credit, and inflation IFT Jacobians toggle one `Dual<1>` lane
in place, and gamma bumps reuse one parameter scratch vector.

The strengthened verifier rejects source `#[test]` attributes, missing
executable `test = false` declarations, and any crate that does not expose
exactly one `tests/*_suite.rs` root. The live census is **171 Rust files**,
**214,194 Rust LOC**, **134 `#[test]` functions (0 under `src/`)**, **23
integration-test binaries**, **0 library/binary unit-test binaries**, and **0
nested `src/` directories**.

Round 8's six required gates were run strictly serially before this closure
record was written:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.77 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.14 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.66 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.54 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.90 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.07 s |

## Round 9 closure — precomputation, COS deduplication, API purity, and census automation

Round 9 removes frequency-invariant lifted-Heston work from the COS frequency
loop, unifies the CIR cumulants and shared COS kernels, and makes the
Double-Heston single-strike path allocation-free. Calibration residuals now
borrow curve nodes through a zero-copy view, and wide-system Dual2 Hessian
seeding reuses one scratch vector. The terminal parser is pure: help text is
exported as `TERMINAL_CLI_USAGE` and only the executable prints it. Integration
roots use the canonical `<name>_suite.rs` names. These changes preserve pricing
formulas, AD rules, summation order, and RNG streams.

Live census (verify_workspace): 171 Rust files; 134 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six serial Round 9 gates passed with the exact wall times recorded below:

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 4.84 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.58 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass | 6.85 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.58 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.93 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.12 s |

## Round 10 closure — spline correctness, affine hoisting, and scratch reuse

Round 10 fixed compact subdiagonal indexing and interpolation edge guards,
deduplicated discount-curve and Hull--White/XVA paths, hoisted COS and ADI
invariants, removed wide-Hessian and iterative nested-vector allocations, and
closed additional slice-validation findings in AMC, LMM, autocallables, XCCS,
portfolio risk, and coupon legs. Regression coverage now exercises between-knot
spline symmetry/continuity (including Dual2), terminal AMC payoff handling, and
exact single/multi-netting-set cube parity. No pricing formula, AD rule,
summation order, or RNG stream was intentionally changed.

Live census (verify_workspace): 171 Rust files; 135 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six Round 10 gates were run strictly serially.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 7.54 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.13 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 6.11 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.63 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.91 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 24.21 s |

## Round 11 closure — verifier hardening, day-count/LMM fixes, and hot-path reuse

Round 11 closes the zero-hash verifier gap and the confirmed DayCount, LMM,
curve-bootstrap, interpolation, calibration, Monte Carlo, credit/inflation,
PDE, commodity-tree, fixed-income, portfolio, and SIMM audit findings.  The
changes preserve formulas, AD semantics, summation order, and RNG streams;
the only behavioral changes are finite, guarded results for malformed or
degenerate public slices and the required LMM tenor clamp.  The adversarial
follow-up sweep added guards for remaining public curve interpolators.

Live census (verify_workspace): 171 Rust files; 137 #[test] functions under crates; 23 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six required gates were run strictly sequentially (gate 5 was rerun after
this documentation census update):

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 6.58 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 1.38 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.64 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.59 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 6.86 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 21.50 s |

## Round 12 closure — cat-bond stability, ragged guards, and quadrature/tree hot paths

Round 12 removes factorial-to-`NaN` overflow from the exponential cat-bond
survival path, adds ragged-correlation guards, flattens multi-asset scratch,
and reuses cached quadrature, lattice, curve-bootstrap, MC, and XVA buffers.
The fixes preserve valid-regime formulas, AD derivatives, IEEE summation order,
and RNG streams; malformed public slices now return their documented safe
failure values instead of panicking.

Live census (verify_workspace): 174 Rust files; 140 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

The six Round 12 gates were run strictly sequentially; final wall times are
recorded here after the documentation census update.

| # | Gate | Result | Wall time |
|---:|---|---|---:|
| 1 | `cargo test --workspace --quiet` | pass | 3.56 s |
| 2 | `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass | 0.13 s |
| 3 | `cargo clean --doc && RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` | pass; cold | 5.75 s |
| 4 | `cargo fmt --all -- --check` | pass | 1.65 s |
| 5 | `python3 scripts/verify_workspace.py` | pass | 7.66 s |
| 6 | `cargo test --workspace --release --quiet` | pass | 23.68 s |
## Round 13 closure — Chinese CB domain and resolver boundary

The first `ccb` vertical-slice boundary is now registered with the workspace:
typed schema/contract values, versioned exchange-calendar snapshots, immutable
cashflows, point-in-time event replay, and a deterministic resolved event grid.
The existing mechanical refactor remains untouched.

Live census (verify_workspace): 184 Rust files; 143 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 14 closure — CB pricing, calibration, and structural risk boundary

The CB resolver now feeds a strict mandatory-time TF lattice and a declared
AFV/PDE subset.  Market snapshots validate curve nodes before existing curve
constructors, calibration is one-dimensional by default, and risk-book cache
keys compare explicit versions and scalar bits structurally.  Fixture generation
is deterministic and offline.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 15 closure — CB lifecycle eligibility hardening

Strict market provenance is now separated from model approval. A
`HistoricalReplayValidated` report carries an independent-review warning and
cannot set `production_eligible`; only an explicitly promoted
`ProductionCandidate` or `ProductionApproved` capability may do so.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 16 closure — CB theta risk hardening

The CB risk report no longer returns a placeholder zero theta.  A declared
positive whole-day horizon rolls the resolved event/cashflow grid and the
discount, credit, borrow, and volatility horizons together before repricing;
invalid or post-maturity horizons return typed errors.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 17 closure — CB key-rate risk hardening

Key-rate DV01 now bumps and reprices each discount-curve pillar independently
instead of repeating the parallel rho.  The strict risk regression confirms a
finite, pillar-specific vector while the existing parallel rate sensitivity is
retained separately.

Live census (verify_workspace): 189 Rust files; 158 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 18 closure — CB request-boundary validation

Risk bump magnitudes, calendar-day theta horizons, and investor cost/tax/
borrow/carry overlays are now validated before any model evaluation. NaNs,
negative costs, invalid rates, and fractional or out-of-range theta horizons
return typed `InvalidRequest` errors.

Live census (verify_workspace): 189 Rust files; 160 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 19 closure — caplet sync, projection, cache coherence, and hot-path sweep

Round 19 fixes the caplet bootstrap trial-buffer synchronization and hoists
caplet curve terms, reduces differential-PCA projection work to linear time
with ragged-row guards, deduplicates CDO inverse-normal thresholds, and
reuses invariant scratch in XVA, QE, VIX, execution, portfolio, and analytic
option paths.  Workstation credit/XVA bumps now share scenario telemetry and
inflation caches include CPI dependencies.  Regression coverage adds caplet
reprice-at-1e-11, ragged DML input, and inflation-cache invalidation checks.
All valid-input formulas, AD rules, summation order, and RNG streams remain
unchanged; only stale-buffer and malformed-slice behavior is corrected.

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

## Round 20 closure — algorithmic invariance, caplet kernel unification, and remaining-crate sweep

Round 20 restores the Bachelier bootstrap Brent tolerance to `1e-12`, replaces
the absolute caplet repricing check with a scale-aware bound, and shares one
bit-identical Bachelier caplet kernel/precompute between pricing and bootstrap.
The remaining audit fixed the eSSVI stale `prev_w` buffer and guarded ragged,
empty, and non-finite public paths in MOT, coupon legs, bond/swap resolution,
and terminal plotting/range helpers.  The verifier now rejects duplicate
round/stage headings.  No valid-input formula, AD rule, summation order, or
RNG stream changed; `ccb` remained untouched.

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

## Round 21 closure — CCB rename, trigger-state guards, and lattice hot-path hardening

The Chinese convertible-bond crate is now named `ccb` throughout the workspace
(package, source path, integration root, imports, lockfile, verifier, README,
and research/docs references).  Public trigger-state constructors reject
non-finite thresholds, zero resource limits, and windows that cannot be
represented by the bit-state machine; exact trigger probabilities no longer
advance an artificial observation at the valuation date.  Resolved conversion
availability now includes the conversion lock-up in its cached event-grid
flags.  Lattice terminal-event data is hoisted out of the node loop and
discrete-dividend interpolation uses a monotone linear scan.  Direct
make-whole queries validate their table invariants, and pricing rejects
non-finite spot/volatility values even when a caller mutates a public market
snapshot after construction; malformed public forward-curve vectors return a
safe boundary value instead of indexing an empty rate array.

No valid-input pricing formula, calibration tolerance, AD rule, summation
order, or RNG stream was changed.  The added regression is limited to these
contract-boundary and hot-path invariants.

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

## Round 22 closure — adversarial cache and unbounded-rank review

The adversarial pass found two boundary issues outside the previous CCB sweep.
The K-th-to-default survival helper could size its dynamic-programming buffer
from an impossible caller-supplied rank (including `usize::MAX`) before
realizing that rank cannot occur; impossible ranks now return the mathematical
survival pair without allocation, and loss-unit summation is checked for
`usize` overflow.  The terminal inflation cache key previously tracked only
the first CPI quote; it now stores the exact label/bit representation of every
inflation quote, preventing stale calibration after any vector mutation.

No valid-input formula, calibration tolerance, AD rule, summation order, or
RNG stream changed.  A focused impossible-rank regression was added.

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

## Round 23 closure — Phase 0 conformance harness

Phase 0.1 adds an immutable `ccb::ConformanceCase`/`ConformanceReport`
boundary. Baseline reports compare scale-aware TF/AFV prices, the complete
ordered resolved event trace, and the shared event-ledger version. The first
fixture locks the current valid-input outputs without changing pricing
arithmetic; the next milestone is the independent hand-computable fixture
set.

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

## Round 24 closure — Phase 0 hand-computable fixtures

Phase 0.2 adds five independent TF baseline cases through the conformance
harness: redemption with conversion disabled, mandatory conversion, certain
default/recovery, zero-volatility optional conversion, and one-period coupon.
The expected values are hand-computable discounted cashflows/conversion
payoffs and use no external provider state. Valid-input pricing arithmetic is
unchanged; the next milestone imports the QuantLib-style parity matrix.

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

## Round 25 closure — Phase 0 QuantLib-style parity matrix

Phase 0.3 adds a compact QuantLib-inspired conformance matrix: OTM
fixed-coupon/bond-floor parity, zero-credit conversion parity, terminal
conversion bounds, settlement-spanning discrete dividends, and a typed
floating-coupon rejection.  The cases reuse immutable reports and preserve
valid-input pricing arithmetic; call/put/soft-call and clean/dirty/convergence
cases are next.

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

## Round 26 closure — Phase 0 call/put/soft-call and convergence fixtures

Phase 0.4 adds hard-call and holder-put payoffs, same-date issuer-call
priority over holder put, explicit future soft-call mode rejection/enabling,
clean/dirty boundary checks, and TF/AFV time-grid convergence fixtures.  The
conformance matrix remains arithmetic-preserving; Phase 1 now starts with
restricted-transfer eligibility semantics.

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

## Round 27 closure — Phase 1 restricted-transfer semantics

Phase 1.1 introduces the explicit `ConversionEligibility` state and routes
conversion availability through it in resolver settlement checks, theta
reconstruction, and TF/AFV terminal exercise.  A restricted-transfer
contract now cannot convert, exposes a typed capability status, and has a
hand-computable regression.  No other valid-input formula changed.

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

## Round 28 closure — Phase 1 canonical corporate-action ordering

Phase 1.2 adds stable corporate-action ranks and source identities, uses them
for deterministic event lowering and point-in-time replay, and rejects empty,
duplicate, or same-date conflicting ratio/reset transforms.  Distinct
dividend/partial-redemption actions remain valid; reversed input order now
produces the same event version and state.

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

## Round 29 closure — Phase 1 reset floor semantics

Phase 1.3 applies `ResetRule.floor_ratio` against the initial conversion price
before lowering reset events, validates the legal floor against an upper bound,
and exposes a `reset-floor-ratio-applied` capability marker.  Direct helper,
resolved-event, and terminal-price fixtures protect the semantics without
changing unrelated valid-input formulas.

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

## Round 30 closure — Phase 1 delayed exercise schedules

Phase 1.4 resolves issuer-call and holder-put decision/announcement/exercise/
settlement schedules.  Notice periods that run beyond maturity are typed
chronology errors, and TF/AFV refuse to price non-zero notice periods until a
delayed-exercise backend exists; immediate valid schedules remain unchanged.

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

## Round 31 closure — Phase 1 clean/dirty exercise settlement

Phase 1.5 lowers clean issuer-call and holder-put quotes to dirty settlement
cash by adding accrued interest before ex-coupon and zero thereafter.  The
resolved event price and cash amount remain identical, and explicit
clean/dirty/ex-coupon regressions protect the policy; no unrelated pricing
formula changed.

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

## Round 32 closure — Phase 1 floating fixing conventions

Phase 1.6 adds optional explicit floating-coupon fixing dates (defaulting to
accrual start), validates index identity and chronology, and queries the
forward curve at the declared fixing time instead of an undocumented
midpoint.  Missing curves and malformed fixings remain typed errors.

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

## Round 33 closure — Phase 1 default/recovery policy boundary

Phase 1.7 makes deterministic default behavior explicit: bond-recovery and
cash-settlement policies share the implemented recovery cash path, while
equity-and-bond/stock settlement and secured/guaranteed support return typed
unsupported capabilities until a dedicated recovery backend exists.  Recovery
and accrued-default cash are now policy-gated.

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

## Round 34 closure — Phase 2 released-calendar validity

Phase 2.1 removes the false long-range calendar claim: the embedded SSE/SZSE
snapshot now has an honest released 2024–2025 validity interval, and
`released_for_date` returns a typed error for 2026+ rather than extrapolating
unknown holidays.  Calendar validity and snapshot-selection regressions pass.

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






## Round 35 closure — Phase 2 data-driven 2026 calendar snapshot

Phase 2.2 adds `from_released_snapshot`, explicit override validation, and
released SSE/SZSE 2026 holiday fixtures.  Snapshot selection now covers
2024–2026 using data-driven masks; overlap/out-of-range overrides are typed
errors and no holiday schedule is inferred beyond the supplied data.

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


## Round 36 closure — Phase 2 session and conversion-suspension metadata

Phase 2.3 carries validated session intervals/lunch breaks/settlement lag
through released calendar construction and adds explicit conversion
suspension windows to `ConversionEligibility` and resolver flags.  Invalid
session or suspension ranges return typed errors; no holiday extrapolation or
immediate-conversion fallback was added.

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


## Round 37 closure — Phase 2 session and conversion-suspension metadata

The current Phase 2 closure carries validated session/lunch/settlement
metadata through released calendar construction and conversion suspension
windows through `ConversionEligibility` and resolver flags. Invalid ranges are
typed errors; all workspace gates pass.

Live census (verify_workspace): 189 Rust files; 212 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 38 closure — Phase 3 deterministic tree strategy boundary

The TF lattice now exposes an explicit `TfTreeStrategy` configuration and
`DeterministicTreeStrategy` transition boundary. The default TF-binomial
strategy owns probability/node-spot math, reports its identity, and preserves
the baseline price exactly.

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
## Round 39 closure — Phase 3 CRR deterministic tree strategy

The shared deterministic strategy boundary now includes CRR with risk-neutral
transition probabilities and per-step node spots. TF remains the default;
CRR is finite, converges toward TF on the fixture, and reports its strategy
identity.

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
## Round 40 closure — Phase 3 cross-strategy monotonicity and replay

TF and CRR now have cross-strategy spot-monotonicity and deterministic replay
fixtures. Event-ledger versions and strategy diagnostics are stable, while the
canonical conformance trace remains shared and ordered.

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
## Round 41 closure — Phase 3 shared model action trace

TF and AFV diagnostics now carry the same bounded `ActionTraceSummary` shape:
event-ledger version, event count, and conversion/call/put/default masses.
Cross-engine payload invariants are covered without duplicating the full
ordered conformance event trace.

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
## Round 42 closure — Phase 4 AFV/PDE capability derivation

AFV/PDE capability is now derived from resolved contract clauses and backend
mode through `AfvCapabilityMatrix::for_contract`. Unsupported floating,
notice, trigger, make-whole, default/recovery, and credit-support combinations
fail before numerical work with typed errors.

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
## Round 43 closure — Phase 4 AFV/PDE scheme selector

AFV/PDE now has a validated `AfvPdeScheme` boundary. Implicit Euler remains
the default and explicit; Crank–Nicolson/Rannacher requests fail with a typed
unsupported capability until the scheme is implemented.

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



## Round 44 closure — Phase 4 Crank–Nicolson/Rannacher AFV/PDE

The AFV/PDE rollback now supports Crank–Nicolson with two implicit Rannacher
startup steps. Implicit Euler remains the default; finite/default-vs-CN parity
fixtures protect the new scheme.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 45 closure — Phase 4 PDE obstacle diagnostics

AFV/PDE convergence now records complementarity residual and fallback usage.
Obstacle residuals feed stability, and unstable Crank–Nicolson grids can
explicitly fall back to implicit Euler.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 46 closure — Phase 4 PDE boundary/recovery diagnostics

TF/AFV diagnostics now expose lower/upper boundary values and finiteness flags,
plus recovery-conservation error. Implicit Euler and Crank–Nicolson fixtures
cover boundary finiteness and default-recovery conservation.

Live census (verify_workspace): 189 Rust files; 218 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 47 closure — Phase 4 PDE boundary policies

AFV/PDE configuration now explicitly selects absorbing, reflecting, or
asymptotic boundaries. Implicit Euler and Crank–Nicolson/Rannacher finite
parity fixtures cover all policies.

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
## Round 48 closure — Phase 4 policy-specific boundary diagnostics

Boundary diagnostics now identify absorbing, reflecting, and asymptotic policy;
implicit/CN fixtures verify finite boundaries and recovery-conservation fields
for every policy.

Live census (verify_workspace): 189 Rust files; 219 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 49 closure — Chinese CB domain mechanics, realized vol, and LSMC engine

Directional trigger state, statutory conversion-price adjustments, released
China exchange horizons, realized-volatility estimators, yield analytics, and
the deterministic LSMC backend now share the validated event/state model.

Live census (verify_workspace): 191 Rust files; 227 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 50 closure — Math solver, interpolation, bivariate AD, and cross-tape non-panic hardening

Math root solvers now reject non-finite domains and false convergence, bounded
AD finite differences stay inside the root bracket, log interpolation validates
positive nodes, zero-correlation bivariate AD retains correlation sensitivity,
Philox path increments wrap safely, and tape gradient queries are fallible for
cross-tape or rewound outputs.

Live census (verify_workspace): 191 Rust files; 233 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 51 closure — Term-structure, NSS, option Greeks, realized-vol, and time boundary hardening

Term-structure, NSS fitting, option Greeks, realized-volatility estimators,
credit curves, and time/calendar boundaries now reject malformed inputs and
remain finite at degenerate or extreme horizons.

Live census (verify_workspace): 191 Rust files; 241 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 52 closure — Pure CCB zero-hash state key, compact event version, chronology, and SSE/SZSE holiday table

The pure `ccb` engine now carries an exact structural trigger-counter key,
keeps historical audit strings opt-in, emits a lossless compact event-ledger
version, compares timestamps in UTC, resolves floating fixings from valuation,
enforces symmetric same-date corporate-action conflicts, resets and cools down
soft calls around waiver windows, scales exercise/default cash for partial
redemptions, and embeds the released 2012–2026 SSE/SZSE weekday holiday table.

Live census (verify_workspace): 191 Rust files; 248 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 53 closure — Pure CCB deterministic lattice and AFV PDE trigger, corporate-action, dividend, and borrow-carry parity

TF lattice and AFV/PDE now share directional trigger qualification, exact
bounded trigger-state seeding/resource checks, holiday-window exercise
boundaries, CSRC corporate-action conversion terms, standalone cash-dividend
jumps, interior bond-floor obstacle updates, and borrow-rate equity carry while
preserving risk-free discounting. Focused regressions cover interior soft calls,
less-than puts, exact-state limits, audit-independent capability rejection,
corporate-action replay, off-grid dividends, AFV bond floors, and borrow-curve
extrapolation.

Live census (verify_workspace): 191 Rust files; 253 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 54 closure — Pure CCB LSMC, bond-yield analytics, OAS/vol calibration, and theta-roll hardening

The pure `ccb` engine now hardens stochastic LSMC capability boundaries and
cashflow timing: path defaults carry an exact first-default step, regression
uses alive paths and rational Chebyshev moneyness, conditional puts and dirty
hard/soft calls consume lowered event-book prices, and terminal conversion
honors lockups/restricted transfer unless mandatory conversion applies. Bond
yield analytics solve in log-gross space, preserve principal-tax exemptions
for partial redemptions, and locate dirty lowered puts in active windows.
Calibration removes discontinuous clean-price behavior, reports raw per-quote
residuals, supports credit-only OAS shifts, and rejects unbracketed targets.
Theta rolls carry corporate actions/resets/partial redemption state and drop
crossed standalone dividends while retaining flat continuation pillars.

The focused `ccb` integration suite has **103 tests passing**; downstream
`ccb_etl` remains source-compatible.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 55 closure — Round 13 caplet/DML/XVA hot-path follow-up

Round 55 closure: caplet bootstrap trials now synchronize the converged pillar
and reuse precomputed Bachelier terms; differential-PCA projection is linear
in sample count with ragged-row guards; CDO inverse-normal work, variance and
lookback branches, drawdown peaks, execution propagators, XVA constants,
VIX/Heston calibration terms, QE/RQMC constants, and workstation inflation/
credit caches are coherent and allocation-aware.  Econometrics and rough/
Bergomi MC paths also guard ragged inputs and hoist discount factors without
changing formulas, AD rules, summation order, or RNG streams.  Regression
coverage includes caplet repricing, ragged DML/econometrics, and inflation
cache invalidation.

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

## Round 56 closure — Comprehensive post-evolution simplification and hot-path hardening

Round 14 closes the post-evolution review across the convertible-bond engines,
foundational numerical crates, portfolio/XVA services, terminal telemetry, and
verification infrastructure. Shared market and trigger helpers, ragged-input
boundaries, immutable precomputation, and allocation-free hot paths preserve
valid-input formulas, AD rules, summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 57 closure — Round 15 adversarial remediation, engine deduplication, and live closure

Round 15 (`Round 57`) closes the adversarial follow-up across the pure `ccb` engines and
cross-workspace numerical hot paths. Contract, state, trigger, settlement, and
recovery helpers now live once in `resolve.rs` and are shared by TF lattice and
AFV/PDE. LSMC terminal context is hoisted, backward-induction regression uses
stack scratch with in-place elimination, and redundant schedule, floor, and
cashflow allocations are removed without changing IEEE-754 accumulation or
Philox streams. Coupon accrual and yield cashflows are reused; calibration and
risk bumps suppress discarded convergence solves and redundant base repricing;
shifted contracts and borrow curves are built directly. CGMY quadrature
constants, Schwartz--Smith accepted residuals, Chebyshev cosine tables, and the
terminal exposure-cube cache are likewise reused, with the latter retaining an
`Arc` rather than cloning a Monte Carlo cube.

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

## Round 58 closure

Round 16 (`Round 58` / `Stage 64`) closes the next hot-path pass.  The CCB
TF lattice now skips forward probability masses when they are not requested,
stores requested masses in one triangular buffer, avoids per-node exercise
winner work when no exercise event exists, and builds lattice summaries only on
demand.  AFV tridiagonal coefficients and event checks are hoisted; risk,
calibration, and coarse-grid calls suppress discarded probability and summary
work.  Event-version construction precomputes canonical signatures and emits
hex/number fields without per-byte formatting allocations.  Historical replay
uses a monotone corporate-action cursor and trigger counters use a bounded
slice window; holiday lookups use binary search.

Curve bootstrap residuals now reuse one mutable meeting-jump curve for scalar
Brent evaluations and quote sensitivities; IRRBB scenarios share bucket
transcendentals; Filipovic RKHS fitting reuses fitted discount factors and
query scratch.  Credit Jacobian assembly is triangular, autocallable AAD
chunks reuse all lane buffers without changing RNG consumption, and MOT IFT
log-k refresh is a single helper.  All changes preserve formulas, AD rules,
IEEE-754 summation order, and valid-input outputs.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 59 closure

Round 17 (`Round 59` / `Stage 65`) closes the deep hot-path hoisting and
structural simplification pass.  XVA Gregory allocation now reuses one weight
scratch buffer rather than cloning allocation specs and correlation matrices;
exposure vectors, collateral adjustments, FRTB correlations, and IMA scenario
sort buffers are preallocated or reused.  Rough, SLV, local-vol, Heston--Nandi,
Cheyette, LMM, PDE, bond, and swap paths hoist invariant terms, share
interpolation helpers, and avoid duplicate discount, boundary, and maturity
work while preserving formulas, AD rules, IEEE-754 accumulation order, and RNG
consumption.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 60 closure

Round 18 (`Round 60` / `Stage 66`) closes the deep XVA, rough/SLV, volatility-surface,
and exotics hot-path pass.  XVA survival, CIR, Gaussian, collateral, and interpolation
terms are carried or hoisted; rough/SLV paths reuse square roots, convolution weights,
and expiry drifts; ESSVI/LSV/SVI calibration reuses polynomial, grid, and strike
precomputation; and Asian, rainbow, Parisian, timer, and passport engines eliminate
duplicate state transitions and per-step allocations without changing valid-input
formulas, AD rules, IEEE-754 accumulation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 61 closure

Round 19 (`Round 61` / `Stage 67`) closes the hot-path invariant-hoisting,
AD-tape reduction, and buffer-reuse pass across exotics, volatility surfaces,
and portfolio analytics.  Everest/Atlas/Altiplano Monte Carlo kernels,
cliquet quadrature, barrier images, rainbow/compound/chooser engines, and
variance replication now carry immutable drift, volatility, discount, and
quadrature terms.  Portfolio allocation and CDaR paths reuse view innovations,
cluster ranges, flat gradients, and softmax/drawdown scratch buffers.  The
additional commodity, inflation, execution, and factor cleanups retain valid
input formulas, AD rules, IEEE-754 accumulation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 62 closure

Round 20 (`Round 62 closure` / `Stage 68`) completes the adversarial
commodities, inflation, and FX hot-path pass.  Storage and battery tree-DP
engines flatten state buffers, reuse node/transition scratch, and hoist
invariant actions and discounting.  Commodity futures/spread kernels,
inflation optionlets, and FX convertible, smile, TARF, accumulator, barrier,
XCCS, and PRDC paths eliminate redundant transcendental evaluations and heap
allocations while preserving formulas, AD rules, IEEE-754 summation order, and
RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 63 closure

Round 21 (`Round 63 closure` / `Stage 69`) closes the adversarial `ql-credit`
pass.  CDS integration and portfolio sensitivity paths now hoist invariant
recovery/spread terms and advance sorted pillar prefixes linearly.  JLT matrix
exponentials use reusable flat scratch buffers, while Duffie--Singleton,
IFRS9/CECL, Lando, and migration analytics reuse maturity, discount, and
quadrature state.  Structural and migration Newton/quadrature loops, CDO
recursions and copula tables, and CDS-option CMCDS/XVA paths remove redundant
transcendentals, allocations, and quadratic drift work without changing formulas,
AD rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 64 closure

Round 22 (`Round 64 closure` / `Stage 70`) closes the `ql-rates` hot-path,
quadrature, AD-tape, and allocation-tightening pass.  Cap/floor, Cheyette,
CMS, CMS-spread, G2++, LMM, Markov-functional, and Hull--White swaption paths
now hoist invariant terms, reuse curve and quadrature state, and recycle
scratch buffers while preserving pricing formulas, AD rules, IEEE-754
summation order, and RNG consumption.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 65 closure

Round 23 (`Round 65 closure` / `Stage 71`) closes the `ql-instruments` and
`ql-models` hot-path, AD-tape, quadrature, and PDE tightening pass.  American,
coupon-leg, and finite-difference PDE kernels reuse invariant terms; COS,
Hull--White, hybrid, local-vol, rough, SLV, VIX, and Bergomi paths deduplicate
transcendentals and quadrature state while preserving formulas, AD rules,
IEEE-754 summation order, and RNG consumption.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 66 closure

Round 24 (`Round 66 closure` / `Stage 72`) completes the `ql-xva` and
`ql-fixed-income` complexity, allocation, and hot-path tightening pass.
Chebyshev/XVA, FRTB, SACCR, SIMM, Gregory allocation, wrong-way-risk,
contingent-CDS, and Brigo--Vrins paths now reuse scratch state and hoist
time-step invariants.  Callable, catastrophe, CoCo, convertible, MBS/CPI,
and NSS engines remove avoidable allocations and duplicate transcendental
work while preserving valid-input formulas, AD rules, IEEE-754 summation order,
and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 67 closure

Round 25 (`Round 67 closure` / `Stage 73`) completes the adversarial
hot-path, allocation, and AD-tape tightening pass across `ql-portfolio`,
`ql-dml`, `ql-levy`, and `ql-exotics`.  Black--Litterman, execution,
Denman--Beavers, factor, DML, CGMY/Merton, barrier, Asian, rainbow, lookback,
chooser, and timer routines now reuse scratch state and hoist invariant
transcendentals while preserving pricing/calibration equations, AD rules,
IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 68 closure

Round 26 (`Round 68 closure` / `Stage 74`) completes adversarial hot-path
hoisting and allocation tightening across `ql-inflation`, `ql-fx`,
`ql-commodities`, `ql-scripting`, and `ccb`.  Inflation, FX, commodity, and
convertible-bond kernels now reuse invariant transcendental terms, discount
factors, partial-redemption schedules, and stopping counters without changing
pricing/calibration equations, AD rules, IEEE-754 summation order, or RNG
streams.  The workspace policy remains free of forbidden hashing, path/include
macros, orphan sources, nested `src` trees, and unit-test binaries.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 69 closure

Round 27 (`Round 69 closure` / `Stage 75`) completes deep code simplification and
hot-path performance tightening across `ql-fx`, `ql-commodities`, and `ccb`.
FX corridor, XCCS, barrier, PRDC, and target-zone engines reuse discount,
normal-CDF, logarithm, square-root, and exponential terms.  Commodity futures,
spread, and swing-storage kernels eliminate duplicate transcendental work and
heap churn; CCB lattice and LSMC paths avoid matching vectors, repeated waiver
checks, and source-id formatting allocations.  All pricing equations, AD rules,
IEEE-754 summation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 70 closure

Round 28 (`Round 70 closure` / `Stage 76`) closes the adversarial curve,
calendar, PDE, and workstation hot-path pass across `ccb` and `ql-terminal`.
Parity and duration analytics reuse discount and cashflow weights; event-date
queries short-circuit non-events and canonical source prefixes stay borrowed.
Released calendar masks are built linearly, SSE/SZSE snapshots share one
builder, AFV reuses its tridiagonal forward sweep for both right-hand sides,
and workstation telemetry removes redundant AD wrapping, bucket cloning, and
manual parameter copies.  Pricing equations, AD rules, IEEE-754 summation
order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.
## Round 71 closure

Round 29 (`Round 71 closure` / `Stage 77`) closes the AMC, Andersen--Broadie,
MC/QMC/RQMC, Heston ADI, civil-calendar, and AD hot-path simplification pass.
Chebyshev rows and intrinsic values, primal-only variance accumulators, path
log-spots, tridiagonal factors, Rannacher buffers, civil conversions, and AD
special-function/logarithm primitives are reused without changing formulas,
calibration decisions, differentiation rules, IEEE-754 summation order, or RNG
streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 72 closure

Round 30 (`Round 72 closure` / `Stage 78`) completes the deep adversarial
allocation and repeated-work review for `ql-math`, `ql-curves`, and `ql-vol`.
Interpolation and solver paths now reuse stencils, tridiagonal output storage,
tail-polynomial evaluations, and damping matrices; copula/distribution helpers
share repeated subexpressions.  Curve bootstrapping carries annuities and
secants, centralizes helper downcasts, and reuses meeting-swap annuities and
Jacobian columns; monotone-convex and Kalman paths avoid redundant copies.
Black/Bachelier greeks, SABR, SVI, Heston--Nandi, and corridor integrations
share invariant logarithms, square roots, CDF terms, and smile powers while
preserving pricing/calibration equations, AD differentiation rules,
IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 73 closure

Round 31 (`Round 73 closure` / `Stage 79`) completes the deep adversarial
review of `ql-vol` (`realized`, `forward_and_varswap`), `ql-instruments`
(`bond`), and `ql-models` (`calibration`, `short_rate`).  Realized-volatility
estimators now validate and derive rolling terms in single passes, share the
Yang--Zhang finalizer, and avoid repeated ZABR forward powers and dead AD work.
Bond yield and duration paths use first-order AD where second derivatives are
not needed; Heston calibration builds residuals, Jacobians, and second-order
sensitivity in one post-convergence pass; and short-rate kernels reuse direct
squares, normal standard deviations, moneyness, and volatility-time terms.
Pricing and calibration equations, AD differentiation rules, IEEE-754
summation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 74 closure

Round 32 (`Round 74 closure` / `Stage 80`) closes the adversarial hot-path and
AD-tape remediation pass across `ql-models`, `ql-curves`, and `ql-vol`.  Equity,
macro-asset-pricing, basis/OIS, convexity/macro, and normal-SABR kernels now
reuse invariant rates, discount factors, square roots, normal CDF inputs,
weights, and polynomial subexpressions without changing pricing equations,
calibration decisions, AD differentiation rules, IEEE-754 summation order, or
RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 75 closure

Round 33 (`Round 75 closure` / `Stage 81`) closes the targeted hot-path and
AD-tape tightening pass across `ql-models`, `ql-rates`, `ql-levy`, `ql-exotics`,
`ql-xva`, and `ql-dml`, preserving pricing equations, calibration behavior,
AD rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 76 closure

Round 34 (`Round 76 closure` / `Stage 82`) closes the deep code-simplification
and AD-tape hot-path tightening pass across `ql-xva::csa_and_wwr` and
`ql-dml::econometrics`, preserving pricing/econometric formulas, AD rules,
IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 77 closure

Round 35 (`Round 77 closure` / `Stage 83`) completes the adversarial hot-path
and AD-tape tightening pass for `ql-portfolio::factor_and_shrinkage` and
`ql-fixed-income::mbs_and_cpi`.  The remediation consolidates math imports,
reuses covariance, volatility, discount, growth, CDF, square-root, and hazard
invariants, and hoists loop-invariant constants across factor, shrinkage, CPI,
MBS, CMO, and contingent-claim engines while preserving pricing/calibration
formulas, AD differentiation rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 78 closure

Round 36 (`Round 78 closure` / `Stage 84`) completes the adversarial hot-path
and AD-tape tightening pass across `ql-fx::barriers_and_prdc`,
`ql-commodities::schwartz_smith`, `ql-inflation`, and `ql-terminal`.  The
remediation hoists shared FX barrier, PRDC, corridor, quanto, and macro-model
terms; reuses BVN quadrature values, inflation powers, and futures exponentials;
and consolidates terminal canvas scans, cache keys, scenario bumps, and swap
construction.  Pricing/calibration formulas, AD differentiation rules,
IEEE-754 summation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 79 closure

Round 37 (`Round 79 closure` / `Stage 85`) closes the targeted `ql-credit`
and `ql-fixed-income` deep audit, hoisting shared hot-path discount factors,
normal CDFs, square roots, lattice multipliers, and AD-tape invariants while
preserving pricing/calibration formulas, AD differentiation rules,
IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 80 closure

Round 38 (`Round 80 closure` / `Stage 86`) closes the targeted `ql-rates`
hot-path and AD-tape tightening pass across Cheyette, CMS, G2++, RFR, and
swaption engines. Shared decay factors, discount factors, G2 exponentials,
root-finding terms, Hull--White conditional bonds, SABR powers, and quadrature
invariants are now carried across loops without changing pricing/calibration
formulas, AD differentiation rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 81 closure

Round 39 (`Round 81 closure` / `Stage 87`) closes the targeted `ql-exotics`
Asian, barrier, lookback, basket/rainbow, cliquet/extensible, double-barrier,
quanto-chooser, and discrete-dividend/timer hot-path and AD-tape review.
Shared exponentials, discount factors, logarithms, square roots, reflection
weights, and Monte-Carlo path scaling are now hoisted or reused while
preserving all pricing formulas, AD differentiation semantics, summation order,
and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 82 closure

Round 40 (`Round 82 closure` / `Stage 88`) closes the targeted adversarial
hot-path and AD-tape remediation pass across `ql-xva`, `ql-dml`, and
`ql-portfolio`, preserving pricing/calibration formulas, AD differentiation
rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 83 closure

Round 41 (`Round 83 closure` / `Stage 89`) closes the targeted `ql-portfolio`
execution and risk-measure deep audit. Loop-invariant exponentials, powers,
square roots, likelihood terms, scratch buffers, spectral weights, and cached
AD-tape basis rows are reused without changing formulas, calibration paths,
AD differentiation rules, IEEE-754 summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 84 closure

Round 42 (`Round 84 closure` / `Stage 90`) closes the deep hot-path,
complexity, and AD-node tightening pass across `ql-portfolio::allocation` and
the callable/convertible bond engines in `ql-fixed-income`. Symmetric cluster,
Hessian, HRP, and covariance work is evaluated once per upper triangle;
discount factors, Black--Litterman view products, Newton terms, and lattice
node multipliers are reused while preserving pricing/calibration formulas,
AD differentiation rules, IEEE-754 summation order where required, and RNG
streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 85 closure

Round 43 (`Round 85 closure` / `Stage 91`) closes the deep hot-path,
loop-invariant, and AD-node tightening pass across `ql-credit` and
`ql-rates`. Matrix/quadrature construction, normal and Student-t terms,
CMS integration, RFR covariance symmetry, Cheyette simulation, and
Hull--White/G2/RFR lattice terms now reuse invariant values and remove
duplicate helpers while preserving pricing/calibration formulas, AD rules,
IEEE-754 summation order where required, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 86 closure

Round 44 (`Round 86 closure` / `Stage 92`) closes the deep code-simplification,
allocation-hoisting, and AD-tape performance-tightening pass across
`ql-exotics`, `ql-xva`, and `ql-dml`. Symmetric basket terms, shared normal
helpers, loop-invariant discount/log/root terms, scratch vectors, and
Malliavin/MLMC intermediates are reused without changing valid-input pricing
formulas, calibration equations, AD differentiation rules, IEEE-754
summation order where required, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 87 closure

Round 45 (`Round 87 closure` / `Stage 93`) closes the targeted `ql-curves`
and `ql-vol` hot-path AD/transcendental deduplication and `Copy` unification
pass. Bauer--Hamilton, Ang--Piazzesi, Duffee, Crump--Eusepi--Moench,
Ludvigson--Ng, Bansal--Shaliastovich, Fontaine--Garcia, Chun, Todorov, BKM,
Bekaert--Hoerova, Kaeck--Alexander, Zheng--Kwok, and Cui--Kirkby--Nguyen
engines now reuse loop-invariant scalar, exponential, normal-density, and
moment intermediates while preserving formulas, valid-input numerical output,
AD derivatives, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 88 closure

Round 46 (`Round 88 closure` / `Stage 94`) closes the deep-slice line-by-line
audit across `ql-fx` (`lib`, `tarf`, `xccs`), `ql-instruments` (`american`,
`legs`, `options`, `pde1d`), and `ql-levy` (`cgmy`, `merton`). Copy-eligible
value reports are now explicit, loop-invariant AD/scalar terms are hoisted or
reused, duplicate option/leg implementation blocks are consolidated, and
moment powers use direct algebraic products while preserving every pricing and
calibration equation, AD rule, IEEE-754 summation order, and RNG stream.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 89 closure

Round 47 (`Round 89 closure` / `Stage 95`) closes the deep-slice line-by-line
audit across `ql-commodities` (`schwartz_smith`, `futures_curve`,
`swing_storage`, `spreads`) and `ql-inflation::lib`. Copy-eligible reports and
specifications are explicit, loop-invariant exponentials, products, moments,
and volatility terms are hoisted or reused, and all pricing/calibration
formulas, AD differentiation rules, IEEE-754 summation order, and RNG streams
remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 90 closure

Round 48 (`Round 90 closure` / `Stage 96`) completes the deep-slice audit
across `ccb` (`lattice`, `lsmc`, `market`, `resolve`, `state`, `cashflows`,
`calibration`, `conformance`, `contract`, `diagnostics`, `errors`, and `risk`).
Copy-eligible value types are explicit, terminal and rollback invariants are
hoisted, LSMC event schedules are pre-bucketed, conversion eligibility and
dividend matching are single-pass, and risk bumps reuse denominators and event
indices. Pricing/calibration equations, AD rules, IEEE-754 summation order,
and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 91 closure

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


## Round 92 closure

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

## Round 93 closure

Round 51 (`Round 93 closure` / `Stage 99`) completes the requested value-semantics, allocation, helper-extraction, quadrature-constant, and dashboard-rendering remediation across `ql-rates`, `ql-instruments`, `ql-models`, and `ql-terminal`. All valid-input pricing equations, AD differentiation rules, IEEE-754 summation order, and RNG streams remain unchanged.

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

## Round 94 closure

Round 52 (`Round 94 closure` / `Stage 100`) completes the `ql-terminal` prelude and workstation-metrics consolidation plus the `ql-vol::surface` value-type, allocation, and trait ergonomics audit. Submodule re-exports are collision-safe, live metric wrappers share one evaluator, stack and borrowed collections remove avoidable allocations, and requested surface specs/reports carry complete value semantics without changing valid-input algorithms, AD rules, or RNG streams.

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

## Round 95 closure

Round 53 (`Round 95 closure` / `Stage 101`) completes the targeted `ql-fx::barriers_and_prdc`, `ql-portfolio::factor_and_shrinkage`, and `ql-terminal::scenario` trait-completeness, allocation-tightening, and array-idiom audit. Requested value/report types now expose complete `Copy`/`PartialEq` semantics, redundant bindings and temporary probability/array allocations are removed, and frame snapshots compare by value. Valid-input formulas, IEEE-754 evaluation order, AD differentiation rules, and RNG streams remain unchanged.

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

## Round 96 closure

Round 54 (`Round 96 closure` / `Stage 102`) completes the `ql-fixed-income` and `ql-xva` trait-completeness, allocation-tightening, and fixed-array construction pass. Requested scalar/spec/report types now expose complete value semantics; bond asset-swap schedules reuse one compact cache; PAC waterfall accounting is fused without principal-vector temporaries; and fixed-size sweeps use functional array construction. Valid-input formulas, AD differentiation rules, IEEE-754 summation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

### Gate 1 — `cargo test -p ql-fixed-income -p ql-xva`

Exit status: `0` (`15` tests passed).

### Gate 2 — `python3 scripts/verify_workspace.py`

Exit status: `0`.

## Round 97 closure

Round 55 (`Round 97 closure` / `Stage 103`) closes the `ql-dml::econometrics` and `ql-models` trait-completeness and functional fixed-array initialization pass. Requested public value types now expose complete `Copy`/`PartialEq` semantics, fixed-size sweeps use `std::array::from_fn`, and the redundant Alvarez–Jermann metrics alias is removed while preserving numerical formulas, IEEE-754 evaluation order, AD rules, and RNG streams.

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

## Round 98 closure

Round 56 (`Round 98 closure` / `Stage 104`) closes the `ql-vol` `normal_sabr.rs` and `forward_and_varswap.rs` public value-type completeness and hot-path simplification pass. Requested scalar and fixed-array specs, reports, analytics, and configurations now expose complete `Copy`/`PartialEq` or `PartialEq` semantics; repeated normal-CDF/PDF, volatility, drift, moment, and kernel terms are hoisted without changing formulas; and fixed-size profiles use `std::array::from_fn` functional initialization. Valid-input mathematical formulas, IEEE-754 evaluation order, AD differentiation rules, and RNG streams remain unchanged.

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

## Round 99 closure

Round 57 (`Round 99 closure` / `Stage 105`) closes the `ql-curves` `basis_and_ois.rs` and `convexity_and_macro.rs` public value-type completeness and hot-path simplification pass. Requested scalar and fixed-array specs, reports, analytics, and collection-bearing specifications now expose complete `Copy`/`PartialEq` or `PartialEq` semantics; the duplicate Lyashenko–Mercurio local normal-CDF helper is removed in favor of the shared `norm_cdf`; and Bauer–Hamilton, Abrahams–Adrian–Crump–Moench–Yu, Boenkost–Schmidt, Crump–Eusepi–Moench, Bansal–Shaliastovich, and Fontaine–Garcia fixed-size profiles use hoisted loop-invariant terms with `std::array::from_fn` functional initialization. Valid-input mathematical formulas, IEEE-754 evaluation order, AD differentiation rules, and RNG streams remain unchanged.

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

## Round 100 closure

Round 58 (`Round 100 closure` / `Stage 106`) closes the `ql-credit` value-semantics and duplicate-helper remediation. Requested scalar and fixed-array specs, reports, analytics, and configurations now carry complete `Copy`/`PartialEq` or `PartialEq` semantics; the Lando–JLT 4×4 matrix product uses `std::array::from_fn`; duplicate normal-CDF/PDF implementations are replaced by the shared `norm_cdf`/`norm_pdf`; and valid-input formulas, IEEE-754 evaluation order, AD differentiation rules, and RNG streams remain unchanged.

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

## Round 101 closure

Round 59 (`Round 101 closure` / `Stage 107`) closes the `ql-fixed-income` deep value-semantics and hot-path cleanup pass across callable, convertible, catastrophe, contingent-convertible, and Nelson–Siegel–Svensson bond engines. Requested scalar/fixed-array value types now carry `Copy`/`PartialEq` semantics, collection-bearing specifications carry `PartialEq`, and the requested loop-invariant terms are hoisted without changing valid-input formulas, IEEE-754 summation order, AD differentiation rules, or RNG streams.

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

## Round 102 closure

Round 60 (`Round 102 closure` / `Stage 108`) closes the `ql-rates` value-type and quadrature-constant standardization pass across Cheyette, CMS, G2, RFR, swaption, and cap/floor engines. Requested scalar value types now carry `Copy`/`PartialEq` semantics, collection-bearing specifications and reports carry `PartialEq`, and the shared G2 Gauss–Hermite 9-node constants are hoisted for both Brigo–Mercurio and Hunt–Kennedy paths. The caplet-vega tape scope now accumulates adjoints directly, and range-accrual square-root terms use scalar `Mul<f64>` without changing formulas, IEEE-754 summation order, AD rules, or RNG streams.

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

## Round 103 closure

Round 61 (`Round 103 closure` / `Stage 109`) completes the deep `ql-exotics` value-type standardization and hot-path tightening pass. Requested scalar reports/configurations now carry `Copy, PartialEq`, collection-bearing specifications carry `PartialEq`, and autocallable, timer, chooser, Parisian, variance-swap, and compound-option paths hoist invariant work without changing valid-input formulas, AD rules, IEEE-754 summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 104 closure

Round 62 (`Round 104 closure` / `Stage 110`) completes the deep `ql-xva` and `ql-dml` value-type standardization and hot-path/AD-tape tightening pass. Requested scalar specifications and reports now carry the prescribed `Copy`/`PartialEq` semantics, collection-bearing specifications and reports carry `PartialEq`, barycentric and covariance paths reuse storage and exploit symmetry, FRTB and SIMM tails hoist invariant factors, and XVA/SA-CCR/regression kernels avoid redundant normal-CDF, power, and kernel evaluations. Valid-input mathematical formulas, AD differentiation rules, IEEE-754 summation order where required, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 105 closure

Round 63 (`Round 105 closure` / `Stage 111`) closes the deep `ql-portfolio` value-type standardization and hot-path/AD-tape tightening pass across allocation, execution, risk-measures, and portfolio DAG engines. Requested scalar and fixed-array specifications, reports, results, analytics, metrics, and configurations now carry `Copy, PartialEq`; collection-bearing public value types carry `PartialEq`. Covariance and correlation kernels exploit upper-triangle symmetry, redundant powers and array loops are tightened, and AD tape paths reuse computed values while preserving valid-input formulas, differentiation rules, IEEE-754 summation behavior, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 106 closure

Round 64 (`Round 106 closure` / `Stage 112`) closes the deep `ql-time`, `ql-ad`, and `ql-math` value-type standardization and hot-path/AD-tape tightening pass. Requested calendar, day-counter, schedule, AD specification/report, tape, copula, and interpolation value types now carry the prescribed equality semantics; schedule and PDE/interpolation kernels pre-size or reuse storage; repeated transcendental, denominator, normal-density, and time-step terms are hoisted; and scalar-left tape subtraction records one operation while preserving valid-input formulas, differentiation rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 107 closure

Round 65 (`Round 107 closure` / `Stage 113`) closes the `ql-pde`, `ql-mc`, `ql-curves`, and `ql-vol` value-type and hot-loop remediation pass. Requested equality semantics, invariant hoisting, symmetric-matrix construction, and zero-clone cleanups are complete while preserving valid-input formulas, AD rules, IEEE-754 summation behavior, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 108 closure

Round 66 (`Round 108 closure` / `Stage 114`) completes the `ql-instruments`, `ql-levy`, `ql-rates`, and `ql-models` value-type equality and hot-path remediation pass. Requested engine/specification/report equality derives, zero-clone day-counter ownership transfers, American-option power hoisting, PDE tridiagonal reuse, Lévy invariant hoisting, symmetric LMM buffers, COS and calibration helper deduplication, and Hull–White/hybrid kernel reuse are complete while preserving valid-input formulas, AD rules, IEEE-754 summation behavior, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 109 closure

Round 67 (`Round 109 closure` / `Stage 115`) completes the second-pass deep-slice hoisting and symmetry audit across `ql-models` rough/SLV/VIX/Bergomi engines, `ql-fx` convertible, PRDC, smile, TARF, XCCS, and macro-FX engines, and `ql-inflation` ZCIIS swaption pricing. Loop-invariant powers, square roots, discount factors, covariance terms, Gram matrices, quadrature weights, and normalized Bergomi weights are reused without changing valid-input equations, AD differentiation rules, IEEE-754 summation order where required, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 110 closure

Round 68 (`Round 110 closure` / `Stage 116`) completes the adversarial hot-path and trait cleanup in `ql-commodities`. Schwartz–Smith calibration now reuses Jacobians across rejected damping steps; commodity futures, swaption, MRJD, storage, weather, spread, and power-plant kernels hoist loop-invariant exponentials, covariance terms, quadrature weights, and scalar powers; non-decision gas-storage steps take the continuation fast path; and pure scalar/fixed-array reports and specifications carry the requested `Copy` derives. Valid-input equations, AD differentiation rules, IEEE-754 summation order where required, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 111 closure

Round 69 (`Round 111 closure` / `Stage 117`) closes the deep second-pass hot-loop, allocation, and value-idiom audit across `crates/ccb/src/*`. AFV/PDE diffusion, grid reciprocals, asymptotic boundaries, dividend aggregation, and tridiagonal inverses now reuse step-invariant work; the TF lattice guards empty dividend scans and reuses node offsets and transition complements; LSMC caches Chebyshev bases and conversion reciprocals while assembling symmetric normal equations; and CCB value types, calibration requests, calendar/event resolution, and risk-shift buffers carry the requested derives and capacities without changing formulas, AD rules, summation order, or RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 112 closure

Round 70 (`Round 112 closure` / `Stage 118`) closes the deep second-pass hot-loop, allocation, and boilerplate audit across `ql-scripting` and `ql-terminal`. Script Monte Carlo engines now expose equality semantics and hoist GBM drift rates; terminal canvas rendering reuses row capacity and extends repeated glyphs directly; workstation exposure/MVA grids and chart grids use stack arrays; XVA charting reuses the cached exposure time grid and netting-set swap; dashboard border rendering avoids temporary strings; and live metric frame assembly evaluates all market functions through one callback adapter. Mathematical formulas, AD rules, IEEE-754 summation order, and RNG streams are unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo check --workspace --all-targets` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `cargo machete` — exit status `0`.
5. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 113 closure

Round 71 (`Round 113 closure` / `Stage 119`) consolidates the `ql-benches` catalog runner for Suites 28–34 and removes redundant closure/state boilerplate in Suites 26, 27, 41, and 42. Dual4 array suites now share the common comparison helper; XCCS AD curves and Lévy/RFR strike vectors are hoisted out of hot loops; and the catalog wildcard re-export is the sole benchmark API source. Mathematical formulas, AD differentiation rules, IEEE-754 evaluation order, and RNG streams remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo test --package ql-benches` — `3 tests passed`; exit status `0`.
3. `cargo clippy --all-targets -- -D warnings` — exit status `0`.
4. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 114 — Third-Pass Multi-Crate Audit (`ql-fx`, `ql-portfolio`, `ql-models`, `ql-vol`, `ql-curves`, `ql-fixed-income`, `ql-xva`)

### Round 114 closure

Round 72 (`Round 114 closure` / `Stage 120`) completes the third-pass multi-crate audit. FX specification and report value types now carry `PartialEq`; portfolio/model fixed-array construction uses iterator and array-map idioms; volatility and curve engines hoist repeated grid invariants and consolidate helpers/imports; fixed-income CPI/MBS helpers are shared and loop invariants are hoisted; and xVA Bachelier/SA-CCR helpers are unified and reused. Valid-input formulas, AD differentiation rules, IEEE-754 summation order, and validation behavior remain unchanged.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — `262 tests passed; 0 failed`; exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0` (0 errors/warnings).

## Round 115 closure

Round 73 (`Round 115 closure` / `Stage 121`) completes the third-pass hot-path and AD-tape hoisting audit across `ql-fixed-income`, `ql-xva`, `ql-dml`, `ql-models`, `ql-curves`, and `ql-credit`. Mortgage/MBS compounding constants, collateral/XVA scale terms, econometric noise factors, macro-asset pricing loadings, dual-curve discount factors, cross-currency spread differences, and credit pricing products are hoisted and reused; ISDA interval terms and migration/CDS option kernels share invariant products while preserving exact valid-input formulas, AD differentiation rules, IEEE-754 evaluation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo check --workspace --all-targets` — exit status `0`, zero warnings/errors.
2. `cargo test --workspace --no-run` — exit status `0`, zero warnings/errors.
3. `cargo nextest run --workspace` — `262 tests run: 262 passed, 0 skipped`; exit status `0`, zero warnings/errors.
4. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`, zero warnings/errors.
5. `cargo machete` — exit status `0`, zero warnings/errors.
6. `python3 scripts/verify_workspace.py` — exit status `0`, zero warnings/errors.

Exit status: `0`.

## Round 116 closure

Round 74 (`Round 116 closure` / `Stage 122`) completes the third-pass hot-path and AD-tape tightening across `ql-fixed-income`, `ql-xva`, and `ql-dml`. Callable, CoCo, convertible, Chebyshev, bilateral-XVA, SA-CCR, Cholesky/AAD, PCA, and elastic-net kernels now reuse loop-invariant scalars and tape terms while preserving mathematical formulas, AD differentiation rules, IEEE-754 summation order where outputs could drift, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `python3 scripts/verify_workspace.py` — exit status `0`, zero warnings/errors.
2. `cargo check --workspace --all-targets` — exit status `0`, zero warnings/errors.
3. `cargo test --workspace --tests -- --test-threads=1` — exit status `0`, zero warnings/errors.
4. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`, zero warnings/errors.
5. `cargo fmt --all -- --check` — exit status `0`, zero warnings/errors.
6. `cargo machete` — exit status `0`, zero warnings/errors.

## Round 117 closure

Round 75 completes the third-pass hot-path and AD-tape tightening across ql-commodities and ql-rates. Commodity futures/spread/storage evaluators now hoist repeated scalars, share quadrature and covariance/jump terms, reuse lattice transition factors, and expose equality semantics; rates cap/floor, Cheyette, CMS, G2, RFR, and swaption engines similarly reuse loop invariants, lower-triangular IFT rows, scratch buffers, and Gauss-Legendre nodes while preserving formulas, AD differentiation rules, IEEE-754 summation order, and RNG streams.

Live census (verify_workspace): 191 Rust files; 262 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. cargo fmt --all -- --check — exit status 0.
2. cargo clippy --workspace --all-targets -- -D warnings — exit status 0.
3. cargo check --workspace --all-targets — exit status 0.
4. cargo test --workspace — exit status 0.
5. cargo machete — exit status 0.
6. python3 scripts/verify_workspace.py — exit status 0.

## Round 118 closure

Round 76 (`Round 118 closure` / `Stage 124`) adds foundational equity dividend, dilution, and corporate-action primitives; curve-aware fixed-income pricing, Z-spread and tax-regime analytics; zero-coupon and step-up bond backbones; dividend-aware finite-difference options, Bermudan exercise, and rolling-window trigger probabilities. Existing valid-input fields, signatures, formulas, AD paths, and numerical behavior remain unchanged.

Live census (verify_workspace): 192 Rust files; 265 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 119 closure

Round 77 (`Round 119 closure` / `Stage 125`) tightens Bermudan finite-difference boundary and time-to-maturity semantics in `ql-instruments` and adds Jump-to-Default CEV (`JdcevParams`) local volatility, equity-elastic hazard rates, partial equity loss on default, spot-aware `ExactDiscreteState` rolling-window trigger transitions, notice-period call/put exercise, `MakeWhole` table lookups, and `InstrumentClass::Exchangeable` proportional dividend adjustments across AFV PDE, TF lattice, and LSMC in `ccb`.

Live census (verify_workspace): 192 Rust files; 268 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 120 closure

Round 120 (`Round 120 closure` / `Stage 126`) closes the Chinese convertible-bond institutional tranche in `ccb`: endogenous put-defence downward resets now enforce the four-part CSRC statutory floor, face-value delisting observes a 20-trading-day barrier, tax-regime analytics cover individual/public-fund, QFII, and exempt investors, and three-line safety, extended Greeks, break-even/ASCOT, and smooth-gate AD reports are exported without changing legacy pricing paths.

Live census (verify_workspace): 192 Rust files; 271 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 121 closure

Round 121 closes Phase C hardening and adds a foundational generic step-up
convertible lattice in `ql-fixed-income`, together with the standard Chinese
six-year contract constructor and call-risk, downward-reset, and double-low
book-screen APIs in `ccb`.  The LSMC path ring is allocation-free, annual
Act/Act ICMA periods infer their true frequency, and Dual-6 sensitivities cover
spot, volatility, rates, credit, conversion ratio, and dilution.

Live census (verify_workspace): 192 Rust files; 273 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 122 closure

Round 122 closes the yield/OAS/JDCEV calibration tranche, unifies the ql-*
market bridge adapters, and adds dynamic convertible-arbitrage delta/gamma,
credit, vega, carry, and residual P&L attribution while preserving existing
pricing defaults and quote conversions.

Live census (verify_workspace): 192 Rust files; 275 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 123 closure

Round 123 closes the Taylor P&L attribution remediation and adds a two-factor
spot/credit scenario matrix together with three-line compound portfolio
allocation and call-risk rotation.  The live census remains deterministic
under the workspace verifier.

Live census (verify_workspace): 192 Rust files; 276 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 124 closure

Round 124 closes Phase G with generic market-context equity carry and credit
stores, floating-rate bond discount-margin analytics with AD lifts, endogenous
convertible-bond dilution (including the SZSE treasury-share offset), and
single-pass three-line allocation.  SSE exact-algorithm preemptive placement
and SZSE ex-coupon reference-price/tax-drag reports are now available through
the public `ccb` analytics API; default pricing paths and serialized defaults
remain unchanged.

Live census (verify_workspace): 192 Rust files; 278 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 125 closure

Phase H closes the cross-currency/offshore FX-linked convertible-bond tranche,
callable and putable straight-bond OAS/AD analytics, and Zhang--Feng GARCH
term-structure and mean-reverting mispricing reports.  Legacy market snapshots
retain their default pricing path while optional FX terms are validated at
engine boundaries.

Live census (verify_workspace): 192 Rust files; 280 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 126 closure

Phase I closes the option-implied forward/carry and American put-call bounds
remediation, mandatory PERCS/DECS and De Spiegeleer--Schoutens CoCo valuation,
and constrained multi-convertible stock plus index-futures portfolio hedge
optimizer.  New optional analytics preserve existing pricing paths and
summation/AD behavior at their defaults.

Live census (verify_workspace): 192 Rust files; 282 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.
## Round 127 closure

Phase J closes the multi-step differentiable Tsiveriotis--Fernandes lattice
AD Greeks, Chinese primary-market online subscription and preemptive-placement
safety-buffer analytics, and foundational two- and three-bond duration/convexity
immunization solvers.  All additions are optional APIs and preserve established
pricing, serialization, AD, summation-order, and deterministic-stream defaults.

Live census (verify_workspace): 192 Rust files; 284 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 128 closure

Phase K closes smooth TF lattice AD remediation, variable-ratio mandatory
conversion schedules (PERCS and DECS) across TF, AFV, and LSMC, and the
Chinese convertible-bond clause lifecycle and put-defence solver.  Recovery is
discounted exactly once, dated exercise windows gate smooth debt updates, and
raw AD signs are preserved.  Optional mandatory-conversion terms and lifecycle
analytics retain all default pricing, serialization, summation-order, and
deterministic-stream behavior.

Live census (verify_workspace): 192 Rust files; 285 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `cargo machete` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 129 closure

Phase L closes the generic `ccb` to `ql-fixed-income` AD-engine bridges,
structural Merton/Black--Cox credit calibration, and multi-tenor key-rate and
dedicated cashflow-matching hedge solvers.  Mandatory-conversion class support
is now aligned across the TF lattice, AFV PDE, and LSMC backends while all new
interfaces remain additive.

Live census (verify_workspace): 192 Rust files; 287 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo test --workspace --no-fail-fast` — exit status `0`.
4. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
5. `cargo deny --workspace check all` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 130 closure

Recombining Jarrow--Rudd, Trigeorgis, and Tian trees now share the deterministic
TF lattice strategy boundary with CRR and Tsiveriotis--Fernandes.  Simultaneous
bounded Levenberg--Marquardt calibration reports weighted residuals, spectral
Jacobian diagnostics, and quote sensitivities, while LSMC supports Chinese
exchange daily stock-price limits and Monte Carlo confidence intervals.  All
new controls remain optional and preserve established default pricing paths.

Live census (verify_workspace): 192 Rust files; 288 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo test --workspace --no-fail-fast` — exit status `0`.
4. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
5. `cargo deny --workspace check all` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 131 closure

Smile-consistent volatility surfaces are now opt-in across the AFV PDE and TF
lattice, while LSMC supports out-of-sample stopping evaluation and a bond-floor
control variate.  Bucketed credit CS01 and telescopic theta decomposition expose
pillar-level credit and calendar/event attribution without changing default
pricing behavior.

Live census (verify_workspace): 192 Rust files; 289 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 132 closure

The time-inhomogeneous CTMC convertible engine now reports Padé(1,1)
operator diagnostics and curve-consistent local coefficients.  LSMC adds
opt-in Halton and Brownian-bridge sampling, Chinese daily trading suspension
states, and primal--dual stopping bounds while preserving the default Philox
stream and existing event semantics.

Live census (verify_workspace): 192 Rust files; 290 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 133 closure

Phase P closes the exact structural zero-hash convertible valuation cache, the
six-leg clause attribution waterfall, and the optional sinh-concentrated CTMC
log-spot grid.  Cache identity retains every contract, market, and request
field without hashing; clause legs telescope through credit, conversion, put,
call, and reset effects; and concentrated CTMC diagnostics retain generator
positivity and row-sum guarantees while preserving the uniform default path.

Live census (verify_workspace): 192 Rust files; 291 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test -p ccb --test ccb_suite` — exit status `0`.
2. `cargo test --workspace` — exit status `0`.
3. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 134 closure

Typed market and calendar views now expose immutable curve bounds, explicit
extrapolation policy, and typed invalid-input behavior.  LSMC supplies
pathwise/likelihood-ratio Greek reports with common-random-number validation,
while the offline feature dataset and certified four-dimensional Chebyshev
surrogate provide guarded AD valuation with trusted-model fallback.

Live census (verify_workspace): 192 Rust files; 292 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test -p ccb --test ccb_suite` — exit status `0`.
2. `cargo test --workspace` — exit status `0`.
3. `cargo clippy --workspace --all-targets -- -D warnings` — exit status `0`.
4. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 135 closure

The correlated two-factor convertible adapter now shares event-aware AFV
semantics with a short-rate generator, while deterministic XVA exposure fans,
workstation risk tiles, and a chronological persistence/equity-event panel
baseline remain provider-neutral and hash-free.

Live census (verify_workspace): 192 Rust files; 293 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.
## Round 136 closure

Computed engine capabilities now classify invalid inputs, unsupported clauses
and resources, and explicit approximations before pricing.  TF/PDE/CTMC/LSMC/
two-factor outputs share a five-engine conformance matrix, while bounded trigger
automata are audited against exhaustive small-window enumeration.  Equity
analytics also expose AD-generic stock-borrow recall survival, surcharge,
forward, and short-squeeze option-drag measures.

Live census (verify_workspace): 192 Rust files; 296 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 137 closure

Phase T adds deterministic Chinese convertible-bond index construction with
water-filled caps and four-factor attribution, exchangeable-bond pledge
coverage and maintenance-margin top-up analytics, and a JLT credit-rating
migration valuation across domestic rating buckets.  The additions retain
ordered, hash-free state and explicit finite-domain validation while exposing
terminal and first-passage breach probabilities for collateral monitoring.

Live census (verify_workspace): 192 Rust files; 299 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 138 closure

Phase U adds the Ma--Xu--Yuan fixed-width Willow Tree interface, accreting
LYON analytics with automatic-differentiation sensitivities, and a
capital-structure hedge solver coupling stock and CDS protection. Beginning-of-
period CB index attribution now uses validated previous weights while capped
weights remain the concentration convention.

Live census (verify_workspace): 192 Rust files; 302 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 139 closure

The CB engines now include genuine fixed-width Willow backward induction,
structural Brennan--Schwartz firm-value valuation, Chinese intraday circuit
breaker and T+0 analytics, and a convex/monotone smile arbitrage repair.

Live census (verify_workspace): 192 Rust files; 305 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 140 closure

Phase W adds substantive Chinese convertible-bond default and restructuring
waterfalls, a two-dimensional Heston stochastic-volatility ADI PDE engine, and
bond horizon rolldown and duration-matched barbell-versus-bullet analytics.
All paths retain finite-domain validation, ordered state, and integration-only
test coverage.

Live census (verify_workspace): 192 Rust files; 308 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 141 closure

Phase X closes the Heston ADI one-dimensional limit and adds convertible
asset-swap ASCOT recall-option stripping, Chinese controlling-shareholder
lockup placement/collar analytics, and discrete-dividend equity borrow-curve
bootstrapping with automatic differentiation.

Live census (verify_workspace): 192 Rust files; 311 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 142 closure

The Chinese CB analytics now cover institutional and retail holder crowding,
correlated mutual-fund redemption fire-sale impact, and pre-maturity reset
conversion versus maturity-wall repayment pressure.  Foundational corporate
bond analytics add a recombining normal-rate tree for callable/putable
step-up sinking-fund OAS, one-sided duration, and convexity decomposition.

Live census (verify_workspace): 192 Rust files; 314 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 143 closure

The exact Arrow--Debreu Ho--Lee bond tree now calibrates each payment interval
with eight substeps and preserves the option-free curve price under stochastic
normal-rate volatility.  Chinese CB analytics cover fundraising-purpose-change
additional puts and CSDC repo-haircut forced deleveraging, while the equity
instrument layer supplies AD-compatible dilution-adjusted warrants and TERP
rights valuation.

Live census (verify_workspace): 192 Rust files; 317 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 144 closure

Phase AA adds listing-day Chinese convertible-bond parity and call-auction
suspension analytics, IPO-flipper supply-demand discounts, cross-sectional
valuation/momentum/clause/liquidity scoring with deterministic industry-neutral
portfolio projection, and model-free variance and volatility swap replication
with forward-mode AD.  Domain checks reject non-finite or infeasible requests;
B-tree ordering preserves the workspace zero-hashing invariant; and all new
coverage is integration-only.

Live census (verify_workspace): 192 Rust files; 320 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 145 closure

Round 145 closes the Chinese convertible-bond final-trading-days timeline and
forced-redemption arbitrage analyzer, dividend-induced bank convertible-bond
conversion and CET1 capital-adequacy model, and foundational CDS survival-curve
bootstrap and CDS-bond basis engine.  All domain checks remain finite and
ordered, and integration coverage verifies the T-3/T timeline, passive dividend
reset, capital conversion, hazard calibration, and negative-basis carry.

Live census (verify_workspace): 192 Rust files; 323 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 146 closure

Phase AC closes Chinese convertible-bond double-low lifecycle rotation and
high-YTM defensive allocation, two-year conditional put-window and reset-game
analytics, and foundational key-rate-duration tent-function immunization with
cashflow matching and Redington convexity verification.  All calculations use
finite-domain validation, ordered state, and integration-only coverage.

Live census (verify_workspace): 192 Rust files; 326 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 147 closure

Phase AD closes Chinese convertible-bond ex-rights placement arbitrage with
exact SSE half-lot carry rounding, forced-redemption announcement cliff versus
non-call commitment valuation, and foundational fixed-income horizon carry,
rolldown, and cash/duration-neutral butterfly attribution.  All numerical
inputs are finite-domain validated, ordered collections remain hash-free, and
coverage remains in integration tests.

Live census (verify_workspace): 192 Rust files; 329 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 148 closure

Round 148 closes the Chinese convertible-bond fixed-income-plus core-satellite
CPPI and drawdown-budget allocator, prospectus anti-dilution corporate-action
conversion-price and ex-dividend parity-jump analyzer, and foundational equity
put-call parity conversion/reversal, box-spread, and implied-repo arbitrage
engine.  Inputs remain finite-domain validated, ordered state remains
hash-free, and all new coverage is integration-only.

Live census (verify_workspace): 192 Rust files; 333 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 149 closure

Round 149 closes targeted merger convertible-bond pricing-floor, lock-up
illiquidity, and earnout clawback valuation; intraday stock-to-convertible
lead-lag, limit-up spillover, and T+0 statistical-arbitrage diagnostics; and a
foundational floating-rate-note Bachelier cap/floor and zero-discount-margin
engine.  Inputs remain finite-domain validated and all coverage is integrated
through workspace tests.

Live census (verify_workspace): 192 Rust files; 336 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check` — exit status `0`.
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings` — exit status `0`.
3. `cargo check --workspace --all-targets` — exit status `0`.
4. `cargo test --workspace` — exit status `0`.
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` — exit status `0`.
6. `python3 scripts/verify_workspace.py` — exit status `0`.

## Round 150 closure

Round 150 closes the Chinese convertible-bond pre-reset three-stage event game
with shareholder recusal voting, the cross-market equity-option volatility
scissors and gamma-scalping analyzer, and the foundational inflation-linked
bond index-ratio, real-yield, breakeven, and deflation-floor engine.  Inputs
remain finite-domain validated and coverage remains integration-only.

Live census (verify_workspace): 192 Rust files; 339 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 151 closure

Round 151 closes detachable-warrant convertible-bond stripping valuation with
Galai--Schneller dilution, sub-new convertible-bond chip consolidation and
pre-unlock negative-premium convergence, and foundational bond total-return
repo financing with haircut leverage and specialness breakeven analytics.
Inputs remain finite-domain validated, ordered state remains hash-free, and
coverage remains integration-only.

Live census (verify_workspace): 192 Rust files; 342 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 152 closure

Round 152 closes the Chinese convertible-bond credit-enhancement guarantee,
collateral coverage, and double-default recovery uplift analyzer; the step-up
coupon and compensatory maturity-redemption tax-shielded YTM analyzer; and the
foundational bond-futures conversion-factor, implied-repo, net-basis, and
cheapest-to-deliver basket engine. Inputs remain finite-domain validated,
ordered state remains hash-free, and coverage remains integration-only.

Live census (verify_workspace): 192 Rust files; 345 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 153 closure

Round 153 closes the Chinese convertible-bond CapEx project ramp-up and
post-conversion EPS/ROE dilution analyzer; the market-wide par-100 premium,
double-low, and valuation-temperature timing barometer; and the foundational
bond par-ASW, market-value-ASW, and zero-volatility Z-spread relative-value
engine. Inputs remain finite-domain validated, output diagnostics remain
finite, and coverage remains integration-only.

Live census (verify_workspace): 192 Rust files; 348 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo check --workspace --all-targets`
4. `cargo test --workspace`
5. `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`
6. `python3 scripts/verify_workspace.py`

## Round 154 closure

Round 154 closes the Chinese convertible-bond A/H dual-listing and
offshore/onshore relative-value analyzer with FX-hedging carry, the
shareholder equity-pledge margin-call cascade and forced-reset rescue score,
and the foundational corporate-bond rating-migration horizon return engine
with fallen-angel forced-selling drag and credit VaR. Inputs remain finite-
domain validated, deterministic, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 351 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 155 closure

Round 155 closes Chinese convertible-bond soft-put and hard-put redemption
defense with cash-settlement liquidity stress, equal-weight versus market-cap
portfolio rebalancing turnover and volatility-harvesting edge, and the
foundational corporate-bond make-whole (Treasury-plus-spread) versus
fixed-price call boundary with early-redemption refinancing breakeven. Inputs
remain finite-domain validated, deterministic, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 354 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 156 closure

Round 156 closes the Chinese convertible-bond prospectus conversion-period
entry and pre-unlock negative-premium arbitrage analyzer, the board reset
conversion-price dilution and existing-shareholder wealth-transfer analyzer,
and the foundational discrete cash-dividend escrowed-spot versus Bos--Vandermark
split-strike and pseudo-American early-call dividend-capture engine. Inputs
remain finite-domain validated, deterministic, and covered by integration tests
only.

Live census (verify_workspace): 192 Rust files; 357 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 157 closure

Round 157 closes the Chinese convertible-bond prospectus sovereign/policy-bank
versus corporate credit-spread term-structure bond-floor cushion analyzer and
board forced-redemption execution versus dormant unconverted-holder forfeiture
and anti-dilution wealth-gain analyzer, alongside the foundational corporate
bond/convertible issuer capital-structure priority waterfall and senior versus
subordinated recovery engine. Inputs remain finite-domain validated,
deterministic, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 360 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 158 closure

Round 158 closes the Chinese convertible-bond prospectus board downward-reset
BPS-floor lock versus high-dividend ex-dividend passive-reset bypass analyzer,
the micro-cap and low-float speculative-bubble forced-call notice crash analyzer,
and the foundational equity-option Delta-Gamma-Vega-Theta-Vanna-Volga Taylor P&L
attribution with Boyle-Emanuel discrete delta-hedging tracking-error engine.
Inputs remain finite-domain validated, deterministic, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 363 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 159 closure

Round 159 closes the Chinese convertible-bond prospectus non-reset commitment
window freeze and expiry unlock rebound analytics, the state-owned and
financial-institution reset-veto with passive dividend conversion path
analytics, and the foundational duration-neutral barbell-versus-bullet bond
butterfly solver with convexity pick-up and curve twist/curvature scenarios.
Inputs remain finite-domain validated, deterministic, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 366 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 160 closure

Round 160 closes the Chinese convertible-bond prospectus put-avoidance
precision reset versus legal-floor reset analyzer with valuation-disappointment
and put-retrigger risk diagnostics, the Chinese convertible-bond ETF IOPV
creation/redemption arbitrage and Avellaneda--Stoikov inventory-skew quote
engine, and the foundational equity-option/convertible single-barrier
reflection-principle hitting-probability and Rubinstein--Reiner knock-in,
knock-out parity engine. Inputs remain finite-domain validated, deterministic,
and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 369 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 161 closure

Round 161 closes the Chinese convertible-bond prospectus share-buyback
cancellation anti-dilution versus treasury-stock conversion-facilitation
analytics, the STAR/ChiNext 20% daily-limit versus main-board 10% limit-up
spillover volatility-regime valuation analytics, and the foundational
Margrabe exchange-option, Stulz two-asset min/max rainbow, and correlation
cega engine. Inputs remain finite-domain validated, deterministic, and covered
by integration tests only.

Live census (verify_workspace): 192 Rust files; 372 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 162 closure

Round 162 closes the Chinese convertible-bond double-low plus momentum and
positive-carry dynamic rotation with stop-profit/distress bands, the
prospectus soft-call count-reset/window-gaming and counter-interruption
premium-defense analyzer, and the foundational Geske (1979) call-on-call,
put-on-call, and two-stage critical-spot boundary engine. Inputs remain
finite-domain validated, deterministic, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 375 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 163 closure

Round 163 closes the Chinese convertible-bond prospectus major-shareholder
subscription placement versus pledge-loan financing and unlock breakeven
analytics, the pure-debt substitute after-tax carry and corporate-bond floor
allocation engine, and the foundational single-name CDS standard-coupon
upfront, risky PV01, credit-triangle, and default-defense hedge-ratio engine.
Inputs remain finite-domain validated, deterministic, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 378 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 164 closure

Round 164 closes the Chinese convertible-bond speculative-float turnover
saturation and regulatory trading-halt risk analyzer, the prospectus coupon
record-date retail withholding-tax avoidance versus institutional ex-interest
capture analyzer, and the foundational Conze--Viswanathan (1991) /
Goldman--Sosin--Gatto (1979) floating- and fixed-strike lookback-option
valuation engine. Inputs remain finite-domain validated, deterministic, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 381 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 165 closure

Round 165 closes the Chinese convertible-bond cross-cycle barbell defensive
debt versus offensive equity dynamic risk-budget allocator, the prospectus
sub-par/deep-out-of-the-money four-component call, reset, and put-option
decomposition analyzer, and the foundational Kemna--Vorst (1990) geometric-
average and Turnbull--Wakeman (1991) arithmetic-average Asian-option
valuation engine. Inputs remain finite-domain validated, deterministic, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 384 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 166 closure

Round 166 closes the Chinese convertible-bond sector-concentration and
credit-tiered quota portfolio allocator, the prospectus standby-underwriting
and online-lottery forfeiture absorption analyzer, and the foundational
Jamshidian (1989) one-factor coupon-bond option decomposition with critical
short-rate strike splitting. Inputs remain finite-domain validated,
deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 387 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 167 closure

Round 167 closes the Chinese exchangeable-bond pledge-coverage downward-reset
floor and major-shareholder block-sale replacement analyzer, the convertible-bond
pre-issuance approval-pipeline event-alpha and audited-book-value pricing-floor
analyzer, and the foundational Carr--Madan (1998) / Breeden--Litzenberger
(1978) static option-portfolio power-claim replication engine. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 390 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 168 closure

- Delivered the Chinese convertible-bond intraday T+0 versus overnight gap-carry attribution and seal-break expected-value analyzer.
- Delivered the issuer three-path endgame and free-cash-flow redemption coverage analyzer.
- Delivered the SVI/Durrleman no-arbitrage and Dupire local-volatility equivalence engine.
- Live census (verify_workspace): 192 Rust files; 393 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

## Round 169 closure

- Delivered the Chinese convertible-bond delta-neutral hedge-channel comparison across direct margin short, OTC total-return swap, and index-futures beta-proxy implementations.
- Delivered the post-conversion unrestricted-share T+1 float-expansion supply shock and stock-CB negative-feedback spiral analyzer.
- Delivered the foundational Hull--White (2003) / Schonbucher (2000) single-name CDS payer/receiver option with front-end protection and knockout put-call parity diagnostics.
- Live census (verify_workspace): 192 Rust files; 396 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 170 closure

Round 170 closes the Chinese convertible-bond pre-put-window downward-reset
cash-depletion defense and event-return analyzer, the multi-factor credit-spread
decomposition and equity-cure bond-floor uplift analyzer, and the foundational
Corrado--Su Gram--Charlier skewness and excess-kurtosis option-pricing engine.
Inputs remain finite-domain validated, deterministic, hash-free, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 399 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 171 closure

Round 171 closes the Chinese convertible-bond secondary-market pre-call
forced-conversion premium-collapse and retail forfeiture-loss cliff analyzer,
the fixed-income-plus fund look-through duration, equity-beta, and scenario
attribution analyzer, and the foundational Brace--Gatarek--Musiela (1997) /
Rebonato (1999) LMM swaption volatility and payer/receiver pricing engine.
Inputs remain finite-domain validated, deterministic, hash-free, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 402 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 172 closure

Round 172 closes the Chinese convertible-bond cross-market A+H premium and
offshore-versus-onshore relative-value carry analyzer, the fundraising-project
ROIC versus conversion-dilution EPS breakeven analyzer, and the foundational
Geske--Johnson (1984) three-date Richardson-extrapolated Bermudan-to-American
put and early-exercise-premium engine. Inputs remain finite-domain validated,
deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 405 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 173 closure

Round 173 closes the Chinese convertible-bond pre-conversion lockup negative-premium box-arbitrage and dividend-reset enhancement analyzer, the four-dimensional CB market-valuation thermometer with dynamic target allocation, and the foundational Litterman--Scheinkman (1991) level--slope--curvature decomposition and benchmark hedge engine. Inputs remain finite-domain validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 408 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 174 closure

Round 174 closes the Chinese convertible-bond sub-par delisting and credit-distress
recovery double-hit early-warning analyzer, the CB ETF/index sampling-replication
tracking-drag and primary/secondary PCF arbitrage analyzer, and the foundational
Broadie--Glasserman--Kou (1997) continuity-corrected discrete barrier-monitoring
engine. Inputs remain finite-domain validated, deterministic, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 411 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 175 closure

Round 175 closes the Chinese convertible-bond final-year maturity-redemption
versus final-window conversion sprint, including the retail tax wedge, pseudo-
parity trap, and reset-induced conversion threshold; the quantitative
multi-factor cross-sectional alpha and Grinold--Kahn fundamental-law analyzer;
and the foundational Jarrow--Lando--Turnbull (1997) Markov-chain
rating-transition and credit-spread term-structure engine. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 414 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 176 closure

Round 176 closes the Chinese convertible-bond share-repurchase cancellation
adjustment for passive conversion-price and audited book-per-share floors, the
margin-short collateral maintenance and stock-squeeze stress test, and the
foundational Hagan SABR implied-volatility with Bartlett minimum-variance
forward-delta engine. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 417 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 177 closure

Round 177 closes the Chinese convertible-bond conditional-put consecutive-day
counter-reset defense and buffer-extension analyzer, the exchange-repo
standard-bond conversion-ratio haircut shock and deficit-liquidation analyzer,
and the foundational Heath--Jarrow--Morton (1992) two-factor no-arbitrage
forward-rate drift and bond-volatility engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 420 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 178 closure

Round 178 closes the Chinese convertible-bond cash-dividend versus bonus-share
split parity and trigger-asymmetry analyzer, holder-concentration and insider
unsold-overhang redemption-stampede stress analyzer, and foundational Kou
(2002) double-exponential jump-diffusion characteristic-function option
pricing engine. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 423 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 179 closure

Round 179 closes the Chinese convertible-bond exchange intraday temporary
suspension circuit-breaker and Delta/Gamma hedging-gap analyzer, the block-trade
off-book discount bridge-arbitrage and T+1 liquidation-pressure analyzer, and
the foundational Duffie--Singleton (1999) recovery-of-market-value versus
recovery-of-treasury and recovery-of-face-value credit-risky bond pricing
engine. Inputs remain finite-domain validated, deterministic, hash-free, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 426 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`
## Round 180 closure

Round 180 closes the Chinese convertible-bond major-asset restructuring and
M&A event revaluation with EPS accretion, credit-spread compression, and
restart repricing; the rating-downgrade, repo-ineligibility, and forced-selling
cliff stress analyzer; and the foundational Barone--Adesi--Whaley quadratic
American option and critical spot-boundary engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 429 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`


## Round 181 closure

Round 181 closes the Chinese convertible-bond controlling-shareholder
high-pledge margin-call defense and downward-reset urgency analyzer, the
sub-new listing golden-pit and chip-settlement valuation-reversion analyzer,
and the foundational Cox--Ingersoll--Ross (1985) square-root short-rate affine
bond and European zero-coupon-bond option engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 432 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 182 closure

Round 182 closes the Chinese convertible-bond registration-system primary-market
standby-underwriting, forfeiture-absorption, and 30% issuance-abort-threshold
analyzer; sectoral momentum rotation, equity pass-through efficiency, and
premium-compression analytics; and the foundational Roll--Geske--Whaley exact
American call with a discrete cash dividend. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 435 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 183 closure

Round 183 closes the Chinese convertible-bond downward-reset EGM voting and
veto-arbitrage analyzer, the put-window declaration versus secondary-market
sale net-proceeds analyzer, and the foundational Longstaff--Schwartz two-factor
stochastic-volatility and short-rate affine yield-curve engine. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 438 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 184 closure

Round 184 closes the Chinese convertible-bond exchangeable-bond collateral and
cross-species relative-value analyzer; the non-reset commitment expiry
countdown and reset-option ambush analyzer; and the foundational Carr--Madan
(1999) damped Fourier-transform Heston (1993) stochastic-volatility option
engine. Inputs remain finite-domain validated, deterministic, hash-free, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 441 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 185 closure

Round 185 closes the Chinese convertible-bond fundraising-purpose-change
additional-put arbitrage and issuer cash-drain analyzer; small-cap speculative
daemon-bond bubble, turnover-velocity, and clampdown-crash risk analytics; and
the foundational Leland endogenous-default-boundary, tax-shield versus
bankruptcy-cost capital-structure, and perpetual risky-debt valuation engine.
Inputs remain finite-domain validated, deterministic, hash-free, and covered
by integration tests only.

Live census (verify_workspace): 192 Rust files; 444 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 186 closure

Round 186 closes the Chinese convertible-bond commercial-bank CET1 capital-
replenishment and price-to-book floor-trap analyzer; institutional holding
crowding, herding, and de-crowding stampede-risk analytics; and the
foundational Bjerksund--Stensland (1993) closed-form trigger-boundary
American option approximation engine. Inputs remain finite-domain validated,
deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 447 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 187 closure

Round 187 closes the Chinese convertible-bond sub-par credit-distress versus
oversold golden-pit triage, recovery-floor and reset-revaluation payoff
analytics; the board-announced non-redemption commitment-window protected-put,
high-parity convexity, and post-expiry recount countdown analytics; and the
foundational Vasicek (1977) Gaussian affine short-rate bond and Jamshidian
(1989) European zero-coupon bond option engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 450 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 188 closure

Round 188 closes the Chinese convertible-bond final-two-accrual-year
conditional-put window, annual exercise-quota, accrued-exercise-price, and
discounted protection-floor analyzer; low-premium high-elasticity convexity
capture, downside premium-expansion cushion, and soft-call negative-gamma
truncation analytics; and the foundational Gatheral--Jacquier (2014) SSVI
term-structure, butterfly-bound, and calendar no-arbitrage surface engine.
Inputs remain finite-domain validated, deterministic, hash-free, and covered
by integration tests only.

Live census (verify_workspace): 192 Rust files; 453 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 189 closure

Round 189 closes the Chinese convertible-bond fractional-share conversion
rounding leakage and board-lot search analyzer; short-sale securities-lending
regime-switch and synthetic-short hedge-cost analytics; and the foundational
Black--Karasinski (1991) log-normal short-rate recombining lattice and
zero-coupon bond engine. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 456 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 190 closure

Round 190 closes the Chinese convertible-bond third-party joint-liability
guarantee, pledged-asset maintenance-coverage top-up, counter-guarantee credit
substitution, pure-bond-floor uplift, and pre-issuance rights-placement
safety-cushion analytics; and the foundational Merton (1976) Poisson
log-normal jump-diffusion exact-series equity-option engine. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 459 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 191 closure

Round 191 closes the Chinese convertible-bond follow-on offering conversion-
price shift, dilution/parity, and anti-upward-adjustment protection analytics;
index-enhancement active-return attribution, turnover drag, tracking-error
budget, and net information-ratio analytics; and the foundational Black--Cox
(1976) first-passage structural-credit barrier, survival-probability, risky
debt valuation, and credit-spread engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 462 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 192 closure

Round 192 closes the Chinese convertible-bond bondholder-meeting capital-
reduction exemption veto, statutory creditor early-repayment claim, par-
repayment arbitrage, reset-concession payoff, and implied-versus-realized
volatility dispersion analytics; and the foundational Bates (1996)
stochastic-volatility jump-diffusion characteristic-function option engine.
Inputs remain finite-domain validated, deterministic, hash-free, and covered
by integration tests only.

Live census (verify_workspace): 192 Rust files; 465 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 193 closure

Round 193 closes the Chinese convertible-bond A-share spin-off subsidiary-
listing SOTP re-rating, parent BPS reset-floor uplift, three-quadrant style
classification, and convexity-efficiency analytics; and the foundational
Hull--White (1990) one-factor exact yield-curve-fit drift and zero-coupon
bond-option engine. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 468 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 194 closure

Round 194 closes the Chinese convertible-bond equity-incentive and ESOP
unlock-to-soft-call catalyst alignment, interest-saving earnings accretion,
and management conversion-resonance analytics; cross-asset bottom-fishing
relative value against matched-maturity corporate credit and high-dividend
equity; and the foundational Kirk (1995) non-zero-strike two-asset spread
option, normal-spread benchmark, and correlation-sensitivity engine. Inputs
remain finite-domain validated, deterministic, hash-free, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 471 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 195 closure

Round 195 closes the Chinese convertible-bond CAS 22/CAS 37 compound-instrument
liability/equity bifurcation and effective-interest amortization analytics;
pre-announcement downward-reset propensity, trigger-counting, and ambush-alpha
analytics; and a foundational Bachelier (1900) versus shifted-Black (1976)
caplet/floorlet volatility bridge for negative-rate pricing. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 474 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 196 closure

Round 196 closes the Chinese convertible-bond CAS 34 if-converted diluted-EPS
accounting, anti-dilution screening, and reported diluted-EPS analytics;
barbell offensive/defensive sleeve drift-triggered rebalancing, turnover-cost,
and volatility-harvesting analytics; and the foundational Levy (1992) /
Gentle (1993) three-asset basket-option moment-matching and geometric
lower-bound engine. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 477 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 197 closure

Round 197 closes the Chinese convertible-bond refinancing rollover and
capital-structure quota bridge, macro equity-risk-premium and valuation-regime
quadrant rotation, and the foundational Cox–Ingersoll–Ross square-root affine
bond and non-central-chi-square zero-coupon option engine. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 480 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 198 closure

Round 198 closes Chinese convertible-bond conversion deleveraging, interest
coverage, and ROE-impact analytics; newly listed convertible-bond scarcity
premium decay, lock-up supply release, and non-call safety-window analytics;
and the foundational Kou (2002) double-exponential jump-diffusion
characteristic-function option-pricing engine. Inputs remain finite-domain
validated, deterministic, hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 483 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 199 closure

Round 199 closes the Chinese convertible-bond put-triggered liquidity backstop
and bank-credit coverage analytics; stock limit-up spillover, T+0 rally
elasticity, and unsealing pullback-risk analytics; and a foundational
Fong–Vasicek cash-flow-dispersion, volatility-exposure immunization, and
non-parallel forward-rate twist-bound engine. Numerical hardening covers
mode-centered log-space CIR non-central-chi-square summation, adaptive Kou
Gil–Pelaez quadrature, integer-lot rounding guards, and sub-new premium
residual decay. Inputs remain finite-domain validated, deterministic,
hash-free, and covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 486 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 200 closure

Round 200 closes the Chinese convertible-bond R-3 call-redemption trading-halt
and R-2--R conversion-only freeze-window loss analytics; CSDC standard-bond
repo conversion-factor haircut, collateral-deficit, and forced-deleveraging
waterfall analytics; and a foundational Fang--Oosterlee (2008) COS
Fourier-cosine option-pricing engine. Numerical hardening covers extreme-
correlation bivariate-normal tails, high critical Roll--Geske--Whaley
dividend brackets, and conditional-put maturity clamping. Inputs remain
finite-domain validated, deterministic, hash-free, and covered by integration
tests only.

Live census (verify_workspace): 192 Rust files; 489 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 201 closure

Round 201 closes the Chinese convertible-bond board-versus-AGM dual-anchor
reset-ratchet floor and passive under-reset analytics; controlling-shareholder
six-month short-swing lockup, block-trade clearing, and unlock-overhang
analytics; and a foundational Brigo--Mercurio G2++ two-factor Gaussian
short-rate zero-coupon bond and European option engine. Numerical hardening
covers exact non-central-chi-square summation tails, CIR intrinsic bounds,
valuation-error contracts, and long rolling-trigger dynamic programming
windows. Inputs remain finite-domain validated, deterministic, hash-free, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 492 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 202 closure

Round 202 closes the unified Chinese convertible-bond core-to-analytics
contract bridge; exchangeable-bond two-tier collateral maintenance,
replenishment, and excess-release analytics; and a foundational Andersen
(2008) quadratic-exponential stochastic-variance discretization step with a
martingale correction. Numerical hardening keeps lazy joint-calibration
anchors and protects exact-discrete-state soft-call values at conversion
parity. Inputs remain finite-domain validated, deterministic, hash-free, and
covered by integration tests only.

Live census (verify_workspace): 192 Rust files; 495 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`

## Round 203 closure

Round 203 closes the Chinese convertible-bond 2024 "Nine National Measures"
trading-class delisting and NEEQ Level-3 transfer recovery analytics; SOE
SASAC net-asset-per-share floor and annual-report impairment-reset unlock
analytics; and a foundational Andersen--Sidenius--Basu (2003) recursive loss
convolution and one-factor Gaussian-copula tranche valuation engine. Inputs
remain finite-domain validated, deterministic, hash-free, and covered by
integration tests only.

Live census (verify_workspace): 192 Rust files; 498 #[test] functions under crates; 24 integration-test binaries; 0 library/binary unit-test binaries; 0 nested src/ directories.

### Sequential verification gates

1. `cargo test --workspace`
2. `cargo test --workspace -- --ignored`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo doc --workspace --no-deps`
5. `cargo bench --workspace --no-run`
6. `python3 scripts/verify_workspace.py`
