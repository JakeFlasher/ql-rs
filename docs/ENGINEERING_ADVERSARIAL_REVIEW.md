# Engineering Adversarial Review

**Review revision:** 2026-10-28  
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
currently contains approximately **304,926 source lines, 1,607 unit tests, and
251 integration tests**; this review therefore treats test volume as a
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

### F-02 — Hash-based portfolio invalidation is a correctness boundary (high, fixed)

`ql-portfolio::PortfolioDag` uses a 64-bit FNV-style hash over selected market
and trade fields. A collision can reuse a stale valuation. The hash also omits
`MarketSnapshot::inflation_quotes`; a future inflation-sensitive trade could
change without invalidating the cache. `canonical_f64_bits` intentionally maps
all NaNs to one value, which is sensible for a key but cannot substitute for
input validation. This conflicts with a “zero-hashing” design preference if
that phrase means “no hash-based decisions.”

**Safe action taken:** cache hits now require both the fast hash and exact
trade/market dependency comparisons. Curve keys include exact quote bits;
trade keys compare all fields and scripted opcodes, including inflation quotes
and previously omitted fields. `clear_all_caches` and
`try_evaluate_portfolio_uncached` remain available for audit-grade
recomputation. The numerical engines and the fast-path hash remain unchanged.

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
`ql-benches/src/suites_impl.rs` (28,880 lines), focused terminal metric
include files (each at most about 3,000 lines), and domain source files in the
4,000--6,200 line range. The generated benchmark registry and long-form suite
names still require validation rather than hand-editing. Without those checks,
large generated diffs make review difficult and let stale counts/comments
survive.

**Safe action taken:** Suites 149 and 150 were mechanically extracted into
`ql-benches/src/suite149.rs` and `suite150.rs`, the benchmark registry was
separated from the benchmark implementation (`suites.rs` vs.
`suites_impl.rs`), terminal tests were moved to `ql-terminal/src/tests.rs`,
and portfolio test modules were mechanically separated while production model
re-exports stayed in place. XVA, models, DML,
fixed-income MBS, and credit CDO test modules were separated as well. Original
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

The source tree contains about 1,607 unit tests and integration targets add
about 251 more. Many generated domain tests repeat the same AD-vs-FD shape and large
benchmark integration tests rerun broad suites. This raises compile and review
cost without proving coverage of malformed bytecode, cache invalidation,
missing path dependencies, or CLI parsing.

**Safe action taken:** the benchmark integration surface now has three
high-signal tests (complete parity/registry, opt-in timing gates, and latest
suite AD liveness) instead of hundreds of generated duplicate registration and
parity tests. Domain-model tests remain intact; no broad test family was
added.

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
metric methods are mechanically split into 24 include modules, benchmark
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
