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

**Objective:** remove ambiguity between fast hash-based caching and audit-grade
recomputation.

**Work:** exact dependency fingerprints or collision detection, explicit cache
policy in the API, and parity checks between cached and uncached paths. Preserve
the current fast path unless an owner-approved performance review authorizes a
behavioral change.

Stage 2 implementation is complete: cache hits require exact dependency
comparison in addition to the fast hash, and the uncached verification path is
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

**Objective:** reduce generated monoliths and manual parallel registries without
editing formulas.

**Work:** mechanically split benchmark/domain/terminal modules, generate or
validate registries from one source, preserve public re-exports, and compare
symbol inventories before and after each split.

Stage 4 is complete for this safe pass with mechanically extracted Suite 149
and Suite 150 benchmark modules (`ql-benches/src/suite149.rs` and
`suite150.rs`), the hand-written benchmark registry (`suites.rs`) now delegates
to a generated implementation module (`suites_impl.rs`), terminal tests
(`ql-terminal/src/tests.rs`), and preserved
`pub use` surfaces. Portfolio test modules are mechanically separated into
`allocation_tests.rs`, `execution_tests.rs`, and `risk_measures_tests.rs`
while production model re-exports remain in their original modules. XVA,
models, DML econometrics, fixed-income MBS, and credit CDO test modules are
now separated by the same mechanical rule, and the XVA CSA/WWR production
module is mechanically split into focused submodules. Production modules for
models, DML econometrics, fixed-income MBS/callable/convertible books, credit
CDO/CDS options, volatility variance/smile, curves, commodities, FX, exotics,
and portfolio allocation/execution/risk/factor books are now split into focused
submodules as well. The terminal workstation is split into tabs, canvas,
scenario/frame data, live metrics, and workstation state modules. Remaining
benchmark implementation code is intentionally generated/internal and is
covered by registry/parity checks.

## Stage 5 — Verification signal and performance discipline

**Objective:** keep only high-signal checks while reducing compile and runtime
overhead.

**Work:** measure duplicate generated tests, consolidate only when coverage is
proven equivalent, separate parity from timing gates, and document benchmark
noise/host assumptions.

Stage 5 benchmark-test simplification is complete: generated duplicate harness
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
