# Working on ql-rs

Use the [crate map](README.md#find-a-crate) to locate the owning library.
Trace the public entry point, its callers and the nearest tests before editing.
The [architecture guide](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
follows resolved trades and market snapshots through pricing and risk.

## Plan and edit

- Check `git status --short` and preserve existing work. Plan cross-crate changes
  in the main session. Keep scratch files and plans outside the repository.
- For large independent reviews, use parallel native Codex subagents when
  available. Start with read-only investigation. Give each editor disjoint
  files, avoid nested agents and Codex CLI subprocesses, and review every diff and
  test result in the main session. Work locally if delegation is unavailable.
- Prefer deletion and reuse. Keep changes local, comments brief and documentation
  in one place. Avoid new dependencies, process gates and audit infrastructure.
- Preserve local assets and research checkouts. Leave `repos/`, `books/` and
  `papers/` out of commits. Commit, push or publish only when authorized.
  Updating the benchmark scorecard requires an explicit `--write-report` run.

## Review guidelines

- Preserve public signatures and [failure contracts](docs/API_FAILURE_CONTRACTS.md).
  Propagate typed errors in checked paths. Keep compatibility wrappers and
  financial input validation intact.
- Check cashflow units, signs, fixing availability, settlement entitlement and
  day-count conventions. Keep valuation dates and market inputs explicit.
  Ask directly when contracts or conventions conflict.
- Preserve numerical behavior unless a regression test demonstrates a defect.
  Check prices against an independent identity or limiting case. Check AD on
  smooth branches and restore the caller's tape on failed or trial evaluations.
- Preserve random streams, caller order, tie handling and reduction order.
  Compare incremental portfolio results with uncached valuation after input changes.

## Verify

Use the pinned [Rust toolchain](rust-toolchain.toml) and locked dependencies.
If a local Cargo dependency is missing, run `bash scripts/restore_local_dependencies.sh`.
Leave existing checkouts untouched.

- Prefer the relevant `crates/<crate>/tests/` suite. Many manifests disable
  library tests. Run `cargo test --locked -p <crate> --test <suite>` and
  confirm the intended tests actually ran.
- Run `cargo fmt --all -- --check` for Rust edits and
  `cargo test --workspace --locked` for shared or cross-crate changes once
  editing is complete. Release tests enable the larger pricing workloads.
  See [the README](README.md#tests-and-documentation) for Python and rustdoc checks.
- For a quick parity check across the benchmark catalog, use
  `cargo test --release --locked -p ql-benches --test catalog_smoke`.
  The CLI still runs expensive calibrations at `--scale 1`.
- Review `git diff` and `git diff --check`. Report concrete findings, tests run
  and remaining gaps. Keep mathematical and functional coverage when consolidating tests.
