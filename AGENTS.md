# Workspace rules

## Core workflow

Planner (`gemini-4-argon`) → Worker (`gpt-6-astra:max` via `codex exec --yolo`).
The Worker executes all heavy commands, tool calls, code changes, and verification.
Keep changes focused; preserve existing work and verify before committing.

## Zero historical baggage

Never introduce stage, phase, round, milestone, or plan ledgers/identifiers in
source files, comments, test names, or documentation: no `Stage XXX`, `Phase XX`,
`Round XXX`, `Milestone XX`, `Suite XXX`, or `PE-XXX`. Name code and documentation
by domain and behavior. Stable benchmark registry IDs and genuine financial
terminology (IFRS 9 credit stages and two-stage announcements) are not project history.

## Architecture and hygiene

- Use deterministic collections (`BTreeMap`, `BTreeSet`, `Vec`). No `HashMap`,
  `HashSet`, `std::hash`, `core::hash`, or `Hash` derives/impls in `crates/`.
- Keep `crates/*/src/` flat with explicit `mod` declarations; no `include!`,
  path overrides, orphan Rust files, or tests under `src/`.
- Keep one integration test binary per crate at
  `crates/<crate>/tests/<name>_suite.rs`. Set `test = false` on `[lib]` and every
  `[[bin]]` target.
- Run `python3 scripts/verify_workspace.py`: formatting, workspace tests,
  Clippy and rustdoc with `-D warnings`, `cargo tree -d -e normal`, and structural
  and hygiene checks. Use `--clean` after committing; `--full` additionally runs
  release tests and regenerates benchmark reports.
- Synchronize published benchmark tables with `python3 scripts/sync_benchmarks.py`.
  Keep local dependencies and the PDF library on disk, not in commits.
