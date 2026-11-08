# Workspace rules

- Main session plans and reviews before implementations or execution 
- Make the final smallest and maintainable codebase; makeuseful change; prefer deletion and reuse, however, conduct full speculative
  abstractions, dependencies or infrastructure if code refactoring benefits more!
- Keep mathematical/functional correctness tests and essential runtime guards,
  including financial input validation; run relevant tests and consolidate redundant cases.
- Do not add policy gates, audit/fingerprint tooling or process scaffoldingss
- Keep docs/comments brief, current and useful; no duplicate prose or project-history
  ledgers. Keep plans/scratch outside the repo in `CLEANUP_RUN_DIR`.
- Preserve user work, public contracts, numerical behavior, observable deterministic
  ordering and local assets, make repair when possible; only conduct overwriting when fatal problems or logic faults occur. Keep local dependencies/research
  on disk and out of commits; restore missing build dependencies with
  `scripts/restore_local_dependencies.sh`.
- Return the complete diff and results for main-session review; commit, push or publish
  only when authorized. Publish benchmark results only with an explicit `--write-report` invocation.
