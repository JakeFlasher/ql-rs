# Workspace rules

- Main session plans and reviews before implementations or execution
- Main session always spawns multiple parallel `codex` agents (`codex exec --yolo -c model="gpt-6-astra" -c model_reasoning_effort="max"`), each responsible for a smaller, pairwise-disjoint component with its own separate component-specific prompt; worker agents execute only their assigned slice without spawning nested workers.
- Before `codex` agents return, the main session actively reviews all previous work/diffs and drafts, splits, reviews, and polishes the next-round component prompts until nothing remains to prepare, finalizing them when `codex` returns.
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
