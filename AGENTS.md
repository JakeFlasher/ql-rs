# Workspace rules

- Plan and review in the coordinator session before implementation or execution.
- Decompose multi-agent execution across parallel native `swarm` workers: run the orchestrator, codebase research, and read-only adversarial verifiers on `model: "gemini-4-carbon-high"` (`workspace: "inherit"`), and concurrent authoring workers on `model: "gemini-4-neon-xhigh"` (`workspace: "share"`), each owning a small, self-contained, pairwise-disjoint file slice without spawning nested workers or `codex` CLI sub-processes.
- While workers run, actively review completed diffs and mathematical/edge-case invariants, prepare next-stage briefs and verification checks, and review and land every `share`/`branch` worker's diff before calling `swarm(action="kill", ...)`.
- Keep the codebase small and maintainable: make useful changes, prefer deletion and reuse, and refactor abstractions, dependencies, or infrastructure only when the simplification benefit is clear.
- Keep mathematical and functional correctness tests and essential runtime guards, including financial input validation; run relevant tests and consolidate redundant cases.
- Do not add policy gates, audit/fingerprint tooling, or process scaffolding.
- Keep docs and comments brief, current, and domain-focused, with no duplicate prose or project-history ledgers. Keep scratch files and plans outside the repository.
- Preserve user work, public contracts, numerical behavior, observable deterministic ordering, and local assets; repair in place rather than overwriting unless fixing a fatal logic fault. Keep local dependencies and research checkouts on disk and out of commits; restore missing build dependencies with `scripts/restore_local_dependencies.sh`.
- Return complete diffs and verification results for coordinator review; commit, push, or publish only when authorized. Publish benchmark scorecards only via an explicit `--write-report` invocation.
