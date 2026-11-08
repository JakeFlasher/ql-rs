# Workspace rules

The main session plans and reviews. One `gpt-6-astra:max` execution worker,
launched by the parent with `codex exec --yolo`, performs repository commands,
investigation, edits and correctness tests. The worker does not delegate.

Preserve user work, public contracts, numerical behavior and local assets.
Prefer small domain-named changes and mathematical explanations. Preserve
observable deterministic ordering. Keep plans and scratch files outside the
repository in `CLEANUP_RUN_DIR`.

Run relevant mathematical and functional correctness tests. Return the complete
diff and results for parent review before committing. Commit only when authorized.
Publish benchmark results only with an explicit `--write-report` invocation.

Local dependencies and research libraries stay on disk and out of commits.
Use `scripts/restore_local_dependencies.sh` to clone missing build dependencies;
never overwrite existing work to repair setup.
