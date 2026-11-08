# Workspace rules

The main session plans and reviews. One `gpt-6-astra:max` execution worker,
launched by the parent with `codex exec --yolo`, performs repository commands,
investigation, edits and verification. The worker does not delegate or launch
nested workers.

Preserve user work, public contracts, numerical behavior and local assets.
Prefer small domain-named changes and durable mathematical explanations over
project-history narration. Choose collections and code/test organization for
the problem; preserve observable deterministic ordering. Keep detailed plans,
audit logs and scratch evidence outside the repository in `CLEANUP_RUN_DIR`.

Verify with `python3 -B scripts/verify_workspace.py --full`, review the complete
diff, and commit only when authorized. After committing, repeat verification
with `--clean`. Checks must not regenerate reports; publish benchmark changes
explicitly with `python3 -B scripts/sync_benchmarks.py --execute`.

Local dependencies and research libraries stay on disk and out of commits.
Restore build dependencies with `scripts/restore_local_dependencies.sh`;
never discard modifications or overwrite local research to repair setup.
