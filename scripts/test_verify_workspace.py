"""Verifier dispatch and preservation contracts; numerical registries live in Rust."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

import verify_workspace as verifier


class VerifierTests(unittest.TestCase):
    def dispatch(self, args, deny=True):
        with patch.object(verifier, "verify_local_dependencies") as inputs, patch.object(verifier, "require_no_duplicate_dependencies") as duplicates, patch.object(verifier, "require_clean") as clean, patch.object(verifier, "run") as run, patch.object(verifier.shutil, "which", return_value="cargo-deny" if deny else None):
            self.assertEqual(verifier.main(args), 0)
            inputs.assert_called_once_with(verifier.ROOT)
            duplicates.assert_called_once()
            return [c.args[0] for c in run.call_args_list], clean.call_count

    def test_default_runs_substantive_read_only_gates(self):
        commands, clean = self.dispatch([])
        self.assertEqual(clean, 0)
        self.assertIn(["cargo", "fmt", "--all", "--", "--check"], commands)
        self.assertIn(["cargo", "test", "--workspace", "--locked", "--quiet"], commands)
        self.assertIn(["cargo", "clippy", "--workspace", "--all-targets", "--all-features", "--locked", "--", "-D", "warnings"], commands)
        self.assertTrue(any("RUSTDOCFLAGS=-D warnings" in c for c in commands))
        self.assertTrue(any("unittest" in c for c in commands))
        self.assertTrue(any("scripts/sync_benchmarks.py" in c and "--check" in c for c in commands))
        self.assertTrue(any("deny" in c for c in commands))
        self.assertFalse(any("--execute" in c or "--write-report" in c for c in commands))

    def test_full_and_clean_are_compatible_and_execute_work(self):
        commands, clean = self.dispatch(["--full", "--clean"])
        self.assertEqual(clean, 1)
        self.assertIn(["cargo", "test", "--workspace", "--release", "--locked", "--no-fail-fast"], commands)
        self.assertIn(["cargo", "run", "-p", "ql-benches", "--release", "--locked", "--", "--scale", "1"], commands)
        self.assertTrue(any("ql-terminal" in c for c in commands))
        self.assertFalse(any("--execute" in c or "--write-report" in c for c in commands))

    def test_full_requires_deny_default_reports_optional(self):
        self.dispatch([], deny=False)
        with patch.object(verifier, "verify_local_dependencies"), patch.object(verifier.shutil, "which", return_value=None), patch.object(verifier, "run") as run:
            with self.assertRaisesRegex(SystemExit, "requires cargo-deny"):
                verifier.main(["--full"])
            run.assert_not_called()

    def test_clean_asserts_without_modification(self):
        for status in (" M README.md\n", "?? local.txt\n", "D  papers/example.pdf\n"):
            with patch.object(verifier.subprocess, "run", return_value=Mock(stdout=status)) as run:
                with self.assertRaisesRegex(SystemExit, "not clean"):
                    verifier.require_clean()
                self.assertEqual(run.call_args.args[0], ["git", "--no-optional-locks", "status", "--short"])
        with patch.object(verifier.subprocess, "run", return_value=Mock(stdout="")):
            verifier.require_clean()

    def test_duplicate_graph_is_not_silently_ignored(self):
        with patch.object(verifier.subprocess, "run", return_value=Mock(stdout="duplicate dependency")):
            with self.assertRaisesRegex(SystemExit, "duplicate"):
                verifier.require_no_duplicate_dependencies()

    def test_run_removes_write_environment_and_propagates_failures(self):
        with patch.dict(verifier.os.environ, {"QL_WRITE_BENCH_REPORT":""}), patch.object(verifier.subprocess, "run") as run:
            verifier.run(["cargo", "test"])
            self.assertNotIn("QL_WRITE_BENCH_REPORT", run.call_args.kwargs["env"])
            self.assertTrue(run.call_args.kwargs["check"])
            run.side_effect = subprocess.CalledProcessError(1, "cargo")
            with self.assertRaises(subprocess.CalledProcessError):
                verifier.run(["cargo", "test"])

    def test_bad_arguments_and_inputs_fail(self):
        with self.assertRaises(SystemExit):
            verifier.main(["--unknown"])
        with patch.object(verifier, "verify_local_dependencies", side_effect=ValueError("wrong pin")):
            with self.assertRaisesRegex(SystemExit, "wrong pin"):
                verifier.main([])
