"""Restoration cases using temporary local repositories, never developer checkouts."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import local_dependencies as deps


class RestoreTests(unittest.TestCase):
    def setUp(self):
        # A caller running these tests from a hook must never become a fixture.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.enterContext(patch.dict(os.environ, env, clear=True))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "workspace with spaces"
        (self.root / "scripts").mkdir(parents=True)
        self.upstream = Path(temporary.name) / "upstream"
        self.upstream.mkdir()
        self.git(self.upstream, "init", "--quiet")
        (self.upstream / "Cargo.toml").write_text("# fixture\n")
        self.commit()
        self.first = self.git(self.upstream, "rev-parse", "HEAD")
        (self.upstream / "later.txt").write_text("later revision")
        self.commit()
        self.pin(self.first)
        self.path = self.root / "repos/demo"

    def git(self, path, *args):
        return subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self):
        self.git(self.upstream, "add", ".")
        self.git(
            self.upstream, "-c", "user.name=Fixture", "-c",
            "user.email=fixture@example.invalid", "commit", "--quiet", "-m", "fixture",
        )

    def pin(self, revision, url=None):
        (self.root / "scripts/local_dependencies.toml").write_text(
            f'[demo]\nurl={json.dumps(str(url or self.upstream))}\n'
            f'revision={json.dumps(revision)}\n'
        )

    def test_shell_help_and_invalid_arguments_do_not_start_a_restore(self):
        scripts = self.root / "scripts"
        for name in ("local_dependencies.py", "restore_local_dependencies.sh"):
            (scripts / name).write_bytes(Path(deps.__file__).with_name(name).read_bytes())
        for flag, status in [("--help", 0), ("--unknown", 2)]:
            with self.subTest(flag=flag):
                result = subprocess.run(
                    ["bash", scripts / "restore_local_dependencies.sh", flag],
                    cwd=self.root.parent, capture_output=True, text=True,
                )
                self.assertFalse((self.root / "repos").exists())
                self.assertEqual(result.returncode, status)
                self.assertIn("usage:", result.stdout + result.stderr)

    def test_missing_clone_uses_pinned_commit(self):
        deps.restore(self.root)
        self.assertEqual(self.git(self.path, "rev-parse", "HEAD"), self.first)
        self.assertTrue((self.path / "Cargo.toml").is_file())
        self.assertFalse((self.path / "later.txt").exists())
        (self.path / "Cargo.toml").write_text("developer edit")
        with patch.object(deps.subprocess, "run") as run:
            deps.restore(self.root)
            run.assert_not_called()
        self.assertEqual((self.path / "Cargo.toml").read_text(), "developer edit")

    def test_git_hook_environment_does_not_redirect_the_checkout(self):
        head = self.git(self.upstream, "rev-parse", "HEAD")
        outer_git = self.upstream / ".git"
        index = outer_git / "index"
        contents = index.read_bytes()
        redirected = outer_git / "other-index"
        with patch.dict(os.environ, {
            "GIT_DIR": str(outer_git),
            "GIT_INDEX_FILE": str(redirected),
        }):
            deps.restore(self.root)
        self.assertEqual(self.git(self.upstream, "rev-parse", "HEAD"), head)
        self.assertEqual(index.read_bytes(), contents)
        self.assertFalse(redirected.exists())
        self.assertTrue((self.upstream / "later.txt").exists())
        self.assertEqual(self.git(self.path, "rev-parse", "HEAD"), self.first)
        self.assertTrue((self.path / ".git/index").is_file())
        self.assertTrue((self.path / "Cargo.toml").is_file())
        self.assertFalse((self.path / "later.txt").exists())

    def test_existing_directories_are_left_alone(self):
        self.path.mkdir(parents=True)
        with patch.object(deps.subprocess, "run") as run:
            deps.restore(self.root)
            (self.path / "notes.txt").write_text("developer notes")
            (self.path / ".git").write_text("unassociated metadata")
            deps.restore(self.root)
            run.assert_not_called()
        self.assertEqual((self.path / "notes.txt").read_text(), "developer notes")
        self.assertEqual((self.path / ".git").read_text(), "unassociated metadata")

    def test_files_and_symlinks_are_refused(self):
        self.path.parent.mkdir()
        for path in (self.path, self.path.parent):
            if path.is_dir():
                path.rmdir()
            for kind in ("file", "symlink"):
                with self.subTest(path=path, kind=kind):
                    if kind == "file":
                        path.write_text("developer file")
                    else:
                        path.symlink_to(self.upstream, target_is_directory=True)
                    with patch.object(deps.subprocess, "run") as run:
                        with self.assertRaisesRegex(ValueError, "refusing"):
                            deps.restore(self.root)
                        run.assert_not_called()
                    if kind == "file":
                        self.assertEqual(path.read_text(), "developer file")
                    else:
                        self.assertEqual(path.readlink(), self.upstream)
                    path.unlink()

    def test_clone_and_checkout_failures_propagate(self):
        for revision, url in [
            (self.first, self.root / "missing upstream"),
            ("missing-revision", self.upstream),
        ]:
            with self.subTest(revision=revision):
                self.pin(revision, url)
                with self.assertRaises(subprocess.CalledProcessError):
                    deps.restore(self.root)
                self.assertFalse(self.path.exists())

        self.pin(self.first)
        deps.restore(self.root)
        self.assertEqual(self.git(self.path, "rev-parse", "HEAD"), self.first)

    def test_bad_pins_fail_before_creating_a_checkout(self):
        for revision in ["--", "--quiet", "", "  ", 42, False]:
            with self.subTest(revision=revision):
                self.pin(revision)
                with patch.object(deps.subprocess, "run") as run:
                    with self.assertRaisesRegex(ValueError, "revision"):
                        deps.restore(self.root)
                    run.assert_not_called()
                self.assertFalse(self.path.exists())

    def test_non_table_and_empty_url_are_diagnosed(self):
        for pin in ['demo = 5', '[demo]\nurl=""\nrevision="HEAD"']:
            with self.subTest(pin=pin):
                (self.root / "scripts/local_dependencies.toml").write_text(pin)
                with self.assertRaisesRegex(ValueError, "demo"):
                    deps.restore(self.root)
                self.assertFalse(self.path.exists())

    def test_destination_created_during_checkout_is_preserved_and_validated(self):
        run = subprocess.run

        def concurrent_checkout(args, **kwargs):
            result = run(args, **kwargs)
            if "checkout" in args:
                self.path.write_text("developer file")
            return result

        with patch.object(deps.subprocess, "run", side_effect=concurrent_checkout):
            with self.assertRaisesRegex(ValueError, "refusing"):
                deps.restore(self.root)
        self.assertEqual(self.path.read_text(), "developer file")
