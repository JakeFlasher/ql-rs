"""Local-only restore tests: never operate on the user's dependency checkouts."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import local_dependencies as deps


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        (self.root / "scripts").mkdir(parents=True)
        self.upstream = Path(tmp.name) / "upstream"
        self.upstream.mkdir()
        self.git(self.upstream, "init", "--quiet")
        (self.upstream / "Cargo.toml").write_text("# dependency fixture\n")
        (self.upstream / ".gitignore").write_text("local.txt\n")
        self.commit("first")
        self.first = deps.git(self.upstream, "rev-parse", "HEAD")
        (self.upstream / "version").write_text("second")
        self.commit("second")
        self.second = deps.git(self.upstream, "rev-parse", "HEAD")
        self.pin(self.first)
        self.path = self.root / "repos/demo"

    def git(self, path, *args):
        return subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args], check=True, capture_output=True)

    def commit(self, message):
        self.git(self.upstream, "add", ".")
        self.git(self.upstream, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--quiet", "-m", message)

    def pin(self, revision):
        (self.root / "scripts/local_dependencies.toml").write_text(f'[demo]\nurl="{self.upstream}"\nrevision="{revision}"\n')

    def checkout_state(self, path):
        """Observe content and index bytes without refreshing Git's stat cache."""
        gitdir = Path(deps.git(path, "rev-parse", "--absolute-git-dir"))
        return {
            "head": deps.git(path, "rev-parse", "HEAD"),
            "head_file": (gitdir / "HEAD").read_bytes(),
            "gitfile": (path / ".git").read_bytes() if (path / ".git").is_file() else None,
            "semantic_index": self.git(path, "ls-files", "--stage", "-z").stdout,
            "index_bytes": (gitdir / "index").read_bytes(),
            "status": self.git(path, "status", "--porcelain", "--untracked-files=all", "--ignored").stdout,
            "files": {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*")
                      if p.is_file() and p.relative_to(path).parts[0] != ".git"},
        }

    def late_unsafe_workspace(self, name):
        root = self.root.parent / name
        (root / "scripts").mkdir(parents=True)
        (root / "repos").mkdir()
        (root / "scripts/local_dependencies.toml").write_text("".join(
            f'[{dependency}]\nurl="{self.upstream}"\nrevision="{self.first}"\n'
            for dependency in ("early", "absent", "unsafe")))
        early = root / "repos/early"
        self.git(root, "clone", "--quiet", str(self.upstream), str(early))
        return root, early, root / "repos/unsafe"

    def assert_refused_without_changes(self, root, checkouts, *, no_git=False):
        before = [self.checkout_state(path) for path in checkouts]
        for action in (deps.restore, deps.verify):
            with patch.object(deps, "git", wraps=deps.git) as repository_git, \
                    patch.object(deps.subprocess, "run", wraps=subprocess.run) as run:
                with self.assertRaisesRegex(ValueError, "refusing"):
                    action(root)
                repository_git.assert_not_called()
                if no_git:
                    run.assert_not_called()
                else:
                    # Only explicit, read-only config parsing may precede refusal.
                    for call in run.call_args_list:
                        self.assertEqual(call.args[0][:3], ["git", "--no-optional-locks", "config"])
                        self.assertEqual(call.kwargs["cwd"], deps.ROOT)
            self.assertEqual([self.checkout_state(path) for path in checkouts], before)
            self.assertFalse((root / "repos/absent").exists())

    def test_absent_empty_and_idempotent(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                if empty:
                    # A second independent workspace, not removal of a checkout.
                    self.root = self.root.parent / "empty"
                    (self.root / "scripts").mkdir(parents=True)
                    self.pin(self.first)
                    self.path = self.root / "repos/demo"
                    self.path.mkdir(parents=True)
                deps.restore(self.root)
                before = (self.path / "Cargo.toml").read_bytes()
                deps.restore(self.root)
                deps.verify(self.root)
                self.assertEqual(deps.git(self.path, "rev-parse", "HEAD"), self.first)
                self.assertEqual((self.path / "Cargo.toml").read_bytes(), before)

    def test_clean_incorrect_revision_is_restored(self):
        deps.restore(self.root)
        self.pin(self.second)
        with self.assertRaisesRegex(ValueError, "expected"):
            deps.verify(self.root)
        deps.restore(self.root)
        self.assertEqual(deps.git(self.path, "rev-parse", "HEAD"), self.second)

    def test_noncheckout_is_untouched(self):
        self.path.mkdir(parents=True)
        user = self.path / "important"
        user.write_bytes(b"preserve")
        with self.assertRaisesRegex(ValueError, "refusing"):
            deps.restore(self.root)
        self.assertEqual(user.read_bytes(), b"preserve")
        self.assertFalse((self.path / ".git").exists())

    def test_dirty_tracked_and_untracked_are_refused(self):
        deps.restore(self.root)
        for name in ("Cargo.toml", "version"):
            with self.subTest(name=name):
                path = self.path / name
                old = path.read_bytes() if path.exists() else None
                path.write_bytes(b"user data")
                self.pin(self.second)
                with self.assertRaisesRegex(ValueError, "modifications"):
                    deps.restore(self.root)
                with self.assertRaisesRegex(ValueError, "modifications"):
                    deps.verify(self.root)
                self.assertEqual(path.read_bytes(), b"user data")
                self.assertEqual(deps.git(self.path, "rev-parse", "HEAD"), self.first)
                if old is None:
                    path.unlink()
                else:
                    path.write_bytes(old)

    def test_ignored_collision_is_not_overwritten(self):
        deps.restore(self.root)
        (self.upstream / "local.txt").write_text("upstream")
        self.git(self.upstream, "add", "--force", "local.txt")
        self.commit("tracked collision")
        pin = deps.git(self.upstream, "rev-parse", "HEAD")
        (self.path / "local.txt").write_text("local data")
        self.pin(pin)
        with self.assertRaises(subprocess.CalledProcessError):
            deps.restore(self.root)
        self.assertEqual((self.path / "local.txt").read_text(), "local data")
        self.assertEqual(deps.git(self.path, "rev-parse", "HEAD"), self.first)

    def test_file_and_symlink_destinations_are_refused(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("local data")
        with self.assertRaises(ValueError):
            deps.restore(self.root)
        self.assertEqual(self.path.read_text(), "local data")
        self.path.unlink()
        self.path.symlink_to(self.upstream, target_is_directory=True)
        with self.assertRaises(ValueError):
            deps.restore(self.root)
        self.assertEqual(deps.git(self.upstream, "rev-parse", "HEAD"), self.second)

    def test_bad_pin_and_missing_manifest_are_errors(self):
        self.pin("not-a-revision")
        with self.assertRaises(ValueError):
            deps.restore(self.root)
        self.assertFalse(self.path.exists())
        self.pin(self.first)
        deps.restore(self.root)
        (self.path / "Cargo.toml").unlink()
        with self.assertRaises(ValueError):
            deps.verify(self.root)

    def test_preflight_protects_all_checkouts(self):
        (self.root / "scripts/local_dependencies.toml").write_text(
            f'[demo]\nurl="{self.upstream}"\nrevision="{self.first}"\n'
            f'[other]\nurl="{self.upstream}"\nrevision="{self.first}"\n')
        other = self.root / "repos/other"
        other.mkdir(parents=True)
        (other / "user").write_text("local")
        with self.assertRaises(ValueError):
            deps.restore(self.root)
        self.assertFalse(self.path.exists())

    def test_symlinked_container_preflight_preserves_all_destinations(self):
        for dangling in (False, True):
            with self.subTest(dangling=dangling):
                root, early, _ = self.late_unsafe_workspace(f"container-{dangling}")
                external = root.parent / f"external-{dangling}"
                (root / "repos").rename(external)
                target = root.parent / "missing-container" if dangling else external
                (root / "repos").symlink_to(target, target_is_directory=True)
                self.assert_refused_without_changes(root, [self.upstream, external / early.name], no_git=True)
                self.assertFalse((external / "absent").exists())
                self.assertFalse((external / "unsafe").exists())
                self.assertTrue((root / "repos").is_symlink())
                self.assertEqual((root / "repos").readlink(), target)
                if dangling:
                    self.assertFalse(target.exists())

    def test_late_symlinked_git_entry_is_refused_before_git(self):
        for dangling in (False, True):
            with self.subTest(dangling=dangling):
                root, early, unsafe = self.late_unsafe_workspace(f"git-link-{dangling}")
                shutil.copytree(self.upstream, unsafe, ignore=shutil.ignore_patterns(".git"))
                target = self.upstream / ("missing-metadata" if dangling else ".git")
                (unsafe / ".git").symlink_to(target, target_is_directory=True)
                contents = {p.name: p.read_bytes() for p in unsafe.iterdir() if p.name != ".git"}
                self.assert_refused_without_changes(root, [self.upstream, early], no_git=True)
                self.assertEqual({p.name: p.read_bytes() for p in unsafe.iterdir() if p.name != ".git"}, contents)
                self.assertTrue((unsafe / ".git").is_symlink())
                self.assertEqual((unsafe / ".git").readlink(), target)

    def test_late_gitfile_aliases_preserve_backing_checkouts(self):
        for layout in ("ordinary", "declared-owner", "linked"):
            with self.subTest(layout=layout):
                root, early, unsafe = self.late_unsafe_workspace(f"gitfile-alias-{layout}")
                backing = self.upstream
                if layout == "linked":
                    backing = root.parent / "backing-linked"
                    self.git(self.upstream, "worktree", "add", "--detach", str(backing), self.second)
                elif layout == "declared-owner":
                    backing = root.parent / "backing-declared"
                    self.git(root, "clone", "--quiet", str(self.upstream), str(backing))
                    self.git(backing, "config", "core.worktree", str(backing))
                gitdir = Path(deps.git(backing, "rev-parse", "--absolute-git-dir"))
                shutil.copytree(backing, unsafe, ignore=shutil.ignore_patterns(".git"))
                gitfile = f"gitdir: {gitdir}\n"
                (unsafe / ".git").write_text(gitfile)
                self.assert_refused_without_changes(root, [self.upstream, backing, early, unsafe])
                self.assertEqual((unsafe / ".git").read_text(), gitfile)

    def assert_gitfile_restore(self, root, path):
        upstream = self.checkout_state(self.upstream)
        self.assertTrue((path / ".git").is_file())
        self.assertFalse((path / ".git").is_symlink())
        deps.restore(root)
        self.assertEqual(deps.git(path, "rev-parse", "HEAD"), self.first)
        restored = self.checkout_state(path)
        deps.restore(root)
        deps.verify(root)
        self.assertEqual(self.checkout_state(path), restored)
        self.assertEqual(self.checkout_state(self.upstream), upstream)
        # Association checks do not replace the existing dirty-checkout guard.
        (path / "Cargo.toml").write_text("local edit\n")
        dirty = self.checkout_state(path)
        for action in (deps.restore, deps.verify):
            with self.assertRaisesRegex(ValueError, "modifications"):
                action(root)
            self.assertEqual(self.checkout_state(path), dirty)
            self.assertEqual(self.checkout_state(self.upstream), upstream)

    def test_old_submodule_gitfile_is_supported(self):
        self.git(self.root, "init", "--quiet")
        self.git(self.root, "-c", "protocol.file.allow=always", "submodule", "add", "--quiet", str(self.upstream), "repos/demo")
        # Restoration must not depend on the retired parent .gitmodules file.
        (self.root / ".gitmodules").unlink()
        self.assert_gitfile_restore(self.root, self.path)

    def test_linked_worktree_gitfiles_are_supported(self):
        for relative in (False, True):
            with self.subTest(relative=relative):
                root = self.root.parent / f"linked workspace {relative}"
                (root / "scripts").mkdir(parents=True)
                (root / "scripts/local_dependencies.toml").write_bytes((self.root / "scripts/local_dependencies.toml").read_bytes())
                path = root / "repos/demo"
                self.git(self.upstream, "worktree", "add", "--detach", str(path), self.second)
                if relative:
                    gitdir = Path(deps.git(path, "rev-parse", "--absolute-git-dir"))
                    # Exercise relative links without requiring a new Git CLI flag.
                    (path / ".git").write_text(f"gitdir: {os.path.relpath(gitdir, path)}\n")
                    (gitdir / "gitdir").write_text(os.path.relpath(path / ".git", gitdir) + "\n")
                self.assert_gitfile_restore(root, path)

    def test_unassociated_separate_gitdir_is_refused_until_associated(self):
        metadata = self.root.parent / "separate metadata"
        self.path.parent.mkdir()
        self.git(self.root, "clone", "--quiet", "--separate-git-dir", str(metadata), str(self.upstream), str(self.path))
        self.assert_refused_without_changes(self.root, [self.upstream, self.path])
        # Only this scratch fixture is configured; restoration never repairs ownership.
        self.git(self.path, "config", "core.worktree", str(self.path))
        self.assert_gitfile_restore(self.root, self.path)
