"""Fast regression tests for repository policy; no Cargo processes required."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_workspace as verifier


class WorkspacePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(verifier, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.write("README.md", "# Quantitative workspace\n")
        self.write("CHANGELOG.md", "# Changelog\n")
        self.write("docs/API_FAILURE_CONTRACTS.md", "| Boundary | API |\n\n## Integration rule\n")
        for crate in ("ccb", "ql-benches", "ql-terminal"):
            self.write(f"crates/{crate}/Cargo.toml", "[lib]\ntest = false\n")
            self.write(f"crates/{crate}/src/lib.rs", "")
            self.write(f"crates/{crate}/tests/{crate.removeprefix('ql-')}_suite.rs", "")
        self.write(
            "crates/ql-benches/src/lib.rs",
            'pub const SUITE_COUNT: usize = 2;\n'
            'pub const SUITE_NAMES: [&str; SUITE_COUNT] = ["01_calendar", "02_rates"];\n',
        )
        self.write("crates/ql-terminal/src/lib.rs", "mod tabs;\n")
        self.write(
            "crates/ql-terminal/src/tabs.rs",
            "pub enum TabId { Market, Rates, Credit }\n"
            "impl TabId {\n"
            "pub const TAB_COUNT: usize = 3;\n"
            "pub const ALL: [Self; Self::TAB_COUNT] = [Self::Market, Self::Rates, Self::Credit];\n"
            "}\n",
        )

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def replace(self, relative: str, old: str, new: str) -> None:
        path = self.root / relative
        self.write(relative, path.read_text(encoding="utf-8").replace(old, new))

    def test_positive_dynamic_registries(self) -> None:
        verifier.require_architectural_invariants()

    def test_nonpositive_and_missing_counts(self) -> None:
        for relative, count in (
            ("crates/ql-benches/src/lib.rs", "SUITE_COUNT: usize = 2"),
            ("crates/ql-terminal/src/tabs.rs", "TAB_COUNT: usize = 3"),
        ):
            original = (self.root / relative).read_text()
            for replacement in (count[:-1] + "0", count.replace("COUNT", "TOTAL")):
                with self.subTest(count=count, replacement=replacement):
                    self.write(relative, original.replace(count, replacement))
                    with self.assertRaisesRegex(SystemExit, "must be positive"):
                        verifier.require_architectural_invariants()
            self.write(relative, original)

    def test_suite_ids_must_be_contiguous_and_ordered(self) -> None:
        relative = "crates/ql-benches/src/lib.rs"
        original = (self.root / relative).read_text()
        for names in ('"01_calendar"', '"01_calendar", "03_rates"', '"02_rates", "01_calendar"', '"01_calendar", "01_rates"'):
            with self.subTest(names=names):
                self.write(relative, original.replace('"01_calendar", "02_rates"', names))
                with self.assertRaisesRegex(SystemExit, "suite IDs must be contiguous"):
                    verifier.require_architectural_invariants()

    def test_tab_registry_requires_matching_distinct_entries(self) -> None:
        relative = "crates/ql-terminal/src/tabs.rs"
        original = (self.root / relative).read_text()
        for entries in ("Self::Market", "Self::Market, Self::Rates, Self::Rates"):
            with self.subTest(entries=entries):
                self.write(relative, original.replace("Self::Market, Self::Rates, Self::Credit", entries))
                with self.assertRaisesRegex(SystemExit, "distinct variants"):
                    verifier.require_architectural_invariants()

    def test_history_is_rejected_in_every_scope(self) -> None:
        for relative in (
            "README.md", "CHANGELOG.md", "docs/history.md",
            "knowledge_base/history.md", "crates/ccb/tests/data/fixture.json",
        ):
            for marker in (
                "Stage 42", "phase12", "phase0_fixture", "Round 7", "Milestone 4",
                "Phase\n42", "Round7_check", "Suite\n150",
                "Plan 6", "Pass 2", "PE-120", "suite23_workloads", "Suite 150",
                "KunitomoIkedaCurvedBarrierSuite150Spec", "Section 162",
                "chinese-convertible-bond-data-research",
                "ARCHITECTURAL_DEBT_REMEDIATION_PLAN", "ENGINEERING_ADVERSARIAL_REVIEW",
            ):
                with self.subTest(relative=relative, marker=marker):
                    self.write(relative, marker)
                    with self.assertRaisesRegex(SystemExit, "repository hygiene failure"):
                        verifier.require_repository_hygiene()
            self.write(relative, "")

    def test_history_is_rejected_in_paths(self) -> None:
        self.write("docs/PE-999.md", "")
        with self.assertRaisesRegex(SystemExit, "repository hygiene failure"):
            verifier.require_repository_hygiene()

    def test_financial_terms_and_registry_ids_are_preserved(self) -> None:
        self.write(
            "README.md",
            "IFRS 9 Stage 1/2/3 expected credit loss\n"
            "IFRS 9 Stage 1, Stage 2 and Stage 3\n"
            "Two-stage announcement Stage-1 and Stage-2 responses\n"
            "01_calendar; 150_domain_ad; 150 benchmark suites; 148 tabs\n",
        )
        verifier.require_repository_hygiene()

    def test_stage_exception_is_not_a_project_history_loophole(self) -> None:
        for text in ("Stage 1", "Stage 2", "Stage 3", "IFRS 9 Stage 4", "IFRS 9 Phase 1"):
            with self.subTest(text=text):
                self.write("README.md", text)
                with self.assertRaisesRegex(SystemExit, "repository hygiene failure"):
                    verifier.require_repository_hygiene()

    def test_forbidden_source_constructs(self) -> None:
        for source, message in (
            ("use std::collections::HashMap;", "forbidden token"),
            ("#[derive(\nDebug, Hash\n)] struct Key;", "forbidden Hash derive"),
            ("impl<T> Hash for Key<T> {}", "forbidden Hash impl"),
            ('include!("hidden.rs");', "forbidden token"),
            ('#[path = "hidden.rs"] mod hidden;', "forbidden token"),
            ("#[test] fn misplaced() {}", "forbidden under crate src"),
        ):
            with self.subTest(source=source):
                self.write("crates/ccb/src/lib.rs", source)
                with self.assertRaisesRegex(SystemExit, message):
                    verifier.require_architectural_invariants()

    def test_only_one_integration_root(self) -> None:
        self.write("crates/ccb/tests/extra.rs", "")
        with self.assertRaisesRegex(SystemExit, "exactly one integration-test root"):
            verifier.require_architectural_invariants()

    def test_lib_and_binary_unit_harnesses_are_disabled(self) -> None:
        self.write("crates/ccb/Cargo.toml", "[lib]\ntest = true\n")
        with self.assertRaisesRegex(SystemExit, "must set test = false"):
            verifier.require_architectural_invariants()
        self.write("crates/ccb/Cargo.toml", "[lib]\ntest = false\n")
        self.write("crates/ccb/src/main.rs", "fn main() {}")
        with self.assertRaisesRegex(SystemExit, "must set test = false"):
            verifier.require_architectural_invariants()

    def test_source_layout_is_flat(self) -> None:
        self.write("crates/ccb/src/nested/hidden.rs", "")
        with self.assertRaisesRegex(SystemExit, "nested source directory"):
            verifier.require_architectural_invariants()

    def test_explicit_binary_harness_is_disabled(self) -> None:
        self.write(
            "crates/ccb/Cargo.toml",
            '[lib]\ntest = false\n[[bin]]\nname = "driver"\npath = "src/driver.rs"\n',
        )
        with self.assertRaisesRegex(SystemExit, "must set test = false"):
            verifier.require_architectural_invariants()

    def test_orphan_modules_are_rejected(self) -> None:
        self.write("crates/ccb/src/orphan.rs", "")
        with self.assertRaisesRegex(SystemExit, "orphan source file"):
            verifier.require_architectural_invariants()

    def test_api_contract_rows_precede_integration_rule(self) -> None:
        self.write("docs/API_FAILURE_CONTRACTS.md", "## Integration rule\n| Late | Row |\n")
        with self.assertRaisesRegex(SystemExit, "table row follows Integration rule"):
            verifier.require_architectural_invariants()


if __name__ == "__main__":
    unittest.main()
