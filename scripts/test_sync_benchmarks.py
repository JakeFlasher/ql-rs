"""Report shape, read-only modes, regeneration dispatch and footer preservation."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import sync_benchmarks as sync

DOCUMENT = (sync.ROOT / sync.REPORT).read_text()


class ReportTests(unittest.TestCase):
    def test_valid_and_footer(self):
        sync.validate_summary(DOCUMENT)
        sync.validate_summary(DOCUMENT + "\n## Notes\nPreserve this footer.\n")

    def test_empty_malformed_missing_summary(self):
        for document in ("", "# Empty", DOCUMENT[:DOCUMENT.index("Summary:")], DOCUMENT.replace("|---|", "bad", 1)):
            with self.subTest(document=document[:80]), self.assertRaises(ValueError):
                sync.validate_summary(document)

    def test_invalid_numbers(self):
        row = next(line for line in DOCUMENT.splitlines() if line.startswith("| 01_"))
        for index, value in [(3,"nan (IQR 1.0)"),(3,"0.0 (IQR 1.0)"),(4,"1.0 (IQR -1.0)"),(4,"inf (IQR 0.0)"),(5,"nanx"),(5,"-1x"),(6,"nan"),(6,"-1")]:
            parts = row.split("|")
            parts[index] = value
            with self.subTest(index=index,value=value), self.assertRaises(ValueError):
                sync.validate_summary(DOCUMENT.replace(row,"|".join(parts)))

    def test_corrupt_summary(self):
        with self.assertRaises(ValueError):
            sync.validate_summary(DOCUMENT.replace("Summary: 150", "Summary: 149"))

    def test_modes_preserve_document_and_unset_write_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root / sync.REPORT
            path.parent.mkdir(parents=True)
            path.write_text(DOCUMENT+"\nFooter unchanged.\n")
            before=path.read_bytes()
            with patch.object(sync,"ROOT",root), patch.object(sync.subprocess,"run") as run, patch.dict(sync.os.environ,{"QL_WRITE_BENCH_REPORT":"1"}):
                for args in ([],["--check"],["--execute","--scale","1"]):
                    run.reset_mock()
                    self.assertEqual(sync.main(args),0)
                    commands=[c.args[0] for c in run.call_args_list]
                    self.assertEqual(len(commands),2 if "--execute" in args else 1)
                    self.assertIn("--check-report",commands[-1])
                    self.assertNotIn("QL_WRITE_BENCH_REPORT",run.call_args.kwargs["env"])
                    self.assertEqual(path.read_bytes(),before)
                run.side_effect=subprocess.CalledProcessError(1,"native registry validation")
                with self.assertRaises(subprocess.CalledProcessError):
                    sync.main(["--check"])
            path.unlink()
            with patch.object(sync,"ROOT",root), self.assertRaises(SystemExit):
                sync.main(["--check"])

    def test_invalid_cli(self):
        for args in (["--scale","0"],["--scale","bad"],["--execute","--check"],["--unknown"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                sync.main(args)
