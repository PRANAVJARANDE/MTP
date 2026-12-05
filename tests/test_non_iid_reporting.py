"""Regression coverage for removed or changed bundled runtime links."""

import os
from pathlib import Path
import tempfile
import unittest

from src.experiments.non_iid_reporting import ensure_runtime_link


@unittest.skipUnless(os.name == "nt", "report runtime uses a Windows junction")
class RuntimeLinkTests(unittest.TestCase):
    def test_removed_runtime_target_is_replaced_without_deleting_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, workspace = root / "old", root / "new", root / "report"
            old.mkdir()
            new.mkdir()
            (new / "keep.txt").write_text("current packages")
            ensure_runtime_link(workspace, old)
            old.rmdir()
            junction = workspace / "node_modules"
            self.assertFalse(junction.exists())
            self.assertTrue(os.path.lexists(junction))
            ensure_runtime_link(workspace, new)
            self.assertEqual(junction.resolve(), new.resolve())
            self.assertEqual((junction / "keep.txt").read_text(), "current packages")
            ensure_runtime_link(workspace, new)
            os.rmdir(junction)
            self.assertEqual((new / "keep.txt").read_text(), "current packages")

    def test_real_directory_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packages = root / "report" / "node_modules"
            packages.mkdir(parents=True)
            (packages / "keep.txt").write_text("unrelated contents")
            target = root / "new"
            target.mkdir()
            with self.assertRaisesRegex(RuntimeError, "refusing to replace directory"):
                ensure_runtime_link(root / "report", target)
            self.assertEqual((packages / "keep.txt").read_text(), "unrelated contents")


if __name__ == "__main__":
    unittest.main()
