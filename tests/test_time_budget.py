"""Exercise the actual foreground supervisor's exit and timeout paths."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.run_with_time_budget import supervise
from run_non_iid_study import study_jobs


class TimeBudgetTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows process-tree fallback')
    def test_timeout_stops_grandchild_worker(self):
        import ctypes
        from ctypes import wintypes
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / 'grandchild.pid'
            code = ("import subprocess,sys,time,pathlib; "
                    "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
                    f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(120)")
            self.assertEqual(supervise([sys.executable, '-c', code], .002, directory), 124)
            pid = int(pid_file.read_text())
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenProcess(0x100000, False, pid)
            if handle:
                try:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 1000), 0)
                finally:
                    kernel.CloseHandle(handle)

    def test_pilot_preserves_full_data_and_both_distributions(self):
        _, jobs = study_jobs("configs/non_iid_12h_study.json")
        self.assertEqual(len(jobs), 2)
        self.assertEqual({j["config"]["dirichlet_alpha"] for j in jobs}, {0.1, 1.0})
        for job in jobs:
            cfg = job["config"]
            self.assertEqual(cfg["num_clients"], 8)
            self.assertEqual(cfg["num_rounds"], 10)
            self.assertEqual(cfg["train_samples"], 50000)
            self.assertEqual(cfg["proof_threshold"], 1.0)
            self.assertEqual(cfg["evaluation_interval"], 1)
            self.assertEqual(cfg["report_interval"], 1)

    def test_success_and_failure_are_not_reported_as_timeouts(self):
        for code in (0, 3):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(supervise([sys.executable, "-c", f"raise SystemExit({code})"], 0.01, directory), code)
                status = json.loads((Path(directory) / "budget_status.json").read_text())
                self.assertEqual(status["state"], "completed" if code == 0 else "failed")

    def test_timeout_stops_worker_and_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            checkpoint.write_text('{"completed_rounds": 2}')
            code = supervise([sys.executable, "-c", "import time; time.sleep(120)"], 0.001, directory)
            self.assertEqual(code, 124)
            status = json.loads((Path(directory) / "budget_status.json").read_text())
            self.assertEqual(status["state"], "budget_exhausted")
            self.assertEqual(json.loads(checkpoint.read_text())["completed_rounds"], 2)
            self.assertLess(status["elapsed_seconds"], 30)


if __name__ == "__main__":
    unittest.main()
