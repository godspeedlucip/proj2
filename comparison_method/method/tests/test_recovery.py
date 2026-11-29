import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from rstar_comparison.train import load_checkpoint, reject_duplicate_inputs, restore_best


class CheckpointRecoveryTests(unittest.TestCase):
    def test_regenerates_best_if_write_was_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            best = Path(directory) / "best.pt"
            state = {
                "version": 1, "params": {"method": "stam"}, "cohort": {},
                "intensity": {}, "step": 23, "sam_sha256": None,
                "model": {"weights": torch.arange(3)}, "optimizer": {},
                "validation_mae": 1.0, "best_validation_mae": 1.0, "best_step": 23,
            }
            self.assertEqual(restore_best(state, best), (23, 1.0))
            loaded = load_checkpoint(best)
            self.assertEqual(loaded["step"], 23)
            self.assertNotIn("optimizer", loaded)
            torch.testing.assert_close(loaded["model"]["weights"], torch.arange(3))

    def test_prepared_volume_alias_cannot_cross_splits(self):
        metadata = {"source_hashes": {}, "phase_labels": [1, 2]}
        rows = [
            {"case_id": "ref", "animal_id": "a", "sha256": "same", "metadata": metadata},
            {"case_id": "alias", "animal_id": "b", "sha256": "same", "metadata": metadata},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate prepared volume"):
            reject_duplicate_inputs(rows, {"train": ["a"], "val": [], "test": ["b"]})

    def test_evaluate_refuses_existing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "summary.json"
            report.write_text("previous report", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-B", "-m", "rstar_comparison", "evaluate",
                 "--manifest", "invalid", "--predictions", "invalid", "--split", "invalid", "--out", directory],
                capture_output=True, text=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("output already exists", completed.stderr)
            self.assertEqual(report.read_text(encoding="utf-8"), "previous report")


if __name__ == "__main__":
    unittest.main()

