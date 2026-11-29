from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

from rstar4d.utils.io import sha256
from rstar_comparison.reconstruct import _check_distinct_partitions, checked_archive, export_case


class FakeCase:
    phase_labels = (2, 5)
    row = {"case_id": "c1", "animal_id": "animal", "sha256": "image_hash", "projections_sha256": "raw_hash"}
    metadata = {"intensity_domain": "mu"}
    geometry = {"shape_zyx": [2, 3, 4]}
    evaluation_shape_zyx = (2, 3, 4)

    def to_evaluation_grid(self, values):
        return torch.as_tensor(values)


class ProjectionWorkflowTests(unittest.TestCase):
    def test_export_preserves_case_phase_and_projection_hash(self):
        import h5py
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            record = export_case(output, FakeCase(), "volmovis", lambda label: torch.full((2,3,4), .01 * label))
            self.assertEqual(record["source_sha256"], "image_hash")
            self.assertEqual(record["projection_sha256"], "raw_hash")
            with h5py.File(output / record["path"], "r") as f:
                np.testing.assert_allclose(f["prediction"][:, 0, 0, 0], [.02, .05])
                self.assertEqual(json.loads(f.attrs["metadata_json"])["inference"]["method"], "volmovis")

    def test_planning_must_be_separate_acquisition(self):
        with tempfile.TemporaryDirectory() as root:
            small = Path(root) / "prior.npz"
            np.savez(small, reference_mu_zyx=np.zeros((2, 3, 4)))
            common = {"case_id": "c1", "animal_id": "animal", "path": small, "sha256": sha256(small)}
            with self.assertRaisesRegex(ValueError, "independent"):
                checked_archive({**common, "role": "planning", "acquisition_id": "c1"}, FakeCase(), "planning")
            with self.assertRaisesRegex(ValueError, "role"):
                checked_archive({**common, "role": "target", "acquisition_id": "p1"}, FakeCase(), "planning")
            self.assertEqual(checked_archive({**common, "role": "planning", "acquisition_id": "p1"}, FakeCase(), "planning"), small)


    def test_raw_view_alias_cannot_cross_partitions(self):
        rows = [
            {"animal_id": "a", "sha256": "paired1", "projections_sha256": "same"},
            {"animal_id": "b", "sha256": "paired2", "projections_sha256": "same"},
        ]
        with self.assertRaisesRegex(ValueError, "cross data partitions"):
            _check_distinct_partitions(rows, {"train": ["a"], "val": [], "test": ["b"]})

    def test_declared_prior_original_source_cannot_be_a_test_input(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "prior.npz"
            np.savez(path, reference_mu_zyx=np.zeros((2, 3, 4)))
            case = FakeCase()
            case.metadata = {"source_hashes": {"2": "original_ct_phase"}}
            record = {"case_id": "c1", "animal_id": "animal", "path": path, "sha256": sha256(path),
                      "role": "planning", "acquisition_id": "separate-id", "source_sha256s": ["original_ct_phase"]}
            with self.assertRaisesRegex(ValueError, "not an independent planning scan"):
                checked_archive(record, case, "planning")
