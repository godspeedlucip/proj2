from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from piccs.cases import inspect_case
from piccs.io import load_json, save_json
from piccs.operators import available_cuda
from piccs.phantom import generate_phantom
from piccs.run import artifact_complete, reconstruct, resolve_run


class RunTest(unittest.TestCase):
    def test_incomplete_receipt_or_missing_member(self):
        with tempfile.TemporaryDirectory() as p:
            a = Path(p)
            (a / ".volume.tmp.tif").touch()
            self.assertFalse(artifact_complete(a))
            save_json(a / "complete.json", {"files": {"volume.tif": 1}})
            self.assertFalse(artifact_complete(a))
            (a / "volume.tif").write_bytes(b"0")
            self.assertTrue(artifact_complete(a))
            (a / "volume.tif").write_bytes(b"")
            self.assertFalse(artifact_complete(a))

    @unittest.skipUnless(available_cuda(), "TIGRE CUDA unavailable")
    def test_phantom_end_to_end_and_configuration_isolation(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            generate_phantom(root)
            case = inspect_case("phantom", root, root / "case")
            cfg = root / "cfg.json"
            save_json(cfg, {"max_outer": 1, "tv_backend": "numpy"})
            kwargs = dict(case_path=case, methods=["prior", "fdk", "piccs"], phases=[1],
                          protocol="all", config_path=cfg, out_dir=root / "run")
            run = reconstruct(**kwargs, monitor=False)
            self.assertEqual(run, resolve_run(root / "run"))
            main = load_json(run / "run.json")
            item = run / main["products"]["piccs:01"]
            side = load_json(item / "complete.json")
            self.assertEqual(side["fit_ids"], [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33])
            self.assertEqual(tifffile.imread(item / "image.tif").shape, (24, 24, 24))
            self.assertEqual(side["output_grid"]["axes"], "ZYX")
            self.assertEqual(load_json(item / "history.json")["iterations"][0]["outer"], 1)
            first_prior = main["prior_signature"]
            self.assertEqual(reconstruct(**kwargs, monitor=False), run)
            kwargs["protocol"] = "every5"
            held = reconstruct(**kwargs, monitor=False)
            self.assertNotEqual(run, held)
            self.assertNotEqual(first_prior, load_json(held / "run.json")["prior_signature"])
