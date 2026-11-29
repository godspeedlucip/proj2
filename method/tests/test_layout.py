from importlib import import_module
from pathlib import Path
import unittest

import rstar_comparison
from rstar_comparison.reconstruct import _METHODS


class LayoutTests(unittest.TestCase):
    def test_each_paper_has_its_own_implementation_package(self):
        package_root = Path(rstar_comparison.__file__).parent
        names = {key.replace("-", "_") if key != "4d-precise" else "precise4d"
                 for key in _METHODS} | {"stam", "mbst"}
        self.assertEqual(len(names), 10)
        for name in names:
            with self.subTest(method=name):
                self.assertTrue((package_root / name / "model.py").is_file())
                self.assertTrue((package_root / name / "README.md").is_file())
        for module_name, _, fit_name, _ in _METHODS.values():
            public_package = import_module(f"rstar_comparison.{module_name}")
            implementation = getattr(public_package, fit_name)
            self.assertEqual(implementation.__module__, f"rstar_comparison.{module_name}.model")
