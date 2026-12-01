import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from piccs.cases import fit_intensity, read_lines, read_mapping, split_views
from piccs.real import assign_ecg, load_geometry, select_geometry, RAW_FILES


class CasesTest(unittest.TestCase):
    def test_measurement_domains_and_common_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = np.array([[[25, 15]], [[30, 25]], [[40, 5]]], dtype=np.uint16)
            np.save(p / "a.npy", a.astype("float32"))
            tifffile.imwrite(p / "a.tif", a, photometric="minisblack", byteorder=">")
            sim = dict(key="phantom", measurement=str(p / "a.npy"), shape=list(a.shape),
                       domain="line_integral")
            np.testing.assert_array_equal(read_lines(sim, [0, 2], {})[0], a[[0, 2]])
            real = dict(sim, measurement=str(p / "a.tif"), domain="raw_uint16")
            state = fit_intensity(real, [0, 1])
            self.assertEqual(state["minimum"], 15)
            lines, valid = read_lines(real, [0], state)
            self.assertAlmostEqual(float(lines[0, 0, 1]), -np.log(10 / 65535), places=6)
            lines, valid = read_lines(real, [2], state)
            self.assertAlmostEqual(float(lines[0, 0, 0]), -np.log(35 / 65535), places=6)
            self.assertFalse(valid[0, 0, 1])

    def test_invalid_ids_and_empty_group_name_the_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "map.csv"
            for ids in [[0, 0], [0], [0, 2]]:
                p.write_text("projection_index,phase_label\n" +
                             "".join(f"{i},1\n" for i in ids))
                with self.assertRaisesRegex(ValueError, "pig-A"):
                    read_mapping(p, 2, [1], "pig-A")
            p.write_text("projection_index,phase_label\n0,1\n1,1\n")
            with self.assertRaisesRegex(ValueError, "pig-A.*empty"):
                read_mapping(p, 2, [1, 2], "pig-A")

    def test_holdout_is_per_phase_in_acquisition_order(self):
        rows = [dict(view_id=i, phase=i % 2 + 1) for i in reversed(range(24))]
        fit, hold = split_views(rows, "every5")
        self.assertEqual(hold, [8, 9, 18, 19])
        self.assertEqual(sorted(fit + hold), list(range(24)))

    def test_real_selection_and_ecg(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for i, (name, filename) in enumerate(RAW_FILES.items(), start=1):
                np.array([i, i + 1, i + 3], dtype="float32").tofile(p / filename)
            g = load_geometry(p, 3)
            s = select_geometry(g, [2, 0])
            self.assertEqual(len(s), 6)
            for name, values in s.items():
                np.testing.assert_array_equal(values, g[name][[2, 0]])
            np.testing.assert_allclose(s["angles"], [3, 0])
            np.testing.assert_allclose(s["uoffset"], g["uoffset"][[2, 0]])
        labels, fractions = assign_ecg([-.01, 0, .5, 1, 2.9, 3], [0, 1, 3], 2)
        self.assertEqual(labels, [None, 1, 2, 1, 2, None])
        self.assertEqual(fractions[1:4], [0, .5, 0])
