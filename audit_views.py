"""Check the two gating tables against the actual DICOM pixels. Does not export any pixels."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pydicom

ROOT = Path(os.environ.get("RSTAR_FDA_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
N = 600


def pixels(z, filename):
    ds = pydicom.dcmread(BytesIO(z.read(filename)), specific_tags=["PixelData"])
    return sha256(ds.PixelData).digest()


def read_gates(data):
    gates = {}
    with zipfile.ZipFile(data / "联影-重建-无导丝.zip") as z:
        files = z.namelist()
        index = next(f for f in files if f.endswith("Prior/projection_indices.csv"))
        table = csv.DictReader(StringIO(z.read(index).decode("utf-8-sig")))
        ids = {int(r["slice_index"]): int(r["original_index"]) for r in table}
        assert sorted(ids.values()) == list(range(N))
        lookup = {}
        for name in files:
            if "/Prior/" in name and name.lower().endswith(".dcm"):
                k = ids[int(name.split("/")[-1].split("_")[0])]
                lookup[pixels(z, name)] = k
        if len(lookup) != N or len(set(lookup.values())) != N:
            raise ValueError("Prior projection digests are not unique")
        for key, phases in (("cycle1", 11), ("cycle2", 10)):
            labels = np.zeros(N, int)
            for name in files:
                if f"/FDK/{key}/" in name and name.lower().endswith(".dcm"):
                    i = lookup[pixels(z, name)]
                    if labels[i]:
                        raise ValueError("A projection occurs twice")
                    labels[i] = int(name.split("/phase_")[1].split("/")[0])
            if set(labels) != set(range(1, phases + 1)):
                raise ValueError("Incomplete phase assignment")
            source = data / "astra_to_fdk/cardiac_cycles_prior_fdk_preserved_headers/FDK"
            with (source / key / "projection_phase_mapping.csv").open(encoding="utf-8-sig") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: int(r["original_index"]))
            assert [int(r["original_index"]) for r in rows] == list(range(N))
            np.testing.assert_array_equal(labels, [int(r["phase_label"]) for r in rows])
            gates[key] = labels
    return gates


def counts(v):
    return np.bincount(v)[1:].tolist()


def run(root, out):
    data = root / "data/真实数据"
    gates = read_gates(data)
    cfg = json.loads(next((data / "H版分相核验/h_pair").rglob("reconstruction_config.json")).read_text(encoding="utf-8-sig"))
    h = np.zeros(N, int)
    for phase, indices in cfg["phase_view_indices"].items():
        if h[indices].any():
            raise ValueError("Repeated H views")
        h[indices] = int(phase)
    assert h.min() == 1 and h.max() == 10
    bundles = sorted((root / "get_data/settings/heart_only/prior_h_v1").glob("R?_*.npz"))
    for file in bundles:
        with np.load(file, allow_pickle=False) as z:
            np.testing.assert_array_equal(h, z["phase"])
            mod, angles = z["modulation"], z["angle_rad"]
            if file == bundles[0]:
                base_mod, base_angles = mod, angles
            np.testing.assert_array_equal(mod, base_mod)
            np.testing.assert_array_equal(angles, base_angles)
    # Reassigning the phase label also changes the mean of the original time curves.
    c2 = gates["cycle2"]
    def imbalance(v):
        return float(max(abs(base_mod[v == i].mean(0)).max() for i in range(1, 11)))
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (h-1, c2-1), 1)
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-confusion)
    stats = dict(hash_matched_views_per_gate=N, csv_matched_views_per_gate=N, bundles=len(bundles),
                 filter=cfg["phase_fdk_filter"], same_modulation_and_angles=True,
                 views={k:counts(v) for k,v in dict(H=h, **gates).items()},
                 same_index=int((h == c2).sum()), best_one_to_one=int(confusion[rows, cols].sum()),
                 best_label_per_H_phase=(cols+1).tolist(), confusion_H_rows_cycle2_cols=confusion.tolist(),
                 max_abs_anchor_mean_H=imbalance(h), max_abs_anchor_mean_if_relabel_only=imbalance(c2))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "view_mapping.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["projection_index0","H10","cycle1_11","cycle2_10"])
        w.writerows(zip(range(N), h, gates["cycle1"], c2))
    (out / "audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print({k:v for k,v in stats.items() if not k.startswith("confusion")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    run(args.root, args.out)
