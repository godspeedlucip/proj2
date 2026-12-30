"""Compare the actual training reader with raw, unrolled B2ND slices."""

from types import SimpleNamespace

import numpy as np
import torch

from rstar4d.utils.io import atomic_json, read_json, sha256

from .context import PATCHES, context_volume
from .inputs import SNAPSHOT, source, stamp
from .paths import LOW, OUT
from .reader import b2nd, sampling
from .reader.pipeline import StageLoader


def ready():
    index, cfg = source()
    meta = read_json(OUT / "preflight/data.json")
    assert meta["digest"] == index["digest"] and meta["snapshot"] == sha256(SNAPSHOT)
    assert meta["context"] == sha256(LOW / "index.json") and meta["train_arrays_verified"] == 188
    cache = read_json(OUT / "preflight/cache_stamps.json")
    for row in index["train"]:
        assert cache[row["case_id"]] == stamp(row)
    return index, cfg


def queue(index, cfg, device):
    group = SimpleNamespace(world=1, rank=0, device=device, cuda=device.type == "cuda")
    return StageLoader(index, cfg, 2, group, workers=3)


def check():
    index, cfg = ready()
    cfg.update(device="cpu", draws=[512, 8])
    rows = {r["case_id"]: r for r in index["train"]}
    device = torch.device("cpu")
    tested = []
    with queue(index, cfg, device) as loader:
        for draw, batch in enumerate(loader.start(1)):
            assert batch["route"] == ["b2nd"] and batch["draw"].item() == draw
            row = rows[batch["case_id"][0]]
            x, y, mask = sampling.transfer(batch, device)
            origin = batch["origin"][0].tolist()
            shape = tuple(y.shape[-3:])
            z, a, b = [slice(o, o + n) for o, n in zip(origin, shape)]
            for name, t in zip(b2nd.KEYS, batch["arrays"]):
                arr = b2nd.open_array(row["b2nd"], row, name)
                if name == "valid_mask":
                    raw = np.unpackbits(arr[:, z, a, :], axis=-1, bitorder="big")[..., b].astype(bool)
                else:
                    raw = arr[:, z, a, b]
                    if name == "prior":
                        raw = raw[0]
                np.testing.assert_array_equal(t[0].numpy(), raw)
                assert np.isfinite(raw).all()
            assert torch.equal(x[0, 0], batch["arrays"][0][0] / 0.02)
            assert torch.equal(x[0, 1], (batch["arrays"][1][0] / 0.02).expand_as(x[0, 1]))
            assert torch.equal(y[0, 0], batch["arrays"][2][0] / 0.02)
            assert not y[~mask].count_nonzero() and mask.float().mean() >= 0.5
            assert mask.reshape(10, -1).any(1).all()
            tested.append(
                dict(
                    draw=draw,
                    series=row["series"],
                    origin=origin,
                    shape=shape,
                    route="b2nd",
                    valid=int(mask.sum()),
                )
            )
    assert set(x["shape"] for x in tested) == set(PATCHES)
    # Include the padded last Z-slab, checking the entire pooled input for one case.
    row = index["train"][0]
    low = np.load(LOW / (row["case_id"] + ".npy"), allow_pickle=False)
    for k, sl in [("cbct", slice(0, 10)), ("prior", slice(10, 11))]:
        a = b2nd.open_array(row["b2nd"], row, k)
        ref = context_volume(torch.from_numpy(a[:])).numpy() / np.float32(0.02)
        np.testing.assert_array_equal(ref, low[sl])
    atomic_json(
        OUT / "preflight/reader.json",
        dict(
            train=47,
            heldout=13,
            checks=tested,
            pooled_exact=True,
            source=index["digest"],
            pipeline="nnunet",
        ),
    )
    print("PASS", tested)


if __name__ == "__main__":
    check()
