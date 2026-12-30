"""Read-only per-case GT arrays. Packed masks use NumPy big bit order."""

import math
from pathlib import Path

import numpy as np

from rstar4d.utils.io import read_json, safe_id, sha256

from .sources import require, stamp

TILE = (8, 64, 64)
FORMATS = ("planes", "tiles", "masks")


def layout(shape, fmt):
    t, z, y, x = shape
    require(fmt in FORMATS, f"Unknown GT layout: {fmt}")
    specs = dict(valid_mask=((t, z, y, (x + 7) // 8), "u1"), counts=((z,), "<u4"))
    if fmt != "masks":
        image = (z, t, y, x)
        if fmt == "tiles":
            grid = tuple(math.ceil(n / k) for n, k in zip((z, y, x), TILE))
            image = (*grid, t, *TILE)
        specs.update(cbct=(image, "<f4"), target=(image, "<f4"), prior=((z, y, x), "<f4"))
    return specs


def check_case(folder, row, digest, verify=False):
    meta = read_json(folder / "case.json")
    require(
        meta["version"] == 1
        and meta["source"] == digest
        and meta["case_id"] == row["case_id"]
        and meta["shape"] == list(row["shape"])
        and meta["bitorder"] == "big",
        f"Wrong GT cache: {folder}",
    )
    fmt = meta["layout"]
    require(fmt != "tiles" or meta["tile"] == list(TILE), "GT tile shape changed")
    for key, (shape, dtype) in layout(row["shape"], fmt).items():
        file = folder / (key + ".npy")
        record = meta["files"][key]
        arr = np.load(file, mmap_mode="r", allow_pickle=False)
        require(
            arr.shape == shape and arr.dtype == np.dtype(dtype) and arr.flags.c_contiguous,
            f"Wrong GT cache shape/type: {file}",
        )
        if verify or stamp(file, True) != record["stamp"]:
            require(sha256(file) == record["sha256"], f"Bad GT cache contents: {file}")
    return fmt


def attach_cases(index, root, verify=False):
    root = Path(root).resolve()
    found = {}
    for row in index["train"]:
        folder = root / safe_id(row["case_id"])
        if folder.exists():
            fmt = check_case(folder, row, index["digest"], verify)
            row["case_cache"] = dict(folder=str(folder), layout=fmt)
            found[row["case_id"]] = fmt
    require(found, f"No GT training cases in {root}")
    index["cached_cases"] = found
    return index


def unpack_crop(packed, slices):
    z, y, x = slices
    data = packed[:, z, y, x.start // 8 : (x.stop + 7) // 8]
    offset = x.start % 8
    return np.unpackbits(data, axis=-1, bitorder="big")[..., offset : offset + x.stop - x.start].view(
        np.bool_
    )


def image_crop(a, slices, fmt):
    z, y, x = slices
    if fmt == "planes":
        return a[z, :, y, x].swapaxes(0, 1)
    # Only visit the tiles intersecting this crop. Output axes are T,Z,Y,X.
    bounds = tuple(slice(s.start // k, (s.stop + k - 1) // k) for s, k in zip(slices, TILE))
    block = a[bounds]
    t = block.shape[3]
    joined = block.transpose(3, 0, 4, 1, 5, 2, 6).reshape(
        t, *(n * k for n, k in zip(block.shape[:3], TILE))
    )
    local = tuple(slice(s.start % k, s.start % k + s.stop - s.start) for s, k in zip(slices, TILE))
    return joined[(slice(None),) + local]
