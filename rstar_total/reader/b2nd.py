"""Optional nnU-Net style chunked arrays, with T as the channel dimension."""

import ctypes
import mmap
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from rstar4d.utils.io import read_json, safe_id, sha256

from .sources import cache_dtype, require, stamp

KEYS = ("cbct", "prior", "target", "valid_mask")


@lru_cache(maxsize=1)
def backend():
    try:
        import blosc2
    except ImportError as exc:
        raise ImportError("For .b2nd use the Python 3.10+ environment in the total extra") from exc
    require(hasattr(blosc2, "asarray"), "Blosc2 with NDArray support required")
    # Each loader thread owns its own readers. Avoid nested thread teams.
    blosc2.set_nthreads(1)
    return blosc2


def specs(row, key):
    t, z, y, x = row["shape"]
    shape = (1 if key == "prior" else t, z, y, (x + 7) // 8 if key == "valid_mask" else x)
    return shape, cache_dtype(x, key)


def parts(shape, itemsize):
    # Target ~1 MiB chunks / ~20 KiB blocks, all phases together. Match the
    # middle-sized training crop, with smaller chunks for the low-volume arrays.
    t, z, y, x = shape
    depth = 16 if y >= 288 else 8
    side = 64 if t * itemsize <= 24 or depth == 8 else 48
    width = side // 8 if itemsize == 1 else side
    chunk = (t, min(depth, z), min(side, y), min(width, x))
    base = (t, 4, 16, min(width, 16) if t * itemsize <= 24 else 8)
    block = tuple(min(a, b) for a, b in zip(base, chunk))
    return chunk, block


def open_array(folder, row, key):
    opts = dict(mode="r", dparams={"nthreads": 1}, mmap_mode="r")
    arr = backend().open(str(Path(folder) / (key + ".b2nd")), **opts)
    shape, dtype = specs(row, key)
    require(
        arr.shape == shape
        and arr.dtype == dtype
        and (arr.chunks, arr.blocks) == parts(shape, dtype.itemsize),
        f"Incorrect b2nd geometry or dtype: {folder}/{key}",
    )
    return arr


def check_case(folder, row, digest, verify=False):
    meta = read_json(folder / "case.json")
    require(
        meta["version"] == 1
        and meta["case_id"] == row["case_id"]
        and meta["source"] == digest
        and meta["shape"] == list(row["shape"])
        and meta["bitorder"] == "big"
        and set(meta["files"]) == set(KEYS),
        f"Wrong b2nd metadata: {folder}",
    )
    for key, record in meta["files"].items():
        p = folder / (key + ".b2nd")
        if verify or stamp(p, True) != record["stamp"]:
            require(sha256(p) == record["sha256"], f"B2nd checksum failed: {p}")
        open_array(folder, row, key)
    return {k: meta["files"][k]["sha256"] for k in KEYS}


def attach(index, root, verify=False):
    root = Path(root).resolve()
    found = {}
    for row in index["train"]:
        folder = root / safe_id(row["case_id"])
        if folder.exists():
            found[row["case_id"]] = check_case(folder, row, index["digest"], verify)
            row["b2nd"] = str(folder)
    require(found, f"No matching b2nd training cases under {root}")
    index["b2nd_cases"] = found


def use_chunks(row, slices, h50):
    # Continuous planes in a local raw cache avoid decompression. Without a
    # local image cache, use b2nd even for planes instead of 31/34 TIFFs.
    if "b2nd" not in row:
        return False
    y, x = slices[1:]
    full = y == slice(0, row["shape"][2]) and x == slice(0, row["shape"][3])
    local = h50 or row.get("case_cache", {}).get("layout") in ("planes", "tiles")
    return not (full and local)


@lru_cache(maxsize=1)
def _mincore():
    """Optional Linux hint. No pages are read, pinned or evicted."""
    if sys.platform == "linux":
        query = getattr(ctypes.CDLL(None), "mincore", None)
        if query is not None:
            query.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
            query.restype = ctypes.c_int
            return query
    return None


def likely_resident(maps, slices):
    # Only a speed hint. Probe the middle row at the edges and centre of the
    # crop, not an entire volume's page table. Both choices decode identically.
    query = _mincore()
    if query is None:
        return False
    z, y, x = slices
    flag = ctypes.c_ubyte()
    for key in ("cbct", "target", "prior"):
        a = maps[key]
        for t in (0, a.shape[0] - 1) if a.ndim == 4 else (0,):
            start = a.ctypes.data + (a.strides[0] * t if t else 0)
            start += ((y.start + y.stop) // 2) * a.strides[-2] + x.start * a.strides[-1]
            for plane in (z.start, (z.start + z.stop) // 2, z.stop - 1):
                address = start + plane * a.strides[-3]
                if query(address - address % mmap.PAGESIZE, 1, ctypes.byref(flag)) or not flag.value & 1:
                    return False
    return True


class Readers:
    """Not shared across ranks, threads or processes."""

    def __init__(self, limit):
        self.limit = limit
        self.cases = OrderedDict()

    def crop(self, row, key, slices):
        folder = row["b2nd"]
        case = self.cases.setdefault(folder, {})
        self.cases.move_to_end(folder)
        if len(self.cases) > self.limit:
            self.cases.popitem(last=False)
        if key not in case:
            case[key] = open_array(folder, row, key)
        a = case[key]
        z, y, x = slices
        if key == "valid_mask":
            packed = a[:, z, y, x.start // 8 : (x.stop + 7) // 8]
            offset = x.start % 8
            return np.unpackbits(packed, axis=-1, bitorder="big")[
                ..., offset : offset + x.stop - x.start
            ].view(bool)
        out = a[:, z, y, x]
        return out[0] if key == "prior" else out
