"""Deterministic sampling in global draw order. Each worker opens its own read-only files."""

import math
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from .b2nd import Readers, likely_resident, use_chunks
from .cases import image_crop, unpack_crop
from .settings import budget, local_batch
from .sources import cache_dtype, cache_layout, require


def h50_order(count, stage, epoch, length, seed=2026):
    rng = np.random.default_rng([seed, stage, epoch, 8191])
    return np.concatenate([rng.permutation(count) for _ in range(math.ceil(length / count))])[
        :length
    ].tolist()


def partition(draws, rank, world):
    if world < 1 or not 0 <= rank < world or draws <= 0 or draws % world:
        raise ValueError("Global draw count must divide evenly across ranks")
    return range(rank, draws, world)


def crop_slices(start, shape, volume):
    if (
        len(start) != 3
        or len(shape) != 3
        or any(a < 0 or k < 1 or a + k > n for a, k, n in zip(start, shape, volume))
    ):
        raise ValueError(f"Invalid crop {start} / {shape} for {volume}")
    return tuple(slice(a, a + k) for a, k in zip(start, shape))


def gt_read(row, key, slices, reader):
    if reader == "hdf5":
        with h5py.File(row["path"], "r") as f:
            return f[key][slices if key == "prior" else (slice(None),) + slices]
    dtype = "u1" if key == "valid_mask" else "<f4"
    parts = [
        np.memmap(v["path"], mode="r", dtype=dtype, offset=v["offset"], shape=tuple(row["shape"][1:]))[
            slices
        ]
        for v in row["files"][key]
    ]
    return parts[0].copy() if key == "prior" else np.stack(parts)


class PatchDataset(Dataset):
    """A sampler sends (epoch, draw) explicitly to each spawned worker."""

    def __init__(self, index, cfg, stage, epoch, validation=False):
        self.index, self.cfg, self.stage = index, cfg, stage
        self.rows = index["val" if validation else "train"]
        self.fixed = index["validation"][str(stage)] if validation else None
        self.by_id = {r["case_id"]: r for r in self.rows}
        self.shapes = [cfg["stage1_patch"]] if stage == 1 else cfg["stage2_patches"]
        self.length = len(self.fixed) if validation else cfg["draws"][stage - 1]
        self.fast = cfg.get("pipeline", "optimized") != "legacy"
        self.nnunet = cfg.get("pipeline") == "nnunet"
        self.chunks = Readers(cfg.get("open_cases", 3))
        self.foreground = cfg.get("foreground_fraction", 0.0) if self.fixed is None else 0.0
        if self.foreground:
            require(
                cfg["h50"] and 0 < self.foreground <= 1 and all("locations" in r for r in self.rows),
                "Foreground sampling requires an H50 coordinate index",
            )
        self._maps = OrderedDict()
        self.proposals, self.started = 0, time.monotonic()
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.cfg["h50"] and self.fixed is None:
            self.order = h50_order(len(self.rows), self.stage, epoch, self.length, self.cfg["seed"])

    def __len__(self):
        return self.length

    def __getstate__(self):
        return dict(self.__dict__, _maps=OrderedDict(), chunks=Readers(self.chunks.limit))

    def maps(self, cid):
        if cid not in self._maps:
            width = self.index["width"]
            self._maps[cid] = {
                k: np.memmap(
                    Path(self.index["cache"]) / cid / k,
                    mode="r",
                    shape=shape,
                    dtype=cache_dtype(width, k),
                )
                for k, shape in cache_layout(width).items()
            }
        return self._maps[cid]

    def gt_maps(self, row, key):
        # Keep at most a few cases open per worker, including the TIFF fallback.
        cid = row["case_id"]
        case = self._maps.setdefault(cid, {})
        self._maps.move_to_end(cid)
        if len(self._maps) > self.cfg.get("open_cases", 3):
            self._maps.popitem(last=False)
        if key not in case:
            cached = row.get("case_cache")
            if cached and (key in ("valid_mask", "counts") or cached["layout"] != "masks"):
                case[key] = np.load(
                    Path(cached["folder"]) / (key + ".npy"), mmap_mode="r", allow_pickle=False
                )
            else:
                dtype = "u1" if key == "valid_mask" else "<f4"
                case[key] = [
                    np.memmap(
                        f["path"],
                        mode="r",
                        dtype=dtype,
                        offset=f["offset"],
                        shape=tuple(row["shape"][1:]),
                    )
                    for f in row["files"][key]
                ]
        return case[key]

    def gt_chunks(self, row, slices):
        if not self.nnunet or self.cfg["reader"] != "memmap" or not use_chunks(row, slices, False):
            return False
        if self.cfg.get("b2nd_policy", "auto") == "chunks":
            return True
        layout = row.get("case_cache", {}).get("layout")
        if layout == "tiles":
            # The existing spatially tiled cache already supports local reads.
            return False
        if layout != "planes":
            return True
        # Planes use ZTYX. Expose strides in the same TZYX order as H50, without copying.
        maps = {k: self.gt_maps(row, k).swapaxes(0, 1) for k in ("cbct", "target")}
        maps["prior"] = self.gt_maps(row, "prior")
        return not likely_resident(maps, slices)

    def gt_array(self, row, key, slices, blocked):
        if not self.fast or self.cfg["reader"] == "hdf5":
            a = gt_read(row, key, slices, self.cfg["reader"])
            return a.astype(bool) if key == "valid_mask" else a
        if blocked:
            return self.chunks.crop(row, key, slices)
        src = self.gt_maps(row, key)
        if isinstance(src, list):
            if key == "prior":
                return src[0][slices]
            a = np.stack([v[slices] for v in src])
            return a.astype(bool) if key == "valid_mask" else a
        if key == "valid_mask":
            return unpack_crop(src, slices)
        if key == "prior":
            return src[slices]
        return image_crop(src, slices, row["case_cache"]["layout"])

    def h50_crop(self, i):
        # In Stage I a pair shares a random stream. On the odd draw replay
        # the first crop's mask retries, without loading its image volumes.
        first = i - i % 2 if self.stage == 1 else i
        step = i // 2 if self.stage == 1 else i
        rng = np.random.default_rng([self.cfg["seed"], self.epoch, step, self.stage])
        shape = self.shapes[int(rng.integers(len(self.shapes)))]
        for j in range(first, i + 1):
            row = self.rows[self.order[j]]
            # A separate stream keeps shape, case order and paired RNG reproducible.
            guided = None
            if self.foreground:
                candidate = np.random.default_rng([self.cfg["seed"], self.epoch, j, self.stage, 13007])
                if candidate.random() < self.foreground:
                    guided = candidate
            for _ in range(self.cfg["max_attempts"]):
                self.proposals += 1
                origin = [int(rng.integers(n - k + 1)) for n, k in zip(row["shape"][1:], shape)]
                if guided is not None:
                    points = row["locations"][int(self.cfg.get("foreground_class") == "lv")]
                    point = points[guided.integers(len(points))]
                    origin = [
                        max(0, min(n - k, int(p) - k // 2))
                        for p, k, n in zip(point, shape, row["shape"][1:])
                    ]
                z, y, x = crop_slices(origin, shape, row["shape"][1:])
                blocked = self.nnunet and use_chunks(row, (z, y, x), True)
                case = self.maps(row["case_id"])
                if blocked and self.cfg.get("b2nd_policy", "auto") == "auto":
                    blocked = not likely_resident(case, (z, y, x))
                if blocked:
                    valid = self.chunks.crop(row, "valid_mask", (z, y, x))
                elif self.fast:
                    valid = unpack_crop(case["valid_mask"], (z, y, x))
                else:
                    valid = np.unpackbits(case["valid_mask"][:, z, y, :], axis=-1)[..., x].view(np.bool_)
                if self.accept(valid, self.cfg["min_valid_fraction"]):
                    break
            else:
                raise ValueError(f"No valid crop for {row['case_id']} at draw {j}")
        self.mask_s = time.monotonic() - self.started
        self.guided = guided is not None
        self.route = "b2nd" if blocked else "memmap"
        if blocked:
            arrays = tuple(self.chunks.crop(row, k, (z, y, x)) for k in ("cbct", "prior", "target"))
            return row, origin, (*arrays, valid)
        return (
            row,
            origin,
            (case["cbct"][:, z, y, x], case["prior"][z, y, x], case["target"][:, z, y, x], valid),
        )

    def accept(self, mask, threshold):
        return (np.count_nonzero(mask) / mask.size if self.nnunet else mask.mean()) >= threshold

    def gt_candidates(self, i):
        cfg = self.cfg
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], self.epoch, i, self.stage]))
        if self.fixed is not None:
            spec = self.fixed[i]
            row, shape = self.by_id[spec["case_id"]], spec["shape"]
            require(shape in self.shapes, "Invalid fixed validation shape")
        else:
            row = self.rows[int(rng.integers(len(self.rows)))]
            rng.integers(1)  # Exactly one case per scan ID in the original sampler.
            shape = self.shapes[int(rng.integers(len(self.shapes)))]
        for _ in range(1 if self.fixed is not None else cfg["max_attempts"]):
            origin = (
                spec["origin"]
                if self.fixed is not None
                else [int(rng.integers(n - k + 1)) for n, k in zip(row["shape"][1:], shape)]
            )
            yield row, origin, crop_slices(origin, shape, row["shape"][1:])

    def gt_crop(self, i):
        threshold = self.cfg["min_valid_fraction"]
        for row, origin, slices in self.gt_candidates(i):
            self.proposals += 1
            z, y, x = slices
            t, _, h, w = row["shape"]
            if (
                self.fast
                and self.cfg["reader"] == "memmap"
                and "case_cache" in row
                and y == slice(0, h)
                and x == slice(0, w)
            ):
                valid = int(self.gt_maps(row, "counts")[z].sum())
                if valid / (t * (z.stop - z.start) * h * w) < threshold:
                    continue
            blocked = self.gt_chunks(row, slices)
            mask = self.gt_array(row, "valid_mask", slices, blocked)
            if self.accept(mask, threshold):
                self.mask_s = time.monotonic() - self.started
                self.route = (
                    "b2nd"
                    if blocked
                    else row["case_cache"]["layout"]
                    if self.fast and "case_cache" in row and self.cfg["reader"] == "memmap"
                    else self.cfg["reader"]
                )
                values = tuple(
                    self.gt_array(row, k, slices, blocked) for k in ("cbct", "prior", "target")
                )
                return row, origin, (*values, mask)
        raise ValueError(f"No valid crop for {i}")

    def __getitem__(self, key):
        if isinstance(key, tuple):
            epoch, i = key[:2]
            if epoch != self.epoch:
                self.set_epoch(epoch)
            if len(key) == 3:
                return self.staged_item(i, key[2])
        else:
            i = key
        row, origin, arrays = self.read(i)
        copying = time.monotonic()
        tensors = tuple(
            torch.from_numpy(
                v
                if self.fast and v.flags.owndata and v.flags.c_contiguous and v.flags.writeable
                else np.array(v, copy=True, order="C")
            )
            for v in arrays
        )
        end = time.monotonic()
        return dict(
            draw=i,
            case_id=row["case_id"],
            origin=torch.tensor(origin),
            route=self.route,
            guided=self.guided,
            arrays=tensors,
            io=(self.mask_s, end - copying, end - self.started, self.proposals),
        )

    def read(self, i):
        if not 0 <= i < self.length:
            raise IndexError(i)
        self.started = time.monotonic()
        self.proposals = 0
        self.guided = False
        return self.h50_crop(i) if self.cfg["h50"] else self.gt_crop(i)

    def staged_item(self, i, directory):
        # Private files are published as a complete window by the rank-zero producer.
        start = time.monotonic()
        with np.load(Path(directory) / f"{i}.npz", allow_pickle=False) as data:
            require(int(data["epoch"]) == self.epoch and int(data["draw"]) == i, "Stale staged patch")
            arrays = tuple(torch.from_numpy(data[k]) for k in ("cbct", "prior", "target", "valid_mask"))
            item = dict(
                draw=i,
                case_id=str(data["case_id"]),
                origin=torch.from_numpy(data["origin"]),
                arrays=arrays,
                route="window",
                guided=False,
            )
        item["io"] = (0.0, 0.0, time.monotonic() - start, 0)
        return item


class EpochSampler:
    def __init__(self, dataset, rank, world):
        self.rank, self.world, self.size = rank, world, len(dataset)
        self.set_epoch(dataset.epoch)

    def set_epoch(self, epoch, start=0, stop=None, directory=None):
        stop = self.size if stop is None else stop
        require(
            0 <= start < stop <= self.size and start % self.world == 0 and stop % self.world == 0,
            "Unaligned window",
        )
        self.indices = range(start + self.rank, stop, self.world)
        self.epoch = epoch
        self.directory = directory

    def __iter__(self):
        epoch, path = self.epoch, self.directory
        for i in self.indices:
            yield (epoch, i) if path is None else (epoch, i, path)

    def __len__(self):
        return len(self.indices)


def collate(items, stack=False):
    stats = tuple(sum(values) for values in zip(*(item.pop("io") for item in items)))
    # A 1-item batch already owns a writable buffer. No stack is required.
    if len(items) == 1 and not stack:
        item = items[0]
        batch = dict(
            draw=torch.tensor([item["draw"]]),
            case_id=[item["case_id"]],
            route=[item["route"]],
            guided=torch.tensor([item["guided"]]),
            origin=item["origin"][None],
            arrays=tuple(v[None] for v in item["arrays"]),
        )
    else:
        batch = default_collate(items)
    batch["io"] = stats
    return batch


def loader(dataset, rank, world, workers, validation=False):
    if validation:
        indices, batch = range(len(dataset)), 1
    else:
        budget(dataset.cfg, dataset.stage, world)
        indices = EpochSampler(dataset, rank, world)
        batch = local_batch(dataset.cfg, dataset.stage, world)
    opts = (
        dict(
            multiprocessing_context="spawn",
            prefetch_factor=dataset.cfg.get("prefetch", 2),
            persistent_workers=dataset.fast and not validation,
        )
        if workers
        else {}
    )
    generator = torch.Generator().manual_seed(
        dataset.cfg["seed"] + 100003 * dataset.epoch + dataset.stage
    )
    return DataLoader(
        dataset,
        batch_size=batch,
        sampler=indices,
        num_workers=workers,
        collate_fn=partial(collate, stack=not dataset.fast),
        generator=generator,
        pin_memory=dataset.cfg.get("device") == "cuda",
        **opts,
    )


def transfer(batch, device):
    cb, prior, gt, mask = [v.to(device, non_blocking=True) for v in batch["arrays"]]

    def decode(v):
        # Never mutate an input that might be reused after overflow or for validation.
        return (v.float() * float(np.float32(2e-5)) if v.dtype == torch.int16 else v) / 0.02

    x = torch.stack((decode(cb), decode(prior)[:, None].expand_as(cb)), dim=1)
    return x, decode(gt)[:, None], mask[:, None]
