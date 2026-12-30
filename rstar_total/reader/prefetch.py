"""Ordered, bounded prefetch without multiprocessing tensor queues."""

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import torch

from .sampling import PatchDataset, partition
from .settings import budget, local_batch


def batch_tensor(arrays, pin):
    # The only zero-copy case is a writable, privately allocated output. Never
    # return a writable view of an mmap or reuse an in-flight AMP retry buffer.
    first = arrays[0]
    if (
        not pin
        and len(arrays) == 1
        and first.flags.c_contiguous
        and first.flags.writeable
        and first.flags.owndata
    ):
        return torch.from_numpy(first).unsqueeze(0)
    dtype = torch.from_numpy(np.empty(0, dtype=first.dtype)).dtype
    output = torch.empty((len(arrays), *first.shape), dtype=dtype, pin_memory=pin)
    view = output.numpy()
    for target, src in zip(view, arrays):
        if src.shape != target.shape:
            raise ValueError("Unequal batch shapes")
        np.copyto(target, src, casting="no")
    return output


class OrderedBatches:
    def __init__(self, dataset, group, workers):
        budget(dataset.cfg, dataset.stage, group.world)
        if workers < 0 or dataset.cfg.get("prefetch", 2) < 1:
            raise ValueError("Invalid number of workers or prefetch depth")
        self.template = dataset
        self.group = group
        self.pin = group.cuda
        self.batch = local_batch(dataset.cfg, dataset.stage, group.world)
        self.depth = workers * dataset.cfg.get("prefetch", 2)
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="rstar-input") if workers else None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def _read(self, epoch, draws):
        if not hasattr(self.local, "dataset"):
            if self.pin:
                torch.cuda.set_device(self.group.device)
            ds = self.template
            self.local.dataset = PatchDataset(ds.index, ds.cfg, ds.stage, epoch)
        ds = self.local.dataset
        if ds.epoch != epoch:
            ds.set_epoch(epoch)
        start = time.monotonic()
        mask_s, attempts = 0.0, 0
        ids, origins, arrays, routes, guided = [], [], [], [], []
        for i in draws:
            row, origin, parts = ds.read(i)
            ids.append(row["case_id"])
            origins.append(origin)
            routes.append(ds.route)
            guided.append(ds.guided)
            arrays.append(parts)
            mask_s += ds.mask_s
            attempts += ds.proposals
        copying = time.monotonic()
        tensors = tuple(batch_tensor(values, self.pin) for values in zip(*arrays))
        end = time.monotonic()
        return dict(
            draw=torch.tensor(draws),
            case_id=ids,
            origin=torch.tensor(origins),
            route=routes,
            guided=torch.tensor(guided),
            arrays=tensors,
            io=(mask_s, end - copying, end - start, attempts),
        )

    def start(self, epoch):
        indices = iter(partition(len(self.template), self.group.rank, self.group.world))
        batches = iter(lambda: tuple(islice(indices, self.batch)), ())
        if not self.pool:
            return (self._read(epoch, draws) for draws in batches)
        pending = deque(self.pool.submit(self._read, epoch, d) for d in islice(batches, self.depth))

        def consume():
            try:
                while pending:
                    batch = pending.popleft().result()
                    draws = next(batches, None)
                    if draws is not None:
                        pending.append(self.pool.submit(self._read, epoch, draws))
                    yield batch
                    del batch
            finally:
                for future in pending:
                    future.cancel()

        return consume()
