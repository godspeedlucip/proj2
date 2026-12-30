"""Stage-scoped loader and optional single-host, ordered GT window staging."""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .prefetch import OrderedBatches
from .sampling import PatchDataset, loader
from .sources import require


def prepare_window(dataset, root, epoch, start, stop):
    """The only writer is a rank-zero background thread with its own dataset."""
    started = time.monotonic()
    dataset.set_epoch(epoch)
    folder = Path(root) / f"e{epoch}-d{start}"
    folder.mkdir()
    jobs = []
    estimate = 0
    for i in range(start, stop):
        row, origin, slices = next(dataset.gt_candidates(i))
        # Rejections may move this Z estimate. The real sampler replays all retries.
        jobs.append((row["case_id"], origin[0], i))
        volume = int(np.prod([s.stop - s.start for s in slices]))
        estimate += (9 * row["shape"][0] + 4) * volume + 8192
    require(shutil.disk_usage(root).free > estimate + 64 * 2**20, "Insufficient window space")
    totals = np.zeros(4, dtype=np.float64)
    for _, _, i in sorted(jobs):
        sample = dataset[i]
        totals += sample["io"]
        cbct, prior, target, mask = sample["arrays"]
        np.savez(
            folder / f"{i}.npz",
            epoch=epoch,
            draw=i,
            case_id=sample["case_id"],
            origin=sample["origin"].numpy(),
            cbct=cbct.numpy(),
            prior=prior.numpy(),
            target=target.numpy(),
            valid_mask=mask.numpy(),
        )
    # A future is published only after every file has closed successfully.
    return dict(
        directory=str(folder),
        start=start,
        stop=stop,
        epoch=epoch,
        producer_s=time.monotonic() - started,
        mask_s=float(totals[0]),
        copy_s=float(totals[1]),
        source_s=float(totals[2]),
        proposals=int(totals[3]),
    )


class StageLoader:
    """Use one ordered queue or DataLoader per rank per stage."""

    def __init__(self, index, cfg, stage, group, workers, window_dir=None):
        self.group, self.cfg, self.workers = group, cfg, workers
        self.dataset = PatchDataset(index, cfg, stage, 1)
        self.dl = None
        self.window = cfg.get("window_draws", 0)
        self.ordered = (
            OrderedBatches(self.dataset, group, workers)
            if cfg.get("pipeline") == "nnunet" and not self.window
            else None
        )
        self.temp = self.pool = self.future = None
        if self.window:
            require(
                not cfg["h50"] and self.dataset.fast and window_dir is not None,
                "Window staging requires optimized GT and a window directory",
            )
            require(
                self.window > 0 and self.window % group.world == 0,
                "Window size must be a multiple of the number of ranks",
            )
            self.producer = PatchDataset(index, cfg, stage, 1) if group.main else None

            def allocate():
                path = Path(window_dir).resolve()
                path.mkdir(parents=True, exist_ok=True)
                self.temp = TemporaryDirectory(prefix="rstar-window-", dir=path)
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gt-reader")

            group.primary(allocate)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.dl = None
        if self.ordered:
            self.ordered.close()
        if self.pool:
            self.pool.shutdown(wait=True)
        if self.temp:
            self.temp.cleanup()

    def start(self, epoch, prefetch_next=False):
        self.dataset.set_epoch(epoch)
        self.windows = []
        if self.ordered:
            return self.ordered.start(epoch)
        if self.dl is None or not self.dataset.fast:
            self.dl = loader(self.dataset, self.group.rank, self.group.world, self.workers)
        if self.window:
            return self._staged(epoch, prefetch_next)
        self.dl.sampler.set_epoch(epoch)
        return iter(self.dl)

    def _queue(self, epoch, start):
        stop = min(start + self.window, len(self.dataset))
        self.future = self.pool.submit(prepare_window, self.producer, self.temp.name, epoch, start, stop)

    def _staged(self, epoch, prefetch_next):
        size = len(self.dataset)
        for start in range(0, size, self.window):
            stop = min(start + self.window, size)

            def ready():
                if self.future is None:
                    self._queue(epoch, start)
                record = self.future.result()
                self.future = None
                require(
                    (record["epoch"], record["start"], record["stop"]) == (epoch, start, stop),
                    "Unexpected GT window",
                )
                if stop < size:
                    self._queue(epoch, stop)
                elif prefetch_next:
                    self._queue(epoch + 1, 0)
                return record

            record = self.group.primary(ready)
            self.windows.append({k: v for k, v in record.items() if k != "directory"})
            self.dl.sampler.set_epoch(epoch, start, stop, record["directory"])
            yield from self.dl
            # All ranks have consumed this window, including worker prefetch queues.
            self.group.barrier()
            self.group.primary(lambda: shutil.rmtree(record["directory"]))
