"""Approximate device-total peak, measured independently of TIGRE/PyTorch."""
import shutil
import subprocess
import threading
from time import perf_counter


class Monitor:
    def __init__(self, enabled=True):
        self.enabled = enabled and shutil.which("nvidia-smi") is not None
        self.done = threading.Event()
        self.initial_mib, self.peak_mib = None, None

    def _sample(self):
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), text=True)
            return int(output.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _worker(self):
        while not self.done.wait(.5):
            current = self._sample()
            if current is not None:
                self.peak_mib = max(self.peak_mib or 0, current)

    def __enter__(self):
        self.start = perf_counter()
        if self.enabled:
            self.initial_mib = self.peak_mib = self._sample()
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        self.elapsed = perf_counter() - self.start
        if self.enabled:
            self.done.set()
            self.thread.join()

    def result(self):
        return dict(elapsed_s=self.elapsed, device_index=0, initial_device_mib=self.initial_mib,
                    peak_device_mib=self.peak_mib, sample_interval_s=.5,
                    device_memory_scope="device-total, including other processes",
                    estimated_increment_mib=(self.peak_mib-self.initial_mib
                        if self.peak_mib is not None and self.initial_mib is not None else None))
