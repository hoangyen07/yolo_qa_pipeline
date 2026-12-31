"""Record the CPU and memory use of the current process while code runs."""
import threading
from dataclasses import dataclass
from statistics import mean, median

import psutil

MEGABYTE = 1024 * 1024


@dataclass(frozen=True)
class ResourceSample:
    cpu_percent: float  # 100 means one full core
    rss_mb: float  # memory held in RAM


class ResourceMonitor:
    """
    Sample resource use in a background thread.

    with ResourceMonitor() as monitor:
        run_inference()
    print(monitor.summary())
    """

    def __init__(self, interval_s: float = 0.1, process=None) -> None:
        if not interval_s > 0:
            raise ValueError(f"Interval must be positive, got {interval_s}")
        self.samples: list[ResourceSample] = []
        self._interval_s = interval_s
        self._process = process or psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "ResourceMonitor":
        self._process.cpu_percent()  # the first call only sets the starting point
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.samples.append(ResourceSample(
                cpu_percent=self._process.cpu_percent(),
                rss_mb=self._process.memory_info().rss / MEGABYTE,
            ))

    def summary(self) -> dict[str, float]:
        """
        Growth compares the median memory of the last quarter with the first, so
        that one short peak does not look like a leak.

        Raises:
            ValueError: If the code finished before the first sample.
        """
        if not self.samples:
            raise ValueError("No samples; run longer or use a shorter interval")

        cpu = [sample.cpu_percent for sample in self.samples]
        rss = [sample.rss_mb for sample in self.samples]
        quarter = max(1, len(rss) // 4)
        return {
            "samples": len(self.samples),
            "cpu_mean_percent": round(mean(cpu), 1),
            "cpu_max_percent": round(max(cpu), 1),
            "rss_peak_mb": round(max(rss), 1),
            "rss_growth_mb": round(median(rss[-quarter:]) - median(rss[:quarter]), 1),
        }
