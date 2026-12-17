from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager


class StageTimer:
    def __init__(self) -> None:

        self.elapsed_time: defaultdict[str, float] = defaultdict(float)
        self.call_count: defaultdict[str, int] = defaultdict(int)

    @contextmanager
    def measure(self, name: str) -> Generator[None, None, None]:

        t0 = time.perf_counter()

        try:
            yield

        finally:
            final_time = time.perf_counter()
            elapsed = final_time - t0
            self.elapsed_time[name] += elapsed
            self.call_count[name] += 1

    def mean_ms(self, name: str) -> float:

        count = self.call_count.get(name, 0)
        if count == 0:
            return 0.0

        return (self.elapsed_time[name] / self.call_count[name]) * 1000

    def names(self) -> list[str]:

        return list(self.elapsed_time.keys())
