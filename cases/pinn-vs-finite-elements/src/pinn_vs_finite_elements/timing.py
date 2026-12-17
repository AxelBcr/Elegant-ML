"""Wall-clock timing with repeats, as fixed in the plan."""

import statistics
import time


def repeat_time(fn, *args):
    """Median wall time of whole calls: at least 5 repeats until 1 s in total (at most 20); 3 when a call takes > 10 s."""
    times = []
    while True:
        t0 = time.perf_counter()
        out = fn(*args)
        times.append(time.perf_counter() - t0)
        if times[0] > 10:
            if len(times) == 3:
                break
        elif (len(times) >= 5 and sum(times) >= 1) or len(times) == 20:
            break
    return out, statistics.median(times), times


def median_call_time(fn, *args, calls=10):
    """Median of `calls` timed calls after one untimed warm-up call (evaluation times, C6)."""
    out = fn(*args)
    times = []
    for _ in range(calls):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times)


class Clock:
    """A pausable wall clock: checkpoint scoring runs with the clock paused."""

    def __init__(self):
        self.total, self.t0 = 0.0, time.perf_counter()

    def elapsed(self):
        return self.total + (time.perf_counter() - self.t0 if self.t0 is not None else 0.0)

    def pause(self):
        self.total, self.t0 = self.elapsed(), None

    def resume(self):
        self.t0 = time.perf_counter()
