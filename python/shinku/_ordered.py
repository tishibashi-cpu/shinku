"""Bounded, ordered work for numerical scans."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def ordered(fn, jobs, workers):
    """Run at most workers outstanding jobs, consuming inputs on the caller."""
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be an integer in 1..32")
    if workers == 1:
        yield from map(fn, jobs)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        it = iter(jobs)
        pending = deque(pool.submit(fn, item) for item in islice(it, workers))
        for item in it:
            result = pending.popleft().result()
            pending.append(pool.submit(fn, item))
            yield result
        while pending:
            yield pending.popleft().result()
