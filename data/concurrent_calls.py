"""Teacher calls of one stage, several at once: results in job order, and the first failure stops the ones not begun."""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor


def in_order[Job, Result](work: Callable[[Job], Result], jobs: list[Job], calls: int, report: Callable[[int], None]) -> list[Result]:
    """`work` of every job with at most `calls` running; `report` gets the number of leading jobs done, on the
    caller's thread, and may raise to stop. Work that is running when something fails still finishes, so what it
    caches is kept."""
    stopped = threading.Event()

    def guarded(job: Job) -> list[Result]:
        if stopped.is_set():
            return []  # an earlier failure ends the run; its own future carries the error
        try:
            return [work(job)]
        except BaseException:
            stopped.set()
            raise

    results: list[Result] = []
    with ThreadPoolExecutor(max_workers=calls) as pool:
        futures = [pool.submit(guarded, job) for job in jobs]
        try:
            for done, future in enumerate(futures):
                report(done)
                results += future.result()
        except BaseException:
            stopped.set()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return results
