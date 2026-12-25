"""`data_synthetic` data/concurrent_calls.py: results keep the job order and a failure stops what has not begun."""

import time

import pytest

from data.concurrent_calls import in_order


def test_results_keep_the_job_order_whatever_finishes_first() -> None:
    def slow_first(job: int) -> int:
        time.sleep(0.03 if job == 0 else 0)
        return job * 10

    reported: list[int] = []
    assert in_order(slow_first, [0, 1, 2, 3], 3, reported.append) == [0, 10, 20, 30] and reported == [0, 1, 2, 3]


def test_a_failure_is_raised_and_the_rest_is_not_begun() -> None:
    begun: list[int] = []

    def work(job: int) -> int:
        begun.append(job)
        if job == 1:
            raise ConnectionError("gone")
        return job

    with pytest.raises(ConnectionError):
        in_order(work, list(range(20)), 1, lambda done: None)
    assert begun == [0, 1]
