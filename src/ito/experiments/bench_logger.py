# bench_logger.py
from __future__ import annotations

import csv
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class Timer:
    start: float
    end: Optional[float] = None

    def __call__(self) -> float:
        """Allow Timer() to return elapsed seconds."""
        return self.elapsed

    @property
    def elapsed(self) -> float:
        if self.end is None:
            return time.perf_counter() - self.start
        return self.end - self.start



@contextmanager
def timed() -> Timer:
    """
    Context manager to measure elapsed wall time.

    Usage:
        with timed() as t:
            ...
        print(t.elapsed)
    """
    t = Timer(start=time.perf_counter())
    try:
        yield t
    finally:
        t.end = time.perf_counter()


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def append_sample_inference_row(
    csv_path: str,
    *,
    name: str,
    total_sample_steps: int,
    chunk_steps: int,
    time_taken_sec: float,
    generator_limit_reached: bool,
) -> None:
    """
    Append one benchmark row with the fixed schema:
    seq,total_sample_steps,chunk_steps,time_taken_sec,generator_limit_reached

    generator_limit_reached is written as 'y' or 'n'.
    """
    _ensure_parent_dir(csv_path)

    fieldnames = [
        "seq",
        "total_sample_steps",
        "chunk_steps",
        "time_taken_sec",
        "generator_limit_reached",
    ]

    row = {
        "seq": str(name),
        "total_sample_steps": int(total_sample_steps),
        "chunk_steps": int(chunk_steps),
        "time_taken_sec": float(time_taken_sec),
        "generator_limit_reached": "y" if bool(generator_limit_reached) else "n",
    }

    file_exists = os.path.exists(csv_path)
    write_header = (not file_exists) or (os.path.getsize(csv_path) == 0)

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
