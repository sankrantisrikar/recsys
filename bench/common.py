"""Shared by the benchmarks: walking through the quarters, running in parallel, and recording where it ran."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config

from recsys.data import LIKED, Film, Ratings, Snapshot, quarters
from recsys.pipeline import MIN_HISTORY

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WORKERS = 3
WARM_UP, VALIDATION, TEST = (2000, 2004), (2005, 2009), (2010, 2018)


@dataclass(frozen=True)
class Case:
    """One person in one quarter, and the films they rated 4 or more in it."""
    user: int
    history_size: int
    liked: np.ndarray  # catalogue positions; films unknown at the cutoff are missing here
    total: int         # all liked films, including the unknown ones


def periods() -> list[tuple[str, int, int]]:
    return quarters(WARM_UP[0], TEST[1])[:-1]  # the data ends in September 2018


def between(years: tuple[int, int]) -> list[int]:
    return [k for k, (name, _, _) in enumerate(periods()) if years[0] <= int(name[:4]) <= years[1]]


def cases_in(ratings: Ratings, snap: Snapshot, end: int, smallest: int = MIN_HISTORY) -> list[Case]:
    window = ratings.where((ratings.time >= snap.cutoff) & (ratings.time < end) & (ratings.stars >= LIKED))
    before = dict(zip(*np.unique(snap.ratings.user, return_counts=True), strict=True))
    cases = []
    for user in np.unique(window.user):
        size = int(before.get(user, 0))
        if size < smallest:
            continue
        films = window.film[window.user == user]
        known = [snap.position[f] for f in films.tolist() if f in snap.position]
        cases.append(Case(int(user), size, np.array(known, dtype=int), len(films)))
    return cases


def snapshot(ratings: Ratings, films: dict[int, Film], period: int) -> Snapshot:
    return Snapshot(ratings, films, periods()[period][1])


def run_all(function, jobs: list[tuple]) -> list:
    with parallel_config("loky", inner_max_num_threads=1):
        return Parallel(n_jobs=WORKERS)(delayed(function)(*job) for job in jobs)


def shell(*command: str) -> str:
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def about(started: float, load_before: float) -> dict:
    changed = shell("git", "status", "--porcelain", "--", "recsys", "bench", "data")
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": shell("git", "rev-parse", "--short", "HEAD") + (" plus uncommitted changes" if changed else ""),
        "machine": f"{shell('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor()}, "
                   f"{os.cpu_count()} cores, {platform.system()} {platform.release()}",
        "python": platform.python_version(), "numpy": version("numpy"), "scipy": version("scipy"),
        "workers": WORKERS, "seconds": round(time.time() - started),
        "load_average_before_and_after": [round(load_before, 1), round(os.getloadavg()[0], 1)],
    }


def save(path: Path, body: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(body, indent=1, default=lambda value: value.tolist()) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
