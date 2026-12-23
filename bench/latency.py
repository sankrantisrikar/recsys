"""Time one request, stage by stage, on the largest snapshot. One thread of Python, everyone with a history once.

  python -m bench.latency      writes results/latency.json
"""
from __future__ import annotations

import os
import time

import numpy as np

from bench.common import RESULTS, about, between, periods, save, snapshot
from recsys.data import load_films, load_ratings
from recsys.pipeline import MIN_HISTORY, Pipeline, Settings, load_weights
from recsys.retrieve import best_first


def milliseconds(function) -> float:
    start = time.perf_counter()
    function()
    return (time.perf_counter() - start) * 1000


def main() -> None:
    started, load = time.time(), os.getloadavg()[0]
    period = between((2018, 2018))[-1]
    snap = snapshot(load_ratings(), load_films(), period)
    start = time.perf_counter()
    pipeline = Pipeline(snap, Settings.chosen(), load_weights()[periods()[period][0]])
    fit_seconds = time.perf_counter() - start
    people = [user for user in snap.users if len(snap.history(user)) >= MIN_HISTORY]
    timings = {name: [] for name in ("popular", "neighbours", "factors", "factors, scan only", "whole pipeline")}
    vectors = pipeline.sources["factors"].film_vectors
    pipeline.recommend(snap.history(people[0]))  # warm the caches once
    for user in people:
        history = snap.history(user)
        for name in ("popular", "neighbours", "factors"):
            source = pipeline.sources[name]
            timings[name].append(milliseconds(lambda s=source, h=history: best_first(s.scores(h), h.item)))
        timings["factors, scan only"].append(milliseconds(lambda: vectors @ vectors[0]))
        timings["whole pipeline"].append(milliseconds(lambda h=history: pipeline.recommend(h)))
    save(RESULTS / "latency.json", {
        "about": about(started, load) | {"workers": 1}, "quarter": periods()[period][0], "films": snap.size,
        "requests": len(people), "fit_seconds": fit_seconds,
        "median_history": float(np.median([len(snap.history(user)) for user in people])),
        "milliseconds": {name: dict(zip(("p50", "p95", "max"), np.percentile(v, [50, 95, 100]).tolist(), strict=True))
                         for name, v in timings.items()}})


if __name__ == "__main__":
    main()
