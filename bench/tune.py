"""Choose every setting on the validation quarters, 2005 to 2009. Never reads a rating from 2010 or later.

  python -m bench.tune      writes recsys/settings.json and results/tuning.json
"""
from __future__ import annotations

import itertools
import os
import time
from dataclasses import asdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from bench.common import RESULTS, VALIDATION, WARM_UP, about, between, cases_in, periods, run_all, save, snapshot
from recsys.data import load_films, load_ratings, quarter_start
from recsys.metrics import ndcg, per_person, variety
from recsys.pipeline import SETTINGS_FILE, Pipeline, Settings
from recsys.rank import TrainingList, fit_weights
from recsys.rerank import diversify
from recsys.retrieve import Factorization, ItemNeighbours, Popularity, best_first

GRIDS = {
    "popular": (Popularity, {"years": [None, 5, 2, 1, 0.5]}),
    "neighbours": (ItemNeighbours, {"signal": ["all", "liked"], "k": [10, 50, 100_000], "shrink": [0, 10, 50]}),
    "factors": (Factorization, {"signal": ["all", "liked"], "factors": [8, 16, 32], "alpha": [2, 10, 40],
                                "reg": [1, 10, 50]}),
}
PENALTIES = [0.0001, 0.001, 0.01, 0.1]
STRENGTHS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
KEEP = 0.95  # diversity may cost at most 5% of validation NDCG@10


def combinations(grid: dict) -> list[dict]:
    return [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]


def validation_data():
    ratings = load_ratings()
    return ratings.where(ratings.time < quarter_start(VALIDATION[1] + 1, 1)), load_films()


def score_sources(period: int) -> tuple[list[int], dict[str, list[list[float]]]]:
    """NDCG@10 of every setting of every source, for each case in one quarter."""
    ratings, films = validation_data()
    snap = snapshot(ratings, films, period)
    cases = cases_in(ratings, snap, periods()[period][2])
    histories = [snap.history(case.user) for case in cases]
    scores = {}
    for name, (model, grid) in GRIDS.items():
        scores[name] = []
        for options in combinations(grid):
            fitted = model(snap, **options)
            scores[name].append([ndcg(best_first(fitted.scores(h), h.item), c.liked, c.total)
                                 for h, c in zip(histories, cases, strict=True)])
    return [case.user for case in cases], scores


def collect_lists(period: int, settings: Settings) -> list[dict]:
    """The candidates, features and labels the ranker trains or is scored on, for one quarter."""
    ratings, films = validation_data()
    snap = snapshot(ratings, films, period)
    pipeline = Pipeline(snap, settings)
    found = []
    for case in cases_in(ratings, snap, periods()[period][2]):
        got = pipeline.retrieve(snap.history(case.user))
        liked = np.isin(got.candidates, case.liked)
        found.append({"period": period, "user": case.user, "list": TrainingList(got.x, liked), "total": case.total,
                      "genres": snap.genres[got.candidates]})
    return found


def boosted_scorer(lists: list[TrainingList]):
    x, y = np.vstack([one.x for one in lists]), np.concatenate([one.liked for one in lists])
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=50,
                                           early_stopping=False, random_state=0).fit(x, y)
    return lambda x: model.predict_proba(x)[:, 1]


def linear_scorer(lists: list[TrainingList], penalty: float):
    weights = fit_weights(lists, penalty)
    return lambda x: x @ weights


def walk(found: list[dict], fit) -> list[tuple[dict, np.ndarray]]:
    """Score each validation quarter with a ranker that saw only earlier quarters."""
    scored = []
    for period in between(VALIDATION):
        now = [one for one in found if one["period"] == period]
        if now:
            score = fit([one["list"] for one in found if one["period"] < period])
            scored += [(one, score(one["list"].x)) for one in now]
    return scored


def person_mean(users, values) -> float:
    return float(per_person(np.array(users), np.array(values)).mean())


def ndcg_of(scored) -> float:
    return person_mean([one["user"] for one, _ in scored], [
        ndcg(np.argsort(-s, kind="stable"), np.flatnonzero(one["list"].liked), one["total"]) for one, s in scored])


def diversity_row(scored, strength: float) -> dict:
    users, quality, varied = [], [], []
    for one, scores in scored:
        order = np.argsort(-scores, kind="stable")
        picks = order[diversify(scores[order], one["genres"][order], strength, 10)[0]]
        users.append(one["user"])
        quality.append(ndcg(picks, np.flatnonzero(one["list"].liked), one["total"]))
        varied.append(variety(one["genres"][picks]))
    return {"strength": strength, "ndcg": person_mean(users, quality), "variety": person_mean(users, varied)}


def main() -> None:
    started, load = time.time(), os.getloadavg()[0]
    results = run_all(score_sources, [(period,) for period in between(VALIDATION)])
    users = [user for found, _ in results for user in found]
    report, best = {}, {}
    for name, (_, grid) in GRIDS.items():
        rows = [{**options, "ndcg": person_mean(users, [v for _, s in results for v in s[name][k]])}
                for k, options in enumerate(combinations(grid))]
        report[name] = sorted(rows, key=lambda row: -row["ndcg"])
        best[name] = {key: value for key, value in report[name][0].items() if key != "ndcg"}
        print(name, report[name][0])

    settings = Settings(**best)
    found = [one for lists in run_all(collect_lists, [(p, settings) for p in between((WARM_UP[0], VALIDATION[1]))])
             for one in lists]
    linear = {penalty: walk(found, lambda lists, p=penalty: linear_scorer(lists, p)) for penalty in PENALTIES}
    report["ranker"] = [{"ranker": "linear", "penalty": p, "ndcg": ndcg_of(s)} for p, s in linear.items()]
    settings.penalty = max(report["ranker"], key=lambda row: row["ndcg"])["penalty"]
    report["ranker"].append({"ranker": "boosted trees", "ndcg": ndcg_of(walk(found, boosted_scorer))})
    merged = [(one, -np.arange(len(one["list"].liked), dtype=float)) for one, _ in linear[settings.penalty]]
    report["ranker"].append({"ranker": "none (merged order)", "ndcg": ndcg_of(merged)})
    print(*report["ranker"], sep="\n")

    rows = [diversity_row(linear[settings.penalty], strength) for strength in STRENGTHS]
    settings.strength = max(row["strength"] for row in rows if row["ndcg"] >= KEEP * rows[0]["ndcg"])
    report["diversity"] = rows
    print(*rows, sep="\n")

    where = about(started, load)
    size = {"cases": len(users), "people": len(set(users)), "quarters": len(between(VALIDATION))}
    save(RESULTS / "tuning.json", {"about": where, "validation": size, "chosen": asdict(settings), **report})
    save(SETTINGS_FILE, {"chosen_on": "validation quarters 2005 Q1 to 2009 Q4, by bench/tune.py",
                         "settings": asdict(settings)})


if __name__ == "__main__":
    main()
