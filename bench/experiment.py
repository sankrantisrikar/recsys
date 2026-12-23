"""The test: 2010 to September 2018, with every setting frozen by bench/tune.py.

  python -m bench.experiment      writes results/experiment.json and recsys/weights.json
"""
from __future__ import annotations

import os
import time
from collections import defaultdict

import numpy as np

from bench.common import (
    MIN_HISTORY,
    RESULTS,
    TEST,
    WARM_UP,
    Case,
    about,
    between,
    cases_in,
    periods,
    run_all,
    save,
    snapshot,
)
from recsys.data import LIKED, YEAR_SECONDS, Ratings, Snapshot, load_films, load_ratings, sitting_ids
from recsys.metrics import auc, interval, ndcg, per_person, recall, sign_flip_p, variety
from recsys.pipeline import CANDIDATES, WEIGHTS_FILE, Pipeline, Settings
from recsys.rank import FEATURES, TrainingList, fit_weights
from recsys.retrieve import Factorization, ItemNeighbours, best_first

DEPTHS = [50, 100, 200, 300]
STAGES = ["popular", "neighbours", "factors", "merged", "ranked", "final"]
SOURCES = ["popular", "neighbours", "factors", "merged"]
HISTORY_SLICES = {"5 to 49": (5, 50), "50 to 199": (50, 200), "200 or more": (200, 10**9)}
FILM_SLICES = {"1 to 4": (1, 5), "5 to 19": (5, 20), "20 or more": (20, 10**9)}
COMPARISONS = [("ranked", "popular", "main"), ("ranked", "merged", "second"), ("merged", "popular", "extra"),
               ("neighbours", "popular", "extra"), ("factors", "popular", "extra"), ("final", "ranked", "extra"),
               ("final", "popular", "extra")]
SHUFFLES = 100


def training_lists(period: int) -> list[tuple[int, TrainingList]]:
    ratings, films = load_ratings(), load_films()
    snap = snapshot(ratings, films, period)
    pipeline = Pipeline(snap, Settings.chosen())
    lists = []
    for case in cases_in(ratings, snap, periods()[period][2]):
        got = pipeline.retrieve(snap.history(case.user))
        lists.append((case.user, TrainingList(got.x, np.isin(got.candidates, case.liked))))
    return lists


def score_case(pipeline: Pipeline, case: Case, leaky: np.ndarray, shuffled: dict) -> dict:
    snap = pipeline.snap
    history = snap.history(case.user)
    result = pipeline.recommend(history)
    orders = {**result.retrieved.orders, "ranked": result.stages["ranked"], "final": result.stages["final"]}
    tops = {name: orders[name][:10] for name in STAGES}
    inside = np.intersect1d(result.retrieved.candidates, case.liked)
    popular_inside = orders["popular"][np.isin(orders["popular"], result.retrieved.candidates)]
    count = np.bincount(snap.item, minlength=snap.size)
    row = {
        "user": case.user, "history": case.history_size,
        "tops": {name: snap.catalogue[top].tolist() for name, top in tops.items()},
        "ndcg": {name: ndcg(orders[name], case.liked, case.total) for name in STAGES},
        "recall10": {name: recall(orders[name], case.liked, case.total, 10) for name in STAGES},
        "variety": {name: variety(snap.genres[top]) for name, top in tops.items()},
        "candidate_recall": {name: [recall(orders[name], case.liked, case.total, k) for k in DEPTHS]
                             for name in SOURCES},
        "known": len(case.liked) / case.total,
        "best_possible": ndcg(np.r_[inside, np.setdiff1d(result.retrieved.candidates, inside)], case.liked, case.total),
        "liked_by_count": {label: [int(np.isin(case.liked[keep], result.retrieved.candidates).sum()), int(keep.sum())]
                           for label, (low, high) in FILM_SLICES.items()
                           for keep in [(count[case.liked] >= low) & (count[case.liked] < high)]},
        "unknown": case.total - len(case.liked),
        "controls": {name: {"ndcg": ndcg(order, case.liked, case.total),
                            "recall200": recall(order, case.liked, case.total, CANDIDATES)}
                     for name, scores in {"future_popular": leaky, **{name: model.scores(history)
                                                                      for name, model in shuffled.items()}}.items()
                     for order in [best_first(scores, history.item)]},
    }
    if len(inside):  # ranking quality given the candidates: only films the ranker could have moved
        row["inside"] = {name: ndcg(order, inside, len(inside))
                         for name, order in {"popular": popular_inside, "merged": result.retrieved.candidates,
                                             "ranked": orders["ranked"]}.items()}
    return row


def test_quarter(period: int, weights: np.ndarray) -> dict:
    ratings, films = load_ratings(), load_films()
    name, start, end = periods()[period]
    settings = Settings.chosen()
    pipeline = Pipeline(snapshot(ratings, films, period), settings, weights)
    snap = pipeline.snap

    # A planted leak: the same five-year count as the baseline, but the window ends after the test quarter.
    peek = ratings.film[(ratings.time < end) & (ratings.time >= end - settings.popular["years"] * YEAR_SECONDS)
                        & np.isin(ratings.film, snap.catalogue)]
    leaky = np.bincount(np.searchsorted(snap.catalogue, peek), minlength=snap.size).astype(float)
    past = snap.ratings
    mixed = Ratings(np.random.default_rng(period).permutation(past.user), past.film, past.stars, past.time)
    mixed_snap = Snapshot(mixed, films, start)
    shuffled = {"neighbours_shuffled_people": ItemNeighbours(mixed_snap, **settings.neighbours),
                "factors_shuffled_people": Factorization(mixed_snap, **settings.factors)}

    rows = [score_case(pipeline, case, leaky, shuffled) for case in cases_in(ratings, snap, end)]
    new_people = []
    for case in cases_in(ratings, snap, end, smallest=0):
        if case.history_size < MIN_HISTORY:
            top = pipeline.recommend(snap.history(case.user)).stages["popular"]
            new_people.append({"user": case.user, "history": case.history_size,
                               "ndcg": ndcg(top, case.liked, case.total),
                               "recall10": recall(top, case.liked, case.total, 10)})
    return {"quarter": name, "catalogue": snap.size, "rows": rows, "new_people": new_people}


def sitting_overlap(ratings: Ratings) -> dict:
    """How much of each test sits in the same sitting as that person's training ratings."""
    sitting = sitting_ids(ratings)
    counts = np.zeros(2)
    people = set()
    for period in between(TEST):
        _, start, end = periods()[period]
        before, now = ratings.time < start, (ratings.time >= start) & (ratings.time < end) & (ratings.stars >= LIKED)
        users, sizes = np.unique(ratings.user[before], return_counts=True)
        now &= np.isin(ratings.user, users[sizes >= MIN_HISTORY])
        same = now & np.isin(sitting, sitting[before])
        counts += same.sum(), now.sum()
        people |= set(ratings.user[same].tolist())
    train, test = usual_split(ratings)
    mask = np.isin(sitting[test], sitting[train])
    return {"walk_forward": {"same_sitting": int(counts[0]), "liked": int(counts[1]), "people": len(people)},
            "usual_split": {"same_sitting": int(mask.sum()), "ratings": int(test.sum()),
                            "people": len(set(ratings.user[test][mask].tolist())),
                            "people_total": len(set(ratings.user.tolist()))}}


def usual_split(ratings: Ratings) -> tuple[np.ndarray, np.ndarray]:
    """Each person's first 80% of ratings for training and last 20% for testing, whatever the calendar says."""
    train = np.zeros(len(ratings), dtype=bool)
    for user in np.unique(ratings.user):
        mine = np.flatnonzero(ratings.user == user)  # already in time order
        train[mine[:int(0.8 * len(mine))]] = True
    return train, ~train


def usual_split_scores(test_people: set[int]) -> dict:
    """What the common evaluation would have reported for the same models and settings.

    `test_people` are the returning people of the main test. The common split tests almost everyone, so its result is
    also given for three groups: those people, people whose whole history is one sitting, and the rest.
    """
    ratings, films = load_ratings(), load_films()
    train, test = usual_split(ratings)
    settings = Settings.chosen()
    snap = Snapshot(ratings.where(train), films, int(ratings.time.max()) + 1)
    pipeline = Pipeline(snap, settings)
    users, scores = [], defaultdict(list)
    held = ratings.where(test & (ratings.stars >= LIKED))
    for user in np.unique(held.user):
        films_liked = held.film[held.user == user]
        liked = np.array([snap.position[f] for f in films_liked.tolist() if f in snap.position], dtype=int)
        orders = pipeline.retrieve(snap.history(user)).orders
        users.append(user)
        for name in SOURCES:
            scores[name].append(ndcg(orders[name], liked, len(films_liked)))
    users, table = np.array(users), {name: np.array(v) for name, v in scores.items()}

    def report(keep: np.ndarray) -> dict:
        return {"people": int(keep.sum()), "ndcg": {name: interval(v[keep]) for name, v in table.items()},
                "over_popular": {name: compare(users[keep], table[name][keep], table["popular"][keep])
                                 for name in SOURCES[1:]}}

    sitting = sitting_ids(ratings)
    pairs = np.unique(np.column_stack([ratings.user, sitting]), axis=0)
    once = np.isin(users, np.flatnonzero(np.bincount(pairs[:, 0]) == 1))
    main = np.isin(users, list(test_people))
    same = np.isin(sitting, sitting[train])
    groups = {"everyone": np.ones(len(users), dtype=bool), "same_people_as_main_test": main,
              "one_sitting_only": once & ~main, "everyone_else": ~once & ~main}
    return {name: report(keep) | {"test_ratings_in_a_training_sitting": same[test & np.isin(ratings.user, users[keep])
                                                                             ].mean()}
            for name, keep in groups.items()}


def compare(users: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    gaps = per_person(users, first - second)
    return {"difference": interval(gaps), "p": sign_flip_p(gaps),
            "people_better_same_worse": [int((gaps > 1e-12).sum()), int((np.abs(gaps) <= 1e-12).sum()),
                                         int((gaps < -1e-12).sum())]}


def shuffled_labels(lists: dict[int, list]) -> dict:
    """Train on lists from before 2010 with the labels mixed up, then score the test lists. Chance is 0.5."""
    train = [one for period in between((WARM_UP[0], TEST[0] - 1)) for _, one in lists[period]]
    test = [(user, one) for period in between(TEST) for user, one in lists[period]
            if one.liked.any() and not one.liked.all()]
    users, penalty = np.array([user for user, _ in test]), Settings.chosen().penalty

    def test_auc(training: list[TrainingList]) -> float:
        weights = fit_weights(training, penalty)
        return float(per_person(users, np.array([auc(one.x @ weights, one.liked) for _, one in test])).mean())

    rng = np.random.default_rng(0)
    values = np.array([test_auc([TrainingList(one.x, rng.permutation(one.liked)) for one in train])
                       for _ in range(SHUFFLES)])
    return {"real_labels_auc": test_auc(train), "shuffles": SHUFFLES, "shuffled_auc_mean": values.mean(),
            "shuffled_auc_standard_error": values.std(ddof=1) / np.sqrt(SHUFFLES),
            "shuffled_auc_range": [values.min(), values.max()]}


def summarise(quarters_: list[dict]) -> dict:
    rows = [row for quarter in quarters_ for row in quarter["rows"]]
    users = np.array([row["user"] for row in rows])

    def column(group: str, name: str) -> np.ndarray:
        return np.array([row[group][name] for row in rows])

    def person_interval(values: np.ndarray, keep=slice(None)) -> list[float]:
        return interval(per_person(users[keep], np.asarray(values, dtype=float)[keep]))

    catalogue = np.unique(np.concatenate([row["tops"][name] for row in rows for name in STAGES]))
    last_catalogue = max(quarter["catalogue"] for quarter in quarters_)
    stages = {name: {
        "ndcg": person_interval(column("ndcg", name)), "recall10": person_interval(column("recall10", name)),
        "variety": person_interval(column("variety", name)),
        "distinct_films": len({film for row in rows for film in row["tops"][name]}),
    } for name in STAGES}
    sizes = np.array([row["history"] for row in rows])
    inside = [k for k, row in enumerate(rows) if "inside" in row]
    slices = {}
    for label, (low, high) in HISTORY_SLICES.items():
        keep = (sizes >= low) & (sizes < high)
        slices[label] = {"cases": int(keep.sum()), "people": len(set(users[keep])),
                         "ndcg": {name: person_interval(column("ndcg", name), keep) for name in STAGES}}
    new = [row for quarter in quarters_ for row in quarter["new_people"]]
    new_users = np.array([row["user"] for row in new])
    films = {label: np.sum([row["liked_by_count"][label] for row in rows], axis=0).tolist() for label in FILM_SLICES}
    return {
        "test": {"cases": len(rows), "people": len(set(users)), "quarters": len(quarters_),
                 "liked_films": int(sum(sum(n for _, n in row["liked_by_count"].values()) + row["unknown"]
                                        for row in rows)),
                 "catalogue_first_and_last": [quarters_[0]["catalogue"], last_catalogue],
                 "distinct_films_shown_by_any_stage": len(catalogue)},
        "stages": stages,
        "comparisons": [{"first": a, "second": b, "role": role,
                         **compare(users, column("ndcg", a), column("ndcg", b))} for a, b, role in COMPARISONS],
        "candidates": {"depths": DEPTHS, "budget": CANDIDATES,
                       "recall": {name: [person_interval(np.array([row["candidate_recall"][name][k] for row in rows]))
                                         for k in range(len(DEPTHS))] for name in SOURCES},
                       "merged_minus_popular_at_budget": compare(
                           users, *(np.array([row["candidate_recall"][name][DEPTHS.index(CANDIDATES)] for row in rows])
                                    for name in ("merged", "popular"))),
                       "ceiling_known_films": person_interval([row["known"] for row in rows])},
        "ranking_inside_candidates": {
            "cases": len(inside), "people": len(set(users[inside])),
            "ndcg": {name: interval(per_person(users[inside], np.array([rows[k]["inside"][name] for k in inside])))
                     for name in ("popular", "merged", "ranked")},
            "best_possible_overall_ndcg": person_interval([row["best_possible"] for row in rows])},
        "by_history": slices,
        "new_people": {"cases": len(new), "people": len(set(new_users)),
                       "no_history": sum(row["history"] == 0 for row in new),
                       "ndcg": interval(per_person(new_users, np.array([row["ndcg"] for row in new]))),
                       "recall10": interval(per_person(new_users, np.array([row["recall10"] for row in new])))},
        "liked_films_reaching_candidates_by_earlier_ratings": {
            "0 (unknown film)": [0, int(sum(row["unknown"] for row in rows))], **films},
        "controls": {name: {metric: person_interval([row["controls"][name][metric] for row in rows])
                            for metric in ("ndcg", "recall200")} for name in rows[0]["controls"]},
    }


def main() -> None:
    started, load = time.time(), os.getloadavg()[0]
    every = between((WARM_UP[0], TEST[1]))
    lists = dict(zip(every, run_all(training_lists, [(period,) for period in every]), strict=True))
    settings = Settings.chosen()
    weights = {period: fit_weights([one for p in every if p < period for _, one in lists[p]], settings.penalty)
               for period in between(TEST)}
    quarters_ = run_all(test_quarter, [(period, weights[period]) for period in between(TEST)])
    people = {row["user"] for quarter in quarters_ for row in quarter["rows"]}
    summary = {**summarise(quarters_), "usual_split": usual_split_scores(people),
               "sittings": sitting_overlap(load_ratings()),
               "shuffled_labels": shuffled_labels(lists)}
    save(RESULTS / "experiment.json", {"about": about(started, load), **summary})
    save(WEIGHTS_FILE, {"meaning": "ranker weights for each test quarter, learned only from earlier quarters",
                        "features": list(FEATURES), "weights": {periods()[p][0]: w for p, w in weights.items()}})


if __name__ == "__main__":
    main()
