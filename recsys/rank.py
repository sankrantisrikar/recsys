"""The learned ranker: nine features, one weight each, trained so that liked films rise within their list."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from .data import History, Snapshot

FEATURES = {
    "neighbours": "rated by the same people as films in the history",
    "factors": "fits the taste vector",
    "recent": "popular lately",
    "all_time": "popular over all time",
    "rating": "highly rated by everyone",
    "genre_share": "a genre they rate often",
    "genre_taste": "a genre they rate higher than others",
    "age": "an older film",
    "year_gap": "from a different era than their usual films",
}
PRIOR_RATINGS = 10  # how many average ratings to mix in before trusting a film's or genre's own average


@dataclass(frozen=True)
class FilmFacts:
    """Per-film numbers that are the same for everyone at this cutoff."""
    log_count: np.ndarray
    mean_rating: np.ndarray
    year: np.ndarray
    log_age: np.ndarray
    genres: np.ndarray  # each row sums to 1, or 0 if the film has no genre

    @classmethod
    def of(cls, snap: Snapshot) -> FilmFacts:
        count = np.bincount(snap.item, minlength=snap.size)
        total = np.bincount(snap.item, snap.ratings.stars, minlength=snap.size)
        overall = snap.ratings.stars.mean()
        years = np.array([film.year or np.nan for film in snap.films], dtype=float)
        years = np.where(np.isnan(years), np.nanmedian(years), years)
        now = 1970 + snap.cutoff / (365.25 * 86400)
        return cls(np.log1p(count), (total + PRIOR_RATINGS * overall) / (count + PRIOR_RATINGS), years,
                   np.log1p(np.maximum(now - years, 0)), snap.genres / np.maximum(snap.genres.sum(1, keepdims=True), 1))


def features(facts: FilmFacts, history: History, items: np.ndarray, rank_of: dict[str, np.ndarray]) -> np.ndarray:
    """One row per candidate, one column per entry of FEATURES, scaled within this list."""
    mine = facts.genres[history.item]
    share = mine.mean(axis=0)
    taste = mine.T @ (history.stars - history.stars.mean()) / (mine.sum(axis=0) + PRIOR_RATINGS)
    columns = {
        "neighbours": -np.log(rank_of["neighbours"][items]),
        "factors": -np.log(rank_of["factors"][items]),
        "recent": -np.log(rank_of["popular"][items]),
        "all_time": facts.log_count[items],
        "rating": facts.mean_rating[items],
        "genre_share": facts.genres[items] @ share,
        "genre_taste": facts.genres[items] @ taste,
        "age": facts.log_age[items],
        "year_gap": np.abs(facts.year[items] - facts.year[history.item].mean()),
    }
    return scale(np.column_stack([columns[name] for name in FEATURES]))


def scale(table: np.ndarray) -> np.ndarray:
    """Zero is the average of this list, so a contribution reads as "compared with the other candidates"."""
    spread = table.std(axis=0)
    return (table - table.mean(axis=0)) / np.where(spread > 1e-12, spread, 1)


@dataclass(frozen=True)
class TrainingList:
    x: np.ndarray      # candidates by features
    liked: np.ndarray  # True where the person later liked the candidate


def fit_weights(lists: list[TrainingList], penalty: float) -> np.ndarray:
    """Softmax loss: within each list, put probability on the liked films. Convex, so there is one answer."""
    lists = [one for one in lists if one.liked.any()]
    if not lists:
        raise ValueError("The ranker needs at least one list with a liked film in it.")

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        value, slope = penalty * w @ w, 2 * penalty * w
        for one in lists:
            score, target = one.x @ w, one.liked / one.liked.sum()
            value -= target @ log_softmax(score) / len(lists)
            slope = slope - one.x.T @ (target - softmax(score)) / len(lists)
        return value, slope

    return minimize(loss, np.zeros(lists[0].x.shape[1]), jac=True, method="L-BFGS-B").x
