"""Run the stages in order for one person: popular, retrieve and merge, rank, diversify."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import Film, History, Ratings, Snapshot
from .rank import FEATURES, FilmFacts, features
from .rerank import diversify
from .retrieve import Factorization, ItemNeighbours, Popularity, best_first, fuse, ranks

MIN_HISTORY = 5
CANDIDATES = 200
SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"
WEIGHTS_FILE = Path(__file__).resolve().parent / "weights.json"


@dataclass
class Settings:
    popular: dict = field(default_factory=lambda: {"years": 1})
    neighbours: dict = field(default_factory=lambda: {"signal": "all", "k": 50, "shrink": 10})
    factors: dict = field(default_factory=lambda: {"signal": "all", "factors": 16, "alpha": 10, "reg": 10})
    penalty: float = 0.01
    strength: float = 0.2

    @classmethod
    def chosen(cls) -> Settings:
        """The values picked on 2005 to 2009 by bench/tune.py."""
        return cls(**json.loads(SETTINGS_FILE.read_text())["settings"])


def load_weights() -> dict[str, np.ndarray]:
    """Ranker weights by quarter name, saved by bench/experiment.py."""
    return {name: np.array(w) for name, w in json.loads(WEIGHTS_FILE.read_text())["weights"].items()}


@dataclass
class Retrieved:
    """Everything known about one person before the ranker runs."""
    orders: dict[str, np.ndarray]    # every unseen film, best first, for each source and for "merged"
    rank_of: dict[str, np.ndarray]   # the same as positions
    candidates: np.ndarray           # the first 200 of the merged order
    x: np.ndarray                    # their features


@dataclass
class Result:
    personal: bool
    stages: dict[str, np.ndarray]    # popular, merged, ranked, final: catalogue positions, best first
    retrieved: Retrieved | None = None
    scores: np.ndarray | None = None   # ranker scores, in the order of stages["ranked"]
    overlap: np.ndarray | None = None  # genre overlap of each final pick with an earlier pick


class Pipeline:
    """Models fitted on one snapshot. `weights` must come from quarters that ended by the snapshot's cutoff."""

    def __init__(self, snap: Snapshot, settings: Settings, weights: np.ndarray | None = None):
        self.snap, self.settings, self.weights = snap, settings, weights
        self.sources = {
            "popular": Popularity(snap, **settings.popular),
            "neighbours": ItemNeighbours(snap, **settings.neighbours),
            "factors": Factorization(snap, **settings.factors),
        }
        self.facts = FilmFacts.of(snap)

    @classmethod
    def at(cls, ratings: Ratings, films: dict[int, Film], cutoff: int, settings: Settings,
           weights: np.ndarray | None = None) -> Pipeline:
        return cls(Snapshot(ratings, films, cutoff), settings, weights)

    def retrieve(self, history: History) -> Retrieved:
        size = self.snap.size
        orders = {name: best_first(source.scores(history), history.item) for name, source in self.sources.items()}
        rank_of = {name: ranks(order, size) for name, order in orders.items()}
        orders["merged"] = best_first(fuse(list(rank_of.values())), history.item)
        candidates = orders["merged"][:CANDIDATES]
        return Retrieved(orders, rank_of, candidates, features(self.facts, history, candidates, rank_of))

    def recommend(self, history: History, strength: float | None = None, length: int = 10) -> Result:
        if len(history) < MIN_HISTORY:
            popular = best_first(self.sources["popular"].scores(history), history.item)
            return Result(False, {"popular": popular, "final": popular[:length]})
        if self.weights is None:
            raise ValueError("This pipeline has no ranker weights.")
        got = self.retrieve(history)
        scores = got.x @ self.weights
        order = np.argsort(-scores, kind="stable")
        ranked = got.candidates[order]
        strength = self.settings.strength if strength is None else strength
        picks, overlap = diversify(scores[order], self.snap.genres[ranked], strength, length)
        stages = {"popular": got.orders["popular"], "merged": got.orders["merged"], "ranked": ranked,
                  "final": ranked[picks]}
        return Result(True, stages, got, scores[order], overlap)

    def reasons(self, result: Result, item: int) -> dict[str, float]:
        """How much each feature adds to a film's score, compared with the average candidate. They sum to the score."""
        row = result.retrieved.x[result.retrieved.candidates == item][0]
        return dict(zip(FEATURES, (row * self.weights).tolist(), strict=True))

    def because(self, history: History, item: int, count: int = 3) -> list[tuple[int, float]]:
        """The films in the history that are most similar to this one."""
        similar = self.sources["neighbours"].similarity_to(history.item)[item]
        best = np.argsort(-similar, kind="stable")[:count]
        return [(int(history.item[k]), float(similar[k])) for k in best if similar[k] > 0]
