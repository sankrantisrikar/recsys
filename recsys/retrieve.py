"""Three ways to score every film for one person: popularity, item neighbours, matrix factorization."""
from __future__ import annotations

import numpy as np

from .data import YEAR_SECONDS, History, Snapshot, signal_mask

RRF_CONSTANT = 60  # the usual value from Cormack et al. 2009; not tuned


class Popularity:
    """Count ratings, either all of them or those from the last few years."""

    def __init__(self, snap: Snapshot, years: float | None):
        total = np.bincount(snap.item, minlength=snap.size)
        if years is None:
            self.score = total.astype(float)
            return
        recent = snap.ratings.time >= snap.cutoff - years * YEAR_SECONDS
        # The all-time count only breaks ties between films with equal recent counts.
        self.score = np.bincount(snap.item[recent], minlength=snap.size) + total / (total.max() + 1)

    def scores(self, history: History) -> np.ndarray:
        return self.score


class ItemNeighbours:
    """A film scores high if the people who rated it also rated films in this person's history.

    Similarity is the cosine between two films' columns of raters, shrunk towards 0 when few people rated either.
    A film's score is the sum over its `k` most similar films in the history.
    """

    def __init__(self, snap: Snapshot, signal: str, k: int, shrink: float):
        self.signal, self.k, self.shrink = signal, k, shrink
        self.matrix = snap.matrix(signal).tocsc()
        self.norm = np.sqrt(np.asarray(self.matrix.sum(axis=0)).ravel())

    def similarity_to(self, items: np.ndarray) -> np.ndarray:
        """Every film (rows) against the given films (columns)."""
        together = (self.matrix.T @ self.matrix[:, items]).toarray()
        return together / (self.norm[:, None] * self.norm[items] + self.shrink + 1e-9)

    def scores(self, history: History) -> np.ndarray:
        items = history.item[signal_mask(history.stars, self.signal)]
        if len(items) == 0:
            return np.zeros(len(self.norm))
        similar = self.similarity_to(items)
        if len(items) > self.k:
            similar = np.partition(similar, -self.k, axis=1)[:, -self.k:]
        return similar.sum(axis=1)


class Factorization:
    """Implicit-feedback matrix factorization (Hu, Koren and Volinsky 2008), fitted by alternating least squares.

    Every person and film gets a short vector. A signal counts as a 1 with weight 1 + alpha; everything else is a 0 with
    weight 1. With one side fixed, the best vectors on the other side are the solution of a small linear system.
    """

    def __init__(self, snap: Snapshot, signal: str, factors: int, alpha: float, reg: float, rounds: int = 10):
        self.signal, self.alpha, self.reg = signal, alpha, reg
        matrix = snap.matrix(signal)
        rng = np.random.default_rng(0)
        self.film_vectors = rng.normal(0, 0.1, (snap.size, factors))
        for _ in range(rounds):
            people = self.solve(matrix, self.film_vectors)
            self.film_vectors = self.solve(matrix.T.tocsr(), people)

    def solve(self, matrix, fixed: np.ndarray) -> np.ndarray:
        """Best vector for each row of `matrix`, given the vectors of its columns."""
        n, f = fixed.shape
        outer = (fixed[:, :, None] * fixed[:, None, :]).reshape(n, f * f)
        left = fixed.T @ fixed + self.reg * np.eye(f) + self.alpha * (matrix @ outer).reshape(-1, f, f)
        right = (1 + self.alpha) * (matrix @ fixed)
        return np.linalg.solve(left, right[:, :, None])[:, :, 0]

    def person_vector(self, history: History) -> np.ndarray:
        """Fold in: works for anyone with a history, whether or not they were in the training data."""
        films = self.film_vectors
        liked = films[history.item[signal_mask(history.stars, self.signal)]]
        left = films.T @ films + self.reg * np.eye(films.shape[1]) + self.alpha * liked.T @ liked
        return np.linalg.solve(left, (1 + self.alpha) * liked.sum(axis=0))

    def scores(self, history: History) -> np.ndarray:
        return self.film_vectors @ self.person_vector(history)


def best_first(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """All unseen films from best to worst. Equal scores keep catalogue order, so results never depend on chance."""
    order = np.argsort(-scores, kind="stable")
    return order[~np.isin(order, seen)]


def ranks(order: np.ndarray, size: int) -> np.ndarray:
    """Position of each film in the order, starting at 1. Films not in it get size + 1."""
    result = np.full(size, size + 1)
    result[order] = np.arange(1, len(order) + 1)
    return result


def fuse(rank_lists: list[np.ndarray]) -> np.ndarray:
    """Reciprocal rank fusion: a film near the top of any list gets a high score."""
    return sum(1 / (RRF_CONSTANT + r) for r in rank_lists)
