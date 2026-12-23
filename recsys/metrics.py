"""Scores for one list, and honest summaries over people."""
from __future__ import annotations

import numpy as np

from .rerank import genre_similarity


def recall(order: np.ndarray, liked: np.ndarray, total: int, k: int) -> float:
    """Share of all liked films found in the first k. `total` also counts films that could not be recommended."""
    return float(np.isin(order[:k], liked).sum() / total)


def ndcg(order: np.ndarray, liked: np.ndarray, total: int, k: int = 10) -> float:
    """1 if the first k are all hits (or hold every liked film, first). Hits near the top count more."""
    discount = 1 / np.log2(np.arange(2, k + 2))
    hits = np.isin(order[:k], liked)
    return float(hits @ discount[:len(hits)] / discount[:min(total, k)].sum())


def variety(genres: np.ndarray) -> float:
    """Average genre difference between two films in a list. 0: all the same genres. 1: none shared."""
    n = len(genres)
    return float((1 - genre_similarity(genres))[np.triu_indices(n, 1)].mean())


def auc(scores: np.ndarray, liked: np.ndarray) -> float:
    """Chance that a liked film scores above one that was not. 0.5 is guessing. Ties count half."""
    good, bad = scores[liked], scores[~liked]
    return float(((good[:, None] > bad).mean() + (good[:, None] >= bad).mean()) / 2)


def per_person(users: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Average within each person first, so someone tested in 30 quarters still counts once."""
    _, row = np.unique(users, return_inverse=True)
    return np.bincount(row, values) / np.bincount(row)


def interval(values: np.ndarray, draws: int = 10_000, seed: int = 0) -> list[float]:
    """Mean and 95% bootstrap interval, resampling people."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return [float(values.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def sign_flip_p(differences: np.ndarray, draws: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired test: how often would random signs give a mean difference at least this large?"""
    rng = np.random.default_rng(seed)
    flipped = (rng.choice([-1, 1], (draws, len(differences))) * differences).mean(axis=1)
    return float((1 + (np.abs(flipped) >= abs(differences.mean()) - 1e-12).sum()) / (draws + 1))
