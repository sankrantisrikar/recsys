"""Diversity: pick films one at a time, each time taking a little off films like those already picked."""
from __future__ import annotations

import numpy as np

POOL = 50  # only the best 50 may enter the final list


def genre_similarity(genres: np.ndarray) -> np.ndarray:
    """Jaccard similarity: shared genres over all genres of the two films."""
    shared = genres @ genres.T
    count = genres.sum(axis=1)
    return shared / np.maximum(count[:, None] + count - shared, 1)


def diversify(scores: np.ndarray, genres: np.ndarray, strength: float, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Maximal marginal relevance (Carbonell and Goldstein 1998).

    `scores` and `genres` must already be sorted best first. Returns the picked positions, and how similar each pick was
    to its closest film picked earlier.
    """
    scores, genres = scores[:POOL], genres[:POOL]
    spread = scores[0] - scores[-1]
    relevance = (scores - scores[-1]) / spread if spread > 0 else np.ones(len(scores))
    similar = genre_similarity(genres)
    closest = np.zeros(len(scores))
    left = np.ones(len(scores), dtype=bool)
    picks, overlap = [], []
    for _ in range(min(length, len(scores))):
        value = np.where(left, (1 - strength) * relevance - strength * closest, -np.inf)
        best = int(np.argmax(value))
        picks.append(best)
        overlap.append(closest[best])
        left[best] = False
        closest = np.maximum(closest, similar[best])
    return np.array(picks, dtype=int), np.array(overlap)
