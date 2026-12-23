"""Load MovieLens and cut it at a moment in time.

A Snapshot is the only thing models ever see. It holds ratings made strictly before its cutoff, and nothing else.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import sparse

FOLDER = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"
LIKED = 4.0
SITTING_GAP = 30 * 60  # a pause longer than this starts a new sitting
YEAR_SECONDS = 365.25 * 86400


@dataclass(frozen=True)
class Ratings:
    """Four columns, one entry per rating, sorted by time."""
    user: np.ndarray
    film: np.ndarray
    stars: np.ndarray
    time: np.ndarray

    def __len__(self) -> int:
        return len(self.user)

    def where(self, keep: np.ndarray) -> Ratings:
        return Ratings(self.user[keep], self.film[keep], self.stars[keep], self.time[keep])


@dataclass(frozen=True)
class Film:
    id: int
    title: str
    year: int | None
    genres: tuple[str, ...]


@dataclass(frozen=True)
class History:
    """What one person had rated before the cutoff. `item` is a position in the snapshot's catalogue."""
    item: np.ndarray
    stars: np.ndarray
    time: np.ndarray

    def __len__(self) -> int:
        return len(self.item)


def load_ratings(folder: Path = FOLDER) -> Ratings:
    table = np.loadtxt(folder / "ratings.csv", delimiter=",", skiprows=1)
    table = table[np.lexsort((table[:, 1], table[:, 0], table[:, 3]))]
    return Ratings(table[:, 0].astype(int), table[:, 1].astype(int), table[:, 2], table[:, 3].astype(int))


def load_films(folder: Path = FOLDER) -> dict[int, Film]:
    films = {}
    with open(folder / "movies.csv", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            year = re.search(r"\((\d{4})\)\s*$", row["title"])
            genres = () if row["genres"].startswith("(") else tuple(row["genres"].split("|"))
            film_id = int(row["movieId"])
            films[film_id] = Film(film_id, row["title"].strip(), int(year[1]) if year else None, genres)
    return films


def quarter_start(year: int, quarter: int) -> int:
    return int(datetime(year, 3 * quarter - 2, 1, tzinfo=UTC).timestamp())


def quarters(first_year: int, last_year: int) -> list[tuple[str, int, int]]:
    """(name, start, end) of every calendar quarter in these years."""
    result = []
    for year in range(first_year, last_year + 1):
        for q in range(1, 5):
            end = quarter_start(year + 1, 1) if q == 4 else quarter_start(year, q + 1)
            result.append((f"{year} Q{q}", quarter_start(year, q), end))
    return result


class Snapshot:
    def __init__(self, ratings: Ratings, films: dict[int, Film], cutoff: int):
        self.cutoff = cutoff
        self.ratings = ratings.where(ratings.time < cutoff)
        self.catalogue, self.item = np.unique(self.ratings.film, return_inverse=True)  # films known at the cutoff
        self.users, self.row = np.unique(self.ratings.user, return_inverse=True)
        self.films = [films[f] for f in self.catalogue]
        self.position = {film: k for k, film in enumerate(self.catalogue.tolist())}
        names = sorted({g for film in self.films for g in film.genres})
        self.genres = np.array([[g in film.genres for g in names] for film in self.films], dtype=float)
        self.genre_names = names

    @property
    def size(self) -> int:
        return len(self.catalogue)

    def history(self, user: int) -> History:
        mine = self.ratings.user == user
        return History(self.item[mine], self.ratings.stars[mine], self.ratings.time[mine])

    def history_from(self, films: list[int], stars: list[float]) -> History:
        """A history typed in by hand. Films nobody had rated before the cutoff are ignored."""
        known = [(self.position[f], s) for f, s in zip(films, stars, strict=True) if f in self.position]
        item = np.array([k for k, _ in known], dtype=int)
        return History(item, np.array([s for _, s in known], dtype=float), np.full(len(item), self.cutoff - 1))

    def matrix(self, signal: str) -> sparse.csr_matrix:
        """People by films, 1 where there is a signal. "liked" keeps only ratings of 4 or more."""
        keep = signal_mask(self.ratings.stars, signal)
        return sparse.csr_matrix((np.ones(keep.sum()), (self.row[keep], self.item[keep])),
                                 shape=(len(self.users), self.size))


def signal_mask(stars: np.ndarray, signal: str) -> np.ndarray:
    return stars >= LIKED if signal == "liked" else np.ones(len(stars), dtype=bool)


def sitting_ids(ratings: Ratings) -> np.ndarray:
    """Number each person's sittings. Two ratings share a sitting if no pause between them exceeds 30 minutes."""
    order = np.lexsort((ratings.time, ratings.user))
    user, time = ratings.user[order], ratings.time[order]
    new = np.r_[True, (user[1:] != user[:-1]) | (np.diff(time) > SITTING_GAP)]
    ids = np.empty(len(ratings), dtype=int)
    ids[order] = np.cumsum(new)
    return ids
