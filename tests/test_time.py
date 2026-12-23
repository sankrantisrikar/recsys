"""Nothing that happens after the cutoff may change anything the system says at the cutoff."""
import numpy as np
import pytest

from bench.common import TEST, Case, between, cases_in, periods, snapshot
from recsys.data import Ratings, Snapshot, sitting_ids
from recsys.pipeline import Pipeline, Settings
from recsys.retrieve import Popularity
from tests.conftest import CUTOFF, WEIGHTS

PEOPLE = 12


def join(a: Ratings, b: Ratings) -> Ratings:
    return Ratings(*(np.concatenate([getattr(a, c), getattr(b, c)]) for c in ("user", "film", "stars", "time")))


def futures(ratings: Ratings) -> dict[str, Ratings]:
    """The same past followed by different futures."""
    rng = np.random.default_rng(0)
    past, later = ratings.where(ratings.time < CUTOFF), ratings.where(ratings.time >= CUTOFF)
    n = len(later)
    return {
        "nothing ever happens again": past,
        "other people rate other films": join(past, Ratings(rng.permutation(later.user), rng.permutation(later.film),
                                                            rng.permutation(later.stars), later.time)),
        "everyone rates one obscure film at the cutoff itself": join(past, Ratings(
            np.arange(1, n + 1), np.full(n, past.film[0]), np.full(n, 5.0), np.full(n, CUTOFF))),
        "old ratings are changed afterwards": join(past, Ratings(past.user, past.film, 5.5 - past.stars,
                                                                 np.full(len(past), CUTOFF + 1))),
    }


def everything_it_says(pipeline: Pipeline) -> list[np.ndarray]:
    said = [pipeline.snap.catalogue]
    for user in pipeline.snap.users[:PEOPLE]:
        result = pipeline.recommend(pipeline.snap.history(user))
        said += [result.stages[name] for name in result.stages]
        if result.personal:
            said += [result.retrieved.candidates, result.retrieved.x, result.scores]
    return said


def same(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("future", ["nothing ever happens again", "other people rate other films",
                                    "everyone rates one obscure film at the cutoff itself",
                                    "old ratings are changed afterwards"])
def test_a_different_future_changes_nothing(ratings, films, pipeline, future):
    other = Pipeline.at(futures(ratings)[future], films, CUTOFF, Settings.chosen(), WEIGHTS)
    assert same(everything_it_says(pipeline), everything_it_says(other))


def test_the_check_above_catches_a_planted_leak(ratings, films, monkeypatch):
    """Let popularity count the whole file. The comparison must now fail, or it proves nothing."""
    def leaky(self, snap, years):
        known = np.isin(self.whole_file.film, snap.catalogue)
        self.score = np.bincount(np.searchsorted(snap.catalogue, self.whole_file.film[known]),
                                 minlength=snap.size).astype(float)

    monkeypatch.setattr(Popularity, "__init__", leaky)
    said = []
    for version in (ratings, futures(ratings)["nothing ever happens again"]):
        monkeypatch.setattr(Popularity, "whole_file", version, raising=False)
        said.append(everything_it_says(Pipeline.at(version, films, CUTOFF, Settings.chosen(), WEIGHTS)))
    assert not same(*said)


def test_the_check_above_catches_an_off_by_one_cutoff(ratings, films, pipeline):
    late = Pipeline.at(futures(ratings)["everyone rates one obscure film at the cutoff itself"], films, CUTOFF + 1,
                       Settings.chosen(), WEIGHTS)
    assert not same(everything_it_says(pipeline), everything_it_says(late))


def test_snapshot_is_strictly_before_the_cutoff(ratings, films):
    moment = int(ratings.time[len(ratings) // 2])  # a moment when a rating was made
    snap = Snapshot(ratings, films, moment)
    assert snap.ratings.time.max() < moment
    assert len(snap.ratings) == (ratings.time < moment).sum()


def test_cases_come_only_from_the_quarter_after_the_cutoff(ratings, films):
    period = between(TEST)[0]
    snap = snapshot(ratings, films, period)
    _, start, end = periods()[period]
    cases = cases_in(ratings, snap, end)
    assert len(cases) > 3
    for case in cases:
        history = snap.history(case.user)
        assert history.time.max() < start and len(history) == case.history_size >= 5
        mine = (ratings.user == case.user) & (ratings.time >= start) & (ratings.time < end) & (ratings.stars >= 4)
        assert case.total == mine.sum()
        assert set(snap.catalogue[case.liked]) <= set(ratings.film[mine])
        # Each film is rated once per person, so a test film can never sit in the history.
        assert not np.isin(case.liked, history.item).any()


def test_quarters_touch_without_gap_or_overlap():
    all_periods = periods()
    assert all(a[2] == b[1] for a, b in zip(all_periods, all_periods[1:], strict=False))
    assert all_periods[-1][0] == "2018 Q3"


def test_sittings_split_on_long_pauses_only():
    ratings = Ratings(np.array([1, 1, 2, 1, 1]), np.arange(5), np.full(5, 4.0), np.array([0, 100, 150, 1900, 3701]))
    assert sitting_ids(ratings).tolist() == [1, 1, 3, 1, 2]


def test_unknown_films_count_as_misses(ratings, films):
    period = between(TEST)[0]
    snap = snapshot(ratings, films, period)
    case: Case = next(c for c in cases_in(ratings, snap, periods()[period][2]) if c.total > len(c.liked))
    assert len(case.liked) < case.total
