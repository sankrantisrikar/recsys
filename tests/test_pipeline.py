import numpy as np
import pytest

from recsys.data import History
from recsys.metrics import auc, interval, ndcg, per_person, recall, sign_flip_p, variety
from recsys.pipeline import CANDIDATES, Pipeline, Settings


def test_no_stage_repeats_a_film_or_shows_one_already_rated(pipeline):
    for user in pipeline.snap.users[::15]:
        history = pipeline.snap.history(user)
        result = pipeline.recommend(history)
        for name, order in result.stages.items():
            assert len(set(order.tolist())) == len(order), name
            assert not np.isin(order, history.item).any(), name


def test_each_stage_only_passes_on_what_it_was_given(pipeline):
    result = pipeline.recommend(pipeline.snap.history(pipeline.snap.users[0]))
    candidates = set(result.retrieved.candidates.tolist())
    assert len(candidates) == CANDIDATES
    assert set(result.stages["ranked"].tolist()) == candidates
    assert set(result.stages["final"].tolist()) <= set(result.stages["ranked"][:50].tolist())


def test_every_known_film_is_ranked_not_a_sample(pipeline):
    history = pipeline.snap.history(pipeline.snap.users[0])
    for order in pipeline.retrieve(history).orders.values():
        assert len(order) == pipeline.snap.size - len(history)


def test_unknown_person_gets_the_popular_list_and_is_told(pipeline):
    history = pipeline.snap.history(999_999)
    result = pipeline.recommend(history)
    assert len(history) == 0 and not result.personal and len(result.stages["final"]) == 10
    count = np.bincount(pipeline.snap.item)
    assert count[result.stages["final"]].min() > np.median(count)


def test_four_ratings_are_too_few_and_five_are_enough(pipeline):
    known = pipeline.snap.catalogue[:5].tolist()
    assert not pipeline.recommend(pipeline.snap.history_from(known[:4], [5] * 4)).personal
    assert pipeline.recommend(pipeline.snap.history_from(known, [5] * 5)).personal


def test_films_unknown_at_the_cutoff_are_ignored_in_a_history(pipeline):
    known = pipeline.snap.catalogue[:6].tolist()
    plain = pipeline.recommend(pipeline.snap.history_from(known, [4] * 6))
    mixed = pipeline.recommend(pipeline.snap.history_from([*known, 193609, -1], [4] * 6 + [5, 5]))  # a 2018 film
    assert 193609 not in pipeline.snap.position
    assert np.array_equal(plain.stages["final"], mixed.stages["final"])


@pytest.mark.parametrize("stars", [0.5, 5.0])
def test_a_history_of_equal_ratings_gives_finite_scores(pipeline, stars):
    """Disliking everything leaves the "liked" signal empty. It must not divide by zero."""
    size = 5
    result = pipeline.recommend(History(np.arange(size), np.full(size, stars), np.zeros(size)))
    assert np.isfinite(result.scores).all() and len(result.stages["final"]) == 10


def test_someone_who_rated_everything_popular_still_gets_a_list(pipeline):
    popular = np.argsort(-np.bincount(pipeline.snap.item))[:2000]
    result = pipeline.recommend(History(popular, np.full(2000, 4.0), np.zeros(2000)))
    assert len(result.stages["final"]) == 10


def test_same_input_same_answer(pipeline, ratings, films):
    again = Pipeline.at(ratings, films, pipeline.snap.cutoff, Settings.chosen(), pipeline.weights)
    history = pipeline.snap.history(pipeline.snap.users[3])
    assert np.array_equal(pipeline.recommend(history).scores, again.recommend(history).scores)


def test_because_names_films_from_the_history(pipeline):
    history = pipeline.snap.history(pipeline.snap.users[0])
    top = pipeline.recommend(history).stages["ranked"][0]
    because = pipeline.because(history, int(top))
    assert because and {item for item, _ in because} <= set(history.item.tolist())
    assert [s for _, s in because] == sorted((s for _, s in because), reverse=True)


def test_metrics_by_hand():
    order, liked = np.array([7, 1, 8, 2]), np.array([1, 2])
    assert recall(order, liked, total=4, k=4) == 0.5  # two liked films were unknown: still misses
    first_two = 1 + 1 / np.log2(3)
    assert ndcg(order, liked, total=2) == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / first_two)
    assert ndcg(np.array([1, 2, 5]), liked, total=2) == pytest.approx(1)
    assert ndcg(np.array([5, 6]), liked, total=2) == 0
    assert auc(np.array([3, 1, 2.0]), np.array([True, False, False])) == 1
    assert auc(np.zeros(3), np.array([True, False, False])) == 0.5
    assert variety(np.array([[1, 0], [1, 0], [0, 1.0]])) == pytest.approx(2 / 3)


def test_each_person_counts_once():
    assert per_person(np.array([1, 1, 1, 2]), np.array([0, 0, 0, 1.0])).tolist() == [0, 1]


def test_interval_and_paired_test_behave():
    rng = np.random.default_rng(0)
    covered = 0
    for k in range(200):
        low, high = interval(rng.normal(0.3, 1, 60), draws=1000, seed=k)[1:]
        covered += low <= 0.3 <= high
    assert 0.89 <= covered / 200 <= 0.99
    assert sign_flip_p(np.full(20, 0.1)) < 0.001
    assert sign_flip_p(np.r_[np.full(10, 0.1), np.full(10, -0.1)]) > 0.9
