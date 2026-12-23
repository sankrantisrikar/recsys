import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import log_softmax

from bench.common import between, cases_in, periods, snapshot
from recsys.metrics import auc
from recsys.pipeline import Pipeline, Settings
from recsys.rank import FEATURES, TrainingList, fit_weights, scale
from recsys.rerank import diversify, genre_similarity


def made_up_lists(rng, n=60, size=40):
    """Lists where only the first feature decides what is liked."""
    lists = []
    for _ in range(n):
        x = scale(rng.normal(size=(size, 3)))
        liked = np.zeros(size, dtype=bool)
        liked[np.argsort(-(x[:, 0] + rng.normal(0, 0.3, size)))[:5]] = True
        lists.append(TrainingList(x, liked))
    return lists


def mean_auc(weights, lists):
    return np.mean([auc(one.x @ weights, one.liked) for one in lists])


def test_ranker_finds_the_feature_that_matters():
    weights = fit_weights(made_up_lists(np.random.default_rng(0)), 0.001)
    assert weights[0] > 1 and abs(weights[1]) < 0.2 and abs(weights[2]) < 0.2


def test_weights_are_the_minimum_of_the_stated_loss():
    lists, penalty = made_up_lists(np.random.default_rng(1), n=10), 0.01

    def loss(w):
        return penalty * w @ w - np.mean([log_softmax(one.x @ w)[one.liked].mean() for one in lists])

    best = fit_weights(lists, penalty)
    rng = np.random.default_rng(2)
    assert all(loss(best + rng.normal(0, 0.05, 3)) > loss(best) for _ in range(50))
    assert check_grad(loss, lambda w: np.zeros(3), best) < 1e-3


@pytest.fixture(scope="module")
def real_lists(ratings, films):
    lists = []
    for period in between((2006, 2007)):
        snap = snapshot(ratings, films, period)
        pipeline = Pipeline(snap, Settings.chosen())
        for case in cases_in(ratings, snap, periods()[period][2]):
            got = pipeline.retrieve(snap.history(case.user))
            lists.append(TrainingList(got.x, np.isin(got.candidates, case.liked)))
    return [one for one in lists if one.liked.any()]


def test_shuffled_labels_fall_to_chance(real_lists):
    train, test = real_lists[::2], real_lists[1::2]
    real = mean_auc(fit_weights(train, 0.01), test)
    rng = np.random.default_rng(0)
    mixed = np.array([mean_auc(fit_weights([TrainingList(one.x, rng.permutation(one.liked)) for one in train], 0.01),
                               test) for _ in range(40)])
    error = mixed.std(ddof=1) / np.sqrt(len(mixed))
    assert abs(mixed.mean() - 0.5) < 3 * error + 0.01, "shuffled labels must teach nothing"
    assert real > 0.55, "the control: with real labels the same code does learn"


def test_list_with_no_liked_film_is_ignored_and_all_empty_is_refused():
    lists = made_up_lists(np.random.default_rng(3), n=5)
    empty = TrainingList(lists[0].x, np.zeros(40, dtype=bool))
    assert fit_weights([*lists, empty], 0.01) == pytest.approx(fit_weights(lists, 0.01))
    with pytest.raises(ValueError, match="at least one list"):
        fit_weights([empty], 0.01)


def test_scaling_survives_a_constant_column():
    table = scale(np.column_stack([np.ones(4), np.arange(4.0)]))
    assert (table[:, 0] == 0).all() and table[:, 1].mean() == pytest.approx(0) and np.isfinite(table).all()


def test_reasons_add_up_to_the_score(pipeline):
    result = pipeline.recommend(pipeline.snap.history(pipeline.snap.users[0]))
    for item, score in zip(result.stages["ranked"][:20], result.scores[:20], strict=True):
        reasons = pipeline.reasons(result, item)
        assert list(reasons) == list(FEATURES) and sum(reasons.values()) == pytest.approx(score)


GENRES = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)


def test_genre_similarity_by_hand():
    similar = genre_similarity(GENRES)
    assert similar[0, 1] == 1 and similar[0, 2] == 0.5 and similar[0, 3] == 0
    assert (similar[4, :4] == 0).all()  # a film with no genre is like nothing


def test_no_diversity_keeps_the_ranking_and_full_strength_avoids_repeats():
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert diversify(scores, GENRES, 0, 5)[0].tolist() == [0, 1, 2, 3, 4]
    picks, overlap = diversify(scores, GENRES, 1, 5)
    assert picks.tolist() == [0, 3, 4, 2, 1] and overlap.tolist() == [0, 0, 0, 0.5, 1]


def test_diversify_handles_short_and_tied_lists():
    assert diversify(np.array([2.0]), GENRES[:1], 0.5, 10)[0].tolist() == [0]
    assert sorted(diversify(np.zeros(5), GENRES, 0.3, 5)[0]) == [0, 1, 2, 3, 4]
