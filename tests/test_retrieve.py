import numpy as np
import pytest

from recsys.data import Film, History, Ratings, Snapshot
from recsys.retrieve import Factorization, ItemNeighbours, Popularity, best_first, fuse, ranks


def tiny() -> Snapshot:
    """Films 10 and 11 share all raters. Film 12 is popular with other people. Film 13 has one rater."""
    pairs = [(1, 10), (1, 11), (2, 10), (2, 11), (3, 10), (3, 11), (4, 12), (5, 12), (6, 12), (7, 12), (4, 13)]
    user, film = np.array(pairs).T
    stars = np.array([5, 5, 4, 4, 5, 2, 4, 4, 4, 4, 3.0])
    films = {k: Film(k, f"Film {k}", 2000, ("Drama",)) for k in (10, 11, 12, 13)}
    return Snapshot(Ratings(user, film, stars, np.arange(len(pairs))), films, 100)


def history(*items: int) -> History:
    return History(np.array(items, dtype=int), np.full(len(items), 5.0), np.zeros(len(items)))


def test_similarity_matches_hand_calculation():
    model = ItemNeighbours(tiny(), "all", k=10, shrink=0)
    assert model.similarity_to(np.array([0]))[:, 0] == pytest.approx([1, 1, 0, 0])
    assert model.similarity_to(np.array([2]))[3, 0] == pytest.approx(1 / 2)  # 1 shared / sqrt(4 * 1)
    shrunk = ItemNeighbours(tiny(), "all", k=10, shrink=10).similarity_to(np.array([2]))
    assert shrunk[3, 0] == pytest.approx(1 / 12)


def test_liked_signal_drops_low_ratings():
    model = ItemNeighbours(tiny(), "liked", k=10, shrink=0)
    assert model.similarity_to(np.array([0]))[1, 0] == pytest.approx(2 / np.sqrt(3 * 2))


def test_only_the_k_nearest_count():
    snap = tiny()
    both = ItemNeighbours(snap, "all", k=2, shrink=0).scores(history(0, 2))
    one = ItemNeighbours(snap, "all", k=1, shrink=0).scores(history(0, 2))
    assert both[0] == pytest.approx(1) and one[3] == pytest.approx(0.5)
    three = ItemNeighbours(snap, "all", k=1, shrink=0).scores(history(0, 1))
    assert three[0] == pytest.approx(1)  # two perfect neighbours, only one counted


def test_personal_models_prefer_the_film_shared_by_similar_people():
    snap = tiny()
    for model in (ItemNeighbours(snap, "all", 10, 0), Factorization(snap, "all", 2, 10, 0.1)):
        assert best_first(model.scores(history(0)), np.array([0]))[0] == 1
    assert best_first(Popularity(snap, None).scores(history(0)), np.array([0]))[0] == 2


def loss(snap, model, people, films):
    x = snap.matrix("all").toarray()
    weight = 1 + model.alpha * x
    return (weight * (x - people @ films.T) ** 2).sum() + model.reg * ((people ** 2).sum() + (films ** 2).sum())


def test_least_squares_step_is_the_minimum():
    snap = tiny()
    model = Factorization(snap, "all", factors=2, alpha=5, reg=0.5)
    people = model.solve(snap.matrix("all"), model.film_vectors)
    best = loss(snap, model, people, model.film_vectors)
    rng = np.random.default_rng(1)
    for _ in range(50):
        assert loss(snap, model, people + rng.normal(0, 0.01, people.shape), model.film_vectors) > best


def test_fold_in_equals_the_training_solution():
    snap = tiny()
    model = Factorization(snap, "all", factors=2, alpha=5, reg=0.5)
    trained = model.solve(snap.matrix("all"), model.film_vectors)
    for row, user in enumerate(snap.users):
        assert model.person_vector(snap.history(user)) == pytest.approx(trained[row])


def test_recent_popularity_forgets_and_breaks_ties_by_all_time_count():
    year = int(365.25 * 86400)
    user, film = np.arange(6), np.array([1, 1, 1, 2, 3, 3])
    time = np.array([0, 0, 9 * year, 9 * year, 0, 0])
    films = {k: Film(k, str(k), None, ()) for k in (1, 2, 3)}
    snap = Snapshot(Ratings(user, film, np.full(6, 4.0), time), films, 9 * year + 1)
    nobody = np.array([], dtype=int)
    assert best_first(Popularity(snap, 1).score, nobody).tolist() == [0, 1, 2]
    assert best_first(Popularity(snap, None).score, nobody).tolist() == [0, 2, 1]


def test_order_ranks_and_fusion():
    order = best_first(np.array([1.0, 3.0, 3.0, 2.0]), seen=np.array([3]))
    assert order.tolist() == [1, 2, 0]
    assert ranks(order, 4).tolist() == [3, 1, 2, 5]
    assert fuse([np.array([1, 2]), np.array([1, 3])]) == pytest.approx([2 / 61, 1 / 62 + 1 / 63])
