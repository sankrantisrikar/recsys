import threading

import numpy as np
import pytest

from recsys.data import Film, Ratings, load_films, load_ratings, quarter_start
from recsys.pipeline import Pipeline, Settings
from recsys.server import start

CUTOFF = quarter_start(2010, 1)
WEIGHTS = np.array([1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.2, -0.1, -0.1])  # any fixed values do for these tests


@pytest.fixture(scope="session")
def ratings() -> Ratings:
    return load_ratings()


@pytest.fixture(scope="session")
def films() -> dict[int, Film]:
    return load_films()


@pytest.fixture(scope="session")
def pipeline(ratings, films) -> Pipeline:
    return Pipeline.at(ratings, films, CUTOFF, Settings.chosen(), WEIGHTS)


@pytest.fixture(scope="session")
def link():
    server = start()  # already listening here
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()
