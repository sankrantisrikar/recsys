"""The committed settings and ranker weights must be the ones the code produces."""
import json

import numpy as np
import pytest

from bench.common import RESULTS, TEST, WARM_UP, between, cases_in, periods, snapshot
from recsys.pipeline import Pipeline, Settings, load_weights
from recsys.rank import FEATURES, TrainingList, fit_weights


def test_settings_match_the_tuning_result():
    saved = json.loads((RESULTS / "tuning.json").read_text())["chosen"]
    assert vars(Settings.chosen()) == saved


def test_every_test_quarter_has_weights():
    weights = load_weights()
    assert list(weights) == [periods()[p][0] for p in between(TEST)]
    assert all(len(w) == len(FEATURES) for w in weights.values())


def test_first_weights_come_from_the_quarters_before_2010(ratings, films):
    """Relearn them from ratings before 2010 only. Matching proves the saved ones used nothing later."""
    past = ratings.where(ratings.time < periods()[between(TEST)[0]][1])
    lists = []
    for period in between((WARM_UP[0], TEST[0] - 1)):
        snap = snapshot(past, films, period)
        pipeline = Pipeline(snap, Settings.chosen())
        for case in cases_in(past, snap, periods()[period][2]):
            got = pipeline.retrieve(snap.history(case.user))
            lists.append(TrainingList(got.x, np.isin(got.candidates, case.liked)))
    assert fit_weights(lists, Settings.chosen().penalty) == pytest.approx(load_weights()["2010 Q1"], abs=0.02)
