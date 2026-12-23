import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from recsys.data import quarter_start
from recsys.server import DEFAULT_QUARTER, NEW_PERSON, STRENGTHS, options, person

EXAMPLES = [50, 62, 519]


def fetch(link: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(link, timeout=60) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as problem:
        return problem.code, json.load(problem)


@pytest.mark.parametrize("path", [
    "api/person?quarter=2018%20Q2&user=x", "api/person?quarter=2018%20Q2&user=987654", "api/person?quarter=2018%20Q2",
    "api/person?quarter=1999%20Q1&user=1", "api/options?quarter=never"])
def test_bad_requests_are_explained(link, path):
    status, body = fetch(link + path)
    assert status == 400 and body["error"]


@pytest.mark.parametrize("path", ["../pipeline.py", "%2e%2e/pipeline.py", "settings.json", "nothing.html"])
def test_only_page_files_are_served(link, path):
    assert fetch(link + path)[0] == 404


@pytest.mark.parametrize("user", EXAMPLES)
def test_person_answer_is_consistent(user):
    answer = person(DEFAULT_QUARTER, user)
    assert list(answer["finals"]) == [f"{s:g}" for s in STRENGTHS]
    assert [pick["film"] for pick in answer["finals"]["0"]] == answer["stages"]["ranked"]  # no variety, no change
    for stage, films in answer["stages"].items():
        for place, film in enumerate(films, start=1):
            assert answer["films"][str(film)]["ranks"][stage] == place
    for card in answer["films"].values():
        assert (card["ranks"]["ranked"] is None) == (card["ranks"]["merged"] > 200) == ("reasons" not in card)


def test_liked_next_is_the_answer_sheet_and_nothing_more(ratings):
    answer = person(DEFAULT_QUARTER, 50)
    start, end = quarter_start(2018, 2), quarter_start(2018, 3)
    mine = (ratings.user == 50) & (ratings.time >= start) & (ratings.time < end) & (ratings.stars >= 4)
    assert answer["next"]["liked"] == mine.sum()


def test_new_person_is_not_personalised():
    answer = person(DEFAULT_QUARTER, NEW_PERSON)
    assert not answer["personal"] and list(answer["stages"]) == ["popular"] and answer["history"]["rated"] == 0


def test_demo_person_62_is_the_largest_drop_in_the_quarter():
    """The guided demo says so. If the models change, this tells us to pick the new example."""
    people = [p["id"] for p in options()["people"] if p["rated"] >= 5]
    drops = [(a["ndcg"]["ranked"] - a["ndcg"]["merged"]) for a in (person(DEFAULT_QUARTER, user) for user in people)]
    assert people[int(np.argmin(drops))] == 62
