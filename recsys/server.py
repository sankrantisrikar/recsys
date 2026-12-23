"""Local web server for the demo. Standard library only.

  python -m recsys.server

Models are fitted on request for the chosen quarter (about a second), then kept. The ranker weights are the saved ones,
because learning them means walking through every earlier quarter.
"""
from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .data import LIKED, Ratings, load_films, load_ratings, quarters
from .metrics import ndcg
from .pipeline import CANDIDATES, Pipeline, Result, Settings, load_weights
from .retrieve import ranks

HERE = Path(__file__).resolve().parent
STATIC, RESULTS = HERE / "static", HERE.parent / "results"
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
STRENGTHS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
DEFAULT_QUARTER = "2018 Q2"  # the last complete quarter in the data
NEW_PERSON = 0  # no MovieLens id is 0
one_at_a_time = threading.Lock()


class BadRequest(ValueError):
    pass


@lru_cache(maxsize=1)
def data() -> tuple[Ratings, dict]:
    return load_ratings(), load_films()


@lru_cache(maxsize=1)
def test_quarters() -> dict[str, tuple[int, int]]:
    return {name: (start, end) for name, start, end in quarters(2010, 2018) if name in load_weights()}


@lru_cache(maxsize=3)
def fitted(quarter: str) -> Pipeline:
    ratings, films = data()
    return Pipeline.at(ratings, films, test_quarters()[quarter][0], Settings.chosen(), load_weights()[quarter])


def pipeline_for(quarter: str) -> Pipeline:
    if quarter not in test_quarters():
        raise BadRequest("Unknown quarter.")
    with one_at_a_time:
        return fitted(quarter)


def liked_next(quarter: str) -> Ratings:
    """The answer sheet. Only the page and the tests read it; no model does."""
    ratings, _ = data()
    start, end = test_quarters()[quarter]
    return ratings.where((ratings.time >= start) & (ratings.time < end) & (ratings.stars >= LIKED))


def options(quarter: str = DEFAULT_QUARTER) -> dict:
    snap = pipeline_for(quarter).snap
    later = liked_next(quarter)
    people = []
    for user in np.unique(later.user).tolist():
        rated = len(snap.history(user))
        if rated:
            people.append({"id": user, "rated": rated, "liked_next": int((later.user == user).sum())})
    return {"quarter": quarter, "quarters": list(test_quarters()), "people": people, "new_person": NEW_PERSON,
            "films": snap.size, "ratings": len(snap.ratings), "budget": CANDIDATES, "strengths": STRENGTHS,
            "default_strength": Settings.chosen().strength}


def film_card(pipeline: Pipeline, result: Result, history, item: int, liked: set[int], where: dict) -> dict:
    film = pipeline.snap.films[item]
    card = {"title": film.title, "genres": list(film.genres), "liked_next": film.id in liked,
            "ranks": {name: int(rank[item]) for name, rank in where.items()}}
    if result.personal:
        if where["ranked"][item] > CANDIDATES:
            card["ranks"]["ranked"] = None
        else:
            card["reasons"] = {k: round(v, 3) for k, v in pipeline.reasons(result, item).items()}
        card["because"] = [pipeline.snap.films[k].title for k, _ in pipeline.because(history, item)]
    return card


def person(quarter: str, user: int) -> dict:
    pipeline = pipeline_for(quarter)
    snap = pipeline.snap
    history = snap.history(user)
    if len(history) == 0 and user != NEW_PERSON:
        raise BadRequest(f"Person {user} had no ratings before {quarter}.")
    result = pipeline.recommend(history, strength=0.0)
    later = liked_next(quarter)
    liked = set(later.film[later.user == user].tolist())
    known = np.array([snap.position[f] for f in liked if f in snap.position], dtype=int)

    finals = {}
    for strength in STRENGTHS if result.personal else [0.0]:
        again = pipeline.recommend(history, strength=strength)
        overlap = again.overlap if again.personal else np.zeros(10)
        finals[f"{strength:g}"] = [{"film": int(k), "overlap": round(float(o), 2)}
                                   for k, o in zip(again.stages["final"], overlap, strict=True)]
    stages = {name: order[:10].tolist() for name, order in result.stages.items() if name != "final"}
    if result.personal:
        where = {**result.retrieved.rank_of, "merged": ranks(result.stages["merged"], snap.size),
                 "ranked": ranks(result.stages["ranked"], snap.size)}
    else:
        where = {"popular": ranks(result.stages["popular"], snap.size)}
    shown = {k for order in stages.values() for k in order} | {p["film"] for final in finals.values() for p in final}
    favourites = np.argsort(-history.time, kind="stable")
    favourites = favourites[history.stars[favourites] >= LIKED][:6]
    genre_counts = snap.genres[history.item].sum(axis=0)
    return {
        "quarter": quarter, "id": user, "personal": result.personal,
        "history": {"rated": len(history), "liked": int((history.stars >= LIKED).sum()),
                    "genres": [snap.genre_names[k] for k in np.argsort(-genre_counts, kind="stable")[:3]
                               if genre_counts[k] > 0],
                    "recent_likes": [snap.films[k].title for k in history.item[favourites]]},
        "next": {"liked": len(liked), "unknown": len(liked) - len(known),
                 "in_candidates": int(np.isin(known, result.retrieved.candidates).sum()) if result.personal else None},
        "stages": stages, "finals": finals,
        "ndcg": {name: round(ndcg(np.array(order), known, len(liked)), 3) for name, order in stages.items()}
        if liked else None,
        "films": {str(k): film_card(pipeline, result, history, k, liked, where) for k in sorted(shown)},
    }


def results() -> dict:
    full = json.loads((RESULTS / "experiment.json").read_text())
    keep = ("about", "test", "stages", "comparisons", "candidates", "new_people", "usual_split", "sittings")
    latency = json.loads((RESULTS / "latency.json").read_text())
    return {name: full[name] for name in keep} | {"latency": latency}


def one(query: dict, name: str, default: str | None = None) -> str:
    value = query.get(name, [default])[0]
    if value is None:
        raise BadRequest(f"Missing: {name}.")
    return value


def person_from_query(query: dict) -> dict:
    try:
        user = int(one(query, "user"))
    except ValueError:
        raise BadRequest("user must be a whole number.") from None
    return person(one(query, "quarter"), user)


ROUTES = {
    "/api/options": lambda query: options(one(query, "quarter", DEFAULT_QUARTER)),
    "/api/person": person_from_query,
    "/api/results": lambda query: results(),
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ROUTES:
            try:
                self.reply_json(200, ROUTES[url.path](parse_qs(url.query)))
            except BadRequest as problem:
                self.reply_json(400, {"error": str(problem)})
            return
        file = STATIC / (url.path.lstrip("/") or "index.html")
        if file.parent != STATIC or file.suffix not in TYPES or not file.is_file():
            self.reply_json(404, {"error": "Not found."})
            return
        self.reply(200, TYPES[file.suffix], file.read_bytes())

    def reply_json(self, status: int, body: dict) -> None:
        self.reply(status, "application/json", json.dumps(body).encode())

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def start(port: int = 0) -> ThreadingHTTPServer:
    """Port 0 picks a free one. The socket is already listening when this returns."""
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the recommender demo in your browser.")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    args = parser.parse_args()
    server = start(args.port)
    link = f"http://127.0.0.1:{server.server_port}/"
    print(f"Recsys is running at {link}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(link)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
