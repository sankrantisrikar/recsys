"""Copy numbers from results/*.json into the tables in the README and docs.

  python -m bench.report           rewrite the tables
  python -m bench.report --check   fail if a table no longer matches its result file
"""
import json
import re
import sys

from bench.common import RESULTS, ROOT

DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "benchmarks.md", ROOT / "docs" / "interview.md"]
NAMES = {"popular": "Popular films", "neighbours": "Item neighbours", "factors": "Matrix factorization",
         "merged": "Merged candidates (rank fusion)", "ranked": "Learned ranker", "final": "Ranker + diversity"}
ROLES = {"main": "main, chosen in advance", "second": "second, chosen in advance", "extra": "extra"}


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


def signed(value: float) -> str:
    return ("+" if value >= 0 else "") + number(value)


def with_range(triple: list, show=number) -> str:
    return f"{show(triple[0])} ({show(triple[1])} to {show(triple[2])})"


def percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def percent_range(triple: list) -> str:
    return with_range(triple, percent)


def p_value(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(heads: list[str], rows: list[list[str]]) -> str:
    lines = [heads, ["---"] + ["---:"] * (len(heads) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def stages_table() -> str:
    return table(["Stage", "NDCG@10 (95% interval)", "Recall@10", "Variety", "Different films shown"], [
        [NAMES[name], with_range(s["ndcg"]), percent(s["recall10"][0]), number(s["variety"][0], 2),
         f"{s['distinct_films']:,}"] for name, s in read("experiment")["stages"].items()])


def comparisons_table() -> str:
    return table(["Comparison", "Difference in NDCG@10 (95% interval)", "p", "People better / same / worse", "Role"], [
        [f"{NAMES[c['first']]} − {NAMES[c['second']].lower()}", with_range(c["difference"], signed), p_value(c["p"]),
         " / ".join(map(str, c["people_better_same_worse"])), ROLES[c["role"]]]
        for c in read("experiment")["comparisons"]])


def recall_table() -> str:
    found = read("experiment")["candidates"]
    rows = [[NAMES[name], *(percent(point[0]) for point in points)] for name, points in found["recall"].items()]
    limit = percent(found["ceiling_known_films"][0])
    rows.append(["Limit: films known at the time", *[limit] * len(found["depths"])])
    return table(["Candidates from", *(f"Recall@{k}" for k in found["depths"])], rows)


def inside_table() -> str:
    inside = read("experiment")["ranking_inside_candidates"]
    return table(["Order of the same 200 candidates", "NDCG@10 inside the candidates (95% interval)"], [
        [{"popular": "By popularity", "merged": "By rank fusion", "ranked": "By the learned ranker"}[name],
         with_range(value)] for name, value in inside["ndcg"].items()])


def history_table() -> str:
    slices = read("experiment")["by_history"]
    shown = ("popular", "merged", "ranked")
    rows = [[f"{label} ratings", str(s["people"]), str(s["cases"]), *(with_range(s["ndcg"][n]) for n in shown)]
            for label, s in slices.items()]
    new = read("experiment")["new_people"]
    rows.append(["Under 5 (popular list only)", str(new["people"]), str(new["cases"]), with_range(new["ndcg"]),
                 "not run", "not run"])
    return table(["History before the cutoff", "People", "Cases", *(NAMES[n] for n in shown)], rows)


def films_table() -> str:
    found = read("experiment")["liked_films_reaching_candidates_by_earlier_ratings"]
    return table(["Earlier ratings of the film", "Liked films", "Reached the 200 candidates"], [
        [label, f"{total:,}", f"{hit:,} ({percent(hit / total)})"] for label, (hit, total) in found.items()])


GROUPS = {"everyone": "Everyone", "same_people_as_main_test": "The people in the main test",
          "one_sitting_only": "People with one sitting", "everyone_else": "The rest"}


def usual_table() -> str:
    data = read("experiment")
    popular, merged = (data["stages"][name]["ndcg"][0] for name in ("popular", "merged"))
    main = next(c for c in data["comparisons"] if (c["first"], c["second"]) == ("merged", "popular"))
    same = data["sittings"]["walk_forward"]
    share = percent(same["same_sitting"] / same["liked"])
    rows = [["**Split by date (this project)**", str(data["test"]["people"]), share, number(popular),
             number(merged), with_range(main["difference"], signed), p_value(main["p"])]]
    for name, label in GROUPS.items():
        group = data["usual_split"][name]
        gap = group["over_popular"]["merged"]
        rows.append([f"Last 20% per person: {label[0].lower() + label[1:]}", str(group["people"]),
                     percent(group["test_ratings_in_a_training_sitting"]), number(group["ndcg"]["popular"][0]),
                     number(group["ndcg"]["merged"][0]), with_range(gap["difference"], signed), p_value(gap["p"])])
    return table(["Test", "People", "Test ratings in a training sitting", "Popular films", "Merged candidates",
                  "Difference (95% interval)", "p"], rows)


def controls_table() -> str:
    data = read("experiment")
    depth = data["candidates"]["depths"].index(data["candidates"]["budget"])
    rows = []
    for name, honest, label in (
            ("future_popular", "popular", "Popularity that can see the test quarter (planted leak)"),
            ("neighbours_shuffled_people", "neighbours", "Item neighbours, people shuffled"),
            ("factors_shuffled_people", "factors", "Matrix factorization, people shuffled")):
        control = data["controls"][name]
        rows.append([label, number(control["ndcg"][0]), number(data["stages"][honest]["ndcg"][0]),
                     percent(control["recall200"][0]), percent(data["candidates"]["recall"][honest][depth][0])])
    return table(["Control", "NDCG@10", "Honest version", "Recall@200", "Honest version"], rows)


def latency_table() -> str:
    data = read("latency")
    labels = {"popular": "Popular films", "neighbours": "Item neighbours", "factors": "Matrix factorization",
              "factors, scan only": "Matrix factorization, the full scan alone", "whole pipeline": "**Whole request**"}
    return table(["Step", "p50 (ms)", "p95 (ms)", "Slowest (ms)"], [
        [labels[name], *(number(t[k], 2) for k in ("p50", "p95", "max"))] for name, t in data["milliseconds"].items()])


def tuning_table() -> str:
    data = read("tuning")
    rows = [[NAMES[name], ", ".join(f"{k} = {v}" for k, v in data["chosen"][name].items()),
             number(data[name][0]["ndcg"]), str(len(data[name]))] for name in ("popular", "neighbours", "factors")]
    for one in data["ranker"]:
        rows.append([one["ranker"], f"penalty = {one['penalty']}" if "penalty" in one else "", number(one["ndcg"]), ""])
    return table(["Model", "Best setting", "Validation NDCG@10", "Settings tried"], rows)


def diversity_table() -> str:
    data = read("tuning")
    return table(["Strength", "Validation NDCG@10", "Variety"], [
        [f"{row['strength']}" + (" (chosen)" if row["strength"] == data["chosen"]["strength"] else ""),
         number(row["ndcg"]), number(row["variety"])] for row in data["diversity"]])


def runs_table() -> str:
    rows = []
    for name in ("tuning", "experiment", "latency"):
        about = read(name)["about"]
        before, after = about["load_average_before_and_after"]
        rows.append([f"`results/{name}.json`", about["date"][:16].replace("T", " "), f"`{about['commit']}`",
                     f"{about['seconds']} s", f"{before} → {after}"])
    return table(["File", "Date (UTC)", "Commit", "Time", "Load average"], rows)


TABLES = {"stages": stages_table, "comparisons": comparisons_table, "recall": recall_table, "inside": inside_table,
          "history": history_table, "films": films_table, "usual": usual_table, "controls": controls_table,
          "latency": latency_table, "tuning": tuning_table, "diversity": diversity_table, "runs": runs_table}


def fill(text: str) -> str:
    def replace(match: re.Match) -> str:
        return f"<!-- table:{match[1]} -->\n{TABLES[match[1]]()}\n<!-- end -->"

    return re.sub(r"<!-- table:([a-z-]+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


def main() -> None:
    stale = []
    for path in DOCUMENTS:
        old = path.read_text()
        new = fill(old)
        if new != old:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(new)
    if "--check" in sys.argv and stale:
        raise SystemExit(f"Tables do not match results/ in: {', '.join(stale)}. Run: python -m bench.report")
    print("Tables updated." if stale else "Tables match the result files.")


if __name__ == "__main__":
    main()
