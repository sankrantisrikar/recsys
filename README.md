# Recsys

A film recommender you can follow stage by stage, tested only on what people rated afterwards. The honest result: the simple popular list was never clearly beaten.

[![tests](https://github.com/sankrantisrikar/recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/sankrantisrikar/recsys/actions/workflows/ci.yml)

![The guided demo: one person's list passes through four stages, a case where ranking makes it worse, someone new, and the results over everyone](docs/media/demo.gif)

This is a real recording of the app running locally ([video](docs/media/demo.mp4)). You can also [click through a recorded run](https://sankrantisrikar.github.io/recsys/demo/). That page replays saved answers; nothing is running behind it.

```bash
git clone https://github.com/sankrantisrikar/recsys.git
cd recsys
make demo
```

Needs Python 3.12 or newer (tested on 3.13). No API key, no account, and no download beyond two Python packages: the data is included.

## The problem

Recommenders are built in stages: find candidates, rank them, adjust the list. Each stage adds code, and each is easy to believe in. Whether it helps depends on the test.

The common test hides each person's last few ratings. On MovieLens that is misleading, because a timestamp says when someone *rated* a film, often dozens in one sitting, not when they watched it. This project asks the question a real system faces: given only what was known on the day, what will this person like in the next three months?

## How it works

```mermaid
flowchart LR
    s["Ratings before the date<br>(nothing later)"] --> p["Popular films"]
    s --> n["Similar films<br>(item neighbours)"]
    s --> f["Taste vector<br>(matrix factorization)"]
    p & n & f --> m["Merge<br>best 200"]
    m --> r["Learned ranker<br>nine features"]
    r --> d["Variety<br>final ten"]
    d -.compared with.-> a["Films rated 4+<br>in the next three months"]
```

- Every model takes a `Snapshot`, which holds only ratings made before its date. That is the one rule the design depends on.
- The ranker for a quarter learns only from quarters that had already ended.
- Its score is a sum of nine parts, so the page can show exactly why a film moved.
- With fewer than 5 ratings there is no taste to model. The system shows the popular list and says so.

![One person's list at all four stages, with lines following each film](docs/media/stages.png)

## Results

82 returning people, 349 cases, 35 quarters from 2010 to September 2018, every known film ranked. Settings were chosen on 2005 to 2009.

<!-- table:stages -->
| Stage | NDCG@10 (95% interval) | Recall@10 | Variety | Different films shown |
| --- | ---: | ---: | ---: | ---: |
| Popular films | 0.081 (0.052 to 0.114) | 4.8% | 0.78 | 176 |
| Item neighbours | 0.077 (0.047 to 0.112) | 4.2% | 0.79 | 135 |
| Matrix factorization | 0.071 (0.044 to 0.104) | 4.7% | 0.78 | 464 |
| Merged candidates (rank fusion) | 0.080 (0.050 to 0.114) | 4.5% | 0.79 | 193 |
| Learned ranker | 0.074 (0.052 to 0.101) | 5.1% | 0.76 | 339 |
| Ranker + diversity | 0.075 (0.053 to 0.101) | 5.2% | 0.81 | 335 |
<!-- end -->

- **No stage clearly beats the popular list.** Learned ranker against popular: −0.006 NDCG@10, 95% interval −0.033 to +0.017, p = 0.64. With 82 people, a modest gain or a larger loss is still possible.
- **Finding films did improve.** The 200 merged candidates hold 31.6% of the liked films, against 28.2% for the 200 most popular (+3.4 points, 0.5 to 7.0). The gain did not carry through to the top ten.
- **39% of liked films had fewer than 5 earlier ratings, and none of them became candidates.** No ranker can fix that.

The usual test would have told a different story:

<!-- table:usual -->
| Test | People | Test ratings in a training sitting | Popular films | Merged candidates | Difference (95% interval) | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Split by date (this project)** | 82 | 0.0% | 0.081 | 0.080 | −0.001 (−0.022 to +0.017) | 0.935 |
| Last 20% per person: everyone | 592 | 48.4% | 0.066 | 0.108 | +0.041 (+0.031 to +0.052) | <0.001 |
| Last 20% per person: the people in the main test | 82 | 15.7% | 0.160 | 0.154 | −0.005 (−0.038 to +0.026) | 0.745 |
| Last 20% per person: people with one sitting | 294 | 100.0% | 0.044 | 0.083 | +0.038 (+0.026 to +0.051) | <0.001 |
| Last 20% per person: the rest | 216 | 50.2% | 0.061 | 0.124 | +0.063 (+0.046 to +0.081) | <0.001 |
<!-- end -->

It reports a clear win, but the whole gain comes from people outside the main test. For the 82 who came back in a later quarter it shows none.

Methods, candidate recall, slices, controls and timing (median request about 6 ms): [docs/benchmarks.md](docs/benchmarks.md).

## What was tested

75 automated tests, including these attempts to break it:

| Attempt | Result |
|---|---|
| Delete, shuffle or invent every rating after the date | Every candidate, feature and score stays identical |
| Plant a leak, or move the date by one second | The same check fails, as it should |
| Train the ranker on shuffled labels | Falls to chance: AUC 0.497 over 100 runs, against 0.681 with real labels |
| Give each rating to a random person | Both personal searches lose candidate recall |
| Someone unknown, someone with 4 ratings, a film from the future, a history of all 0.5 stars | A valid list or the popular one, never an error |
| Relearn the ranker from ratings before 2010 only | Matches the saved weights |
| Answers that arrive late or fail in the browser | The newest choice wins; the page says what to do |

## Design trade-offs

| Choice | Gains | Costs |
|---|---|---|
| Test by calendar quarter | Matches how a system is used; no future data | Only 82 people qualify, so intervals are wide |
| Linear ranker | Exact reasons for each score | Cannot learn interactions (boosted trees did worse on validation) |
| Merge by rank, no training | Nothing to tune; hard to beat | A weak search can dilute a strong one, and did here |
| Exact search, no index | Simple; the scan takes well under 1 ms | Would need an index at millions of films |
| Matrix factorization, not a two-tower network | Fits 600 people; short enough to read | Cannot use text or images |

## Limitations

- Offline scores are not business impact. People could only rate what MovieLens showed them, and nobody saw these lists.
- Small, old data. GroupLens calls this a development dataset, not one for shared research results. Expect other data to give another answer.
- "Liked" means rated 4 or more. A film watched but not rated counts as a miss.
- Films with few ratings are never recommended, because the models use ratings and not content.
- The dataset only includes people with at least 20 ratings, so truly casual users are missing.
- The timings were taken on a shared, busy laptop and leave out the web server.

## Commands

| Command | What it runs |
|---|---|
| `make demo` | Install and open the app |
| `make test` | All tests; browser tests are skipped if no browser is installed |
| `make lint` | Code check, and that the tables here match the result files |
| `make bench` | Choose settings, run the test, time requests: about 10 minutes |
| `make record` | Re-record the video, screenshot and replay |

`recsys/` is the recommender and page, `bench/` the evaluation, `results/` its output. Also: [design decisions](docs/decisions.md) and an [interview guide](docs/interview.md).

## Credits and license

Built by Srikar Sankranti with substantial help from Claude, Anthropic's AI model, which wrote much of the code, tests and documentation under my direction.

Data: MovieLens ml-latest-small, by GroupLens at the University of Minnesota, which does not endorse this project. F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

The code is under the [MIT License](LICENSE). **The data is not**: it, the replay and the result files stay under the [MovieLens terms](data/README.md), which forbid commercial use without permission.
