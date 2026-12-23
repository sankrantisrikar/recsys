# Benchmarks

Every table is written from `results/*.json` by `python -m bench.report`; CI fails if one drifts. All numbers are offline
tests on old ratings. They say nothing about what people would do with a live recommender.

## How the test works

- **Data:** MovieLens ml-latest-small: 100,836 ratings, 610 people, 9,742 films, 1996 to September 2018.
- **Walk forward:** at the start of each quarter, fit on everything rated before it, then test on what each person rated 4
  or more in the next three months. 2010 Q1 to 2018 Q3, 35 quarters.
- **Who:** people with at least 5 earlier ratings and one liked film in the quarter: 349 cases from 82 people.
- **Ranking:** every film known at the time is ranked, 6,269 in the first quarter and 9,573 in the last. No sampling.
- **Averages:** first within a person, then over people. Intervals are 95% bootstrap intervals over people (10,000 draws).
  p is a two-sided paired sign-flip test over people.
- **NDCG@10** is 1 when all ten films were liked next. **Recall@K** is the share of all liked films in the first K,
  including films nobody had rated yet, which no stage could find.

## Stages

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

Variety is the average genre difference between two films in a list, from 0 to 1.

<!-- table:comparisons -->
| Comparison | Difference in NDCG@10 (95% interval) | p | People better / same / worse | Role |
| --- | ---: | ---: | ---: | ---: |
| Learned ranker − popular films | −0.006 (−0.033 to +0.017) | 0.638 | 33 / 31 / 18 | main, chosen in advance |
| Learned ranker − merged candidates (rank fusion) | −0.005 (−0.027 to +0.014) | 0.626 | 29 / 29 / 24 | second, chosen in advance |
| Merged candidates (rank fusion) − popular films | −0.001 (−0.022 to +0.017) | 0.935 | 27 / 34 / 21 | extra |
| Item neighbours − popular films | −0.004 (−0.026 to +0.015) | 0.748 | 26 / 36 / 20 | extra |
| Matrix factorization − popular films | −0.010 (−0.037 to +0.013) | 0.470 | 29 / 33 / 20 | extra |
| Ranker + diversity − learned ranker | +0.001 (−0.002 to +0.003) | 0.614 | 24 / 41 / 17 | extra |
| Ranker + diversity − popular films | −0.006 (−0.033 to +0.018) | 0.674 | 32 / 31 / 19 | extra |
<!-- end -->

**Nothing beats the popular list.** The test cannot rule out a modest gain or a larger loss: 82 people is few, and the
interval for the main comparison runs from 41% below the baseline's score to 21% above it. The five extra comparisons are
not corrected for multiple testing; none is significant anyway.

The diversity step did what it should: more variety with no measurable loss.

## Finding candidates

A film missing from the 200 candidates can never be recommended, so this is measured apart from ranking.

<!-- table:recall -->
| Candidates from | Recall@50 | Recall@100 | Recall@200 | Recall@300 |
| --- | ---: | ---: | ---: | ---: |
| Popular films | 13.5% | 19.0% | 28.2% | 33.1% |
| Item neighbours | 11.9% | 18.7% | 25.9% | 32.0% |
| Matrix factorization | 13.3% | 22.0% | 34.6% | 40.4% |
| Merged candidates (rank fusion) | 14.1% | 22.5% | 31.6% | 39.8% |
| Limit: films known at the time | 84.3% | 84.3% | 84.3% | 84.3% |
<!-- end -->

Personal retrieval does find more: merged candidates beat the popular list at 200 by 3.4 points (0.5 to 7.0, p = 0.030,
an extra comparison). Matrix factorization alone finds more than the merge at this depth, so fusing in two weaker lists
cost some recall here. The merge was fixed in advance and was not changed after seeing this.

Which liked films reach the candidates depends almost entirely on how many ratings they already had:

<!-- table:films -->
| Earlier ratings of the film | Liked films | Reached the 200 candidates |
| --- | ---: | ---: |
| 0 (unknown film) | 756 | 0 (0.0%) |
| 1 to 4 | 763 | 0 (0.0%) |
| 5 to 19 | 946 | 120 (12.7%) |
| 20 or more | 1,399 | 974 (69.6%) |
<!-- end -->

About 39% of all liked films had fewer than 5 earlier ratings, and none of those reached the candidates. This is the largest
single limit on the system, and no ranker can fix it.

## Ordering candidates

Here only liked films that reached the candidates count (222 cases, 70 people). A perfect ranker of these candidates would
score 0.466 on the full NDCG@10, so there is plenty of room above every stage.

<!-- table:inside -->
| Order of the same 200 candidates | NDCG@10 inside the candidates (95% interval) |
| --- | ---: |
| By popularity | 0.137 (0.096 to 0.184) |
| By rank fusion | 0.140 (0.099 to 0.184) |
| By the learned ranker | 0.150 (0.114 to 0.189) |
<!-- end -->

## By length of history

<!-- table:history -->
| History before the cutoff | People | Cases | Popular films | Merged candidates (rank fusion) | Learned ranker |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 to 49 ratings | 21 | 34 | 0.148 (0.062 to 0.245) | 0.125 (0.051 to 0.210) | 0.078 (0.035 to 0.125) |
| 50 to 199 ratings | 30 | 62 | 0.091 (0.050 to 0.141) | 0.080 (0.037 to 0.130) | 0.083 (0.047 to 0.124) |
| 200 or more ratings | 45 | 253 | 0.050 (0.023 to 0.084) | 0.064 (0.028 to 0.112) | 0.081 (0.048 to 0.123) |
| Under 5 (popular list only) | 225 | 226 | 0.393 (0.355 to 0.432) | not run | not run |
<!-- end -->

The pattern goes the way you would expect, with personal stages doing relatively better for long histories. But these slices are
small, the intervals overlap widely, and we did not plan a test for them.

New people score far higher because they rate many well-known films in their first sitting, so a popular list is close to
what they are about to rate. These scores are not comparable with the rows above.

## What the usual test would have said

Many projects hide each person's last 20% of ratings, whatever the date. Same models, same settings:

<!-- table:usual -->
| Test | People | Test ratings in a training sitting | Popular films | Merged candidates | Difference (95% interval) | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Split by date (this project)** | 82 | 0.0% | 0.081 | 0.080 | −0.001 (−0.022 to +0.017) | 0.935 |
| Last 20% per person: everyone | 592 | 48.4% | 0.066 | 0.108 | +0.041 (+0.031 to +0.052) | <0.001 |
| Last 20% per person: the people in the main test | 82 | 15.7% | 0.160 | 0.154 | −0.005 (−0.038 to +0.026) | 0.745 |
| Last 20% per person: people with one sitting | 294 | 100.0% | 0.044 | 0.083 | +0.038 (+0.026 to +0.051) | <0.001 |
| Last 20% per person: the rest | 216 | 50.2% | 0.061 | 0.124 | +0.063 (+0.046 to +0.081) | <0.001 |
<!-- end -->

The usual test declares a clear win for personal lists. **That win comes entirely from people outside our main test.** For
the 82 people who came back in a later quarter, it shows no gain either. So *who*
is tested matters at least as much as how the split is made. For the others, half or more of the test ratings sit in the
same sitting as training ratings. We cannot separate that from two other differences: the usual test also trains on
ratings made later by other people, and it includes people who never return.

This breakdown was added after the first test run. It changes no model or setting.

## Controls

<!-- table:controls -->
| Control | NDCG@10 | Honest version | Recall@200 | Honest version |
| --- | ---: | ---: | ---: | ---: |
| Popularity that can see the test quarter (planted leak) | 0.086 | 0.081 | 31.4% | 28.2% |
| Item neighbours, people shuffled | 0.071 | 0.077 | 21.2% | 25.9% |
| Matrix factorization, people shuffled | 0.049 | 0.071 | 20.4% | 34.6% |
<!-- end -->

- **Planted leak:** letting popularity see the test quarter raises its scores, even though one quarter is a small part of
  a five-year window.
- **Shuffled people:** if each rating is given to a random person, both personal models lose recall. NDCG@10 is a weak
  check here because the real models had no advantage to lose.
- **Shuffled labels:** with real labels the ranker's AUC on test lists is 0.681. Over 100 rankers trained on shuffled labels
  the mean is 0.497 (standard error 0.007), where guessing is 0.5.

## Request time

597 people, one request after another, on the 2018 Q3 snapshot (9,573 films). Fitting that snapshot takes a little over a second.

<!-- table:latency -->
| Step | p50 (ms) | p95 (ms) | Slowest (ms) |
| --- | ---: | ---: | ---: |
| Popular films | 0.46 | 0.57 | 1.00 |
| Item neighbours | 4.43 | 21.56 | 101.32 |
| Matrix factorization | 0.72 | 0.91 | 3.86 |
| Matrix factorization, the full scan alone | 0.02 | 0.03 | 0.05 |
| **Whole request** | 6.39 | 23.45 | 92.97 |
<!-- end -->

The full scan of all film vectors takes a small fraction of a millisecond, so an approximate index would have nothing to
speed up. The slow part is comparing films with long histories. The time excludes the web server.

## Settings, chosen on 2005 to 2009

279 cases from 52 people. These are the best of many tries on the validation set, so they are optimistic.

<!-- table:tuning -->
| Model | Best setting | Validation NDCG@10 | Settings tried |
| --- | ---: | ---: | ---: |
| Popular films | years = 5 | 0.070 | 5 |
| Item neighbours | signal = liked, k = 100000, shrink = 50 | 0.085 | 18 |
| Matrix factorization | signal = liked, factors = 32, alpha = 10, reg = 50 | 0.090 | 54 |
| linear | penalty = 0.0001 | 0.091 |  |
| linear | penalty = 0.001 | 0.091 |  |
| linear | penalty = 0.01 | 0.090 |  |
| linear | penalty = 0.1 | 0.090 |  |
| boosted trees |  | 0.084 |  |
| none (merged order) |  | 0.093 |  |
<!-- end -->

The factorization picked the most factors and strongest penalty offered, so a wider grid might do better. The ranker did
not beat the plain merge on validation either; the plan was to test it anyway.

Diversity: the largest strength that keeps 95% of the score at strength 0.

<!-- table:diversity -->
| Strength | Validation NDCG@10 | Variety |
| --- | ---: | ---: |
| 0.0 | 0.091 | 0.787 |
| 0.05 | 0.090 | 0.793 |
| 0.1 | 0.089 | 0.800 |
| 0.2 | 0.088 | 0.813 |
| 0.3 (chosen) | 0.088 | 0.829 |
| 0.4 | 0.084 | 0.844 |
| 0.5 | 0.083 | 0.864 |
<!-- end -->

## Runs

Apple M4, 10 cores, macOS, Python 3.13. **The machine was not quiet**: other builds were running, as the load averages show.
That affects the timings, not the scores.

<!-- table:runs -->
| File | Date (UTC) | Commit | Time | Load average |
| --- | ---: | ---: | ---: | ---: |
| `results/tuning.json` | 2026-12-23 20:24 | `6722343` | 445 s | 4.7 → 11.2 |
| `results/experiment.json` | 2026-12-23 20:43 | `7b98e16` | 111 s | 1.9 → 3.1 |
| `results/latency.json` | 2026-12-23 20:44 | `7b98e16` | 12 s | 3.1 → 3.2 |
<!-- end -->

Repeat with `make bench`. Scores should match closely on other machines; timings will not.
