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
<!-- end -->

Variety is the average genre difference between two films in a list, from 0 to 1.

<!-- table:comparisons -->
<!-- end -->

**Nothing beats the popular list.** The test cannot rule out a modest gain or a larger loss: 82 people is few, and the
interval for the main comparison runs from 41% below the baseline's score to 21% above it. The five extra comparisons are
not corrected for multiple testing; none is significant anyway.

The diversity step did what it should: more variety with no measurable loss.

## Finding candidates

A film missing from the 200 candidates can never be recommended, so this is measured apart from ranking.

<!-- table:recall -->
<!-- end -->

Personal retrieval does find more: merged candidates beat the popular list at 200 by 3.4 points (0.5 to 7.0, p = 0.030,
an extra comparison). Matrix factorization alone finds more than the merge at this depth, so fusing in two weaker lists
cost some recall here. The merge was fixed in advance and was not changed after seeing this.

Which liked films reach the candidates depends almost entirely on how many ratings they already had:

<!-- table:films -->
<!-- end -->

About 39% of all liked films had fewer than 5 earlier ratings, and none of those reached the candidates. This is the largest
single limit on the system, and no ranker can fix it.

## Ordering candidates

Here only liked films that reached the candidates count (222 cases, 70 people). A perfect ranker of these candidates would
score 0.466 on the full NDCG@10, so there is plenty of room above every stage.

<!-- table:inside -->
<!-- end -->

## By length of history

<!-- table:history -->
<!-- end -->

The pattern goes the way you would expect, with personal stages doing relatively better for long histories. But these slices are
small, the intervals overlap widely, and we did not plan a test for them.

New people score far higher because they rate many well-known films in their first sitting, so a popular list is close to
what they are about to rate. These scores are not comparable with the rows above.

## What the usual test would have said

Many projects hide each person's last 20% of ratings, whatever the date. Same models, same settings:

<!-- table:usual -->
<!-- end -->

The usual test declares a clear win for personal lists. **That win comes entirely from people outside our main test.** For
the 82 people who came back in a later quarter, it shows no gain either. So the main reason the two tests disagree here is
*who* they test, not only how the split is made. About half of the other people's test ratings sit in the same sitting as
their training ratings. We cannot separate that from two other differences: the usual test also trains on ratings made later
by other people, and it includes people who never return.

This breakdown was added after the first test run. It changes no model or setting.

## Controls

<!-- table:controls -->
<!-- end -->

- **Planted leak:** letting popularity see the test quarter raises its scores, even though one quarter is a small part of
  a five-year window.
- **Shuffled people:** if each rating is given to a random person, both personal models lose recall. NDCG@10 is a weak
  check here because the real models had no advantage to lose.
- **Shuffled labels:** with real labels the ranker's AUC on test lists is 0.681. Over 100 rankers trained on shuffled labels
  the mean is 0.497 (standard error 0.007), where guessing is 0.5.

## Request time

597 people, one request after another, on the 2018 Q3 snapshot (9,573 films). Fitting that snapshot takes about 1.5 s.

<!-- table:latency -->
<!-- end -->

The full scan of all film vectors takes a small fraction of a millisecond, so an approximate index would have nothing to
speed up. The slow part is comparing films with long histories. The time excludes the web server.

## Settings, chosen on 2005 to 2009

279 cases from 52 people. These are the best of many tries on the validation set, so they are optimistic.

<!-- table:tuning -->
<!-- end -->

The factorization picked the most factors and strongest penalty offered, so a wider grid might do better. The ranker did
not beat the plain merge on validation either; the plan was to test it anyway.

Diversity: the largest strength that keeps 95% of the score at strength 0.

<!-- table:diversity -->
<!-- end -->

## Runs

Apple M4, 10 cores, macOS, Python 3.13. **The machine was not quiet**: other builds were running, as the load averages show.
That affects the timings, not the scores.

<!-- table:runs -->
<!-- end -->

Repeat with `make bench`. Scores should match closely on other machines; timings will not.
