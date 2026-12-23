# Interview guide

## In one minute

The project recommends films in stages: popular list, candidate search, learned ranker, variety. I tested it the way it would
be used: fit on the past, score on the next three months, 35 times. On 82 returning people no stage clearly beat the
popular list. The usual test, hiding each person's last ratings, would have shown a clear win. I traced that win to people
who are not the ones coming back.

## Code to know

| Read this | Be able to explain |
|---|---|
| `Snapshot` in `recsys/data.py` | Why every model takes a snapshot, and why the comparison is `<` and not `<=` |
| `ItemNeighbours.scores` in `recsys/retrieve.py` | Cosine similarity between films, and what the shrinkage does to rare films |
| `Factorization.solve` in `recsys/retrieve.py` | Why each half-step is a linear solve, and how zeros are counted without looping over them |
| `Factorization.person_vector` | Folding in: serving someone who was not in training |
| `fit_weights` in `recsys/rank.py` | The softmax loss and its gradient |
| `diversify` in `recsys/rerank.py` | The greedy choice and what `strength` trades |
| `tests/test_time.py` | Changing the future, and why a planted leak is needed to trust the test |

## Likely questions

**Why not one train/test cutoff?** Fewer than 30 returning people would be left to test on. Walking forward gives 82.

**Is walking forward leakage-free if the same person appears many times?** Each quarter's models see only earlier ratings.
Repeats make cases dependent, not leaky, so I average within a person and resample people.

**Why might the ranker lose to popularity?** It learns from several hundred lists. Popularity is a low-variance estimate and
liked films are mostly well-known ones. I can only say there is no clear difference, not that they are equal.

**Why is the ranker linear?** Its score splits into exact reasons, and boosted trees did worse on validation.

**Why no approximate index?** The exact scan takes well under a millisecond for under 10,000 films.

**What would you do next?** Attack candidate recall for films with few ratings, using text or cast, since 39% of liked
films had under 5 earlier ratings and none became candidates. Then get more people before tuning any ranker.

**What do these numbers say about a real product?** Little. People could only rate what MovieLens showed them, and a live
list changes behaviour. That needs an experiment on users.

## Answer these without help

1. Derive the ALS update for one person, starting from the weighted squared loss. Where does the shared matrix come from?
2. A shuffled-label ranker can have NDCG above that of a random order while its AUC is 0.5. Why?
3. The two tests disagree about personal lists. List every difference between them, and design a test that separates two.

## Resume bullets

- Built a staged film recommender (item neighbours, ALS matrix factorization, listwise ranker, diversity re-ranking) with
  NumPy and SciPy, and evaluated it over 35 walk-forward quarters against the full catalogue; found no clear gain over
  popularity for 82 returning users (NDCG@10 0.074 vs 0.081, paired p = 0.64).
- Showed that a common per-user holdout reports a significant gain (+0.041 NDCG@10, 592 users) that disappears for returning
  users, and proved the pipeline free of future leakage with tests that rewrite the future and catch a planted leak.
