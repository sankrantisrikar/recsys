# Design decisions

Sections 1 to 8 were written before any model was scored. Only counts of users, ratings and dates had been looked at.
Changes made later are listed at the end, with the reason.

## 1. The question

A recommender has stages: find candidates, rank them, then adjust the list. Which stages earn their place on a small
dataset, when the test is honest about time? If a simple baseline wins, that is the headline.

## 2. What a MovieLens timestamp means

It is when a person **rated** a film, not when they watched it. Many people rate dozens of films in one sitting: the
median person's whole history spans about 78 minutes. So "predict the next rating" is mostly "predict what the MovieLens
site showed next".

The common split (each person's last 20% of ratings) puts the test in the middle of a sitting for 95% of people. It also
trains on other people's future. We use it only as a contrast, to show how much it changes the scores.

## 3. Split: walk forward through calendar quarters

One global cutoff is honest but leaves fewer than 30 returning people to test on. So we use many:

- At the start of each quarter, every model is fitted on ratings made **before** that moment, by anyone.
- The test is what each person rated 4 stars or more in the next three months.
- 2000 to 2004 only supplies training lists for the ranker. **2005 to 2009 is validation**: every setting is chosen there.
  **2010 to September 2018 is the test**, run with the settings frozen.
- A case is one person in one quarter, with at least 5 earlier ratings and at least one liked film in the quarter.
- Scores are averaged within a person first, then across people, so one heavy user counts once. Intervals resample people.

## 4. Stages

| Stage | Choice | Why |
|---|---|---|
| Baseline | Most-rated films, all time or recent | Hard to beat on small data |
| Retrieval | Item-based neighbours, and implicit-feedback matrix factorization (ALS) | Two different views; both short enough to read |
| Merge | Reciprocal rank fusion of the three lists, best 200 kept | No training, and itself a fair baseline for the ranker |
| Ranking | Linear model with a softmax loss over each list | Every score splits exactly into reasons we can show |
| Diversity | Maximal marginal relevance on genres | One clear knob |

The ranker for a quarter learns only from quarters that had already ended. A gradient-boosted ranker is compared on
validation; it replaces the linear one only if it scores higher there.

Not used: a two-tower network (about 600 people is too few to train one, and with only ids as input it is close to matrix
factorization), and an approximate nearest-neighbour index (fewer than 10,000 films; the exact scan is timed instead).

## 5. Rules fixed in advance

- Settings are chosen by validation NDCG@10, including the baseline's own settings, so the baseline is not a weak one.
- Diversity strength: the largest value on the grid that keeps at least 95% of the validation NDCG@10.
- **Main comparison:** NDCG@10 of the learned ranker against the popularity baseline on the test period, paired by person.
  Second: the ranker against rank fusion, which needs no learning.
- Every film with a rating before the cutoff is ranked. No sampled negatives.
- Liked films that nobody had rated before the cutoff cannot be recommended. They still count as misses in recall.

## 6. New people and new films

With fewer than 5 ratings the system does not pretend to personalise: it returns the popular list and says so. Unknown
films in a history are ignored. New films enter the catalogue at the next quarter after their first rating.

## 7. Checks

- Change, delete or invent any rating after the cutoff: every candidate, feature and score must stay identical.
- The same check must fail when a leak is planted on purpose.
- A ranker trained on shuffled labels must fall to chance. Chance is judged by AUC (0.5), not NDCG: a random direction
  sometimes points towards popularity, and NDCG rewards that more than it punishes the opposite.
- Neighbours and factorization trained on shuffled people must lose their advantage over popularity.

## 8. Data licence

ml-latest-small may be redistributed under its own terms, without commercial use, so the two needed files are in the
repository and the demo works offline. ml-1m and ml-25m forbid redistribution and are not used. GroupLens calls this a
development dataset, not one for shared research results: the numbers here compare stages, they are not a benchmark claim.

---

# Changes made after scoring started

| Change | Why | Effect on models |
|---|---|---|
| The planted leak now counts the same five years as the baseline, shifted to include the test quarter | The first version counted all ratings ever made. That is a different baseline, and it scored lower than the honest one | None |
| Shuffled people are also judged on Recall@200 | The personal models had no NDCG advantage to lose, so NDCG alone checked nothing | None |
| The usual split is also reported for three groups of people | It tests 592 people and the main test 82, so the headline difference mixed two effects. The breakdown showed the gain is absent for the 82, which corrected our first reading that the split itself inflates every score | None |
| The merge was kept, although factorization alone had better Recall@200 on the test | Changing it now would be choosing on the test set | None |

The first full test run and the later ones gave identical scores for every stage.

## Smaller choices

- **Settings are chosen by NDCG@10, even for retrieval.** Each search is also reported as a recommender of its own, and one
  rule is easier to trust than two. Recall@200 might have picked other settings.
- **The demo ships saved ranker weights.** Learning them means walking through every earlier quarter. A test relearns the
  first set from ratings before 2010 only and compares.
- **The demo's default person** is the middle one by number of films liked next, in the last complete quarter, so it is not
  a chosen success. The person whose list gets worse is chosen on purpose, and the demo says why.
- **Dependencies:** NumPy and SciPy to run; scikit-learn only for the boosted-tree comparison.
