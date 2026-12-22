# anomaly-kaggle

FMI Anomaly Detection 2026–2027 competition - Stan David Florin, group 410, master SAL
The competition is in directory comp1/

## Contents
- [The task](#the-task)
- [How to run](#how-to-run)
- [Code structure](#code-structure)
- [0. When we send a new submission](#0-when-we-send-a-new-submission)
- [1. Data standardization](#1-data-standardization)
- [2. Data observations using PCAs](#2-data-observations-using-pcas)
- [3. First models: PCA + Mahalanobis distance scoring](#3-first-models-pca--mahalanobis-distance-scoring)
- [4. Finding the number of blobs](#4-finding-the-number-of-blobs)
- [5. Gaussian Mixture models](#5-gaussian-mixture-models)
  - [2 blobs](#gaussian-mixture-2-blobs)
  - [Many blobs and the small blob](#gaussian-mixture-many-blobs-and-the-small-blob)
  - [Group first, then individual points](#group-first-then-individual-points)
  - [Likelihood ratio](#likelihood-ratio)
  - [Bagging and kNN](#bagging-and-knn)
  - [Choosing the standardization](#choosing-the-standardization)
  - [Rarity: the final scoring algorithm for the gmm model](#rarity-the-final-scoring-algorithm-for-the-gmm-model)
- [6. Final scores](#6-final-scores)
- [7. Final submissions](#7-final-submissions)

## The task
The data has 234,385 rows and 37 numeric features (f01–f37), with no labels. Only about 0.1–0.2% of the points are anomalies, roughly 234 to 469 points. Each row gets a score in [0, 1], and the leaderboard measures Average Precision, so what counts is the order: the ~400 most different points have to come first.

## How to run

```bash
pip install -r comp1/requirements.txt
cd comp1
python scripts/build_submission.py --list                  # all submissions that can be rebuilt
python scripts/build_submission.py gmm_bagged50_rarity     # rebuilds a file in output/submissions
python scripts/plot.py                                     # PCA and correlation plots, in output/graphics
```

`data.csv` is not in the repo, must be downloaded from Kaggle and be placed in `fmi-anomaly-detection-2026-2027/`.

## Code structure

```text
comp1/
├── scripts/                 # all the code
│   ├── data.py              # loading, standardization, PCA, whitening
│   ├── plot.py              # data plots
│   ├── model.py             # Model base class
│   ├── models/              # one file per model
│   ├── build_submission.py  # rebuilds any submitted submission, starting from data.csv
│   ├── count_blobs.py       # BIC for 1-70 blobs: how many blobs the data has (section 4)
│   ├── plot_likelihood_example.py, plot_quantile_example.py, plot_student_example.py  # explanatory figures
│   └── plot_tail_example.py, plot_mockup_example.py  # shape of the tail, mock-up (Figure 5)
├── requirements.txt         # pinned library versions
├── distributions/           # one histogram per feature
└── output/
    ├── submissions/         # submission files
    └── graphics/            # figures
```

## 0. When we send a new submission

Because of the limited number of submissions per day, we submit a score only if it is different enough with the previous best submission so far. In our case, if the top 400 ranking and their scores are similar (for example, above ~95% shared), this means the score won't change, so we won't submit it. Table 2 (section 3) is an example: for PCA models, after 16 components the top 400 stays 96–99% the same, so no more PCA versions were sent.

## 1. Data standardization
In data.py, we will have more ways to "standardize our data", like: normal standardization, whitening etc.

Description for each algorithm:

- `standardize` (z-score): `z = (x - mean) / std`. Every feature is shifted to mean 0 and divided by its std, so all 37 features weigh the same. The shape of each feature stays the same.
- `robust_standardize`: `z = (x - median) / (1.4826 * MAD)`, with `MAD = median(|x - median|)`. The same idea, but with the median instead of the mean and the MAD (the typical distance to the median) instead of the std. Extreme points barely move the median and the MAD, so they cannot stretch the scale. The 1.4826 makes the MAD equal to the std on a bell curve.
- `reshape("quantile")`: `z = Φ⁻¹(rank(x) / n)`, where `Φ⁻¹` is the inverse of the standard normal CDF (cumulative distribution function). The values of a feature are sorted, each one gets its place (0% = smallest, 100% = largest) and is replaced by the bell-curve value at that same place. The order is kept, but long tails are pulled in (Figure 7).
- `reshape("yeojohnson")`: for `x ≥ 0`: `((x + 1)^λ - 1) / λ` (or `log(x + 1)` if `λ = 0`); for `x < 0`: `-((1 - x)^(2 - λ) - 1) / (2 - λ)` (or `-log(1 - x)` if `λ = 2`); `λ` is fitted per feature. A power function (similar to log or square root), chosen per feature, that makes a skewed feature symmetric; then z-score.
- `pca(k)`: `Z = X_std · V_k`, where `V_k` holds the k eigenvectors of the correlation matrix with the largest eigenvalues. Finds the k directions in which the data spreads the most and keeps only those.
- `whiten_features()`: `Z = (X - μ) · C^(-1/2)`, with `C^(-1/2) = V · diag(1/√λ) · Vᵀ` (eigenvectors `V` and eigenvalues `λ` of the covariance `C`). Removes the correlations between features and gives every direction variance 1, keeping all 37 dimensions. After it, the plain distance between points is the Mahalanobis distance. All final models use it.
- `whiten_features(robust=True)`: the same formula, with `μ` and `C` from MinCovDet. The same, but the center and the covariance come from the tightest part of the data (MinCovDet), so outliers cannot stretch them.

## 2. Data observations using PCAs
Before building a model, it is necessary to understand the shape of the data. For easier visualization, we used PCA 2D and PCA 3D, hoping to get a shape.

![2D PCA](comp1/output/graphics/pca_2d.png)

*Figure 1: the data projected on the first 2 PCA components, colored by distance from the center.*

Looking at this structure, we observe a big blob, a potential smaller blob, and a tail. We can guess that the anomaly points are those in the tail. We get a first scoring using Mahalanobis distance. Of course, reducing a 37-feature data in 2D may miss a lot of content.

![3D PCA from several angles](comp1/output/graphics/pca_3d_angles.png)

*Figure 2: the first 3 PCA components, seen from 9 angles.*

Looking through more angles, we observe the initial of the tail from Figure 1 may actually be another smaller blob.

## 3. First models: PCA + Mahalanobis distance scoring

### Mahalanobis on the first k components

Based on the first observations, we can try simple PCA with Mahalanobis distance.

*Table 1: Mahalanobis distance on the first k PCA components.*

| Submission | Score |
|---|---|
| try1 (PCA 2D) | 0.02282 |
| try2 (PCA 3D) | 0.09256 |
| try3 (PCA 4D) | 0.11137 |

Because of limited amount of submissions per day, we compared the scoring and their top (from most anomalous data point to the least) if there are any changes.

*Table 2: share of the top 400 that stays the same when one more PCA component is added (Mahalanobis distance).*

| Components | Top 400 unchanged |
|---|---|
| 2 → 3 | 43.5% |
| 3 → 4 | 72.3% |
| 4 → 5 | 73.5% |
| 5 → 6 | 82.5% |
| 6 → 7 | 93.3% |
| 7 → 8 | 71.5% |
| 8 → 9 | 83.8% |
| 9 → 10 | 85.8% |
| 10 → 11 | 86.0% |
| 11 → 12 | 78.0% |
| 12 → 13 | 89.8% |
| 13 → 14 | 84.5% |
| 14 → 15 | 82.3% |
| **15 → 16** | **96.3%** |
| 16 → 17 | 97.5% |
| 17 → 18 | 96.8% |
| 18 → 19 | 95.5% |
| 19 → 20 | 98.3% |
| 20 → 21 | 97.3% |
| 21 → 22 … 35 → 36 | 96–99% |

As we can see, from 16 components, there are not many changes, so it is redundant to send any further. The latest test with PCA will be PCA-16.

### Robust Mahalanobis on 16 components (MinCovDet)

The scoring was still too low, so we looked at its distribution.

![Robust distance distribution](comp1/output/graphics/pca16d_robust_distribution.png)

*Figure 3: distribution of the robust distance on 16 components (pca16d, score 0.17743).*

The distance distribution has two jumps, like 2 Gauss Bells combined. This confirms our hypothesis that we have at least 2 blobs. This shows us that using Mahalanobis distance is not good enough.

### Other models: LOF and Isolation Forest
- lof (k = 200): Local density does not separate anomalies well from the edges of the cloud (0.036).
- Isolation Forest: the tail breaks the isolation forest, making it bad at detecting the anomalies.

## 4. Finding the number of blobs

Going back to 37 dimensions, even without plotting, we can try to find a way to preview a structure at least mathematically. The above distance distribution hints us that we may have more blobs. 

With `count_blobs.py` we will count how many such blobs we have, in order to confirm our hypothesis. 
So a blob is just a cloud of data points, with a center, a shape that depends on how it is spread on any of 37 axes and a scale. For a number of k blobs we:
- find k possible distinct centers randomly
- for each point, we find on which blob we can put it in, like in a bucket
- adding points may change the blob's structure, so we recompute the center, shape and scale
- repeat until the blobs are stabilized

We compute this number for more K values. We may be tempted to use a big K, but that means a lot of compute and overfit. We will choose the proper K using BIC.

**How many blobs?** The algorithm does not find K by itself, so we run it for K = 1, 2, …, 10, and then for 15, 20, 25, 30, 40, 50 and 70. More blobs always fit the points a little better, so the fit alone cannot choose K. We use BIC (Bayesian Information Criterion), which penalizes every extra blob:

`BIC = −2 · ln(L) + p · ln(N)`

- `L` = how probable the points are under the blobs that were found (the fit);
- `p` = the number of parameters: 741 per blob (37 for the center, 703 for the shape, 1 for the size);
- `N` = 234,385 points.

BIC (Bayesian Information Criterion, Schwarz, 1978) compares models by how probable the data is under each model, with the parameters averaged out instead of fixed at their best values.

The lower the BIC, the better. A new blob is worth it only if it improves the fit more than the penalty costs.

*Table 3: BIC for 1 to 70 blobs.*

| Blobs | BIC | Drop from the row above |
|---|---|---|
| 1 | 24,619,878 | – |
| **2** | **21,209,388** | **3,410,490** |
| 3 | 20,246,514 | 962,874 |
| 4 | 19,671,866 | 574,649 |
| 5 | 19,235,451 | 436,415 |
| 6 | 18,829,444 | 406,007 |
| 7 | 18,356,752 | 472,692 |
| 8 | 18,092,087 | 264,665 |
| 9 | 17,879,978 | 212,109 |
| 10 | 17,657,936 | 222,042 |
| 15 | 16,960,526 | 697,410 |
| 20 | 16,354,863 | 605,663 |
| 25 | 16,071,985 | 282,878 |
| 30 | 15,909,489 | 162,496 |
| 40 | 15,510,818 | 398,671 |
| 50 | 15,329,463 | 181,355 |
| 70 | 14,820,619 | 508,844 |

We observe how from 1 to 2 blobs, we have a big fall, so that confirms the 2 big blobs. This may mean we have more blobs, but with small sizes.

## 5. Gaussian Mixture models

### Finding a model to properly separate 2 blobs and a tail.

My research gave me this new model. We observe how we might have two Gaussian curves but combined. This looks like a Gaussian Mixture might help us a lot. This model describes the data in several Gaussian Blobs, each one having its own structure: center (mean), shape (covariance) and size (share). To see those blobs, we will use the density of the points in that structure. The more dense the points are in a local point, that means we create a Gaussian blob. The anomaly score comes from how unlikely a point is under all blobs together. We will use -log density. 

Based on the previous observations on the previous chapter, we can test this model directly on the data with all 37 features. In order to properly plot these observations, we will plot on different projections and angles.

First, we will try with 2 blobs.

### Gaussian Mixture: 2 blobs
![2 blobs in the 37 features](comp1/output/graphics/blobs_37d.png)

*Figure 4: the 2 blobs found in the 37 features. The first axis is the one that separates the two blobs best (not a PCA axis).*

On the 37 features, two large blobs are clearly visible (71% / 29%), and the extreme points lie outside both of them. 

We got a small improvement, getting a 0.20848 Average Precision score. This means, we could fine tune this model structure. In consequence, we will use this as baseline model.

We estimated previously the possibility of having more blobs, but smaller. The problem becomes if those blobs are anomalies as well.

### Gaussian Mixture: many blobs and the small blob

Let's try with more blobs, so we can see if we have more Gaussian blobs. This mixture shows us that some smaller blobs are not anomalous, only the tiny one far away is.

The score becomes the sum of P(blob | point) * -log(share of the blob), meaning how likely the point is part of a small blob.

**How many blobs and how they shrink** (one fit with 25 blobs on all the data):

| Blob distance from center | Number of blobs | Average size (% of points) |
|---|---|---|
| 1–2 | 7 | 6.4% |
| 2–3 | 9 | 3.8% |
| 3–5 | 7 | 2.8% |
| 5–8 | 1 | 1.3% |
| 8–19 | 0 | – |
| 19.1 | 1 | **0.18% (~435 points)** |

We don't have a concrete number of blobs, as BIC continues to get lower. Because from K >= 25, the BIC doesn't change that much, we will settle with 25 for now. We observe that in the center we have the big blob, and each blob's shape shrinks depending on its distance from the center, possibly exponentially (`size ∝ e^(−0.42·distance)`). To be easier to visualize, I did a small mockup data set that tries to mimic the current dataset, but in 3D, and plot it.

![Mock-up of the tail](comp1/output/graphics/mockup_tail.png)

*Figure 5: simulated points for two ideas (rows 1 and 2) and the real data (row 3). Left: 3D view, the first axis is the direction of the tiny blob. Middle: number of points along that direction. Right: distance from the center in all 37 dimensions.*

We also may observe a small blob that is far away from the others, with no other blobs between them. Its size doesn't change because of the different number of blobs.

### Group first, then individual points

In conclusion, the anomalies are not only the points outside of the big 2 blobs, as they may be either members of a small blob, or points far away from any blob.

We might as well need a new scoring method. We run the gmm model on more seeds, and more blobs, and keep the runs with blobs with size <=0.25%. Then for each point we make a medium of its positions (in which blob it gets) in the rankings of those runs, so a point that is near the top in most of the runs stays at the top, and a point that got there only once, by luck, goes down.

How it is computed: we run the mixture 12 times (25, 30, 35 and 40 blobs × 3 seeds) and keep only the runs that have a blob of at most 0.25%. A point is in the group if, in more than half of the runs, it sits in a blob smaller than 1%. For each point we average its positions in the ranking over the kept runs, separately for the group score and for the distance to its own blob.

The points that sit in a blob smaller than 1% go first, ordered by the group score; everyone else follows, ordered by their distance to their own blob (Mahalanobis, in that blob's shape).

Score: 0.70926 (`gmm_grouping`).

### Likelihood ratio
![Likelihood ratio example](comp1/output/graphics/likelihood_example.png)

*Figure 6: 2D example of the likelihood ratio. Left: a normal group N and a tiny group T. Right: the score everywhere; the dashed line (score 0) is the border.*

To solve the group of anomalies issue, we will use likelihood ratio. The score is computed like: score = log(share x density) of the tiny blob(s) - log(share x density) of the strongest normal blob. With this score, we compare how well a small blob explains a point against the best normal blob.

If the score is above 0, the tiny blob explains the point better than any normal blob, so the point belongs to the small group. Below 0, a normal blob explains it better. At exactly 0 the two are equal: the point is on the border between the small group and the normal blob (the dashed line in Figure 6).

Score: 0.72656 (`gmm_likelihood_ratio`).


### Bagging and kNN
We use randomness, that means our results may be inconsistent. For example, for a 25 blob gmm, blob with size 0.18% may be considered a blob in one run (SEED), or be ignored in another, or some points may be in different groups in 2 or more runs.

To bring some consistency, we tried to use bagging. It consists in rerunning the fitting on x% of the data points several times, then computing the mean. The main idea is the score per run may be score + lucky_error, and we try to minimize that lucky_error.
Bagging solves the grouping problem, but not the order of the other points.

With kNN we will score the points. We compute the distance between a point to its k neighbours, then sort the points by that system.

| Submission | Group | After the group | Score |
|---|---|---|---|
| `gmm_bayesian_knn500` | Bayesian mixture, 5 fits on all rows | kNN 500 | 0.73929 |
| `gmm_bayesian_bagged_knn500` | Bayesian mixture + bagging | kNN 500 | ~0.739 |
| `gmm_bagged_knn500` | bagging, 20 fits on 70% of rows | kNN 500 | **0.74124** |

### Choosing the standardization

![Quantile transformation](comp1/output/graphics/quantile_example.png)

*Figure 7: the quantile transform on the feature with the longest tails: before, the mapping, after.*

The transformation makes each feature look like a Gaussian bell curve, but it breaks the ordering inside the group (~0.71).

**Scores using different standardizations**

| Standardization | Model | Submission | Score |
|---|---|---|---|
| z-score | 2 blobs | `features_gmm2` | 0.20848 |
| z-score + robust whitening (MinCovDet) | 20 blobs | `gmm_robust_whiten` | 0.64409 |
| z-score + whitening | 25 blobs | `gmm_normal` | 0.67740 |
| quantile + whitening (group) | bagging, then kNN | `gmm_bagged_quantile_knn500_zknn` | ~0.71 |
| z-score + whitening | bagging, then kNN | `gmm_bagged_knn500` | **0.74124** |

**Final choice for data modeling**
Based on the results, we use z-score, to reduce each feature to the same scale, whitening to eliminate the correlations between the columns and we will try using 25 blobs.

### Rarity: the final scoring algorithm for the gmm model
After grouping the points, the remaining points are ordered by how improbable they are under the normal blobs, using rarity, which is defined as −log of the summed density of the normal blobs (share > 0.25%), averaged over the same bagged fits that give the group. The best result (0.75676 with 20 mixtures, 0.75721 with 50).

| Submission | After the group | Score |
|---|---|---|
| `gmm_bagged_knn500` | kNN 500 (for comparison) | 0.74124 |
| `gmm_rarity_exp075` | rarity, blobs with a slower edge than a Gauss bell | 0.74883 |
| `gmm_bagged50_rarity_full` | rarity from 20 fits on all rows | 0.75172 |
| `gmm_bagged50_rarity_student` | rarity with Student-t blobs (heavier tails) | 0.75349 |
| `gmm_bagged50_rarity_rows30` | rarity from fits on 30% of rows | 0.75596 |
| `gmm_bagged_rarity` | rarity, same 20 bagged fits as the group | 0.75676 |
| **`gmm_bagged50_rarity`** | **rarity, same 50 bagged fits as the group** | **0.75721** |

## 6. Final scores

| Submission | Score |
|---|---|
| try1 / try2 / try3 (Mahalanobis 2D / 3D / 4D) | 0.02282 / 0.09256 / 0.11137 |
| submission_lof200 | 0.03564 |
| pca16d | 0.17743 |
| features_gmm2 (2 blobs) | 0.20848 |
| gmm_robust_whiten | 0.64409 |
| gmm_normal | 0.67740 |
| gmm_datatype_average | 0.70 |
| gmm_grouping | 0.70926 |
| gmm_bagged_quantile_knn500_zknn | ~0.71 |
| gmm_likelihood_ratio | 0.72656 |
| gmm_bayesian_knn500 | 0.73929 |
| gmm_bayesian_bagged_knn500 | ~0.739 |
| gmm_bagged_knn500 | 0.74124 |
| gmm_rarity_exp075 | 0.74883 |
| gmm_bagged50_rarity_full | 0.75172 |
| gmm_bagged50_rarity_student | 0.75349 |
| gmm_bagged50_rarity_rows30 | 0.75596 |
| gmm_bagged_rarity | 0.75676 |
| **gmm_bagged50_rarity** | **0.75721** |

## 7. Final submissions

| Submission | Model | Score |
|---|---|---|
| `pca16d` | Robust Mahalanobis (MinCovDet) on the first 16 PCA components | 0.17743 |
| `gmm_normal` | Gaussian Mixture, 25 blobs, score of the small blob | 0.67740 |
| **`gmm_bagged50_rarity`** | **Bagged likelihood ratio group first (50 fits), then rarity** | **0.75721** |
