# AIE425 Assignment 1 - Section THREE, Part 1: Clustering Quality vs Recommendation Quality
# Name: Ibrahim El Gaaly        ID: A20000011
#
# Objective: investigate whether K-means clustering quality (tight, well-separated clusters)
# translates into better recommendation quality, and quantify the accuracy/coverage/cost
# trade-off of clustering-based CF versus global CF (Tasks 1-10 and Q3.1-Q3.4).
#
# How to run (from anywhere):
#     py section3_part1.py          (Windows launcher)
#     python section3_part1.py
# The script finds the project root (the folder that contains dataset/) from this file's own
# location, reads dataset/ratings.csv and writes every table, plot and intermediate file to
# results/section3_part1/ at the project root. No absolute paths are used.
# Missing ratings are absent rows; they are never treated as zeros.

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures to files without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]


# ===========================================================================
# Hand-written K-means and silhouette score (NO scikit-learn)
# ---------------------------------------------------------------------------
# The clustering is implemented from scratch rather than calling scikit-learn.
# `KMeans` runs Lloyd's algorithm (assign -> update) with k-means++ seeding and
# n_init random restarts, keeping the restart with the lowest within-cluster
# sum of squares (WCSS = inertia). `silhouette_score` computes the mean
# silhouette coefficient directly from pairwise Euclidean distances. Both are
# deterministic given random_state, so every Section 3 script rebuilds the
# identical clustering. The small call surface (fit_predict, .inertia_,
# .labels_, .cluster_centers_, silhouette_score(Z, labels)) matches the few
# scikit-learn features this project previously used.
# ===========================================================================
def _kmeans_plus_plus(Z, k, rng):
    """k-means++ seeding: spread the initial centres out, sampling each new one
    with probability proportional to its squared distance to the nearest centre."""
    n = Z.shape[0]
    centres = np.empty((k, Z.shape[1]), dtype=float)
    centres[0] = Z[int(rng.integers(n))]                 # first centre: uniform at random
    d2 = ((Z - centres[0]) ** 2).sum(axis=1)             # squared dist to nearest centre so far
    for c in range(1, k):
        total = d2.sum()
        if total == 0:                                   # all points coincide with a centre
            centres[c] = Z[int(rng.integers(n))]
        else:
            target = rng.random() * total                # roulette-wheel on squared distance
            idx = int(np.searchsorted(np.cumsum(d2), target))
            centres[c] = Z[min(idx, n - 1)]
        d2 = np.minimum(d2, ((Z - centres[c]) ** 2).sum(axis=1))
    return centres


def _lloyd(Z, centres, max_iter, tol):
    """One Lloyd run from given centres: alternate (1) assign each point to its
    nearest centre and (2) move each centre to its members' mean, until the
    labels stop changing or the centre shift falls below tol."""
    n, k = Z.shape[0], centres.shape[0]
    labels = None
    for _ in range(max_iter):
        d2 = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)   # n x k squared distances
        new_labels = d2.argmin(axis=1)                   # assignment step
        new_centres = centres.copy()
        for c in range(k):                               # update step
            in_c = new_labels == c
            if in_c.any():
                new_centres[c] = Z[in_c].mean(axis=0)
            else:                                        # empty cluster: reseat to the farthest point
                far = int(d2[np.arange(n), new_labels].argmax())
                new_centres[c] = Z[far]
                new_labels[far] = c
        shift = float(((new_centres - centres) ** 2).sum())
        centres = new_centres
        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            break                                        # converged: assignment stable
        labels = new_labels
        if shift <= tol:
            break                                        # converged: centres barely moved
    d2 = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    inertia = float(d2[np.arange(n), labels].sum())      # WCSS of the final labelling
    return labels, centres, inertia


class KMeans:
    """Minimal hand-written K-means, Lloyd's algorithm with k-means++ seeding."""

    def __init__(self, n_clusters, random_state=0, n_init=10, max_iter=300, tol=1e-4):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol

    def fit_predict(self, Z):
        Z = np.asarray(Z, dtype=float)
        tol = self.tol * float(Z.var(axis=0).mean())     # scale tol by data variance (as sklearn does)
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31 - 1, size=self.n_init)
        best = None
        for s in seeds:                                  # n_init independent restarts
            rng = np.random.default_rng(int(s))
            centres0 = _kmeans_plus_plus(Z, self.n_clusters, rng)
            labels, centres, inertia = _lloyd(Z, centres0, self.max_iter, tol)
            if best is None or inertia < best[2]:        # keep the lowest-WCSS restart
                best = (labels, centres, inertia)
        self.labels_, self.cluster_centers_, self.inertia_ = best
        return self.labels_


def silhouette_score(Z, labels):
    """Mean silhouette coefficient over all points, from Euclidean distances:
    s(i) = (b - a) / max(a, b), where a = mean distance from point i to the
    other members of its own cluster and b = the smallest mean distance from i
    to any other cluster. Points in singleton clusters score 0. This reproduces
    sklearn.metrics.silhouette_score with metric='euclidean'."""
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    n = len(labels)
    clusters = np.unique(labels)
    col = {c: j for j, c in enumerate(clusters)}
    own = np.array([col[l] for l in labels])
    sizes = np.array([int((labels == c).sum()) for c in clusters])
    sq = (Z ** 2).sum(axis=1)
    mean_to = np.empty((n, len(clusters)), dtype=float)   # mean dist from each point to each cluster
    for j, c in enumerate(clusters):
        M = Z[labels == c]
        d2 = sq[:, None] + (M ** 2).sum(axis=1)[None, :] - 2.0 * (Z @ M.T)
        mean_to[:, j] = np.sqrt(np.maximum(d2, 0.0)).mean(axis=1)
    idx = np.arange(n)
    own_size = sizes[own]
    a = mean_to[idx, own] * own_size / np.maximum(own_size - 1, 1)   # drop the point's own 0 distance
    other = mean_to.copy()
    other[idx, own] = np.inf                              # exclude the own cluster from the b search
    b = other.min(axis=1)
    denom = np.maximum(a, b)
    sil = np.where(denom > 0, (b - a) / denom, 0.0)
    sil[own_size <= 1] = 0.0                              # singleton clusters contribute 0
    return float(sil.mean())

# --- locate the project root (the folder that contains dataset/) from this file's own
# --- location, so the script runs from anywhere with no absolute paths.
HERE = Path(__file__).resolve().parent
ROOT = next(b for b in (HERE, *HERE.parents)
            if (b / "dataset" / "ratings.csv").exists())
DATA = ROOT / "dataset"
RESULTS = ROOT / "results" / "section3_part1"
RESULTS.mkdir(parents=True, exist_ok=True)

# print math symbols even on a Windows cp1252 console
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

_log_file = open(RESULTS / "s3p1_console_output.txt", "w", encoding="utf-8")


class _Tee:
    """Write to the real console and to the log file at the same time."""

    def write(self, text):
        sys.__stdout__.write(text)
        _log_file.write(text)
        return len(text)

    def flush(self):
        sys.__stdout__.flush()
        _log_file.flush()


sys.stdout = _Tee()


def show(obj):
    """Print a DataFrame/Series in full (replaces the notebook's display())."""
    print(obj.to_string())


ratings = pd.read_csv(DATA / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id"})
assert not ratings.duplicated(["user_id", "item_id"]).any()
assert ratings["rating"].isin([1, 2, 3, 4, 5]).all()
print(len(ratings), "ratings loaded")

# ===========================================================================
# Preparation: seed-425 split (training observations only)
# The same hold-out split used across Sections 1-2. All features use the training
# part only, so no test information leaks into the clustering.
# ===========================================================================
data = ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)
rng = np.random.default_rng(SEED)


def hold_out(frame, n_out, rng):
    """Pick n_out random rows so every user and item keeps at least one row behind."""
    order = frame.index.to_numpy()[rng.permutation(len(frame))]
    shuffled = frame.loc[order]
    protected = (set(shuffled.drop_duplicates("user_id").index) |
                 set(shuffled.drop_duplicates("item_id").index))
    return [i for i in order if i not in protected][:n_out]


test_rows = hold_out(data, round(0.20 * len(data)), rng)
remaining = data.drop(test_rows)
valid_rows = hold_out(remaining, round(0.20 * len(remaining)), rng)
data["split"] = "train"
data.loc[test_rows, "split"] = "test"
data.loc[valid_rows, "split"] = "validation"
training = data[data["split"] != "test"]
print("training ratings:", len(training), "| users with training data:", training["user_id"].nunique())

# ===========================================================================
# Task 1: three features per eligible user (training observations only)
# X_u = [ mean rating, log(1 + number of ratings), rating standard deviation ].
# An eligible user has at least 2 training ratings, so the standard deviation is
# defined. The standard deviation uses the population form (divide by N), matching
# the assignment's formula.
# ===========================================================================
g = training.groupby("user_id")["rating"]
features = pd.DataFrame({
    "mean_rating": g.mean(),
    "n_ratings": g.size(),
    "rating_std": g.std(ddof=0),          # population std (divide by N)
})
print("\nusers with training ratings:", len(features))

eligible = features[features["n_ratings"] >= 2].copy()
eligible["log_count"] = np.log1p(eligible["n_ratings"])   # log(1 + n_u)
print("eligible users (>= 2 training ratings):", len(eligible))

feature_cols = ["mean_rating", "log_count", "rating_std"]
eligible[feature_cols + ["n_ratings"]].to_csv(RESULTS / "s3p1_user_features.csv")
print("\nFeature summary (raw):")
show(eligible[feature_cols].describe().round(4))

"""
INTERPRETATION (Task 1)
All 6040 MovieLens-1M users have >= 20 training ratings, so every user is eligible and the
standard deviation is always defined. The three raw features live on very different scales:

| Feature                | mean | std  | what it captures                       |
|------------------------|------|------|----------------------------------------|
| mean_rating            | 3.70 | 0.43 | how generous the user is (1-5 scale)   |
| log_count = log(1 + n) | 4.41 | 0.97 | how active the user is (compressed)    |
| rating_std             | 1.00 | 0.21 | how spread-out their ratings are       |

Mean rating sits near 3.7 on the 1-5 scale, the log-count near 4.4, and the rating spread near
1.0, so the features must be standardised before any distance-based clustering (Task 2);
otherwise the log-count would dominate the Euclidean distance.
"""

# ===========================================================================
# Task 2: Z-score normalization (each feature independently)
# z = (x - mu) / sigma, with mu and sigma the mean and population std of that feature
# across all eligible users. Each column is standardised on its own so no feature
# dominates the K-means Euclidean distance.
# ===========================================================================
X = eligible[feature_cols].to_numpy(float)
mu = X.mean(axis=0)
sigma = X.std(axis=0)                      # population std (divide by N)
Z = (X - mu) / sigma

scaled = pd.DataFrame(Z, index=eligible.index, columns=[c + "_z" for c in feature_cols])
scaled.to_csv(RESULTS / "s3p1_user_features_scaled.csv")

check = pd.DataFrame({"feature": feature_cols, "mu": mu, "sigma": sigma,
                      "z_mean": Z.mean(axis=0), "z_std": Z.std(axis=0)})
print("\nAfter Z-score each feature has mean ~ 0 and std ~ 1:")
show(check.round(6))

"""
INTERPRETATION (Task 2)
Each feature is now centred at 0 with unit standard deviation (z_mean ~ 0, z_std = 1), confirming
the normalization is correct. On the standardised vectors a one-unit move means "one standard
deviation" in every direction, so K-means treats generosity, activity and rating-spread as
equally important rather than letting the largest-scale feature dominate.
"""

# ===========================================================================
# Tasks 3 and 4: K-means for K in {5, 10, 15, 20, 30, 50}
# For each K we report the within-cluster sum of squares (WCSS = K-means inertia),
# the silhouette score (cluster separation, higher is better) and the number of
# users in each cluster. K-means uses random_state = 425 and n_init = 10.
# ===========================================================================
rows = []
size_rows = []
labels_by_k = {}
for K in K_VALUES:
    km = KMeans(n_clusters=K, random_state=SEED, n_init=10)
    labels = km.fit_predict(Z)
    labels_by_k[K] = labels
    sil = silhouette_score(Z, labels)
    sizes = np.bincount(labels, minlength=K)
    rows.append({"K": K, "WCSS": km.inertia_, "silhouette": sil,
                 "min_cluster": int(sizes.min()), "max_cluster": int(sizes.max()),
                 "mean_cluster": float(sizes.mean())})
    for c, n in enumerate(sizes):
        size_rows.append({"K": K, "cluster": c, "n_users": int(n)})
    print(f"K={K:2d}  WCSS={km.inertia_:10.1f}  silhouette={sil:.4f}  "
          f"sizes min/max = {sizes.min()}/{sizes.max()}")

quality = pd.DataFrame(rows)
quality.to_csv(RESULTS / "s3p1_cluster_quality.csv", index=False)
pd.DataFrame(size_rows).to_csv(RESULTS / "s3p1_cluster_sizes.csv", index=False)

# store labels for every K so later tasks can reuse the clustering
assignments = pd.DataFrame({f"cluster_K{K}": labels_by_k[K] for K in K_VALUES}, index=eligible.index)
assignments.to_csv(RESULTS / "s3p1_user_cluster_assignments.csv")

print("\nCluster-quality summary:")
show(quality.round(4))

"""
INTERPRETATION (Tasks 3-4)
| K  | WCSS   | silhouette | min cluster | max cluster |
|----|--------|------------|-------------|-------------|
| 5  | 6800.2 | 0.2510     | 720         | 1693        |
| 10 | 4496.6 | 0.2362     | 306         | 926         |
| 15 | 3491.3 | 0.2349     | 167         | 644         |
| 20 | 2926.0 | 0.2321     | 111         | 516         |
| 30 | 2281.1 | 0.2242     | 41          | 330         |
| 50 | 1605.8 | 0.2309     | 2           | 214         |

- WCSS falls monotonically as K grows (6800 -> 1606): more clusters always fit the training
  points more tightly. The single largest drop is from K = 5 to K = 10 (about 34%), so the
  elbow sits around K = 10.
- Silhouette is highest at K = 5 (0.2510) and then stays modest (0.224-0.235) for all larger K.
  Values this low mean the user feature space is fairly continuous rather than made of
  well-separated blobs - the clusters overlap.
- Cluster balance: for K = 5-20 the clusters are reasonably sized (smallest 111-720 users); at
  K = 30 the smallest cluster falls to 41 users and at K = 50 a tiny cluster of just 2 users
  appears, a sign of over-segmentation.
- Clustering quality therefore favours small K (K = 5 by silhouette, K = 10 by the elbow); large K
  lowers WCSS only by fragmenting the data. Whether that better clustering quality also gives
  better recommendation quality is exactly the trade-off the rest of Part 1 tests.
"""

# ===========================================================================
# Task 5: elbow curve and silhouette score versus K
# ===========================================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(quality["K"], quality["WCSS"], "o-", color="#2b6cb0")
ax[0].set_title("Elbow curve (WCSS vs K)")
ax[0].set_xlabel("K (number of clusters)")
ax[0].set_ylabel("WCSS (inertia)")
ax[0].grid(alpha=0.3)
ax[1].plot(quality["K"], quality["silhouette"], "o-", color="#c05621")
ax[1].set_title("Silhouette score vs K")
ax[1].set_xlabel("K (number of clusters)")
ax[1].set_ylabel("silhouette score")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "s3p1_elbow_silhouette.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\nsaved:", (RESULTS / "s3p1_elbow_silhouette.png").name)

"""
INTERPRETATION (Task 5)
The elbow curve drops steeply from K = 5 to K = 10 (WCSS 6800 -> 4497) and then flattens, so the
"elbow" (where extra clusters stop buying much WCSS reduction) is around K = 10. The silhouette
curve is highest at K = 5 (0.2510) and declines to a narrow 0.224-0.235 band for every larger K.
The two plots point in slightly different directions, which Task 6 resolves.
"""

# ===========================================================================
# Task 6: select a clustering configuration (elbow + silhouette)
# ===========================================================================
q = quality.copy()
q["wcss_reduction_%"] = (-q["WCSS"].pct_change() * 100).round(2)
print("\nElbow / silhouette decision table:")
show(q[["K", "WCSS", "wcss_reduction_%", "silhouette"]].round(4))

CHOSEN_K = 10
print(f"\nSelected configuration: K = {CHOSEN_K}")

"""
INTERPRETATION (Task 6) - selection and the disagreement
- Elbow method -> K ~ 10. The single largest WCSS reduction is from K = 5 to K = 10 (about 34%);
  every later step removes proportionally less, so the curve bends at K = 10.
- Silhouette -> K = 5. Separation is strongest at K = 5 (0.2510) and never recovers.
- The disagreement: silhouette rewards a few wide, well-separated clusters (K = 5), while the
  elbow tolerates more clusters because WCSS keeps dropping. They disagree because the user
  feature space is fairly continuous - there are no sharply separated groups, so silhouette is
  modest everywhere and mildly prefers the coarsest split.
- Choice: K = 10. It sits at the elbow, keeps the silhouette essentially on its plateau
  (0.2362 vs the 0.2510 peak), and - unlike larger K - leaves every cluster large (306-926
  users), which matters because Tasks 8-10 need enough users inside each cluster to form
  neighbourhoods. K = 10 is the best balance of cluster quality and usable cluster size.
"""

# ===========================================================================
# Task 7: characterize the clusters by rating behavior and activity
# Per-cluster averages of the three raw features for the selected K = 10.
# ===========================================================================
clabel = assignments[f"cluster_K{CHOSEN_K}"]
profile = eligible.assign(cluster=clabel).groupby("cluster").agg(
    users=("mean_rating", "size"),
    avg_mean_rating=("mean_rating", "mean"),
    avg_n_ratings=("n_ratings", "mean"),
    avg_rating_std=("rating_std", "mean")).round(3)
profile.to_csv(RESULTS / "s3p1_cluster_profiles.csv")
print(f"\nCluster profiles (K = {CHOSEN_K}):")
show(profile)

"""
INTERPRETATION (Task 7)
The 10 clusters separate users along all three axes - generosity, activity and consistency:

| Behaviour type              | example cluster | avg rating | avg #ratings | avg std |
|-----------------------------|-----------------|------------|--------------|---------|
| Generous, light, consistent | 3 (458 users)   | 4.35       | 42           | 0.69    |
| Harsh power users           | 7 (306 users)   | 2.85       | 380          | 1.18    |
| High-volume average raters  | 9 (786 users)   | 3.56       | 355          | 0.96    |
| Generous, active, steady    | 0 (744 users)   | 4.03       | 161          | 0.81    |
| Low-volume volatile raters  | 8 (326 users)   | 3.10       | 41           | 1.39    |

Average rating ranges from 2.85 to 4.35 and average activity from ~32 to ~380 ratings across
clusters, so K-means has captured genuinely different rating personalities rather than arbitrary
splits. This is what makes within-cluster CF plausible: neighbours drawn from the same cluster
share a rating style.
"""

# ===========================================================================
# Tasks 8-10: within-cluster CF vs global CF
# Mean-centered cosine user-based CF (discount beta = 40, neighbourhood k = 10 - the
# best user-based setup from Section 2) applied two ways on the same 30 target users'
# test pairs: global (neighbours from all users) and clustering-based (neighbours
# restricted to the target's own cluster). We record MAE, RMSE, coverage and
# computational cost (number of similarity pairs computed).
# ===========================================================================
MIN_COMMON, K_NB, UB_BETA = 2, 10, 40
training_f = data[data["split"] != "test"]
test_f = data[data["split"] == "test"]
histories = {u: dict(zip(gg["item_id"], gg["rating"])) for u, gg in training_f.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}
item_raters = {}
for u, h in histories.items():
    for i, r in h.items():
        item_raters.setdefault(i, {})[u] = r

cluster_of = clabel.to_dict()
members = defaultdict(list)
for u, c in cluster_of.items():
    members[c].append(u)

# same 30 target users as Section 2
utbl = pd.DataFrame({"fit": data[data["split"] == "train"].groupby("user_id").size(),
                     "train": training_f.groupby("user_id").size(),
                     "test": test_f.groupby("user_id").size()}).fillna(0).astype(int)
el = utbl[(utbl["fit"] >= 20) & (utbl["test"] >= 10)].copy()
el["activity"] = pd.qcut(el["train"].rank(method="first"), 3, labels=["low", "medium", "high"])
urng = np.random.default_rng(SEED)
targets = []
for lv in ["low", "medium", "high"]:
    pool = el.index[el["activity"] == lv].to_numpy()
    targets.extend(int(u) for u in sorted(urng.choice(pool, 10, replace=False)))
test_pairs = test_f[test_f["user_id"].isin(set(targets))][["user_id", "item_id", "rating"]].reset_index(drop=True)
actual = test_pairs["rating"].to_numpy(float)
print(f"\ntarget users: {len(targets)} | eligible test pairs: {len(test_pairs)}")


def mc_sim(t, v):
    """Mean-centered cosine similarity and co-rating count between users t and v."""
    ht, hv = histories[t], histories[v]
    common = ht.keys() & hv.keys()
    if len(common) < MIN_COMMON:
        return None
    ra = np.fromiter((ht[i] for i in common), float, len(common))
    rb = np.fromiter((hv[i] for i in common), float, len(common))
    da, db = ra - user_mean[t], rb - user_mean[v]
    dd = math.sqrt((da @ da) * (db @ db))
    return (float(da @ db / dd), len(common)) if dd > 0 else None


def build_sim(restrict):
    SD = {t: {} for t in targets}
    pairs = 0
    for t in targets:
        pool = members[cluster_of[t]] if restrict else histories.keys()
        for v in pool:
            if v == t:
                continue
            s = mc_sim(t, v)
            if s is not None:
                SD[t][v] = s
                pairs += 1
    return SD, pairs


def predict(SD, u, i):
    raters = item_raters.get(i, {})
    cand = []
    for v, (s, n) in SD[u].items():
        if v in raters and s > 0:
            w = s * min(n, UB_BETA) / UB_BETA          # significance-weighted similarity
            cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K_NB]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * (rv - user_mean[v])
        den += w
    return min(5.0, max(1.0, user_mean[u] + num / den)) if den else np.nan


rows = []
for label, restrict in [("global CF", False), (f"clustering-based CF (K={CHOSEN_K})", True)]:
    t0 = time.time()
    SD, pairs = build_sim(restrict)
    build_t = time.time() - t0
    pred = np.array([predict(SD, int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()])
    msk = ~np.isnan(pred)
    rows.append({"method": label, "MAE": np.mean(np.abs(pred[msk] - actual[msk])),
                 "RMSE": math.sqrt(np.mean((pred[msk] - actual[msk]) ** 2)),
                 "coverage_%": 100 * msk.mean(), "similarity_pairs": pairs,
                 "build_seconds": round(build_t, 2)})
compare = pd.DataFrame(rows)
compare["cost_vs_global_x"] = (compare["similarity_pairs"].iloc[0] / compare["similarity_pairs"]).round(1)
compare.to_csv(RESULTS / "s3p1_cf_comparison.csv", index=False)
print("\nGlobal vs clustering-based CF (same 30 targets, beta=40, k=10):")
show(compare.round(4))

"""
INTERPRETATION (Tasks 8-10) - clustering quality vs recommendation quality
| Method                      | MAE   | RMSE  | coverage | similarity pairs | cost        |
|-----------------------------|-------|-------|----------|------------------|-------------|
| Global CF                   | 0.687 | 0.884 | 99.91%   | 166,786          | 1x          |
| Clustering-based CF (K=10)  | 0.711 | 0.917 | 98.72%   | 18,281           | ~9.1x cheap |

("similarity pairs" counts user-user pairs with a DEFINED similarity - at least 2 co-rated items
and non-zero variance - not every attempted comparison; see Part 3 for the theoretical count.)

- Cost collapses. Restricting neighbours to the target's own cluster cuts the computed
  similarities by about 9.1x (166,786 -> 18,281), because each target is compared only to its
  ~300-900 cluster-mates instead of all 6040 users.
- Accuracy drops slightly. RMSE rises from 0.884 to 0.917 and MAE from 0.687 to 0.711 - clustering
  discards some genuinely similar users who fall in other clusters, so the neighbourhoods weaken.
- Coverage drops slightly too (99.91% -> 98.72%): a few target-item pairs now have no in-cluster
  neighbour who rated the item.
- Headline answer: better clustering quality (tight, well-separated clusters) does NOT translate
  into better recommendation quality. Clustering trades a small, consistent accuracy and coverage
  loss for a large scalability gain. It is the right choice when the user base is huge and global
  all-pairs CF is too expensive, and the wrong choice when maximum accuracy matters and the data
  is small enough to compute globally.
"""

# ===========================================================================
# Q3.1 Does the clustering with the highest silhouette necessarily give the most
# accurate recommendations? We run the same CF at every K and compare silhouette
# against recommendation RMSE and coverage.
# ===========================================================================


def cf_rmse_cov(mem, co):
    SD = {t: {} for t in targets}
    for t in targets:
        pool = mem[co[t]] if mem is not None else histories.keys()
        for v in pool:
            if v == t:
                continue
            s = mc_sim(t, v)
            if s is not None:
                SD[t][v] = s
    pred = np.array([predict(SD, int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()])
    msk = ~np.isnan(pred)
    return math.sqrt(np.mean((pred[msk] - actual[msk]) ** 2)), 100 * msk.mean()


sil_by_k = dict(zip(quality["K"], quality["silhouette"]))
rg, cg = cf_rmse_cov(None, None)
rows = [{"config": "global (no clustering)", "silhouette": np.nan, "RMSE": rg, "coverage_%": cg}]
for Kc in K_VALUES:
    co = assignments[f"cluster_K{Kc}"].to_dict()
    mem = defaultdict(list)
    for u, c in co.items():
        mem[c].append(u)
    r, c = cf_rmse_cov(mem, co)
    rows.append({"config": f"K={Kc}", "silhouette": sil_by_k[Kc], "RMSE": r, "coverage_%": c})
q31 = pd.DataFrame(rows)
q31.to_csv(RESULTS / "q3_1_silhouette_vs_accuracy.csv", index=False)
print("\nQ3.1 - silhouette vs recommendation accuracy by K:")
show(q31.round(4))

"""
ANSWER (Q3.1): No.
| config                 | silhouette      | RMSE  | coverage |
|------------------------|-----------------|-------|----------|
| global (no clustering) | -               | 0.884 | 99.91%   |
| K = 5                  | 0.2510 (best)   | 0.888 | 99.45%   |
| K = 10                 | 0.2362          | 0.917 | 98.72%   |
| K = 15                 | 0.2349          | 0.909 | 97.98%   |
| K = 20                 | 0.2321          | 0.937 | 98.17%   |
| K = 30                 | 0.2242          | 0.952 | 96.79%   |
| K = 50                 | 0.2309          | 0.950 | 94.96%   |

- The highest-silhouette clustering (K = 5) gives the best RMSE among clusterings (0.888), but it
  is still worse than not clustering at all (global 0.884). The most accurate recommendations come
  from the global neighbourhood, which has no silhouette advantage.
- Silhouette does not even rank the clusterings by accuracy: K = 10 has a higher silhouette than
  K = 15 (0.2362 vs 0.2349) yet a worse RMSE (0.917 vs 0.909), and K = 50 has a higher silhouette
  than K = 30 (0.2309 vs 0.2242) yet essentially the same RMSE (0.950 vs 0.952) - the silhouette
  ranking does not line up with the accuracy ranking.
- Why: silhouette measures geometric separation in the 3-feature space (mean, activity, spread),
  while accuracy depends on whether neighbours actually co-rated items the same way - something
  those features don't encode. K = 5 wins among clusterings mainly because its clusters are the
  largest (closest to global), a size effect, not a cluster-quality effect.
"""

# ===========================================================================
# Q3.2 Can users in the same cluster have negative Pearson correlation?
# Search within the K = 10 clusters for user pairs with negative Pearson on their
# co-rated movies.
# ===========================================================================
by_cluster = defaultdict(list)
for u, c in cluster_of.items():
    by_cluster[c].append(u)


def pearson(u, v):
    ht, hv = histories[u], histories[v]
    common = list(ht.keys() & hv.keys())
    if len(common) < 10:
        return None
    a = np.array([ht[i] for i in common], float)
    b = np.array([hv[i] for i in common], float)
    da, db = a - a.mean(), b - b.mean()                  # Pearson = cosine of mean-centred vectors
    denom = math.sqrt(float(da @ da) * float(db @ db))
    if denom == 0:                                       # constant vector -> correlation undefined
        return None
    return float(da @ db / denom), len(common)


examples = []
for c in range(CHOSEN_K):
    mem = by_cluster[c][:120]
    found = False
    for i in range(len(mem)):
        for j in range(i + 1, len(mem)):
            r = pearson(mem[i], mem[j])
            if r and r[0] < -0.3:
                examples.append({"cluster": c, "user_a": mem[i], "user_b": mem[j],
                                 "pearson": round(r[0], 3), "co_rated": r[1]})
                found = True
                break
        if found:
            break
    if len(examples) >= 3:
        break
q32 = pd.DataFrame(examples)
q32.to_csv(RESULTS / "q3_2_same_cluster_negative_pearson.csv", index=False)
print("\nQ3.2 - same-cluster user pairs with negative Pearson correlation:")
show(q32)

"""
ANSWER (Q3.2): Yes.
Searching inside the K = 10 clusters, we find same-cluster pairs whose ratings move in OPPOSITE
directions on their co-rated films:
  - cluster 0: users 9 & 28, Pearson -0.328 (14 co-rated items)
  - cluster 1: users 3 & 350, Pearson -0.533 (10 co-rated items)
  - cluster 2: users 13 & 1342, Pearson -0.582 (10 co-rated items)

Why: the clustering uses only three summary statistics of a user's rating distribution - mean
rating, log(number of ratings) and rating standard deviation. Two users can have almost identical
statistics (same generosity, activity and spread) and therefore land in the same cluster, while
still rating the same individual films oppositely. Cluster membership reflects rating STYLE, not
item-by-item AGREEMENT, so negative Pearson within a cluster is entirely possible.

ANSWER (Q3.3): Why clustering by average ratings can miss genuinely similar users.
Average rating captures how generously a user scores, not what they like. Two users who both
average 3.5 can love completely different genres - one rates action high and dramas low, the other
the reverse - yet collapse to the same number. The mean (and the count and spread) discard which
items were liked, which is the actual preference signal collaborative filtering needs. So
clustering on these statistics groups users who rate similarly in aggregate while they may
disagree film by film. The same-cluster negative-Pearson pairs in Q3.2 are direct evidence:
near-identical rating statistics, opposite preferences.

ANSWER (Q3.4): Is a compact, well-separated cluster necessarily a good CF neighbourhood? No.
Compactness and separation are measured in the summary-feature space (mean, activity, spread),
not in preference space. A tight cluster only guarantees its members share those statistics - not
that they co-rated enough common movies or agree on them. A useful CF neighbourhood needs two
things the features don't capture: overlap (enough shared items to compute similarity) and aligned
item preferences. A compact cluster can hold users with little overlap or opposing tastes -
exactly the Q3.2 pairs. Our results confirm it: the most compact, best-separated clustering (K = 5)
still produces worse recommendations than the global neighbourhood (RMSE 0.888 vs 0.884), and
making clusters tighter and more numerous (higher K) makes accuracy worse, not better. Good
cluster geometry does not equal a good recommendation neighbourhood.
"""

# ===========================================================================
# Final file listing
# ===========================================================================
_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(f"\n{len(saved)} files saved in {RESULTS}:\n")
print("\n".join(saved))
_log_file.flush()
