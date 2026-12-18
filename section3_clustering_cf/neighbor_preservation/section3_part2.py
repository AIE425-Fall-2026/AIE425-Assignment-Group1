# AIE425 Assignment 1 - Section THREE, Part 2: The Missing Neighbor Problem
# Name: Ahmed Wael Tayea        ID: B2000006
#
# Objective: users assigned to different clusters may still be highly similar. For each target
# user we take the top-10 neighbours found by GLOBAL CF, check how many fall inside the user's
# own cluster (neighbor preservation NP@10), average it, find the worst-preserved users, compare
# global vs cluster-restricted predictions, test boundary-relaxation strategies, and study how K
# affects preservation (Tasks 1-9 and Q3.5-Q3.8).
#
# How to run (from anywhere):
#     py section3_part2.py
#     python section3_part2.py
# The script finds the project root (the folder that contains dataset/) from this file's own
# location, reads dataset/ratings.csv and writes all outputs to results/section3_part2/ at the
# project root. No absolute paths are used. Missing ratings are absent rows, never zeros.

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2
UB_BETA = 40          # same discount as the best user-based CF (Section 2 / Part 1)
TOPN = 10             # neighbourhood size
CHOSEN_K = 10         # clustering configuration selected in Part 1


# ===========================================================================
# Hand-written K-means (NO scikit-learn)
# ---------------------------------------------------------------------------
# Lloyd's algorithm (assign -> update) with k-means++ seeding and n_init random
# restarts, keeping the lowest-WCSS restart. Deterministic given random_state,
# so this part rebuilds the IDENTICAL K = 10 clustering used in Part 1. The call
# surface (fit_predict, .inertia_, .labels_) matches what the project used from
# scikit-learn.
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


HERE = Path(__file__).resolve().parent
ROOT = next(b for b in (HERE, *HERE.parents)
            if (b / "dataset" / "ratings.csv").exists())
DATA = ROOT / "dataset"
RESULTS = ROOT / "results" / "section3_part2"
RESULTS.mkdir(parents=True, exist_ok=True)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

_log_file = open(RESULTS / "s3p2_console_output.txt", "w", encoding="utf-8")


class _Tee:
    def write(self, text):
        sys.__stdout__.write(text)
        _log_file.write(text)
        return len(text)

    def flush(self):
        sys.__stdout__.flush()
        _log_file.flush()


sys.stdout = _Tee()


def show(obj):
    print(obj.to_string())


ratings = pd.read_csv(DATA / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id"})
assert not ratings.duplicated(["user_id", "item_id"]).any()
assert ratings["rating"].isin([1, 2, 3, 4, 5]).all()
print(len(ratings), "ratings loaded")

# ===========================================================================
# Preparation: seed-425 split, K=10 clustering, 30 target users
# We rebuild exactly the clustering from Part 1 (3 standardized features, K-means K=10)
# and the same 30 target users from Sections 1-2, so Part 2 analyses the identical setup.
# ===========================================================================
data = ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)
rng = np.random.default_rng(SEED)


def hold_out(frame, n_out, rng):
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
test = data[data["split"] == "test"]

histories = {u: dict(zip(gg["item_id"], gg["rating"])) for u, gg in training.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}

# clustering (K = 10) on the 3 standardized user features
g = training.groupby("user_id")["rating"]
eligible = pd.DataFrame({"mean_rating": g.mean(), "n_ratings": g.size(), "rating_std": g.std(ddof=0)})
eligible = eligible[eligible["n_ratings"] >= 2].copy()
eligible["log_count"] = np.log1p(eligible["n_ratings"])
X = eligible[["mean_rating", "log_count", "rating_std"]].to_numpy(float)
Z = (X - X.mean(0)) / X.std(0)
eligible["cluster"] = KMeans(n_clusters=CHOSEN_K, random_state=SEED, n_init=10).fit_predict(Z)
cluster_of = dict(zip(eligible.index, eligible["cluster"]))

# same 30 target users
utbl = pd.DataFrame({"fit": data[data["split"] == "train"].groupby("user_id").size(),
                     "train": training.groupby("user_id").size(),
                     "test": test.groupby("user_id").size()}).fillna(0).astype(int)
el = utbl[(utbl["fit"] >= 20) & (utbl["test"] >= 10)].copy()
el["activity"] = pd.qcut(el["train"].rank(method="first"), 3, labels=["low", "medium", "high"])
urng = np.random.default_rng(SEED)
targets = []
for lv in ["low", "medium", "high"]:
    pool = el.index[el["activity"] == lv].to_numpy()
    targets.extend(int(u) for u in sorted(urng.choice(pool, 10, replace=False)))
print("clustered users:", len(eligible), "| K =", CHOSEN_K, "| target users:", len(targets))

# ===========================================================================
# Task 1: top-10 global-CF neighbours for each target user
# Neighbours are the 10 most similar users over the whole rating matrix, ranked by
# mean-centered cosine discounted by beta = 40 (positive similarities only).
# ===========================================================================


def mc_discounted(t, v):
    ht, hv = histories[t], histories[v]
    common = ht.keys() & hv.keys()
    if len(common) < MIN_COMMON:
        return None
    ra = np.fromiter((ht[i] for i in common), float, len(common))
    rb = np.fromiter((hv[i] for i in common), float, len(common))
    da, db = ra - user_mean[t], rb - user_mean[v]
    dd = math.sqrt((da @ da) * (db @ db))
    if dd <= 0:
        return None
    s = float(da @ db / dd)
    return s * min(len(common), UB_BETA) / UB_BETA     # discounted similarity


neighbors = {}
for t in targets:
    cand = []
    for v in histories:
        if v == t:
            continue
        d = mc_discounted(t, v)
        if d is not None and d > 0:
            cand.append((round(d, 12), v))
    cand.sort(key=lambda x: (-x[0], x[1]))
    neighbors[t] = cand[:TOPN]

neighbor_df = pd.DataFrame([{"target": t, "rank": r + 1, "neighbor": v, "disc_similarity": d}
                            for t in targets for r, (d, v) in enumerate(neighbors[t])])
print("global top-10 neighbours computed for", len(targets), "target users")
print(f"\nExample - target {targets[0]} top-10 global neighbours:")
show(neighbor_df[neighbor_df["target"] == targets[0]].round(4))

"""
INTERPRETATION (Task 1)
Every one of the 30 target users has a full set of 10 global neighbours (each had at least 10
positively-similar users). These are the users global CF would actually draw on to predict - the
"true" neighbourhood against which clustering is about to be judged. For the example target 88 the
strongest neighbour is user 2544 at discounted similarity 0.506.
"""

# ===========================================================================
# Tasks 2-3: cluster membership of each neighbour and NP@10
# NP@10(u) = (global top-10 neighbours that lie in u's own cluster) / 10.
# ===========================================================================
neighbor_df["neighbor_cluster"] = neighbor_df["neighbor"].map(cluster_of)
neighbor_df["target_cluster"] = neighbor_df["target"].map(cluster_of)
neighbor_df["same_cluster"] = neighbor_df["neighbor_cluster"] == neighbor_df["target_cluster"]
neighbor_df.to_csv(RESULTS / "s3p2_global_top10_neighbors.csv", index=False)

np_df = pd.DataFrame([{"user": t, "cluster": cluster_of[t],
                       "neighbors_in_cluster": int(neighbor_df[neighbor_df["target"] == t]["same_cluster"].sum()),
                       "NP@10": int(neighbor_df[neighbor_df["target"] == t]["same_cluster"].sum()) / TOPN}
                      for t in targets])
np_df.to_csv(RESULTS / "s3p2_neighbor_preservation.csv", index=False)

print(f"\nExample - target {targets[0]} neighbours with cluster membership:")
show(neighbor_df[neighbor_df["target"] == targets[0]]
     [["rank", "neighbor", "disc_similarity", "neighbor_cluster", "same_cluster"]].round(4))
print("\nPer-user neighbor preservation (NP@10):")
show(np_df)

"""
INTERPRETATION (Tasks 2-3)
Tagging each neighbour with its cluster shows that most of a user's genuinely most-similar users
sit in OTHER clusters. For the example target 88 the whole top-10 falls outside its cluster
(NP@10 = 0) - its neighbours scatter across clusters 9, 0, 6 and 7. The per-user table makes the
pattern general: preservation is low across the board, with many users at 0 and none above 0.5.
"""

# ===========================================================================
# Task 4: average neighbor preservation across target users
# ===========================================================================
avg_np = np_df["NP@10"].mean()
zero = int((np_df["NP@10"] == 0).sum())
print(f"\nAverage NP@10 across {len(targets)} target users = {avg_np:.4f}")
print(f"=> on average only {avg_np * TOPN:.1f} of each user's 10 global neighbours lie in their own cluster")
print(f"Target users with NP@10 = 0 (no global neighbour in their cluster): {zero} of {len(targets)}")
print(f"Best preservation observed: NP@10 = {np_df['NP@10'].max():.1f}")
pd.DataFrame([{"target_users": len(targets), "average_NP@10": avg_np,
               "users_with_zero_NP": zero, "max_NP@10": np_df["NP@10"].max()}]
             ).to_csv(RESULTS / "s3p2_np_summary.csv", index=False)

"""
INTERPRETATION (Task 4)
Average NP@10 = 0.1367 - only about 1.4 of every 10 truly-similar neighbours survive inside a
user's cluster, so clustering loses roughly 86% of each user's best neighbours. And 16 of the 30
targets have NP@10 = 0: none of their global top-10 are cluster-mates. This is the Missing Neighbor
Problem quantified - and it explains Part 1's accuracy drop: within-cluster CF is predicting from
the ~14% of neighbours that happen to be preserved, having thrown away most of the useful signal.
"""

# ===========================================================================
# Task 5: five users with the lowest neighbor-preservation
# ===========================================================================
lowest5 = np_df.nsmallest(5, "NP@10")
lowest5.to_csv(RESULTS / "s3p2_lowest_preservation.csv", index=False)
print("\nFive users with the lowest NP@10 (ties broken by user id):")
show(lowest5)
print(f"\n({zero} target users tie at NP@10 = 0.0)")

"""
INTERPRETATION (Task 5)
The five worst-preserved users - 88, 510, 564, 1014, 1248 - each have NP@10 = 0: every one of their
10 global neighbours was placed in a different cluster. They are not rare outliers: 16 of the 30
targets share this NP@10 = 0 fate. For these users, clustering-based CF starts from a neighbourhood
that contains NONE of their genuinely similar users, so any within-cluster prediction is built on
substitutes - the clearest face of the Missing Neighbor Problem.
"""

# ===========================================================================
# Task 6: global vs cluster-restricted predictions and errors, per target user
# Both use mean-centered cosine (beta = 40, k = 10). Global draws neighbours from all
# users; cluster-restricted (strict) draws them only from the target's own cluster.
# ===========================================================================
K_NB = TOPN
item_raters = {}
for u, h in histories.items():
    for i, r in h.items():
        item_raters.setdefault(i, {})[u] = r
members = defaultdict(list)
for u, c in cluster_of.items():
    members[c].append(u)

test_pairs = test[test["user_id"].isin(targets)].copy()

# full discounted similarity from each target to every other user
SIM = {}
for t in targets:
    d = {}
    for v in histories:
        if v == t:
            continue
        s = mc_discounted(t, v)
        if s is not None and s > 0:
            d[v] = s
    SIM[t] = d


def predict(pool_u, u, i):
    raters = item_raters.get(i, {})
    cand = [(round(s, 12), v, s, raters[v]) for v, s in pool_u.items() if v in raters]
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K_NB]
    num = den = 0.0
    for _, v, s, rv in cand:
        num += s * (rv - user_mean[v])
        den += s
    return min(5.0, max(1.0, user_mean[u] + num / den)) if den else np.nan


pool_strict = {t: {v: s for v, s in SIM[t].items() if cluster_of.get(v) == cluster_of[t]} for t in targets}
tp = test_pairs.copy()
preds_global = np.array([predict(SIM[int(r.user_id)], int(r.user_id), int(r.item_id)) for r in tp.itertuples()])
preds_strict = np.array([predict(pool_strict[int(r.user_id)], int(r.user_id), int(r.item_id)) for r in tp.itertuples()])
tp["global_pred"], tp["cluster_pred"] = preds_global, preds_strict

np_lookup = dict(zip(np_df["user"], np_df["NP@10"]))
rows = []
for t in targets:
    sub = tp[tp["user_id"] == t]
    gm = np.nanmean(np.abs(sub["global_pred"] - sub["rating"]))
    cm = np.nanmean(np.abs(sub["cluster_pred"] - sub["rating"]))
    rows.append({"user": t, "NP@10": np_lookup[t], "global_MAE": gm, "cluster_MAE": cm, "delta_MAE": cm - gm})
perr = pd.DataFrame(rows)
perr.to_csv(RESULTS / "s3p2_per_user_errors.csv", index=False)
print("\nPer-user global vs cluster-restricted error:")
show(perr.round(4))

"""
INTERPRETATION (Task 6)
For almost every target the cluster-restricted MAE is >= the global MAE: confining neighbours to
the user's own cluster removes genuinely useful raters, so predictions get worse (e.g. user 1014
jumps from 0.886 to 1.234, delta +0.348). A handful improve (user 3489 -0.228, user 3580 -0.188),
where the discarded neighbours happened to be noisy for that user. The size of the gap varies a lot
from user to user - which Task 7 links back to how many neighbours were lost.
"""

# ===========================================================================
# Task 7: does low neighbor preservation go with larger prediction error?
# Correlate each user's NP@10 with cluster-restricted error and with the error
# increase over global, and compare low-NP vs high-NP user groups.
# ===========================================================================
def _pearson_corr(x, y):
    """Pearson correlation of two aligned numeric columns, dropping any pair with a
    missing value (the rule pandas .corr() uses). Hand-computed, no library call."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    dx, dy = x - x.mean(), y - y.mean()
    denom = math.sqrt(float(dx @ dx) * float(dy @ dy))
    return float(dx @ dy / denom) if denom > 0 else float("nan")


valid = perr.dropna(subset=["cluster_MAE", "global_MAE"])
corr_err = _pearson_corr(valid["NP@10"], valid["cluster_MAE"])
corr_delta = _pearson_corr(valid["NP@10"], valid["delta_MAE"])
low = valid[valid["NP@10"] <= 0.1]
high = valid[valid["NP@10"] >= 0.3]
q7 = pd.DataFrame([
    {"metric": "corr(NP@10, cluster_MAE)", "value": round(corr_err, 4)},
    {"metric": "corr(NP@10, delta_MAE)", "value": round(corr_delta, 4)},
    {"metric": "low-NP users (<=0.1): count", "value": len(low)},
    {"metric": "low-NP users: mean cluster_MAE", "value": round(low["cluster_MAE"].mean(), 4)},
    {"metric": "low-NP users: mean delta_MAE", "value": round(low["delta_MAE"].mean(), 4)},
    {"metric": "high-NP users (>=0.3): count", "value": len(high)},
    {"metric": "high-NP users: mean cluster_MAE", "value": round(high["cluster_MAE"].mean(), 4)},
    {"metric": "high-NP users: mean delta_MAE", "value": round(high["delta_MAE"].mean(), 4)},
])
q7.to_csv(RESULTS / "s3p2_np_vs_error.csv", index=False)
print("\nTask 7 - NP@10 vs prediction error:")
show(q7)

"""
INTERPRETATION (Task 7): yes, low preservation goes with larger error.
- NP@10 is negatively correlated with cluster-restricted error (r = -0.33) and with the error
  increase over global (r = -0.28): the fewer true neighbours a user keeps in their cluster, the
  worse their clustered prediction.
- Split by preservation: the 16 low-NP users (<= 0.1) average cluster_MAE 0.827 and a +0.074 error
  increase over global, while the 8 high-NP users (>= 0.3) average cluster_MAE 0.643 and only
  +0.007. Users whose neighbours survive clustering barely lose accuracy; users whose neighbours
  scatter pay the price. This is the mechanism behind the Missing Neighbor Problem.
"""

# ===========================================================================
# Task 8: boundary-relaxation strategies
# (A) top-M outside: add the M=5 most-similar out-of-cluster users to the in-cluster pool.
# (B) nearest cluster: open the boundary to the single closest cluster (by centroid
# distance in the standardized feature space). Both then predict with the usual top-10.
# ===========================================================================
M_OUT = 5
Zdf = pd.DataFrame(Z, index=eligible.index)
centroids = Zdf.groupby(eligible["cluster"]).mean()
nearest = {}
for c in range(CHOSEN_K):
    dists = ((centroids - centroids.loc[c]) ** 2).sum(axis=1) ** 0.5
    nearest[c] = int(dists.drop(c).idxmin())

pool_relm, pool_relnc = {}, {}
for t in targets:
    c = cluster_of[t]
    incl = {v: s for v, s in SIM[t].items() if cluster_of.get(v) == c}
    outcl = {v: s for v, s in SIM[t].items() if cluster_of.get(v) != c}
    top_m = dict(sorted(outcl.items(), key=lambda x: -x[1])[:M_OUT])
    pool_relm[t] = {**incl, **top_m}
    allowed = set(members[c]) | set(members[nearest[c]])
    pool_relnc[t] = {v: s for v, s in SIM[t].items() if v in allowed}

preds_relm = np.array([predict(pool_relm[int(r.user_id)], int(r.user_id), int(r.item_id)) for r in tp.itertuples()])
preds_relnc = np.array([predict(pool_relnc[int(r.user_id)], int(r.user_id), int(r.item_id)) for r in tp.itertuples()])
actual = tp["rating"].to_numpy(float)
print("\nTask 8 - boundary relaxation:")
for name, p in [("relaxed top-5 outside", preds_relm), ("relaxed nearest-cluster", preds_relnc)]:
    msk = ~np.isnan(p)
    print(f"{name:24s} MAE={np.mean(np.abs(p[msk]-actual[msk])):.4f} "
          f"RMSE={math.sqrt(np.mean((p[msk]-actual[msk])**2)):.4f} cov={100*msk.mean():.4f}%")

"""
INTERPRETATION (Task 8)
Both relaxations pull accuracy and coverage back toward global. Strategy A (top-5 outside) recovers
a little more accuracy (MAE 0.710, RMSE 0.912) because it can pick the single best outside raters,
while strategy B (nearest cluster) recovers the most coverage (99.63%) by widening the candidate
set with a whole adjacent cluster. The cost side - which decides whether each is worthwhile - is
examined in Task 9.
"""

# ===========================================================================
# Task 9: strict vs boundary-relaxed clustering - accuracy, coverage, cost
# Cost is counted as user-user similarity comparisons; cross-cluster search cost is the
# part spent on users outside the target's own cluster.
# ===========================================================================
n_all = len(histories)
own = lambda t: len(members[cluster_of[t]]) - 1
near_sz = lambda t: len(members[nearest[cluster_of[t]]])
cost = {"global CF": sum(n_all - 1 for t in targets),
        "strict cluster": sum(own(t) for t in targets),
        "relaxed top-5 outside": sum(n_all - 1 for t in targets),
        "relaxed nearest-cluster": sum(own(t) + near_sz(t) for t in targets)}
xcluster = {"global CF": np.nan, "strict cluster": 0,
            "relaxed top-5 outside": sum((n_all - 1) - own(t) for t in targets),
            "relaxed nearest-cluster": sum(near_sz(t) for t in targets)}


def mrc(p):
    msk = ~np.isnan(p)
    return np.mean(np.abs(p[msk] - actual[msk])), math.sqrt(np.mean((p[msk] - actual[msk]) ** 2)), 100 * msk.mean()


rows = []
for name, p in [("global CF", preds_global), ("strict cluster", preds_strict),
                ("relaxed top-5 outside", preds_relm), ("relaxed nearest-cluster", preds_relnc)]:
    mae, rmse, cov = mrc(p)
    rows.append({"method": name, "MAE": mae, "RMSE": rmse, "coverage_%": cov,
                 "sim_pairs": cost[name], "cross_cluster_pairs": xcluster[name]})
task9 = pd.DataFrame(rows)
task9.to_csv(RESULTS / "s3p2_strict_vs_relaxed.csv", index=False)
print("\nTask 9 - strict vs relaxed clustering:")
show(task9.round(4))

"""
INTERPRETATION (Task 9)
| Method                   | MAE   | RMSE  | coverage | sim pairs | cross-cluster |
|--------------------------|-------|-------|----------|-----------|---------------|
| Global CF                | 0.687 | 0.884 | 99.91%   | 181,170   | -             |
| Strict cluster           | 0.711 | 0.917 | 98.72%   | 19,882    | 0             |
| Relaxed: top-5 outside   | 0.710 | 0.912 | 99.27%   | 181,170   | 161,288       |
| Relaxed: nearest cluster | 0.715 | 0.914 | 99.63%   | 43,802    | 23,920        |

(Here "sim pairs" counts user-user comparisons ATTEMPTED - the search cost - so global = 30 x 6039
= 181,170. This differs from Part 1's "similarity_pairs", which counted only comparisons that
yielded a defined similarity.)

- Strict is the cheapest (~20k attempted, no cross-cluster search) but the least accurate and lowest
  coverage - it suffers the full missing-neighbour loss.
- Top-5-outside recovers the most accuracy (RMSE 0.917 -> 0.912) and raises coverage, BUT to find
  those 5 outside neighbours it must scan every other user, so its cross-cluster search cost (161k)
  brings total cost up to the global level (181k). Paying global cost for worse-than-global accuracy
  means this naive relaxation is dominated by just running global CF - the key cost lesson.
- Nearest-cluster is the practical winner: it bounds the cross-cluster search to one adjacent
  cluster (24k extra), keeps total cost at 44k (~4x cheaper than global), lifts coverage to the best
  of any method (99.63%), and narrows the accuracy gap (RMSE 0.917 -> 0.914).
- Conclusion: boundary relaxation fixes the missing-neighbour problem only if the cross-cluster
  search is itself bounded. Opening the boundary to the nearest cluster buys back most of the
  coverage and part of the accuracy while keeping clustering's scalability; chasing the single best
  outside neighbours everywhere throws that scalability away. Neither reaches global accuracy,
  because some true neighbours live in clusters further than the nearest one.
"""

# ===========================================================================
# Q3.5 Can two users in different clusters be more similar than two in the same cluster?
# ===========================================================================
example = None
for t in targets:
    c = cluster_of[t]
    out = max(((s, v) for v, s in SIM[t].items() if cluster_of.get(v) != c), default=(0, None))
    inn = max(((s, v) for v, s in SIM[t].items() if cluster_of.get(v) == c), default=(0, None))
    if out[0] > inn[0]:
        example = {"target": t, "target_cluster": c,
                   "best_diff_cluster_user": out[1], "diff_cluster": cluster_of[out[1]], "diff_similarity": out[0],
                   "best_same_cluster_user": inn[1], "same_similarity": inn[0]}
        break
pd.DataFrame([example]).to_csv(RESULTS / "q3_5_cross_cluster_similarity.csv", index=False)
print("\nQ3.5 - cross-cluster vs same-cluster similarity:")
print(f"Target {example['target']} (cluster {example['target_cluster']}):")
print(f"  most similar DIFFERENT-cluster user: {example['best_diff_cluster_user']} "
      f"(cluster {example['diff_cluster']}), similarity {example['diff_similarity']:.3f}")
print(f"  most similar SAME-cluster user:      {example['best_same_cluster_user']} "
      f"(cluster {example['target_cluster']}), similarity {example['same_similarity']:.3f}")

"""
ANSWER (Q3.5): Yes.
Target user 88 (cluster 5) is similar at 0.506 to user 2544 in cluster 9, but only 0.170 to its
most similar own-cluster member (user 4936) - about three times as similar to a different-cluster
user than to anyone in its own cluster. Why: clustering groups users by three summary statistics
(mean rating, activity, spread), not by item-level agreement. Two users can share those statistics
and land in the same cluster while disagreeing on films, and a user in a different cluster can
share far more actual rating patterns. Similarity (co-rating agreement) and cluster membership
(feature-space proximity) measure different things, so cross-cluster pairs can out-rank
same-cluster ones.

ANSWER (Q3.6): If clustering removes 80% of candidates but preserves only 40% of the top-10, is
that necessarily a good trade-off? No - not automatically. Keeping 40% of the top-10 means
discarding 60% of the neighbours that actually drive prediction, which directly risks accuracy and
coverage. Whether the trade is worthwhile depends on scalability gained versus accuracy/coverage
lost, judged on MEASURED numbers - not on the preservation percentage alone. Our results make this
concrete: strict K = 10 preserved only ~14% of the top-10 (NP@10 = 0.137), pushing RMSE from 0.884
to 0.917 and coverage from 99.9% to 98.7%, in exchange for a ~9x cost cut. For a very large system
that cannot afford all-pairs CF, that exchange can be acceptable; where accuracy is paramount and
the data fits in memory, losing most of the real neighbours is a poor deal. "Removes 80% / keeps
40%" is good only if the surviving neighbours still yield acceptable predictions - verified, not
assumed.
"""

# ===========================================================================
# Q3.7 Does restoring excluded neighbours always improve prediction accuracy?
# Compare per-user MAE under strict clustering vs the top-5-outside relaxation.
# ===========================================================================
cmp = test_pairs.copy()
cmp["strict"] = preds_strict
cmp["relaxed"] = preds_relm
change = []
for t in targets:
    sub = cmp[cmp["user_id"] == t]
    sm = np.nanmean(np.abs(sub["strict"] - sub["rating"]))
    rm = np.nanmean(np.abs(sub["relaxed"] - sub["rating"]))
    change.append(rm - sm)
change = np.array(change)
q37 = pd.DataFrame([{"improved": int((change < -1e-9).sum()),
                     "unchanged": int((np.abs(change) <= 1e-9).sum()),
                     "worse": int((change > 1e-9).sum()), "users": len(change)}])
q37.to_csv(RESULTS / "q3_7_restoration_effect.csv", index=False)
print("\nQ3.7 - restoring the top-5 excluded neighbours (per-user MAE vs strict):")
show(q37)

"""
ANSWER (Q3.7): No.
Restoring the five most-similar excluded neighbours improved 16 of 30 users but made 14 worse (none
unchanged). It helps in aggregate - overall RMSE moved 0.917 -> 0.912 - yet it is clearly not
universal. A restored neighbour changes a prediction only if it ranks into the top-k AND rated the
specific test item, and some restored neighbours, though globally similar, pull an individual
prediction the wrong way. So adding back excluded neighbours improves accuracy on average but not
for every user; "always" is false.
"""

# ===========================================================================
# Q3.8 How does the number of clusters affect the probability of excluding useful neighbours?
# Average NP@10 as K varies.
# ===========================================================================
labels_by_k = {Kc: pd.Series(KMeans(n_clusters=Kc, random_state=SEED, n_init=10).fit_predict(Z),
                             index=eligible.index) for Kc in [5, 10, 15, 20, 30, 50]}
global_top10 = {t: [v for v, _ in sorted(SIM[t].items(), key=lambda x: -x[1])[:10]] for t in targets}
rows = []
for Kc in [5, 10, 15, 20, 30, 50]:
    co = dict(zip(labels_by_k[Kc].index, labels_by_k[Kc].values))
    nps = [sum(1 for v in global_top10[t] if co.get(v) == co[t]) / 10 for t in targets]
    rows.append({"K": Kc, "avg_cluster_size": round(len(eligible) / Kc), "avg_NP@10": np.mean(nps)})
q38 = pd.DataFrame(rows)
q38.to_csv(RESULTS / "q3_8_np_vs_k.csv", index=False)
print("\nQ3.8 - average NP@10 vs number of clusters K:")
show(q38.round(4))

"""
ANSWER (Q3.8): more clusters => higher probability of excluding useful neighbours.
| K  | avg cluster size | avg NP@10 |
|----|------------------|-----------|
| 5  | 1208             | 0.270     |
| 10 | 604              | 0.137     |
| 15 | 403              | 0.083     |
| 20 | 302              | 0.043     |
| 30 | 201              | 0.027     |
| 50 | 121              | 0.023     |

NP@10 falls monotonically as K rises: with fewer, larger clusters a user keeps about 27% of their
true neighbours (K = 5), but by K = 30-50 it collapses to ~2-3%. The probability that any given
top-10 neighbour lands in the same cluster shrinks roughly in step with the cluster size, so finer
clustering excludes almost all useful neighbours. This is the structural cause of the Missing
Neighbor Problem and exactly why Part 1's recommendation accuracy worsened as K grew: more clusters
buy tighter geometry at the cost of throwing away the neighbours CF depends on.
"""

# ===========================================================================
# Final file listing
# ===========================================================================
_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(f"\n{len(saved)} files saved in {RESULTS}:\n")
print("\n".join(saved))
_log_file.flush()
