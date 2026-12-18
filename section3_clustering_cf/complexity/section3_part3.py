# AIE425 Assignment 1 - Section THREE, Part 3: Computational Complexity Challenge
# Name: Mazen Hossam        ID: 221100514
#
# Objective: compare the computational cost of global CF and strict clustering-based CF -
# theoretical user-user comparison counts (C_global = m(m-1)/2 vs C_cluster = sum m_c(m_c-1)/2),
# the percentage reduction and reduction factor, measured execution time, memory for dense vs
# block-diagonal similarity matrices, the effect of cluster imbalance and of K, and the split
# between offline preprocessing and online prediction cost (Tasks 1-10 and Q3.9-Q3.12).
#
# How to run (from anywhere):
#     py section3_part3.py
#     python section3_part3.py
# The script finds the project root (the folder that contains dataset/) from this file's own
# location, reads dataset/ratings.csv and writes all outputs to results/section3_part3/ at the
# project root. No absolute paths are used. Missing ratings are absent rows, never zeros.

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
CHOSEN_K = 10          # configuration selected in Part 1
MIN_COMMON, UB_BETA, K_NB = 2, 40, 10


# ===========================================================================
# Hand-written K-means (NO scikit-learn)
# ---------------------------------------------------------------------------
# Lloyd's algorithm (assign -> update) with k-means++ seeding and n_init random
# restarts, keeping the lowest-WCSS restart. Deterministic given random_state,
# so this part rebuilds the SAME clusters as Parts 1-2. The call surface
# (fit_predict, .inertia_, .labels_) matches what the project used from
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
RESULTS = ROOT / "results" / "section3_part3"
RESULTS.mkdir(parents=True, exist_ok=True)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

_log_file = open(RESULTS / "s3p3_console_output.txt", "w", encoding="utf-8")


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
# Preparation: seed-425 split, K-means clusters for each K
# We rebuild the same clustering as Parts 1-2 (3 standardized features) and record the
# cluster sizes for every K, since the comparison counts depend only on those sizes.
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

g = training.groupby("user_id")["rating"]
eligible = pd.DataFrame({"mean_rating": g.mean(), "n_ratings": g.size(), "rating_std": g.std(ddof=0)})
eligible = eligible[eligible["n_ratings"] >= 2].copy()
eligible["log_count"] = np.log1p(eligible["n_ratings"])
X = eligible[["mean_rating", "log_count", "rating_std"]].to_numpy(float)
Z = (X - X.mean(0)) / X.std(0)

m = len(eligible)
t0 = time.time()
labels_by_k = {}
for K in K_VALUES:
    labels_by_k[K] = KMeans(n_clusters=K, random_state=SEED, n_init=10).fit_predict(Z)
sizes_by_k = {K: np.bincount(labels_by_k[K], minlength=K) for K in K_VALUES}
kmeans_time_all = time.time() - t0
print("m (clustered users) =", m)
print("cluster sizes ready for K in", K_VALUES)

# ===========================================================================
# Task 1: comparisons without clustering - C_global = m(m-1)/2
# ===========================================================================
C_global = m * (m - 1) // 2
print(f"\nNumber of users           m = {m}")
print(f"C_global = m(m-1)/2         = {C_global:,}")
pd.DataFrame([{"m": m, "C_global": C_global}]).to_csv(RESULTS / "s3p3_global_cost.csv", index=False)

"""
INTERPRETATION (Task 1)
With all m = 6040 users compared pairwise, global CF needs C_global = 18,237,780 user-user
similarity computations - the full upper triangle of the 6040 x 6040 matrix. This is the O(m^2)
cost that clustering sets out to reduce.
"""

# ===========================================================================
# Task 2: comparisons within clusters - C_cluster = sum m_c(m_c-1)/2 (K = 10)
# ===========================================================================
sizes = sizes_by_k[CHOSEN_K]
per_cluster = pd.DataFrame({"cluster": range(CHOSEN_K), "m_c": sizes.astype(int),
                            "comparisons": [int(s) * (int(s) - 1) // 2 for s in sizes]})
C_cluster = int(per_cluster["comparisons"].sum())
per_cluster.to_csv(RESULTS / "s3p3_cluster_cost_K10.csv", index=False)
print(f"\nC_cluster (K = {CHOSEN_K}) = sum of m_c(m_c-1)/2 = {C_cluster:,}")
show(per_cluster)

"""
INTERPRETATION (Task 2)
For the K = 10 clustering, C_cluster = 2,021,875 comparisons - the ten per-cluster triangles added
up. Because the cost is quadratic in cluster size, breaking 6040 users into ten groups of ~600 is
far cheaper than one group of 6040: ten blocks of roughly 600^2/2 total about 2.0M, against the
single 6040^2/2 = 18.2M. The quadratic term is what makes clustering pay off.
"""

# ===========================================================================
# Tasks 3-4: percentage reduction and reduction factor, for each K
# Reduction(%) = (1 - C_cluster/C_global) x 100 ; reduction factor = C_global / C_cluster.
# ===========================================================================
rows = []
for K in K_VALUES:
    s = sizes_by_k[K]
    Cc = int(sum(int(x) * (int(x) - 1) // 2 for x in s))
    rows.append({"K": K, "C_global": C_global, "C_cluster": Cc,
                 "reduction_%": (1 - Cc / C_global) * 100, "reduction_factor": C_global / Cc})
complexity = pd.DataFrame(rows)
complexity.to_csv(RESULTS / "s3p3_complexity_by_k.csv", index=False)

sel = complexity[complexity["K"] == CHOSEN_K].iloc[0]
print(f"\nSelected K = {CHOSEN_K}:  reduction = {sel['reduction_%']:.2f}%   "
      f"reduction factor = {sel['reduction_factor']:.2f}x")
show(complexity.round(4))

"""
INTERPRETATION (Tasks 3-4)
| K  | C_cluster | reduction % | factor |
|----|-----------|-------------|--------|
| 5  | 3,958,645 | 78.29%      | 4.61x  |
| 10 | 2,021,875 | 88.91%      | 9.02x  |
| 15 | 1,368,890 | 92.49%      | 13.32x |
| 20 | 1,023,074 | 94.39%      | 17.83x |
| 30 |   677,850 | 96.28%      | 26.91x |
| 50 |   418,787 | 97.70%      | 43.55x |

- At the selected K = 10, strict clustering cuts pairwise comparisons by 88.91% - a 9.02x reduction
  (18.24M -> 2.02M). This theoretical factor matches the ~9.1x we measured in Part 1 (166,786 vs
  18,281 computed similarity pairs) and Part 2 (181,170 vs 19,882 attempted comparisons).
- Reduction grows with K: from 78% (4.6x) at K = 5 to 97.7% (43.5x) at K = 50, because splitting
  users into more, smaller clusters shrinks each quadratic term m_c^2.
- But this is only the comparison COUNT. Parts 1-2 showed the catch: the same higher-K that saves
  the most computation also destroys neighbor preservation (NP@10 fell to ~0.02 at K = 50) and
  accuracy. The complexity win and the recommendation-quality loss pull in opposite directions -
  the heart of this challenge.
"""

# ===========================================================================
# Tasks 5-6: measured execution time, and theory vs measurement
# Time the two CF stages - similarity computation and prediction - for global and strict
# clustering on the 30 target users, then compare the measured time reduction with the
# theoretical comparison-count reduction.
# ===========================================================================
labels = labels_by_k[CHOSEN_K]
cluster_of = dict(zip(eligible.index, labels))
members = defaultdict(list)
for u, c in cluster_of.items():
    members[c].append(u)

histories = {u: dict(zip(gg["item_id"], gg["rating"])) for u, gg in training.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}
item_raters = {}
for u, h in histories.items():
    for i, r in h.items():
        item_raters.setdefault(i, {})[u] = r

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
test_pairs = test[test["user_id"].isin(set(targets))][["user_id", "item_id", "rating"]].reset_index(drop=True)
actual = test_pairs["rating"].to_numpy(float)


def mc_ds(t, v):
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
    return float(da @ db / dd) * min(len(common), UB_BETA) / UB_BETA


def build(pool_fn):
    SD = {}
    for t in targets:
        d = {}
        for v in pool_fn(t):
            if v == t:
                continue
            s = mc_ds(t, v)
            if s is not None and s > 0:
                d[v] = s
        SD[t] = d
    return SD


def predict(SD, u, i):
    raters = item_raters.get(i, {})
    cand = [(round(s, 12), v, s, raters[v]) for v, s in SD[u].items() if v in raters]
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K_NB]
    num = den = 0.0
    for _, v, s, rv in cand:
        num += s * (rv - user_mean[v])
        den += s
    return min(5.0, max(1.0, user_mean[u] + num / den)) if den else np.nan


# time the one-time K-means for the chosen K separately (offline cost)
t0 = time.time()
KMeans(n_clusters=CHOSEN_K, random_state=SEED, n_init=10).fit_predict(Z)
kmeans_time = time.time() - t0

t0 = time.time(); SD_global = build(lambda t: histories.keys()); sim_global = time.time() - t0
t0 = time.time(); SD_strict = build(lambda t: members[cluster_of[t]]); sim_strict = time.time() - t0
t0 = time.time(); _ = [predict(SD_global, int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()]; pred_global = time.time() - t0
t0 = time.time(); _ = [predict(SD_strict, int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()]; pred_strict = time.time() - t0

timing = pd.DataFrame([
    {"stage": "similarity", "global_s": sim_global, "strict_s": sim_strict, "time_reduction_x": sim_global / sim_strict},
    {"stage": "prediction", "global_s": pred_global, "strict_s": pred_strict, "time_reduction_x": pred_global / pred_strict}])
timing.to_csv(RESULTS / "s3p3_measured_times.csv", index=False)
print(f"\noffline K-means time (K={CHOSEN_K}) = {kmeans_time:.3f}s")
print("Task 5 - measured stage times (seconds):")
show(timing.round(4))

cmp6 = pd.DataFrame([{"theoretical_count_factor": C_global / C_cluster,
                      "measured_sim_time_factor": sim_global / sim_strict,
                      "measured_total_time_factor": (sim_global + pred_global) / (sim_strict + pred_strict)}])
cmp6.to_csv(RESULTS / "s3p3_theory_vs_measured.csv", index=False)
print("\nTask 6 - reduction factor, theory vs measured:")
show(cmp6.round(3))

"""
INTERPRETATION (Tasks 5-6) - numbers below are from this run; absolute times are machine-dependent.
Measured (30 targets): the similarity stage dropped from ~3.00 s (global) to ~0.40 s (strict), and
the prediction stage from ~0.81 s to ~0.12 s. But the measured speedups are smaller than theory:

| metric                            | reduction factor |
|-----------------------------------|------------------|
| Theoretical comparison count      | 9.02x            |
| Measured similarity time          | ~7.5x            |
| Measured total (sim + pred) time  | ~7.3x            |

The comparison COUNT scales perfectly, but wall-clock time also carries fixed overhead the count
ignores - per-target Python loop setup, dictionary construction, candidate sorting, and the
prediction pass itself - none of which shrink with the cluster. So the real ~7.5x speedup trails
the theoretical 9.02x. This is the general lesson that an operation-count reduction is an UPPER
BOUND on the actual runtime gain, not the gain itself.
"""

# ===========================================================================
# Task 7: memory for the similarity matrices (64-bit floats)
# Dense global matrix stores all m x m similarities; a cluster-restricted matrix stores only
# the within-cluster blocks (block-diagonal). Each value is 8 bytes (float64).
# ===========================================================================
BYTES = 8
global_entries = m * m
cluster_entries = int(sum(int(s) * int(s) for s in sizes))
memory = pd.DataFrame([
    {"matrix": "global dense (m x m)", "entries": global_entries, "MB": global_entries * BYTES / 1e6},
    {"matrix": "cluster-restricted (block-diagonal)", "entries": cluster_entries, "MB": cluster_entries * BYTES / 1e6}])
memory["reduction_%"] = [np.nan, (1 - cluster_entries / global_entries) * 100]
memory.to_csv(RESULTS / "s3p3_memory.csv", index=False)
print("\nTask 7 - memory for similarity matrices (float64):")
show(memory.round(2))

"""
INTERPRETATION (Task 7)
- Global dense matrix: 6040 x 6040 x 8 bytes = 291.85 MB.
- Cluster-restricted (block-diagonal, K = 10): 32.40 MB - an 88.9% saving.
The memory reduction almost exactly equals the comparison-count reduction (88.91%), because stored
entries and computed pairs scale the same way. Keeping only within-cluster blocks turns a ~292 MB
matrix into a ~32 MB one, which is often the deciding factor when the full m x m matrix does not
fit in memory at all.
"""

# ===========================================================================
# Task 8: effect of cluster imbalance on total similarity computations
# ===========================================================================
k = CHOSEN_K
eq = m // k
balanced = k * (eq * (eq - 1) // 2)
big = m - (k - 1)                      # one giant cluster, the rest singletons
worst = big * (big - 1) // 2
imbalance = pd.DataFrame([
    {"scenario": f"balanced ({eq} users each)", "C_cluster": balanced, "pct_of_global": 100 * balanced / C_global},
    {"scenario": f"actual ({int(sizes.min())}-{int(sizes.max())})", "C_cluster": C_cluster, "pct_of_global": 100 * C_cluster / C_global},
    {"scenario": f"worst case (one {big}, rest singletons)", "C_cluster": worst, "pct_of_global": 100 * worst / C_global}])
imbalance.to_csv(RESULTS / "s3p3_imbalance.csv", index=False)
print(f"\nTask 8 - actual clustering is {(C_cluster / balanced - 1) * 100:.1f}% above the balanced ideal")
show(imbalance.round(2))

"""
INTERPRETATION (Task 8)
| Scenario                               | C_cluster  | % of global |
|----------------------------------------|------------|-------------|
| Balanced (604 each)                    | 1,821,060  | 9.99%       |
| Actual (306-926)                       | 2,021,875  | 11.09%      |
| Worst case (one 6031, rest singletons) | 18,183,465 | 99.70%      |

Because m_c(m_c-1)/2 is convex, the sum is minimised when clusters are equal and grows with any
imbalance. Our real clustering is mildly uneven, costing +11.0% more comparisons than a perfectly
balanced split. In the extreme - one cluster holding almost everyone - C_cluster climbs to 99.7% of
the global cost, erasing the benefit entirely. So the saving depends not just on K but on getting
BALANCED clusters; a single dominant cluster makes clustering pointless for cost.
"""

# ===========================================================================
# Task 9: effect of increasing K on efficiency, accuracy and coverage
# ===========================================================================
rows = []
for K in K_VALUES:
    co = dict(zip(eligible.index, labels_by_k[K]))
    mem_k = defaultdict(list)
    for u, c in co.items():
        mem_k[c].append(u)
    sz = sizes_by_k[K]
    Cc = int(sum(int(s) * (int(s) - 1) // 2 for s in sz))
    SD = build(lambda t, co=co, mem_k=mem_k: mem_k[co[t]])
    p = np.array([predict(SD, int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()])
    msk = ~np.isnan(p)
    rows.append({"K": K, "reduction_%": (1 - Cc / C_global) * 100,
                 "RMSE": math.sqrt(np.mean((p[msk] - actual[msk]) ** 2)), "coverage_%": 100 * msk.mean()})
keffect = pd.DataFrame(rows)
keffect.to_csv(RESULTS / "s3p3_k_effect.csv", index=False)
print("\nTask 9 - K vs efficiency, accuracy and coverage:")
show(keffect.round(4))

"""
INTERPRETATION (Task 9)
| K  | reduction % | RMSE  | coverage |
|----|-------------|-------|----------|
| 5  | 78.29%      | 0.888 | 99.45%   |
| 10 | 88.91%      | 0.917 | 98.72%   |
| 15 | 92.49%      | 0.909 | 97.98%   |
| 20 | 94.39%      | 0.937 | 98.17%   |
| 30 | 96.28%      | 0.952 | 96.79%   |
| 50 | 97.70%      | 0.950 | 94.96%   |

Increasing K pulls efficiency and quality in OPPOSITE directions: the comparison reduction climbs
from 78% to 98%, but RMSE worsens (0.888 -> ~0.950) and coverage erodes (99.45% -> 94.96%). Every
extra cluster buys a smaller efficiency gain (diminishing returns on reduction) while steadily
shedding neighbours and accuracy. The chosen K = 10 sits in the sweet spot - an ~89% computation cut
for a modest accuracy/coverage cost - whereas K = 30-50 pays with real quality for efficiency gains
that have already flattened.
"""

# ===========================================================================
# Task 10: offline preprocessing vs online prediction costs
# ===========================================================================
n_pairs = len(test_pairs)
offline = pd.DataFrame([
    {"cost": "clustering (K-means)", "type": "offline (one-time)", "measured_s": round(kmeans_time, 3)},
    {"cost": "similarity precomputation - strict", "type": "offline (one-time)", "measured_s": round(sim_strict, 3)},
    {"cost": "similarity precomputation - global", "type": "offline (one-time)", "measured_s": round(sim_global, 3)}])
online = pd.DataFrame([
    {"cost": "prediction - strict", "type": "online (per request)", "ms_per_query": round(1000 * pred_strict / n_pairs, 3)},
    {"cost": "prediction - global", "type": "online (per request)", "ms_per_query": round(1000 * pred_global / n_pairs, 3)}])
offline.to_csv(RESULTS / "s3p3_offline_costs.csv", index=False)
online.to_csv(RESULTS / "s3p3_online_costs.csv", index=False)
print("\nTask 10 - offline (paid once, amortized over all future recommendations):")
show(offline)
print("\nTask 10 - online (paid on every recommendation request = user-facing latency):")
show(online)

"""
INTERPRETATION (Task 10) - times from this run; machine-dependent.
- Offline preprocessing (paid once, then reused): clustering the users with K-means (~0.5 s) and
  precomputing the similarity matrix (strict ~0.40 s vs global ~3.00 s). It can be large and still
  fine, because it is amortized over every recommendation that follows and refreshed only
  periodically.
- Online prediction (paid on EVERY request - the latency a user feels): the per-query neighbour
  lookup and weighted average, ~0.11 ms/query under strict clustering vs ~0.74 ms/query global.
- Clustering cuts both: a smaller stored matrix offline (32 MB vs 292 MB) and a faster search online
  (each query scans ~604 cluster-mates instead of 6040 users). The distinction matters for system
  design: a one-time offline cost is tolerable even when big, but the online cost multiplies by
  traffic, so clustering's most valuable payoff is the lower per-query latency - at the
  recommendation-quality cost quantified in Parts 1-2.

ANSWER (Q3.9): Why might a 90% reduction in comparisons give a much smaller time reduction?
Execution time is not pure comparison work - it also includes fixed overheads that do not scale with
the comparison count. In Task 6 the count fell 88.91% (9.02x), yet similarity-stage time fell only
~7.5x and total time ~7.3x. The parts that do not shrink: per-target Python loop setup and
dictionary construction; candidate sorting and the prediction pass, which still scans every test
item's raters; and the one-time K-means itself. There is also a composition effect: the comparisons
that SURVIVE (within-cluster) tend to involve users with large co-rating overlap - more arithmetic
each - while many eliminated cross-cluster pairs shared few items and were cheap. So the operation
count and wall-clock time are not proportional; the count reduction is an upper bound on the
achievable speedup.

ANSWER (Q3.10): Can increasing K reduce cost while increasing error? Yes - Task 9 shows exactly
this. Raising K from 5 to 50 lifts the reduction from 78% to 98% (cost keeps dropping), while RMSE
worsens from 0.888 to ~0.950 and coverage falls from 99.45% to 94.96%. More clusters mean smaller
clusters: fewer comparisons (cheaper) but also fewer genuine neighbours retained (Part 2 showed
NP@10 collapsing to ~2% at K = 50), so predictions degrade. Cost and error move in the same
direction as K rises - cheaper and less accurate - the central efficiency-accuracy trade-off.

ANSWER (Q3.11): Why can two K-clusterings with the same K need very different comparison counts?
Because C_cluster = sum m_c(m_c-1)/2 depends on the cluster SIZES, not just on K. The term m_c^2 is
convex, so for fixed K and fixed total m the sum is smallest when clusters are equal and larger for
any imbalance. Task 8 makes this concrete for three K = 10 partitions: balanced (604 each)
1,821,060; the actual clustering (306-926) 2,021,875 (+11.0%); worst case (one 6031, rest
singletons) 18,183,465 (99.7% of global). Same K, up to a ~10x spread. So it is the size
DISTRIBUTION, not the number of clusters, that governs the cost.

ANSWER (Q3.12): When might clustering introduce more overhead than it saves?
- Extreme imbalance: one cluster holds most users, so C_cluster approaches C_global (Task 8 worst
  case = 99.7%) - the within-cluster work is barely reduced, yet you still paid to cluster.
- Unbounded boundary relaxation: restoring missing neighbours by searching all out-of-cluster users
  costs the full global search (Part 2 Task 9: top-5-outside used 181k pairs = global) ON TOP OF the
  clustering overhead - strictly worse than just running global CF.
- Small or fast-changing user bases: the offline K-means and re-clustering cost is not amortized over
  enough queries; frequent re-clustering stops the "one-time" cost being one-time.
- Too few clusters: at very small K the clusters are nearly the whole population, so the saving is
  tiny while the clustering overhead remains.
- Unacceptable accuracy loss: if the quality drop forces heavy relaxation to recover, the combined
  cost can exceed plain global CF.
In short, clustering pays off only with balanced clusters, a large and stable user base, bounded
cross-cluster relaxation, and a K large enough to shrink clusters but not so large it wrecks quality.
Outside those conditions the bookkeeping can outweigh the benefit.
"""

# ===========================================================================
# Final file listing
# ===========================================================================
_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(f"\n{len(saved)} files saved in {RESULTS}:\n")
print("\n".join(saved))
_log_file.flush()
