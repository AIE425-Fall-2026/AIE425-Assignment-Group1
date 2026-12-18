# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011

# # AIE425 Assignment 1: Section TWO - Consolidated Comparison and Final Recommendation
# ## Neighborhood-Based CF: all methods, with and without significance weighting
# Raw cosine, mean-centered cosine and Pearson (user-based) plus adjusted cosine (item-based), compared on
# the same 30 target users' test pairs (seed-425 split), covering discount thresholds, neighbour stability,
# prediction error, accuracy, coverage, computational cost and the strongest failure cases.

# AIE425 Assignment 1 - Section TWO: Consolidated Comparison and Final Recommendation

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2
K = 10
FREQ_MIN = 800
INFREQ_RANGE = (30, 60)

# --- locate the project root (the folder that contains dataset/) from this
# --- file's own location, so the script runs from anywhere with no absolute paths
HERE = Path(__file__).resolve().parent
ROOT = next(b for b in (HERE, *HERE.parents)
            if (b / "dataset" / "ratings.csv").exists())
DATA = ROOT / "dataset"
# print math symbols (Sigma, beta, ...) even on a Windows cp1252 console
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS = ROOT / "results" / "section2_consolidated"
RESULTS.mkdir(parents=True, exist_ok=True)

_log_file = open(RESULTS / "consolidated_console_output.txt", "w", encoding="utf-8")
class _Tee:
    def write(self, text):
        sys.__stdout__.write(text); _log_file.write(text); return len(text)
    def flush(self):
        sys.__stdout__.flush(); _log_file.flush()
sys.stdout = _Tee()

ratings = pd.read_csv(DATA / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id"})
assert not ratings.duplicated(["user_id", "item_id"]).any()
assert ratings["rating"].isin([1, 2, 3, 4, 5]).all()
print(len(ratings), "ratings loaded")

# ## Preparation: split, 30 target users, centered ratings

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

histories = {u: dict(zip(g["item_id"], g["rating"])) for u, g in training.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}
centered = {u: {i: r - user_mean[u] for i, r in h.items()} for u, h in histories.items()}
item_profile = defaultdict(dict)
for u, cr in centered.items():
    for i, c in cr.items():
        item_profile[i][u] = c
item_count = {i: len(p) for i, p in item_profile.items()}
item_norm = {i: math.sqrt(sum(c * c for c in p.values())) for i, p in item_profile.items()}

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
print(len(targets), "target users |", len(test_pairs), "test pairs")

# ## Build user-based (raw / mean-centered / Pearson) and item-based (adjusted cosine) similarities

# user-user similarities for the 30 targets (one pass: raw, mean-centered, Pearson)
t0 = time.time()
user_SD = {t: {} for t in targets}
user_pairs = 0
for t in targets:
    ht = histories[t]
    for v, hv in histories.items():
        if v == t:
            continue
        common = ht.keys() & hv.keys()
        if len(common) < MIN_COMMON:
            continue
        user_pairs += 1
        ra = np.fromiter((ht[i] for i in common), float, len(common))
        rb = np.fromiter((hv[i] for i in common), float, len(common))
        raw = float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))
        da, db = ra - user_mean[t], rb - user_mean[v]
        dd = math.sqrt((da @ da) * (db @ db))
        mc = float(da @ db / dd) if dd > 0 else np.nan
        pa, pb = ra - ra.mean(), rb - rb.mean()
        pp = math.sqrt((pa @ pa) * (pb @ pb))
        pe = float(pa @ pb / pp) if pp > 0 else np.nan
        user_SD[t][v] = (raw, mc, pe, len(common))
user_time = time.time() - t0

item_raters = {}
for u, h in histories.items():
    for i, r in h.items():
        item_raters.setdefault(i, {})[u] = r

def pred_user(u, i, mi, beta, k):
    raters = item_raters.get(i, {})
    cand = []
    for v, sv in user_SD[u].items():
        s = sv[mi]
        if v in raters and s is not None and not (isinstance(s, float) and math.isnan(s)) and s > 0:
            n = sv[3]
            w = s if beta == 0 else s * min(n, beta) / beta
            cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:k]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * rv if mi == 0 else w * (rv - user_mean[v])
        den += w
    if den == 0:
        return np.nan
    return min(5.0, max(1.0, num / den if mi == 0 else user_mean[u] + num / den))

# item-item adjusted cosine for each distinct test item
t0 = time.time()
def item_candidates(i):
    dot = defaultdict(float)
    nc = defaultdict(int)
    for u, ci in item_profile[i].items():
        for j, cj in centered[u].items():
            if j == i:
                continue
            dot[j] += ci * cj
            nc[j] += 1
    return {j: (dot[j] / (item_norm[i] * item_norm[j]), nc[j]) for j in dot
            if nc[j] >= MIN_COMMON and item_norm[i] > 0 and item_norm[j] > 0}

sim_of = {int(i): item_candidates(int(i)) for i in test_pairs["item_id"].unique() if int(i) in item_profile}
item_time = time.time() - t0

def pred_item(u, i, beta, k):
    s = sim_of.get(i)
    if not s:
        return np.nan
    cand = []
    for j, rj in histories.get(u, {}).items():
        v = s.get(j)
        if v and v[0] > 0:
            adj, nc = v
            w = adj if beta == 0 else adj * min(nc, beta) / beta
            cand.append((round(w, 12), j, w, rj))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:k]
    num = den = 0.0
    for _, j, w, rj in cand:
        num += w * (rj - user_mean[u])
        den += w
    if den == 0:
        return np.nan
    return min(5.0, max(1.0, user_mean[u] + num / den))

print(f"user similarities: {user_pairs:,} pairs in {user_time:.1f}s | "
      f"item test-item similarities in {item_time:.1f}s")

# ## 1. Consolidated comparison: accuracy, coverage, discount threshold (k = 10)
# Each method without weighting (beta = 0) and with its weighting (beta from the case studies:
# raw 20, mean-centered 40, Pearson 40; adjusted cosine 40).

def score(pred):
    m = ~np.isnan(pred)
    return (np.mean(np.abs(pred[m] - actual[m])), math.sqrt(np.mean((pred[m] - actual[m]) ** 2)),
            100 * m.mean())

configs = [("raw cosine", "user", 0, 0), ("raw cosine", "user", 0, 20),
           ("mean-centered", "user", 1, 0), ("mean-centered", "user", 1, 40),
           ("Pearson", "user", 2, 0), ("Pearson", "user", 2, 40),
           ("adjusted cosine", "item", 0, 0), ("adjusted cosine", "item", 0, 40)]
rows = []
for name, fam, mi, beta in configs:
    if fam == "user":
        pred = np.array([pred_user(int(r.user_id), int(r.item_id), mi, beta, K) for r in test_pairs.itertuples()])
    else:
        pred = np.array([pred_item(int(r.user_id), int(r.item_id), beta, K) for r in test_pairs.itertuples()])
    mae, rmse, cov = score(pred)
    rows.append({"method": name, "family": fam, "weighting": "with" if beta else "without",
                 "beta": beta, "k": K, "MAE": mae, "RMSE": rmse, "coverage_%": cov})
comparison = pd.DataFrame(rows)
comparison.to_csv(RESULTS / "consolidated_comparison.csv", index=False)
print(comparison.round(4))

# **Interpretation (comparison)**
# | Method | weighting | MAE | RMSE | coverage |
# |---|---|---|---|---|
# | raw cosine | none | 0.766 | 0.973 | 100.00% |
# | raw cosine | beta 20 | 0.745 | 0.962 | 100.00% |
# | mean-centered | none | 0.742 | 0.930 | 99.91% |
# | mean-centered | beta 40 | 0.687 | 0.884 | 99.91% |
# | Pearson | none | 0.748 | 0.937 | 99.91% |
# | Pearson | beta 40 | 0.699 | 0.906 | 99.91% |
# | **adjusted cosine (item)** | **none** | **0.671** | **0.856** | **99.91%** |
# | adjusted cosine (item) | beta 40 | 0.679 | 0.870 | 99.91% |
#
# - **Significance weighting helps every user-based measure** (e.g. mean-centered RMSE 0.930 -> 0.884) but **hurts item-based** (0.856 -> 0.870), because item similarities are already well supported.
# - **Item-based adjusted cosine with no weighting is the most accurate** (RMSE 0.856), ahead of the best user-based method (mean-centered + beta 40, 0.884).
# - Raw cosine is worst throughout and only reaches 100% coverage by never being undefined; the centered methods and item-based all sit at 99.91%.

# ## 2. Neighbour stability and 3. computational cost
# Stability = share of each method's top-10 that survives after dropping 10% of the training ratings.
# Cost = similarity pairs (measured here, and the full-matrix total that a deployed system precomputes).

# --- stability: recompute top-10 on a 10%-reduced training set ---
drop = np.random.default_rng(SEED).choice(training.index.to_numpy(),
                                          size=int(0.1 * len(training)), replace=False)
red = training.drop(drop)
h_r = {u: dict(zip(g["item_id"], g["rating"])) for u, g in red.groupby("user_id")}
um_r = {u: float(np.mean(list(v.values()))) for u, v in h_r.items()}
cen_r = {u: {i: r - um_r[u] for i, r in v.items()} for u, v in h_r.items()}
ip_r = defaultdict(dict)
for u, cr in cen_r.items():
    for i, c in cr.items():
        ip_r[i][u] = c
inorm_r = {i: math.sqrt(sum(c * c for c in p.values())) for i, p in ip_r.items()}

def utop(SD, mi, t):
    g = [(sv[mi], v) for v, sv in SD[t].items()
         if sv[mi] is not None and not (isinstance(sv[mi], float) and math.isnan(sv[mi])) and sv[mi] > 0]
    g.sort(key=lambda x: (-round(x[0], 12), x[1]))
    return [v for _, v in g[:K]]

SD_r = {t: {} for t in targets}
for t in targets:
    ht = h_r.get(t, {})
    for v, hv in h_r.items():
        if v == t:
            continue
        common = ht.keys() & hv.keys()
        if len(common) < MIN_COMMON:
            continue
        ra = np.fromiter((ht[i] for i in common), float, len(common))
        rb = np.fromiter((hv[i] for i in common), float, len(common))
        raw = float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))
        da, db = ra - um_r[t], rb - um_r[v]
        dd = math.sqrt((da @ da) * (db @ db))
        mc = float(da @ db / dd) if dd > 0 else np.nan
        pa, pb = ra - ra.mean(), rb - rb.mean()
        pp = math.sqrt((pa @ pa) * (pb @ pb))
        pe = float(pa @ pb / pp) if pp > 0 else np.nan
        SD_r[t][v] = (raw, mc, pe, len(common))

stability = {}
for name, mi in [("raw cosine", 0), ("mean-centered", 1), ("Pearson", 2)]:
    keep = []
    for t in targets:
        full, red_ = set(utop(user_SD, mi, t)), set(utop(SD_r, mi, t))
        if full:
            keep.append(100 * len(full & red_) / len(full))
    stability[name] = np.mean(keep)

item_rng = np.random.default_rng(SEED)

# Adjust frequent item threshold dynamically if not enough items meet the FREQ_MIN
freq_candidates = sorted(i for i, c in item_count.items() if c >= FREQ_MIN)
if len(freq_candidates) < 10:
    # Fall back to picking from the top 10% most-rated items
    threshold = pd.Series(list(item_count.values())).quantile(0.9)
    freq_candidates = sorted(i for i, c in item_count.items() if c >= threshold)

freq_t = sorted(int(x) for x in item_rng.choice(freq_candidates, min(10, len(freq_candidates)), replace=False))
infreq_candidates = sorted(i for i, c in item_count.items() if INFREQ_RANGE[0] <= c <= INFREQ_RANGE[1])
infreq_t = sorted(int(x) for x in item_rng.choice(infreq_candidates, min(10, len(infreq_candidates)), replace=False))

def itop(cand_dict):
    g = [(s, j) for j, (s, nc) in cand_dict.items() if s > 0]
    g.sort(key=lambda x: (-round(x[0], 12), x[1]))
    return [j for _, j in g[:K]]

def item_candidates_reduced(i):
    if i not in ip_r:
        return {}
    dot = defaultdict(float); nc = defaultdict(int)
    for u, ci in ip_r[i].items():
        for j, cj in cen_r[u].items():
            if j == i:
                continue
            dot[j] += ci * cj; nc[j] += 1
    return {j: (dot[j] / (inorm_r[i] * inorm_r[j]), nc[j]) for j in dot
            if nc[j] >= MIN_COMMON and inorm_r[i] > 0 and inorm_r[j] > 0}

keep = []
for i in freq_t + infreq_t:
    full, red_ = set(itop(item_candidates(i))), set(itop(item_candidates_reduced(i)))
    if full:
        keep.append(100 * len(full & red_) / len(full))
stability["adjusted cosine"] = np.mean(keep)

# --- cost ---
n_users, n_items = len(histories), len(item_profile)
cost = pd.DataFrame([
    {"family": "user-based", "measured_pairs": user_pairs, "measured_seconds": round(user_time, 1),
     "full_matrix_pairs": n_users * (n_users - 1) // 2},
    {"family": "item-based", "measured_pairs": sum(len(s) for s in sim_of.values()),
     "measured_seconds": round(item_time, 1), "full_matrix_pairs": n_items * (n_items - 1) // 2}])
stab_df = pd.DataFrame([{"method": k, "top10_kept_after_10pct_removal_%": v} for k, v in stability.items()])
stab_df.to_csv(RESULTS / "consolidated_stability.csv", index=False)
cost.to_csv(RESULTS / "consolidated_cost.csv", index=False)
print("Neighbour stability:")
print(stab_df.round(1))
print("Computational cost:")
print(cost)

# **Interpretation (stability and cost)**
# - **Stability:** item-based adjusted cosine keeps **66%** of its top-10 after a 10% data removal, versus **52-58%** for the user-based measures. Item relationships rest on many raters, so they move least - the most stable recommendations.
# - **Cost:** a deployed system precomputes the full similarity matrix. Item-item needs **6.87M** pairs against user-user's **18.24M** - item-based is about **2.6x cheaper** and, because items change far less often than users, the matrix is also recomputed less often. (The measured on-the-fly figures here differ because we only built 30 user rows but every test item's full candidate list.)

# ## 4. Recommended neighbourhood size k (for the winning method)
# k-sweep for item-based adjusted cosine, no weighting.

rows = []
for k in [5, 10, 20, 40]:
    pred = np.array([pred_item(int(r.user_id), int(r.item_id), 0, k) for r in test_pairs.itertuples()])
    mae, rmse, cov = score(pred)
    rows.append({"k": k, "MAE": mae, "RMSE": rmse, "coverage_%": cov})
ksweep = pd.DataFrame(rows)
ksweep.to_csv(RESULTS / "consolidated_k_sweep.csv", index=False)
print(ksweep.round(4))

# ## 5. Strongest failure cases (best configuration)
# The best configuration from the k-sweep is item-based adjusted cosine, no weighting, k = 20.
# These are the test pairs where that configuration's prediction is furthest from the true rating.

best_pred = np.array([pred_item(int(r.user_id), int(r.item_id), 0, 20) for r in test_pairs.itertuples()])
failures = test_pairs.copy()
failures["prediction"] = best_pred
failures["item_popularity"] = [item_count.get(int(i), 0) for i in failures["item_id"]]
failures = failures.dropna(subset=["prediction"]).copy()
failures["abs_error"] = (failures["prediction"] - failures["rating"]).abs()
failures = failures.sort_values("abs_error", ascending=False).reset_index(drop=True)
failures.head(20).round(3).to_csv(RESULTS / "consolidated_failure_cases.csv", index=False)

worst = failures.head(10)
r1 = worst[worst["rating"] == 1]
pred_range = f"{r1['prediction'].min():.2f}-{r1['prediction'].max():.2f}" if len(r1) else "n/a"
print("Strongest failure cases (item-based adjusted cosine, no weighting, k = 20):")
print(worst[["user_id", "item_id", "rating", "prediction", "abs_error", "item_popularity"]].round(3).to_string(index=False))
print(f"\n10 worst cases: mean abs error {worst['abs_error'].mean():.2f}; "
      f"actual rating is 1 in {len(r1)} of them (predicted {pred_range}).")

# ## Final recommendation and answer
#
# **Recommended combination: item-based adjusted cosine, no significance weighting (beta = 0), k = 20.**
#
# Evidence, criterion by criterion:
#
# | Criterion | Winner | Numbers |
# |---|---|---|
# | Prediction error / accuracy | adjusted cosine | RMSE 0.853 at k=20 (MAE 0.673) vs best user-based 0.884 |
# | Coverage | tie | 99.91% (same as the centered user methods) |
# | Neighbour stability | adjusted cosine | 66% top-10 kept vs 52-58% for user measures |
# | Computational cost | adjusted cosine | 6.87M item pairs vs 18.24M user pairs (~2.6x cheaper) |
# | Discount threshold | measure-dependent | weighting helps user-based (beta 40) but **hurts** item-based, so beta = 0 for the winner |
# | Neighbourhood size | k = 20 | RMSE 0.865 (k5) -> 0.856 (k10) -> **0.853 (k20)** -> 0.861 (k40) |
#
# **Which combination is most appropriate for this dataset, and why.**
# Adjusted cosine (item-based) with **no discount** and **k = 20** is the most appropriate. It is the most accurate (lowest RMSE and MAE), the most stable, and the cheapest to maintain, all at full practical coverage. The reason traces back to the data: user-user similarities rest on a median of only ~12 co-rated items, so they are noisy and *need* significance weighting (which is why mean-centered + beta 40 is the best user-based option). Item-item similarities rest on far more shared raters (median ~364 for popular items), so they are already reliable - weighting only down-weights good evidence and slightly hurts. k = 20 captures essentially all the accuracy while the k-sweep and the earlier evidence analysis show neighbours past rank 20 add weak, low-similarity support.
#
# **Strongest failure mode (both families):** of the 10 worst cases (mean absolute error 2.69) eight are items the user actually rated 1 but the model predicted ~3.4-3.9 - a generally-liked item that one user disliked. These are genuine taste outliers that neighbourhood evidence, however weighted, cannot anticipate.
#
# **Secondary recommendation (if user-based is required):** mean-centered cosine with beta = 40 and k = 20 - the best user-based configuration, though still behind item-based on every criterion except raw coverage.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(len(saved), "files saved in", RESULTS.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)
