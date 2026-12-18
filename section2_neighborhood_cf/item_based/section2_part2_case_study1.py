# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011

# # AIE425 Assignment 1: Section TWO, Neighborhood-Based CF
# ## Part 2 - Item-Based CF: Reliability and Prediction Stability
# ### Case Study 1: Adjusted Cosine and Item Relationships (Tasks 1-4)
# Item-item adjusted cosine on user-mean-centered ratings, over the 80% training split (seed 425),
# for 20 target items (10 frequently rated, 10 infrequently rated).

# AIE425 Assignment 1 - Section TWO, Part 2, Case Study 1: Adjusted Cosine and Item Relationships

import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2          # an item pair needs at least 2 common raters for a defined similarity
K = 10
FREQ_MIN = 800          # "frequently rated": >= 800 ratings in training
INFREQ_RANGE = (30, 60) # "infrequently rated": 30-60 ratings in training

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

RESULTS = ROOT / "results" / "section2_part2_cs1"
RESULTS.mkdir(parents=True, exist_ok=True)

_log_file = open(RESULTS / "p2cs1_console_output.txt", "w", encoding="utf-8")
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

# ## Preparation: split (seed 425)
# Item similarities use the 80% training portion, identical to the other notebooks.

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
print("Split:", data["split"].value_counts().reindex(["train", "validation", "test"]).to_dict())

# ## Task 1: item-item adjusted cosine on user-mean-centered ratings
# Each rating is centered on the **user's own mean** to remove per-user rating bias. For two items i, j,
# over the users who rated **both**:

histories = {u: dict(zip(g["item_id"], g["rating"])) for u, g in training.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}
centered = {u: {i: r - user_mean[u] for i, r in h.items()} for u, h in histories.items()}

item_profile = defaultdict(dict)                 # item -> {user: centered rating}
for u, cr in centered.items():
    for i, c in cr.items():
        item_profile[i][u] = c
item_count = {i: len(p) for i, p in item_profile.items()}      # ratings per item (training)
item_norm = {i: math.sqrt(sum(c * c for c in p.values())) for i, p in item_profile.items()}
print("Items in training:", len(item_profile))

# ## Task 2: select 20 target items (10 frequent, 10 infrequent)

freq_pool = sorted(i for i, c in item_count.items() if c >= FREQ_MIN)
infreq_pool = sorted(i for i, c in item_count.items() if INFREQ_RANGE[0] <= c <= INFREQ_RANGE[1])
print(f"Frequent pool (>= {FREQ_MIN}): {len(freq_pool)} items | "
      f"infrequent pool ({INFREQ_RANGE[0]}-{INFREQ_RANGE[1]}): {len(infreq_pool)} items")

item_rng = np.random.default_rng(SEED)
freq_targets = sorted(int(x) for x in item_rng.choice(freq_pool, 10, replace=False))
infreq_targets = sorted(int(x) for x in item_rng.choice(infreq_pool, 10, replace=False))
target_items = freq_targets + infreq_targets

target_table = pd.DataFrame({"item": target_items,
                             "group": ["frequent"] * 10 + ["infrequent"] * 10,
                             "ratings": [item_count[i] for i in target_items]})
target_table.to_csv(RESULTS / "p2cs1_target_items.csv", index=False)
print(target_table)

# **Interpretation (Task 2)**
# There are **208 frequently rated items** (>= 800 ratings) and **494 infrequently rated items** (30-60 ratings) in the training data; 10 of each were drawn with seed 425. The frequent targets (e.g. items 21, 356, 597) each have hundreds of raters, while the infrequent ones (e.g. 210, 498, 731) have only 30-60 - exactly the long-tail contrast Section 1 flagged, now tested on the item side.

# ## Tasks 3 and 4: similarity to eligible candidates and the top-10 per target item
# An **eligible candidate** is any other item sharing at least 2 raters with the target. For each target
# item we compute its adjusted cosine to every eligible candidate, then keep the top-10 positive ones.

def adjusted_cosine_candidates(i):
    """Adjusted cosine of item i to every item sharing >= MIN_COMMON raters with it."""
    dot = defaultdict(float)
    n_common = defaultdict(int)
    for u, ci in item_profile[i].items():
        for j, cj in centered[u].items():
            if j == i:
                continue
            dot[j] += ci * cj
            n_common[j] += 1
    out = []
    for j, d in dot.items():
        if n_common[j] >= MIN_COMMON and item_norm[i] > 0 and item_norm[j] > 0:
            out.append((j, n_common[j], d / (item_norm[i] * item_norm[j])))
    return out

# ## Build-time benchmark: full item-item adjusted-cosine similarity build
# The offline cost item-based CF pays once: compute the adjusted cosine of every
# training item to every candidate sharing >= MIN_COMMON raters. Only the build
# loop is timed (data prep and profile construction above are not), mirroring how

_build_pairs = 0
_t0 = time.perf_counter()
for _i in item_profile:
    _build_pairs += len(adjusted_cosine_candidates(_i))
build_seconds = time.perf_counter() - _t0
unique_item_pairs = _build_pairs // 2           # similarity is symmetric: each pair seen twice
print(f"\nItem-item similarity build (measured): {len(item_profile)} items, "
      f"{unique_item_pairs:,} unique pairs, {build_seconds:.3f} s")
pd.DataFrame([{"items": len(item_profile), "unique_pairs": unique_item_pairs,
               "build_seconds": round(build_seconds, 3)}]).to_csv(
    RESULTS / "p2cs1_item_build_time.csv", index=False)

all_pairs, top_rows = [], []
for i in target_items:
    cand = adjusted_cosine_candidates(i)
    for j, nc, s in cand:
        all_pairs.append((i, j, nc, s))
    positive = sorted(((j, nc, s) for j, nc, s in cand if s > 0),
                      key=lambda x: (-round(x[2], 12), x[0]))
    for rank, (j, nc, s) in enumerate(positive[:K], 1):
        top_rows.append((i, rank, j, nc, s))

item_sim = pd.DataFrame(all_pairs, columns=["target_item", "candidate", "common_raters", "adj_cosine"])
top10 = pd.DataFrame(top_rows, columns=["target_item", "rank", "neighbor_item", "common_raters", "adj_cosine"])
item_sim.to_csv(RESULTS / "p2cs1_item_similarities.csv", index=False)
top10.to_csv(RESULTS / "p2cs1_top10_items.csv", index=False)

summary = pd.DataFrame({
    "group": ["frequent", "infrequent"],
    "mean_eligible_candidates": [
        item_sim[item_sim["target_item"].isin(freq_targets)].groupby("target_item").size().mean(),
        item_sim[item_sim["target_item"].isin(infreq_targets)].groupby("target_item").size().mean()],
    "top10_mean_adj_cosine": [
        top10[top10["target_item"].isin(freq_targets)]["adj_cosine"].mean(),
        top10[top10["target_item"].isin(infreq_targets)]["adj_cosine"].mean()],
    "top10_median_common_raters": [
        top10[top10["target_item"].isin(freq_targets)]["common_raters"].median(),
        top10[top10["target_item"].isin(infreq_targets)]["common_raters"].median()]})
print("Candidate item pairs:", len(item_sim))
print(summary.round(4))
print(f"\nTop-5 neighbours of frequent target {freq_targets[0]}:")
print(top10[top10["target_item"] == freq_targets[0]].head(5).round(4))

# **Interpretation (Tasks 3-4)**
# - Each target has many eligible candidates (mean ~3,400 for frequent items, ~2,400 for infrequent), so sharing a couple of raters is common; the question is how *reliable* those similarities are.
# - Adjusted cosine values are **far lower than the user-based raw cosine** (top-10 mean ~0.15 frequent, ~0.20 infrequent, versus ~1.0 earlier). Centring on the user mean removes the all-positive inflation, so even the most similar items only moderately co-move around users' averages - a more honest signal.
# - The key reliability split is in **evidence**: frequent items' top-10 neighbours share a **median of 364 raters**, but infrequent items' top-10 neighbours share only **4**. The infrequent items' slightly higher similarity therefore rests on very little data - the same thin-evidence problem Section 1 warned about, now on the item side. Significance weighting (Case Study 2) targets exactly this.

# ## Task 5: item-based predictions for eligible user-item test pairs
# To compare fairly with Part 1, we predict the **same 30 target users' test ratings**. Each is predicted
# from the user's own rated items that are most similar (adjusted cosine) to the test item:
# with N the top-10 positive-similarity items the user rated. Predictions are clipped to [1, 5].

# the same 30 target users as Part 1
users_tbl = pd.DataFrame({
    "fit": data[data["split"] == "train"].groupby("user_id").size(),
    "train": training.groupby("user_id").size(),
    "test": test.groupby("user_id").size()}).fillna(0).astype(int)
eligible_u = users_tbl[(users_tbl["fit"] >= 20) & (users_tbl["test"] >= 10)].copy()
eligible_u["activity"] = pd.qcut(eligible_u["train"].rank(method="first"), 3,
                                 labels=["low", "medium", "high"])
urng = np.random.default_rng(SEED)
target_users = []
for level in ["low", "medium", "high"]:
    pool = eligible_u.index[eligible_u["activity"] == level].to_numpy()
    target_users.extend(int(u) for u in sorted(urng.choice(pool, 10, replace=False)))
test_pairs = test[test["user_id"].isin(set(target_users))][["user_id", "item_id", "rating"]].reset_index(drop=True)
print("test pairs (30 users):", len(test_pairs))

def item_candidates(i):
    """Adjusted cosine of item i to every item sharing >= MIN_COMMON raters (reuses Task 3 logic)."""
    dot = defaultdict(float)
    n_common = defaultdict(int)
    for u, ci in item_profile[i].items():
        for j, cj in centered[u].items():
            if j == i:
                continue
            dot[j] += ci * cj
            n_common[j] += 1
    return {j: dot[j] / (item_norm[i] * item_norm[j]) for j in dot
            if n_common[j] >= MIN_COMMON and item_norm[i] > 0 and item_norm[j] > 0}

# similarities for each distinct test item (about 15-30 s)
sim_of = {int(i): item_candidates(int(i)) for i in test_pairs["item_id"].unique() if int(i) in item_profile}

def predict_item(u, i):
    s = sim_of.get(i)
    if not s:
        return np.nan
    cand = []
    for j, rj in histories.get(u, {}).items():
        a = s.get(j)
        if a is not None and a > 0:
            cand.append((round(a, 12), j, a, rj))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K]
    num = den = 0.0
    for _, j, a, rj in cand:
        num += a * (rj - user_mean[u])
        den += a
    if den == 0:
        return np.nan
    return min(5.0, max(1.0, user_mean[u] + num / den))

test_pairs["item_based"] = [predict_item(int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()]
print("item-based predictions done")

# Item similarities are computed on the fly for each distinct test item, then each pair is predicted from the user's own highly-similar items.

# ## Task 6: compare with the best user-based method from Part 1
# The best user-based configuration from Part 1 is **mean-centered cosine, beta = 40, top-10**. We run it on
# the identical test pairs and compare.

BEST_BETA = 40
user_sim = {t: {} for t in target_users}
for t in target_users:
    ht = histories.get(t, {})
    for v, hv in histories.items():
        if v == t:
            continue
        common = ht.keys() & hv.keys()
        if len(common) < MIN_COMMON:
            continue
        ra = np.fromiter((ht[i] for i in common), float, len(common))
        rb = np.fromiter((hv[i] for i in common), float, len(common))
        da, db = ra - user_mean[t], rb - user_mean[v]
        dd = math.sqrt((da @ da) * (db @ db))
        if dd > 0:
            user_sim[t][v] = (float(da @ db / dd), len(common))

item_raters = {}
for u, h in histories.items():
    for i, rr in h.items():
        item_raters.setdefault(i, {})[u] = rr

def predict_user(u, i):
    raters = item_raters.get(i, {})
    cand = []
    for v, (s, n) in user_sim[u].items():
        if v in raters and s > 0:
            w = s * min(n, BEST_BETA) / BEST_BETA
            cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * (rv - user_mean[v])
        den += w
    if den == 0:
        return np.nan
    return min(5.0, max(1.0, user_mean[u] + num / den))

test_pairs["user_based"] = [predict_user(int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()]
test_pairs.to_csv(RESULTS / "p2cs1_predictions_vs_userbased.csv", index=False)

actual = test_pairs["rating"].to_numpy(float)
rows = []
for name in ["item_based", "user_based"]:
    pred = test_pairs[name].to_numpy()
    mask = ~np.isnan(pred)
    rows.append({"method": name, "MAE": np.mean(np.abs(pred[mask] - actual[mask])),
                 "RMSE": math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)),
                 "coverage_%": 100 * mask.mean()})
compare = pd.DataFrame(rows)
compare.to_csv(RESULTS / "p2cs1_accuracy_compare.csv", index=False)
print(compare.round(4))

# **Interpretation (Task 6)**
# On the identical 1,091 target-user test pairs:
#
# | Method | MAE | RMSE | Coverage |
# |---|---|---|---|
# | Item-based (adjusted cosine, top-10) | 0.671 | 0.856 | 99.91% |
# | User-based (mean-centered, beta 40, top-10) | 0.687 | 0.884 | 99.91% |
#
# - **Item-based is more accurate here** (RMSE 0.856 vs 0.884, MAE 0.671 vs 0.687) at the same coverage.
# - Item-item relationships rest on many shared raters (hundreds, from Task 4), so they are more stable than user-user similarities built on a median of ~12 co-rated items. This is the reliability advantage the objective asks about.

# ## Task 7: user-item pairs where the two methods disagree substantially

both = (~test_pairs["item_based"].isna()) & (~test_pairs["user_based"].isna())
test_pairs["abs_diff"] = (test_pairs["item_based"] - test_pairs["user_based"]).abs()
big = test_pairs[both & (test_pairs["abs_diff"] >= 1.0)].copy()
big["item_error"] = (big["item_based"] - big["rating"]).abs()
big["user_error"] = (big["user_based"] - big["rating"]).abs()
big["closer"] = np.where(big["item_error"] < big["user_error"], "item-based", "user-based")
big.sort_values("abs_diff", ascending=False).to_csv(RESULTS / "p2cs1_large_differences.csv", index=False)

print(f"Pairs both methods predict: {int(both.sum())}; differ by >= 1.0: {len(big)}")
print(f"  item-based closer: {int((big['closer'] == 'item-based').sum())}, "
      f"user-based closer: {int((big['closer'] == 'user-based').sum())}")
print(big.sort_values("abs_diff", ascending=False).head(5)[
    ["user_id", "item_id", "rating", "item_based", "user_based", "abs_diff", "closer"]].round(3))

# **Interpretation (Task 7)**
# Of the 1,090 pairs both methods predict, **43 differ by at least a full rating point**. On those, the methods are almost evenly split - **item-based is closer 23 times, user-based 20** - so a large disagreement is not systematically won by either side; it flags a pair where the two neighbourhoods see different evidence.

# ## Task 8: what drives the large differences?
# Compare the strongly-different pairs with the rest on user rating behaviour and item popularity.

user_count = {u: len(h) for u, h in histories.items()}
user_std = {u: float(np.std(list(h.values()))) for u, h in histories.items()}

def factor_means(mask):
    sub = test_pairs[mask]
    return {"pairs": int(mask.sum()),
            "mean_user_ratings": np.mean([user_count[int(u)] for u in sub["user_id"]]),
            "mean_user_rating_std": np.mean([user_std[int(u)] for u in sub["user_id"]]),
            "mean_item_popularity": np.mean([item_count.get(int(i), 0) for i in sub["item_id"]])}

big_mask = both & (test_pairs["abs_diff"] >= 1.0)
small_mask = both & (test_pairs["abs_diff"] < 1.0)
factors = pd.DataFrame([{"group": "differ >= 1.0", **factor_means(big_mask)},
                        {"group": "differ < 1.0", **factor_means(small_mask)}])
factors.to_csv(RESULTS / "p2cs1_difference_factors.csv", index=False)
print(factors.round(2))

# **Interpretation (Task 8)**
# The large differences can be attributed mainly to **user rating behaviour** and **item overlap**, not chance:
#
# | | differ >= 1.0 | differ < 1.0 |
# |---|---|---|
# | mean user rating std | **1.20** | 0.99 |
# | mean item popularity (raters) | **391** | 684 |
# | mean user ratings | 268 | 221 |
#
# - **User rating behaviour:** the disagreeing pairs belong to users with a **higher rating spread** (std 1.20 vs 0.99). Mean-centring reacts strongly to such users, so user-based and item-based diverge.
# - **Item overlap / popularity:** the disagreeing items are **far less popular** (391 vs 684 raters). With fewer raters, the item's neighbourhood is built on thinner overlap, so item-based similarity is noisier and parts company with user-based.
# - **Neighbourhood composition** follows from these: a high-variance user paired with a less-popular item gives the two methods different, lightly-supported neighbours, which is where the big gaps appear. On popular items rated by steady users, both methods see the same strong evidence and agree.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(len(saved), "files saved in", RESULTS.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)
