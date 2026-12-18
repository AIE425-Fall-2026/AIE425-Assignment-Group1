# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011

# # AIE425 Assignment 1: Section TWO, Neighborhood-Based CF
# ## Part 2 - Item-Based CF: Reliability and Prediction Stability
# ### Case Study 2: Item-Based Significance Weighting (Tasks 1-4)
# The discount DS = adjcos x min(n, beta) / beta is applied to item-item adjusted cosine, where n is the
# number of users who rated both items, using the same beta thresholds {5, 10, 20, 40} as Part 1.

# AIE425 Assignment 1 - Section TWO, Part 2, Case Study 2: Item-Based Significance Weighting

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2
K = 10
FREQ_MIN = 800
INFREQ_RANGE = (30, 60)
BETAS = [5, 10, 20, 40]
ALL_BETAS = [0] + BETAS          # 0 = no discount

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

RESULTS = ROOT / "results" / "section2_part2_cs2"
RESULTS.mkdir(parents=True, exist_ok=True)

_log_file = open(RESULTS / "p2cs2_console_output.txt", "w", encoding="utf-8")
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

# ## Preparation: split (seed 425), centered ratings, 20 target items, 30 target users
# Same split and selections as Part 2 Case Study 1.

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

item_rng = np.random.default_rng(SEED)
freq_targets = sorted(int(x) for x in item_rng.choice(
    sorted(i for i, c in item_count.items() if c >= FREQ_MIN), 10, replace=False))
infreq_targets = sorted(int(x) for x in item_rng.choice(
    sorted(i for i, c in item_count.items() if INFREQ_RANGE[0] <= c <= INFREQ_RANGE[1]), 10, replace=False))
target_items = freq_targets + infreq_targets

users_tbl = pd.DataFrame({
    "fit": data[data["split"] == "train"].groupby("user_id").size(),
    "train": training.groupby("user_id").size(),
    "test": test.groupby("user_id").size()}).fillna(0).astype(int)
eligible_u = users_tbl[(users_tbl["fit"] >= 20) & (users_tbl["test"] >= 10)].copy()
eligible_u["activity"] = pd.qcut(eligible_u["train"].rank(method="first"), 3, labels=["low", "medium", "high"])
urng = np.random.default_rng(SEED)
target_users = []
for level in ["low", "medium", "high"]:
    pool = eligible_u.index[eligible_u["activity"] == level].to_numpy()
    target_users.extend(int(u) for u in sorted(urng.choice(pool, 10, replace=False)))
test_pairs = test[test["user_id"].isin(set(target_users))][["user_id", "item_id", "rating"]].reset_index(drop=True)
print("items:", len(item_profile), "| 20 target items,", len(target_users), "target users,",
      len(test_pairs), "test pairs")

# ## Task 1: number of common raters for each item pair
# For every target item, the adjusted cosine and the number of users who rated **both** items.

def candidates(i):
    """For item i, {j: (adjusted cosine, common raters)} over items sharing >= MIN_COMMON raters."""
    dot = defaultdict(float)
    n_common = defaultdict(int)
    for u, ci in item_profile[i].items():
        for j, cj in centered[u].items():
            if j == i:
                continue
            dot[j] += ci * cj
            n_common[j] += 1
    return {j: (dot[j] / (item_norm[i] * item_norm[j]), n_common[j]) for j in dot
            if n_common[j] >= MIN_COMMON and item_norm[i] > 0 and item_norm[j] > 0}

sim_target = {i: candidates(i) for i in target_items}

common_rows = [(i, j, nc) for i in target_items for j, (s, nc) in sim_target[i].items()]
common_df = pd.DataFrame(common_rows, columns=["target_item", "candidate", "common_raters"])
common_df.to_csv(RESULTS / "p2cs2_common_raters.csv", index=False)

rows = []
for group, items in [("frequent", freq_targets), ("infrequent", infreq_targets)]:
    sub = common_df[common_df["target_item"].isin(items)]["common_raters"]
    rows.append({"group": group, "pairs": len(sub), "median_common_raters": sub.median(),
                 "mean_common_raters": sub.mean(), "pct_below_5": (sub < 5).mean() * 100})
common_summary = pd.DataFrame(rows)
common_summary.to_csv(RESULTS / "p2cs2_common_raters_summary.csv", index=False)
print(common_summary.round(2))

# **Interpretation (Task 1)**
# Item pairs rest on very different amounts of evidence. Pairs involving a **frequent** target item share a **median of 43 common raters** (mean 81), with only 8% below 5. Pairs involving an **infrequent** target share a **median of 6** (mean 7), and 40% fall below 5 raters. So the discount will mostly re-weight the infrequent-item pairs - the frequent ones are already well supported.

# ## Tasks 2 and 3: apply the discount and compare top-10 lists before vs after
# DS = adjcos x min(common_raters, beta) / beta, for beta in {5, 10, 20, 40}. The top-10 positive
# neighbours are re-selected by DS and compared with the no-discount list.

def top_k(sim, beta):
    scored = [(s if beta == 0 else s * min(nc, beta) / beta, j) for j, (s, nc) in sim.items() if s > 0]
    scored.sort(key=lambda x: (-round(x[0], 12), x[1]))
    return [j for _, j in scored[:K]]

base_top = {i: top_k(sim_target[i], 0) for i in target_items}

rep_rows = []
for b in BETAS:
    replaced = []
    for i in target_items:
        old, new = base_top[i], top_k(sim_target[i], b)
        if old:
            replaced.append(100 * (1 - len(set(old) & set(new)) / len(old)))
    rep_rows.append({"beta": b, "avg_pct_replaced": np.mean(replaced)})
replaced_tab = pd.DataFrame(rep_rows)
replaced_tab.to_csv(RESULTS / "p2cs2_pct_replaced.csv", index=False)
print(replaced_tab.round(1))

# example: first infrequent target, top-10 before vs after beta = 40
ti = infreq_targets[0]
print(f"Infrequent target {ti}: top-10 before vs after beta = 40")
print(pd.DataFrame({"rank": range(1, K + 1), "no_discount": base_top[ti],
                     "beta_40": top_k(sim_target[ti], 40)}))

# **Interpretation (Tasks 2-3)**
# The discount reshuffles item neighbourhoods **far less** than it did for users:
#
# | beta | % of top-10 replaced |
# |---|---|
# | 5 | 20.0% |
# | 10 | 28.5% |
# | 20 | 37.0% |
# | 40 | 38.5% |
#
# Compared with the **96-100%** replacement in the user-based study, item top-10 lists change only 20-39%. The reason is Task 1: item pairs already share tens to hundreds of raters, so the discount barely shrinks the frequent-item neighbours; most of the change is among the infrequent items.

# ## Task 4: effect of discounting on prediction accuracy and coverage
# Item-based predictions on the 30 target users' test pairs, with DS at each beta (beta = 0 is no
# discount). Prediction uses the user's top-10 positive-DS rated items.

# similarities (with common-rater counts) for each distinct test item (~20 s)
sim_of = {int(i): candidates(int(i)) for i in test_pairs["item_id"].unique() if int(i) in item_profile}

def predict_item(u, i, beta):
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
    cand = cand[:K]
    num = den = 0.0
    for _, j, w, rj in cand:
        num += w * (rj - user_mean[u])
        den += w
    if den == 0:
        return np.nan
    return min(5.0, max(1.0, user_mean[u] + num / den))

actual = test_pairs["rating"].to_numpy(float)
rows = []
for b in ALL_BETAS:
    pred = np.array([predict_item(int(r.user_id), int(r.item_id), b) for r in test_pairs.itertuples()])
    mask = ~np.isnan(pred)
    rows.append({"beta": b, "MAE": np.mean(np.abs(pred[mask] - actual[mask])),
                 "RMSE": math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)),
                 "coverage_%": 100 * mask.mean()})
accuracy = pd.DataFrame(rows)
accuracy.to_csv(RESULTS / "p2cs2_accuracy_by_beta.csv", index=False)
print(accuracy.round(4))

# **Interpretation (Task 4)**
# | beta | MAE | RMSE | coverage |
# |---|---|---|---|
# | 0 (none) | 0.671 | 0.856 | 99.91% |
# | 5 | 0.672 | 0.857 | 99.91% |
# | 10 | 0.676 | 0.862 | 99.91% |
# | 20 | 0.679 | 0.864 | 99.91% |
# | 40 | 0.679 | 0.870 | 99.91% |
#
# - **Discounting does not help item-based CF here - it slightly hurts.** The best configuration is **no discount (beta = 0)**, and RMSE rises monotonically with beta (0.856 -> 0.870); coverage is flat at 99.91%.
# - This is the opposite of the user-based result, and for a clear reason: item-item similarities already rest on many common raters (Task 1), so they are reliable without weighting. Shrinking them by overlap only down-weights already-trustworthy neighbours.
# - **Takeaway:** significance weighting is valuable where evidence is thin (user-user, median ~12 co-rated items) and unnecessary - even mildly harmful - where it is already rich (item-item). For this dataset the best item-based setup keeps beta = 0.

# ## Task 5: best user-based vs best item-based on identical eligible observations
# Best item-based = adjusted cosine with **no discount** (beta = 0, from Task 4); best user-based =
# mean-centered cosine, beta = 40, top-10 (Part 1). We compare accuracy on the pairs **both** predict and
# report each method's overall coverage separately.

# best user-based: mean-centered cosine, beta = 40, top-10
UB_BETA = 40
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
            w = s * min(n, UB_BETA) / UB_BETA
            cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * (rv - user_mean[v])
        den += w
    return min(5.0, max(1.0, user_mean[u] + num / den)) if den else np.nan

test_pairs["item_best"] = [predict_item(int(r.user_id), int(r.item_id), 0) for r in test_pairs.itertuples()]
test_pairs["user_best"] = [predict_user(int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()]
test_pairs.to_csv(RESULTS / "p2cs2_best_configs_predictions.csv", index=False)

actual = test_pairs["rating"].to_numpy(float)
coverage = {name: 100 * (~test_pairs[name].isna()).mean() for name in ["user_best", "item_best"]}
both = (~test_pairs["user_best"].isna()) & (~test_pairs["item_best"].isna())
rows = []
for name in ["user_best", "item_best"]:
    p = test_pairs.loc[both, name].to_numpy()
    aa = actual[both.to_numpy()]
    rows.append({"method": name, "overall_coverage_%": coverage[name],
                 "MAE_on_identical": np.mean(np.abs(p - aa)),
                 "RMSE_on_identical": math.sqrt(np.mean((p - aa) ** 2))})
task5 = pd.DataFrame(rows)
task5["identical_observations"] = int(both.sum())
task5.to_csv(RESULTS / "p2cs2_best_configs_compare.csv", index=False)
print(task5.round(4))

# **Interpretation (Task 5)**
# On the **1,090 identical test observations** both methods predict:
#
# | Method | overall coverage | MAE | RMSE |
# |---|---|---|---|
# | User-based (mean-centered, beta 40, top-10) | 99.91% | 0.687 | 0.884 |
# | Item-based (adjusted cosine, no discount, top-10) | 99.91% | 0.671 | 0.856 |
#
# - **Coverage is identical** (99.91% each - both leave the same single pair unpredicted), so the comparison is clean.
# - On the shared pairs **item-based is more accurate** (RMSE 0.856 vs 0.884, MAE 0.671 vs 0.687). Item-item relationships are built on far more shared evidence than user-user ones, which is the reliability advantage this part set out to test.

# ## Task 6: is item-based discounting more effective for popular items than infrequent ones?
# The change in item-based RMSE when the discount is applied (beta 0 -> 10 -> 40), split by the test
# item's popularity.

test_pairs["popularity"] = [item_count.get(int(i), 0) for i in test_pairs["item_id"]]
test_pairs["item_b10"] = [predict_item(int(r.user_id), int(r.item_id), 10) for r in test_pairs.itertuples()]
test_pairs["item_b40"] = [predict_item(int(r.user_id), int(r.item_id), 40) for r in test_pairs.itertuples()]

def rmse(col, mask):
    p = test_pairs.loc[mask, col].to_numpy()
    aa = test_pairs.loc[mask, "rating"].to_numpy(float)
    m = ~np.isnan(p)
    return math.sqrt(np.mean((p[m] - aa[m]) ** 2)) if m.sum() else np.nan

groups = [("popular (>=800)", test_pairs["popularity"] >= 800),
          ("mid (60-799)", (test_pairs["popularity"] >= 60) & (test_pairs["popularity"] < 800)),
          ("infrequent (<60)", test_pairs["popularity"] < 60)]
rows = []
for name, mask in groups:
    r0, r10, r40 = rmse("item_best", mask), rmse("item_b10", mask), rmse("item_b40", mask)
    rows.append({"item_group": name, "pairs": int(mask.sum()), "RMSE_beta0": r0,
                 "RMSE_beta10": r10, "RMSE_beta40": r40, "change_beta40_minus_beta0": r40 - r0})
popularity = pd.DataFrame(rows)
popularity.to_csv(RESULTS / "p2cs2_discount_by_popularity.csv", index=False)
print(popularity.round(4))

# **Interpretation (Task 6)**
# | Item group | pairs | RMSE beta0 | RMSE beta40 | change |
# |---|---|---|---|---|
# | popular (>= 800) | 348 | 0.801 | 0.801 | **+0.000** |
# | mid (60-799) | 713 | 0.886 | 0.899 | +0.013 |
# | infrequent (< 60) | 30 | 0.706 | 0.926 | **+0.220** |
#
# **No - the discount is not more effective for popular items; it is almost inert for them and actively harmful for infrequent ones.**
# - For **popular** items the discount changes RMSE by essentially nothing (+0.000): their item pairs already share many raters, so min(n, beta)/beta is ~1 and the similarity is barely touched.
# - For **infrequent** items the discount is strongly damaging (RMSE +0.220): their pairs share few raters, so the factor shrinks their already-sparse similarities and wrecks the neighbourhood.
# - So significance weighting helps least exactly where the items are well supported and hurts most where they are not - the opposite of a benefit. For item-based CF on this dataset, **no discount (beta = 0) is best**, and the safest place to apply any discount would be the popular items, where it does no harm.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(len(saved), "files saved in", RESULTS.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)

# ## Questions Q2.9 - Q2.12

# Q2.9: raw vs centered cosine for a specific item pair, over the users who rated both
raw_profile = defaultdict(dict)
for u, h in histories.items():
    for i, r in h.items():
        raw_profile[i][u] = r
item_raw_mean = {i: float(np.mean(list(p.values()))) for i, p in raw_profile.items()}

def pairwise_cosines(i, j):
    """Raw cosine and adjusted (centered) cosine over the users who rated both items."""
    common = raw_profile[i].keys() & raw_profile[j].keys()
    if len(common) < MIN_COMMON:
        return None
    ri = np.array([raw_profile[i][u] for u in common])
    rj = np.array([raw_profile[j][u] for u in common])
    raw = float(ri @ rj / math.sqrt((ri @ ri) * (rj @ rj)))
    ci = np.array([centered[u][i] for u in common])
    cj = np.array([centered[u][j] for u in common])
    dd = math.sqrt((ci @ ci) * (cj @ cj))
    adj = float(ci @ cj / dd) if dd > 0 else np.nan
    return raw, adj, len(common)

rows = []
for i in target_items:
    for j in sim_target[i]:
        r = pairwise_cosines(i, j)
        if r and r[2] >= 20:
            rows.append({"item_i": i, "item_j": j, "common_raters": r[2], "raw_cosine": r[0],
                         "adjusted_cosine": r[1], "mean_i": item_raw_mean[i], "mean_j": item_raw_mean[j]})
pairs_df = pd.DataFrame(rows)
q29 = pairs_df[pairs_df["raw_cosine"] >= 0.97].sort_values("adjusted_cosine").head(3)
q29.to_csv(RESULTS / "q2_9_raw_vs_adjusted.csv", index=False)
print("Item pairs with near-identical raw cosine but low/negative adjusted cosine:")
print(q29[["item_i", "item_j", "common_raters", "raw_cosine", "adjusted_cosine"]].round(4))

# ### Q2.9 Why is user-mean centering appropriate for adjusted cosine between items?
# Ratings are all positive (1-5), so a plain cosine between two item vectors is almost always high - it reflects that users rate on a positive scale, not that the items are actually liked together. Centring each rating on the **user's own mean** turns it into "above or below what this user usually gives," so the similarity measures whether users who rate one item above their norm also rate the other above their norm - real co-preference, free of both the all-positive inflation and each user's personal scale.
#
# **Evidence:** items 904 and 1593 share 27 raters with a raw cosine of **0.984** - they look almost identical - but their **adjusted cosine is -0.579**: users who like one relative to their own average tend to *dislike* the other. Without centring they would be treated as near-twins; with centring they are correctly seen as opposites. (These are computed over the users who rated both, to isolate the centring effect.)

# Q2.10: strongly positive adjusted cosine despite very different average ratings
q210 = pairs_df[pairs_df["adjusted_cosine"] >= 0.5].copy()
q210["mean_difference"] = (q210["mean_i"] - q210["mean_j"]).abs()
q210 = q210.sort_values("mean_difference", ascending=False).head(3)
q210.to_csv(RESULTS / "q2_10_high_adj_diff_means.csv", index=False)
print(q210[["item_i", "item_j", "common_raters", "adjusted_cosine", "mean_i", "mean_j",
             "mean_difference"]].round(4))

# ### Q2.10 Can two items have strongly positive adjusted cosine even when their average ratings are substantially different?
# **Yes.** Adjusted cosine measures co-movement around each user's mean, not the absolute rating level, so two items with very different averages can still rise and fall together for the same users.
#
# **Evidence:** items 2515 (average **1.71**) and 2328 (average **2.91**) differ by **1.20 rating points** on average, yet their adjusted cosine over 22 common raters is **+0.514**. One item is generally disliked and the other middling, but the users who rate 2328 above their own norm also rate 2515 above theirs - a genuine positive relationship that the average ratings completely hide.

# Q2.11: item-based is stable but can be inaccurate for high-variance users
user_std = {u: float(np.std(list(h.values()))) for u, h in histories.items()}
pu = test_pairs.dropna(subset=["item_best"]).copy()
pu["abs_err"] = (pu["item_best"] - pu["rating"]).abs()
per_user = pu.groupby("user_id").agg(item_based_MAE=("abs_err", "mean"), pairs=("abs_err", "size"))
per_user["rating_std"] = [user_std[int(u)] for u in per_user.index]
per_user.to_csv(RESULTS / "q2_11_per_user_error.csv")

# Pearson correlation computed by hand (no library call): cosine of the mean-centred columns
_rs = per_user["rating_std"].to_numpy(float)
_me = per_user["item_based_MAE"].to_numpy(float)
_drs, _dme = _rs - _rs.mean(), _me - _me.mean()
_den = float(np.sqrt(float(_drs @ _drs) * float(_dme @ _dme)))
corr = float(_drs @ _dme / _den) if _den > 0 else float("nan")
lo = per_user["rating_std"].quantile(0.25)
hi = per_user["rating_std"].quantile(0.75)
print(f"Correlation(user rating std, item-based MAE) = {corr:.3f}")
print(f"Low-variance users (bottom 25%) MAE: {per_user[per_user['rating_std'] <= lo]['item_based_MAE'].mean():.3f}")
print(f"High-variance users (top 25%) MAE:   {per_user[per_user['rating_std'] >= hi]['item_based_MAE'].mean():.3f}")

# ### Q2.11 Why might an item-based method be more stable yet still inaccurate for particular users?
# Item-item similarities are computed over **many raters** (hundreds, Task 1), so they change little when the data is perturbed - that is what makes item-based recommendations *stable*. But stability is a property of the **item relationships**, not of any one user. The prediction for a user still shifts that user's own mean by the neighbours' deviations, and for a user whose taste departs from the item-average pattern, those deviations are the wrong size.
#
# **Evidence:** the correlation between a user's rating spread and their item-based MAE is **0.589**, and the most variable quarter of users have MAE **0.893** against **0.553** for the steadiest quarter. The item neighbourhoods are equally stable for both groups; the high-variance users are simply harder to predict from population-level item relationships. Stable does not mean accurate for everyone.

# Q2.12: lower MAE at lower coverage is not automatically better
def predict_confident(u, i):
    """Predict only when the user has >= 10 rated items strongly similar (adj >= 0.1) to item i."""
    s = sim_of.get(i)
    if not s:
        return np.nan
    strong = []
    for j, rj in histories.get(u, {}).items():
        v = s.get(j)
        if v and v[0] >= 0.1:
            strong.append((v[0], j, v[0], rj))
    if len(strong) < 10:
        return np.nan
    strong.sort(key=lambda x: -x[0])
    strong = strong[:K]
    num = den = 0.0
    for _, j, w, rj in strong:
        num += w * (rj - user_mean[u])
        den += w
    return min(5.0, max(1.0, user_mean[u] + num / den)) if den else np.nan

actual = test_pairs["rating"].to_numpy(float)
conf = np.array([predict_confident(int(r.user_id), int(r.item_id)) for r in test_pairs.itertuples()])
full = test_pairs["item_best"].to_numpy()
m = ~np.isnan(conf)
q212 = pd.DataFrame([
    {"method": "confident-only (>=10 strong neighbours)", "coverage_%": 100 * m.mean(),
     "MAE": np.mean(np.abs(conf[m] - actual[m]))},
    {"method": "full item-based", "coverage_%": 100 * (~np.isnan(full)).mean(),
     "MAE": np.nanmean(np.abs(full - actual))},
    {"method": "full item-based, on the SAME confident pairs", "coverage_%": 100 * m.mean(),
     "MAE": np.mean(np.abs(full[m] - actual[m]))}])
q212.to_csv(RESULTS / "q2_12_coverage_accuracy.csv", index=False)
print(q212.round(4))

# ### Q2.12 If item-based CF achieves lower MAE but substantially lower coverage, can it automatically be considered better?
# **No.** A lower MAE at lower coverage usually means the method only answered the **easy** pairs and skipped the hard ones - so the two MAE numbers are measured on different, non-comparable sets.
#
# **Evidence:** a "confident-only" item-based rule that predicts only when the user has >= 10 strongly-similar rated items reaches **MAE 0.615 at just 38% coverage**, apparently beating full item-based (MAE 0.671 at 99.9%). But full item-based **on those exact same pairs also scores 0.615** - the gain is entirely from dropping the 62% of harder pairs, not from better predictions.
#
# So methods must be compared at **matched coverage** (as in Task 5, where both were 99.91%) or with coverage reported alongside accuracy. A method that abstains on the hard cases is not automatically better; for most applications the pairs it refuses to predict are exactly the ones the user needs.
