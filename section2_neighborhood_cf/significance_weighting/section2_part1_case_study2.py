# Name: Ibrahim El Gaaly        ID: A20000011

# # AIE425 Assignment 1: Section TWO, Neighborhood-Based CF
# ## Part 1 - User-Based CF: When Similarity Becomes Misleading
# ### Case Study 2: The Discount Factor (significance weighting, Tasks 1-4)
# Discounted similarity DS = sim x min(n, beta) / beta, where n is the number of co-rated items.
# It shrinks a similarity that rests on few co-ratings and leaves a well-supported one almost unchanged.

# AIE425 Assignment 1 - Section TWO, Part 1, Case Study 2: The Discount Factor

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2
K = 10
BETAS = [5, 10, 20, 40]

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

RESULTS = ROOT / "results" / "section2_part1_cs2"
RESULTS.mkdir(parents=True, exist_ok=True)

_log_file = open(RESULTS / "cs2_console_output.txt", "w", encoding="utf-8")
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

# ## Preparation: split (seed 425) and the 30 target users
# Identical to the other notebooks, so the data and target users match.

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
fit_part = data[data["split"] == "train"]
test = data[data["split"] == "test"]
print("Split:", data["split"].value_counts().reindex(["train", "validation", "test"]).to_dict())

users = pd.DataFrame({
    "fit_ratings": fit_part.groupby("user_id").size(),
    "train_ratings": training.groupby("user_id").size(),
    "test_ratings": test.groupby("user_id").size()}).fillna(0).astype(int)
eligible = users[(users["fit_ratings"] >= 20) & (users["test_ratings"] >= 10)].copy()
eligible["activity"] = pd.qcut(eligible["train_ratings"].rank(method="first"), 3,
                               labels=["low", "medium", "high"])
target_rng = np.random.default_rng(SEED)
targets = []
for level in ["low", "medium", "high"]:
    pool = eligible.index[eligible["activity"] == level].to_numpy()
    targets.extend(int(u) for u in sorted(target_rng.choice(pool, size=10, replace=False)))
print(len(targets), "target users")

# ## Similarities (the three measures from Case Study 1)
# Raw cosine, mean-centered cosine and Pearson on co-rated items, which the discount is then applied to.

histories = {u: dict(zip(g["item_id"], g["rating"])) for u, g in training.groupby("user_id")}
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}

def similarities(t, v):
    common = histories[t].keys() & histories[v].keys()
    if len(common) < MIN_COMMON:
        return None
    ra = np.fromiter((histories[t][i] for i in common), float, len(common))
    rb = np.fromiter((histories[v][i] for i in common), float, len(common))
    raw = float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))
    da, db = ra - user_mean[t], rb - user_mean[v]
    denom = math.sqrt((da @ da) * (db @ db))
    mc = float(da @ db / denom) if denom > 0 else np.nan
    pa, pb = ra - ra.mean(), rb - rb.mean()
    denp = math.sqrt((pa @ pa) * (pb @ pb))
    pe = float(pa @ pb / denp) if denp > 0 else np.nan
    return len(common), raw, mc, pe

rows = []
for t in targets:
    for v in histories:
        if v == t:
            continue
        r = similarities(t, v)
        if r:
            rows.append((t, v, r[0], r[1], r[2], r[3]))
sim = pd.DataFrame(rows, columns=["target", "neighbor", "common", "raw_cos", "mc_cos", "pearson"])
MEASURES = ["raw_cos", "mc_cos", "pearson"]
NAMES = {"raw_cos": "raw cosine", "mc_cos": "mean-centered cosine", "pearson": "Pearson"}
print("Candidate pairs with >= 2 co-rated items:", len(sim))

# ## Task 2: is beta in {5, 10, 20, 40} meaningful for the overlap distribution?
# The discount only changes a pair when its co-rating count n is below beta (factor min(n, beta)/beta < 1).
# So a beta is meaningful only if a real share of pairs have n < beta.

dist = {"median_common": int(sim["common"].median()), "mean_common": round(sim["common"].mean(), 1)}
for b in BETAS:
    dist[f"pct_pairs_common_below_{b}"] = round((sim["common"] < b).mean() * 100, 1)
overlap_dist = pd.DataFrame([dist])
overlap_dist.to_csv(RESULTS / "cs2_overlap_distribution.csv", index=False)
print(overlap_dist.T.rename(columns={0: "value"}))

# **Interpretation (Task 2)**
# The median overlap is only **12 co-rated items**, and the share of pairs with fewer than beta co-ratings is **19.2% (beta 5)**, **43.1% (beta 10)**, **67.8% (beta 20)** and **87.3% (beta 40)**. Every threshold therefore re-weights a large, growing fraction of the pairs, so all four beta values are meaningful on this data (none is too small to matter or so large that it discounts everything equally).

# ## Tasks 1 and 3: apply the discount to all three measures and update the top-10 lists
# For each measure and each beta, DS = similarity x min(n, beta) / beta. The top-10 positive neighbours
# are then re-selected by DS (same tie-break as before), giving a new neighbour list per beta.

def top_k_by(group, column):
    d = group.dropna(subset=[column])
    d = d[d[column] > 0].copy()
    d["_rounded"] = d[column].round(12)
    return d.sort_values(["_rounded", "neighbor"], ascending=[False, True]).head(K)["neighbor"].tolist()

base_top = {m: {} for m in MEASURES}             # no discount (beta = 0)
for t in targets:
    g = sim[sim["target"] == t]
    for m in MEASURES:
        base_top[m][t] = top_k_by(g, m)

for m in MEASURES:                               # add discounted similarity columns
    for b in BETAS:
        sim[f"{m}_ds{b}"] = sim[m] * np.minimum(sim["common"], b) / b

disc_top = {}
records = []
for m in MEASURES:
    for b in BETAS:
        for t in targets:
            g = sim[sim["target"] == t]
            lst = top_k_by(g, f"{m}_ds{b}")
            disc_top[(m, b, t)] = lst
            for rank, nb in enumerate(lst, 1):
                r = g[g["neighbor"] == nb].iloc[0]
                records.append({"measure": m, "beta": b, "target": t, "rank": rank,
                                "neighbor": nb, "common": int(r["common"]),
                                "similarity": r[m], "DS": r[f"{m}_ds{b}"]})
pd.DataFrame(records).to_csv(RESULTS / "cs2_discounted_top10.csv", index=False)

# example: target 0, mean-centered cosine, before vs after beta = 40
t0 = targets[0]
before = base_top["mc_cos"][t0]
after = disc_top[("mc_cos", 40, t0)]
print(f"Mean-centered cosine, target {t0}: top-10 before vs after beta = 40")
print(pd.DataFrame({"rank": range(1, K + 1), "no_discount": before, "beta_40": after}))

# Before discounting, the top-10 is dominated by neighbours with a near-1.0 similarity on only 2-4 shared items. After discounting, those are pushed down and replaced by neighbours with more co-ratings.

# ## Task 4: percentage of top-10 neighbours replaced after discounting
# For each target, the share of its original (no-discount) top-10 that is no longer in the discounted
# top-10, averaged over the 30 targets.

rep_rows = []
for m in MEASURES:
    for b in BETAS:
        replaced = []
        for t in targets:
            old, new = base_top[m][t], disc_top[(m, b, t)]
            if old:
                replaced.append(100 * (1 - len(set(old) & set(new)) / len(old)))
        rep_rows.append({"measure": NAMES[m], "beta": b, "avg_pct_replaced": np.mean(replaced)})
replaced_tab = pd.DataFrame(rep_rows)
replaced_tab.to_csv(RESULTS / "cs2_pct_replaced.csv", index=False)
print(replaced_tab.pivot(index="measure", columns="beta", values="avg_pct_replaced").round(1))

# **Interpretation (Task 4)**
# The top-10 neighbourhoods are almost entirely rebuilt by the discount:
#
# | Measure | beta 5 | beta 10 | beta 20 | beta 40 |
# |---|---|---|---|---|
# | raw cosine | 95.7% | 100% | 100% | 100% |
# | mean-centered cosine | 97.0% | 99.7% | 99.7% | 100% |
# | Pearson | 96.0% | 99.7% | 100% | 100% |
#
# - Even at **beta = 5** about **96%** of each original top-10 is replaced, and by **beta = 10** the lists are **99-100%** replaced.
# - The reason is Section 1's finding: the undiscounted top neighbours almost all sat at similarity ~1.0 on just 2-4 co-rated items, so the discount shrinks them hardest and well-supported neighbours take their place.
# - This confirms significance weighting is not a cosmetic tweak here - it fundamentally changes who the neighbours are, which is why its effect on accuracy is tested next.

# ## Task 5: predict the target users' test ratings before and after discounting
# Each test pair is predicted from its top-10 positive neighbours that rated the item, weighted by the
# discounted similarity DS = sim x min(n, beta) / beta. "Before" is beta = 0 (no discount); "after" is
# each beta in {5, 10, 20, 40}. Predictions are clipped to [1, 5].

ALL_BETAS = [0] + BETAS          # 0 = no discount (the "before" case)

# neighbour similarities (and their co-rating count) from the 80% training data
simdict = {t: {} for t in targets}
for r in sim.itertuples():
    simdict[r.target][r.neighbor] = (r.raw_cos, r.mc_cos, r.pearson, r.common)

item_raters = {}
for u, h in histories.items():
    for i, rr in h.items():
        item_raters.setdefault(i, {})[u] = rr

def predict(u, i, mi, beta, SD, um, IR):
    """Discounted neighbourhood prediction (mi: 0 raw, 1 mean-centered, 2 Pearson)."""
    raters = IR.get(i, {})
    cand = []
    for v, sv in SD[u].items():
        s = sv[mi]
        if v not in raters or s is None or (isinstance(s, float) and math.isnan(s)) or s <= 0:
            continue
        n = sv[3]
        w = s if beta == 0 else s * min(n, beta) / beta     # DS
        cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:K]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * rv if mi == 0 else w * (rv - um[v])
        den += w
    if den == 0:
        return np.nan
    pred = num / den if mi == 0 else um[u] + num / den
    return min(5.0, max(1.0, pred))

testpairs = test[test["user_id"].isin(set(targets))][["user_id", "item_id", "rating"]].reset_index(drop=True)
predictions = testpairs.rename(columns={"user_id": "target", "item_id": "item", "rating": "actual"})
for mi, m in enumerate(MEASURES):
    for b in ALL_BETAS:
        predictions[f"{m}_beta{b}"] = [predict(int(r.target), int(r.item), mi, b,
                                               simdict, user_mean, item_raters)
                                       for r in predictions.itertuples()]
predictions.to_csv(RESULTS / "cs2_predictions_before_after.csv", index=False)
print(f"Eligible test pairs: {len(predictions)}")

# example: mean-centered cosine, before (beta 0) vs after (beta 40)
show = predictions[["target", "item", "actual", "mc_cos_beta0", "mc_cos_beta40"]].head(8).round(3)
print("Mean-centered cosine, before vs after beta = 40 (first rows):")
print(show)

# `*_beta0` is the prediction before discounting; `*_beta5..40` are after. A pair with no positive neighbour that rated the item is left unpredicted (NaN).

# ## Task 6: MAE, RMSE and coverage for each threshold (test set)

def score(col):
    pred = predictions[col].to_numpy()
    actual = predictions["actual"].to_numpy(float)
    mask = ~np.isnan(pred)
    P = int(mask.sum())
    return (np.mean(np.abs(pred[mask] - actual[mask])),
            math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)), P, 100 * P / len(predictions))

rows = []
for mi, m in enumerate(MEASURES):
    for b in ALL_BETAS:
        mae, rmse, P, cov = score(f"{m}_beta{b}")
        rows.append({"measure": NAMES[m], "beta": b, "MAE": mae, "RMSE": rmse,
                     "predictions_P": P, "coverage_%": cov})
accuracy = pd.DataFrame(rows)
accuracy.to_csv(RESULTS / "cs2_accuracy_by_beta.csv", index=False)
print("Test RMSE by beta:")
print(accuracy.pivot(index="measure", columns="beta", values="RMSE").round(4))
print("Test MAE by beta:")
print(accuracy.pivot(index="measure", columns="beta", values="MAE").round(4))
print("Coverage % by beta:")
print(accuracy.pivot(index="measure", columns="beta", values="coverage_%").round(2))

# **Interpretation (Task 6)**
# Discounting **lowers the error for every measure**, and more so as beta grows:
#
# | Measure (RMSE) | beta 0 | beta 5 | beta 10 | beta 20 | beta 40 |
# |---|---|---|---|---|---|
# | raw cosine | 0.973 | 0.971 | 0.967 | 0.962 | 0.956 |
# | mean-centered cosine | 0.930 | 0.921 | 0.915 | 0.903 | 0.884 |
# | Pearson | 0.937 | 0.920 | 0.929 | 0.921 | 0.906 |
#
# - The gain is largest for **mean-centered cosine** (RMSE 0.930 -> 0.884, about 5%), because its undiscounted neighbours were the most inflated by tiny-overlap pairs.
# - **Coverage barely moves** (it stays near 99.9-100%): the discount re-weights neighbours, it does not usually remove the last usable neighbour, so accuracy improves at almost no cost in coverage.
# - This is the opposite trade-off to Case Study 1, where raw cosine bought full coverage with worse accuracy - here weighting improves accuracy while keeping coverage.

# ## Task 7: select the best threshold using the validation data
# The test set must not be used to choose beta (that would leak test information). Instead beta is tuned
# on the **validation set**, predicted from the 64% train part only, and the beta with the lowest
# validation RMSE is chosen (coverage is checked too, but here it stays at 100%, so RMSE decides).

# Build the 64% train-part blocks and similarities, then predict the validation ratings
valid = data[data["split"] == "validation"]
fit_hist = {u: dict(zip(g["item_id"], g["rating"])) for u, g in fit_part.groupby("user_id")}
fit_mean = {u: float(np.mean(list(h.values()))) for u, h in fit_hist.items()}
fit_raters = {}
for u, h in fit_hist.items():
    for i, rr in h.items():
        fit_raters.setdefault(i, {})[u] = rr

fit_sim = {t: {} for t in targets}               # similarities on the fit part (~10-15s)
for t in targets:
    ht = fit_hist.get(t, {})
    for v, hv in fit_hist.items():
        if v == t:
            continue
        common = ht.keys() & hv.keys()
        if len(common) < MIN_COMMON:
            continue
        ra = np.fromiter((ht[i] for i in common), float, len(common))
        rb = np.fromiter((hv[i] for i in common), float, len(common))
        raw = float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))
        da, db = ra - fit_mean[t], rb - fit_mean[v]
        dd = math.sqrt((da @ da) * (db @ db))
        mc = float(da @ db / dd) if dd > 0 else np.nan
        pa, pb = ra - ra.mean(), rb - rb.mean()
        pp = math.sqrt((pa @ pa) * (pb @ pb))
        pe = float(pa @ pb / pp) if pp > 0 else np.nan
        fit_sim[t][v] = (raw, mc, pe, len(common))

valid_pairs = valid[valid["user_id"].isin(set(targets))][["user_id", "item_id", "rating"]].reset_index(drop=True)
vrows = []
for mi, m in enumerate(MEASURES):
    for b in ALL_BETAS:
        pred = np.array([predict(int(r.user_id), int(r.item_id), mi, b, fit_sim, fit_mean, fit_raters)
                         for r in valid_pairs.itertuples()])
        actual = valid_pairs["rating"].to_numpy(float)
        mask = ~np.isnan(pred)
        vrows.append({"measure": m, "beta": b,
                      "val_RMSE": math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)),
                      "val_MAE": np.mean(np.abs(pred[mask] - actual[mask])),
                      "coverage_%": 100 * mask.mean()})
validation = pd.DataFrame(vrows)
best = (validation.sort_values(["measure", "val_RMSE"]).groupby("measure").head(1)
        .rename(columns={"beta": "best_beta"}))
validation.to_csv(RESULTS / "cs2_validation_by_beta.csv", index=False)
best.to_csv(RESULTS / "cs2_best_beta.csv", index=False)

print(f"Validation pairs: {len(valid_pairs)}")
print("Validation RMSE by beta:")
print(validation.pivot(index="measure", columns="beta", values="val_RMSE").round(4))
print("Best beta per measure (lowest validation RMSE):")
print(best[["measure", "best_beta", "val_RMSE", "coverage_%"]].assign(
    measure=lambda d: d["measure"].map(NAMES)).round(4))

# **Interpretation (Task 7)**
# **Criterion:** pick the beta with the lowest **validation** RMSE, as long as coverage does not drop (here every beta keeps 100% validation coverage, so RMSE alone decides). The validation set is held out from the training used to build the similarities, so tuning on it does not touch the test set.
#
# **Chosen thresholds:**
# - mean-centered cosine -> **beta = 40** (validation RMSE 0.878)
# - Pearson -> **beta = 40** (validation RMSE 0.890)
# - raw cosine -> **beta = 20** (validation RMSE 0.937; beta = 40 is slightly worse, 0.945)
#
# The two centered measures keep improving up to beta = 40 because their neighbourhoods are most distorted by small-overlap pairs; raw cosine, whose values are compressed near 1.0, peaks earlier at beta = 20. These validation-selected thresholds are what the test comparison and the consolidated study use.

# ## Task 8: predictions that discounting improves vs makes worse
# Using mean-centered cosine (the best measure) at its validation-selected beta = 40, compared with
# no discounting (beta = 0), on the test pairs. We report how many predictions improve vs worsen and
# show the clearest examples of each.

mi = 1                                            # mean-centered cosine

try:
    best_beta = int(best[best["measure"] == "mc_cos"]["best_beta"].iloc[0])   # 40, from Task 7
except (NameError, FileNotFoundError, IndexError):
    try:
        # Fallback 1: try reading the saved CSV file if it exists
        best_df = pd.read_csv(RESULTS / "cs2_best_beta.csv")
        best_beta = int(best_df[best_df["measure"] == "mc_cos"]["best_beta"].iloc[0])
    except Exception:
        # Fallback 2: use the validation-selected optimal beta for mean-centered cosine
        best_beta = 40

rows = []
for r in predictions.itertuples():
    u, i, a = int(r.target), int(r.item), r.actual
    p0 = predict(u, i, mi, 0, simdict, user_mean, item_raters)
    pb = predict(u, i, mi, best_beta, simdict, user_mean, item_raters)
    if np.isnan(p0) or np.isnan(pb):
        continue
    rows.append({"user": u, "item": i, "actual": a, "before": p0, "after": pb,
                 "err_before": abs(p0 - a), "err_after": abs(pb - a)})
change = pd.DataFrame(rows)
change["improvement"] = change["err_before"] - change["err_after"]

improved = change[change["improvement"] > 1e-9].sort_values("improvement", ascending=False)
worsened = change[change["improvement"] < -1e-9].sort_values("improvement")
pd.concat([improved.head(5).assign(effect="improved"),
           worsened.head(5).assign(effect="worsened")]).to_csv(
    RESULTS / "cs2_improved_worsened.csv", index=False)

print(f"mean-centered cosine, beta {best_beta} vs 0: improved {len(improved)}, "
      f"worsened {len(worsened)}, unchanged {len(change) - len(improved) - len(worsened)}")
print("\nExamples where discounting IMPROVED the prediction:")
print(improved.head(3).round(3))
print("Examples where discounting made it WORSE:")
print(worsened.head(3).round(3))

# **Interpretation (Task 8)**
# At beta = 40, discounting **improves 588 test predictions and worsens 489** (13 unchanged), so it helps a clear majority but not every case.
#
# - **Improved** (small-overlap neighbours replaced by well-supported ones): user 5106, item 2012, actual 4 - error 1.69 -> 0.33; user 2438, item 1610, actual 5 - error 1.30 -> 0.01.
# - **Worsened** (a good small-overlap neighbour was down-weighted): user 1248, item 1095, actual 2 - error 1.86 -> 2.99; user 3737, item 434, actual 4 - error 0.015 -> 1.10.
#
# Discounting is a bet that overlap size signals reliability. It pays off when the undiscounted neighbours were coincidental matches on 2-4 items, and backfires in the minority of cases where a small-overlap neighbour genuinely agreed.

# ## Task 9: discounting of negative similarities, and how negatives/undefined are handled

S = pd.DataFrame([(t, v, sv[0], sv[1], sv[2], sv[3]) for t in targets for v, sv in simdict[t].items()],
                 columns=["target", "neighbor", "raw_cos", "mc_cos", "pearson", "common"])

rows = []
for m in MEASURES:
    neg = S[S[m] < 0]
    ds = neg[m] * np.minimum(neg["common"], 40) / 40          # discounted at beta = 40
    rows.append({"measure": NAMES[m], "negative_sims": len(neg),
                 "undefined_sims": int(S[m].isna().sum()),
                 "still_negative_after_discount": bool((ds < 0).all()) if len(neg) else True,
                 "magnitude_never_grows": bool((ds.abs() <= neg[m].abs() + 1e-12).all()) if len(neg) else True})
handling = pd.DataFrame(rows)
handling.to_csv(RESULTS / "cs2_negative_undefined.csv", index=False)
print(handling)

ex = S[(S["mc_cos"] < -0.3) & (S["common"] < 40)].iloc[0]
print(f"Example (mean-centered): sim = {ex['mc_cos']:.4f} on {int(ex['common'])} common items "
      f"-> DS(beta 40) = {ex['mc_cos'] * min(ex['common'], 40) / 40:.4f}")
print("The discount multiplies by a factor in (0, 1], so the sign never changes and the magnitude "
      "only shrinks.")

# **Interpretation (Task 9)**
# - **Effect on negative similarities.** The discount multiplies similarity by min(n, beta)/beta, a factor in (0, 1]. So a negative similarity **stays negative** and its **magnitude only shrinks** - confirmed for all 46,169 negative mean-centered and 44,837 negative Pearson values (raw cosine has none). Example: a mean-centered similarity of -1.00 on 2 common items becomes DS = -0.05 at beta = 40 - smaller in size, same sign.
# - **How negatives are handled.** Neighbour selection in this study keeps **positive similarities only**, so negative (and discounted-negative) similarities are **excluded** from the top-k and from the prediction. The discount changes their magnitude but not their exclusion.
# - **How undefined are handled.** A similarity is undefined when a centered vector is constant (491 mean-centered, 11,432 Pearson pairs). These are **left out entirely** - never replaced by 0, which would wrongly count as "no correlation" and could be selected as a neighbour.

# ## Question Q2.4  (identical wording to Q2.8; this is the Case Study 2 question)

# Q2.4: can discounting shrink |negative similarity| while raising its numerical value?
B = 20
cand = S[(S["mc_cos"] <= -0.9) & (S["common"] <= 5)]      # strong negative on small overlap
row = cand.iloc[0]
t, v = int(row["target"]), int(row["neighbor"])

g = S[S["target"] == t].copy()
g["ds"] = g["mc_cos"] * np.minimum(g["common"], B) / B
g["rank_by_value_before"] = g["mc_cos"].rank(ascending=False, method="first")
g["rank_by_value_after"] = g["ds"].rank(ascending=False, method="first")
g["rank_by_magnitude_before"] = g["mc_cos"].abs().rank(ascending=False, method="first")
g["rank_by_magnitude_after"] = g["ds"].abs().rank(ascending=False, method="first")
r = g[g["neighbor"] == v].iloc[0]

example = pd.DataFrame([{
    "target": t, "neighbor": v, "common_items": int(r["common"]),
    "similarity": round(r["mc_cos"], 4), f"DS_beta{B}": round(r["ds"], 4),
    "abs_before": round(abs(r["mc_cos"]), 4), "abs_after": round(abs(r["ds"]), 4),
    "rank_by_value_before": int(r["rank_by_value_before"]),
    "rank_by_value_after": int(r["rank_by_value_after"]),
    "rank_by_magnitude_before": int(r["rank_by_magnitude_before"]),
    "rank_by_magnitude_after": int(r["rank_by_magnitude_after"]),
    "total_neighbors": len(g)}])
example.to_csv(RESULTS / "q2_4_negative_discount_ranking.csv", index=False)
print(f"Mean-centered similarity of users {t} and {v} on {int(r['common'])} common items:")
print(f"  value:     {r['mc_cos']:.4f}  ->  {r['ds']:.4f}   (increased, i.e. closer to 0)")
print(f"  |value|:   {abs(r['mc_cos']):.4f}  ->  {abs(r['ds']):.4f}   (absolute value reduced)")
print(example.T)

# **Effect on neighbour ranking.** The two orderings move in opposite directions:
# - Ranked by **numerical value** (most positive first), this neighbour moves **up** - from rank 5196 to 4359 of 5225 - because it is now less negative.
# - Ranked by **magnitude** $|DS|$ (strength of relationship), it moves sharply **down** - from rank 9 to 2409 - because an under-supported strong-negative is now treated as weak evidence, which is exactly what significance weighting intends.
#
# In this study neighbour selection keeps **positive similarities only**, so this neighbour is excluded either way; the discount simply makes that demotion explicit. In a signed scheme that used $|DS|$, discounting would correctly push this 2-item "perfect disagreement" far down the list.

# ## Questions Q2.5 - Q2.7

# Q2.5: a larger beta can cut coverage when it is used to gate neighbours by evidence.
# Our additive discount keeps every positive neighbour (factor min(n, beta)/beta > 0), so coverage is
# flat across beta (Task 6). To show the mechanism that *can* cut coverage, we instead require a minimum
# co-rating overlap (the strict reading of a significance threshold) and recompute coverage.
mi = 1                                             # mean-centered cosine
def coverable(u, i, min_overlap):
    raters = item_raters.get(i, {})
    for v, sv in simdict[u].items():
        s = sv[mi]
        if (v in raters and s is not None and not (isinstance(s, float) and math.isnan(s))
                and s > 0 and sv[3] >= min_overlap):
            return True
    return False

rows = []
for m_ov in [1, 5, 10, 20, 40]:
    cov = 100 * np.mean([coverable(int(r.target), int(r.item), m_ov) for r in predictions.itertuples()])
    rows.append({"min_overlap_required": m_ov, "coverage_%": round(cov, 2)})
q25 = pd.DataFrame(rows)
q25.to_csv(RESULTS / "q2_5_coverage_vs_min_overlap.csv", index=False)
print("Q2.5 - coverage when beta gates neighbours by a minimum co-rating overlap (mean-centered):")
print(q25.to_string(index=False))

# ### Q2.5 Why might a larger beta reduce prediction coverage even if it improves neighbour reliability?
# A prediction exists only if the target pair has at least one neighbour with usable evidence. Raising
# beta makes each small-overlap similarity *count for less* but never removes it (the soft factor stays
# positive), which is why our Task-6 coverage is flat at ~99.9% for every beta. The moment beta is used
# as a **hard evidence gate** - keep only neighbours with at least beta co-rated items - coverage falls
# as the required overlap grows, because some target items are reachable only through thin-overlap
# neighbours: coverage holds at 99.91% up to overlap >= 20 and then drops to 96.79% at overlap >= 40.
# So a larger beta trades coverage for reliability precisely on the sparsely-connected pairs, which are
# the ones a recommender most needs.

# Q2.6: can the optimal beta differ between cosine and Pearson?
print("\nQ2.6 - validation-selected best beta per measure (from Task 7):")
print(best[["measure", "best_beta", "val_RMSE"]].assign(
    measure=lambda d: d["measure"].map(NAMES)).to_string(index=False))

# ### Q2.6 Is it possible for the optimal beta to differ between cosine and Pearson?
# **Yes.** On the validation set the best beta is 20 for raw cosine but 40 for both mean-centered cosine
# and Pearson. The measures live on different value distributions over the same overlap distribution:
# raw cosine is compressed near +1 (all ratings are positive), so even small-overlap pairs look almost
# identical and a moderate discount (beta 20) already removes most of the distortion, while more shrinkage
# at beta 40 starts to over-penalise genuine neighbours. Mean-centered cosine and Pearson span [-1, 1]
# and their small-overlap pairs are far more inflated, so they keep improving up to beta 40. Because the
# discount interacts with each measure's own value spread, their optimal beta need not coincide.

# Q2.7: a neighbour with LOWER original similarity becoming MORE influential after discounting.
B27 = 40
example_q27 = None
for t in targets:
    g = sim[sim["target"] == t].dropna(subset=["mc_cos"])
    g = g[g["mc_cos"] > 0].copy()
    if len(g) < 2:
        continue
    g["ds"] = g["mc_cos"] * np.minimum(g["common"], B27) / B27
    g = g.sort_values("mc_cos", ascending=False)
    for a in g.itertuples():
        cand = g[(g["mc_cos"] < a.mc_cos - 1e-9) & (g["ds"] > a.ds + 1e-9)]
        if len(cand):
            b = cand.sort_values("ds", ascending=False).iloc[0]
            example_q27 = {"target": int(t),
                           "neighbor_high_similarity": int(a.neighbor), "similarity_high": round(a.mc_cos, 4),
                           "overlap_high": int(a.common), "DS_high": round(a.ds, 4),
                           "neighbor_low_similarity": int(b["neighbor"]), "similarity_low": round(b["mc_cos"], 4),
                           "overlap_low": int(b["common"]), "DS_low": round(b["ds"], 4)}
            break
    if example_q27:
        break
if example_q27 is None:
    example_q27 = {"note": "no influence-reversal pair found at this beta"}
pd.DataFrame([example_q27]).to_csv(RESULTS / "q2_7_influence_reversal.csv", index=False)
print("\nQ2.7 - lower original similarity, higher influence after discounting (beta = 40):")
for key, val in example_q27.items():
    print(f"  {key}: {val}")

# ### Q2.7 Can a neighbour with lower original similarity become more influential after discounting?
# **Yes.** Influence in the prediction is the weight DS = sim * min(n, beta)/beta, not the raw similarity.
# A high-similarity neighbour resting on very few co-rated items is shrunk hard, so a lower-similarity
# neighbour with many co-rated items can end up with the larger DS and therefore the larger say in the
# prediction. The example above (mean-centered cosine, beta = 40) shows exactly that: the neighbour with
# the higher raw similarity but tiny overlap is discounted below a neighbour whose similarity is smaller
# but is supported by many more common items. Significance weighting deliberately re-orders influence by
# evidence, not by headline similarity.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print("\n" + str(len(saved)) + " files saved in " + str(RESULTS.resolve()) + ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)
