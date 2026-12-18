# Name: Ibrahim El Gaaly        ID: A20000011

# # AIE425 Assignment 1: Section TWO, Neighborhood-Based CF
# ## Part 1 - User-Based CF: When Similarity Becomes Misleading
# ### Case Study 3: Neighborhood Size vs Prediction Quality (Tasks 1-5)
# The best user-based configuration from Case Study 2 - mean-centered cosine with beta = 40 - is run at
# k in {5, 10, 20, 40} to study how neighbourhood size affects accuracy, coverage and evidence.

# AIE425 Assignment 1 - Section TWO, Part 1, Case Study 3: Neighborhood Size vs Prediction Quality

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
MIN_COMMON = 2
KS = [5, 10, 20, 40]
BEST_BETA = 40          # mean-centered cosine's validation-selected beta (Case Study 2)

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

RESULTS = ROOT / "results" / "section2_part1_cs3"
RESULTS.mkdir(parents=True, exist_ok=True)

_log_file = open(RESULTS / "cs3_console_output.txt", "w", encoding="utf-8")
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
# Identical to the other notebooks.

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
valid = data[data["split"] == "validation"]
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
target_set = set(targets)
print(len(targets), "target users")

# ## Build the best configuration (mean-centered cosine, beta = 40)
# Test predictions use the 80% training similarities; validation predictions (for the k recommendation)
# use the 64% train-part similarities. The discount DS = sim x min(n, 40) / 40 is applied, positive
# neighbours only.

def blocks(frame):
    H = {u: dict(zip(g["item_id"], g["rating"])) for u, g in frame.groupby("user_id")}
    um = {u: float(np.mean(list(h.values()))) for u, h in H.items()}
    IR = {}
    for u, h in H.items():
        for i, r in h.items():
            IR.setdefault(i, {})[u] = r
    return H, um, IR

def mc_simdict(H, um):
    SD = {t: {} for t in targets}
    for t in targets:
        ht = H.get(t, {})
        for v, hv in H.items():
            if v == t:
                continue
            common = ht.keys() & hv.keys()
            if len(common) < MIN_COMMON:
                continue
            ra = np.fromiter((ht[i] for i in common), float, len(common))
            rb = np.fromiter((hv[i] for i in common), float, len(common))
            da, db = ra - um[t], rb - um[v]
            denom = math.sqrt((da @ da) * (db @ db))
            mc = float(da @ db / denom) if denom > 0 else np.nan
            SD[t][v] = (mc, len(common))
    return SD

def predict(u, i, k, SD, um, IR):
    """Mean-centered, beta=40 prediction from the top-k positive neighbours that rated item i."""
    raters = IR.get(i, {})
    cand = []
    for v, (s, n) in SD[u].items():
        if v not in raters or s is None or (isinstance(s, float) and math.isnan(s)) or s <= 0:
            continue
        w = s * min(n, BEST_BETA) / BEST_BETA
        cand.append((round(w, 12), v, w, raters[v]))
    if not cand:
        return np.nan, 0
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[:k]
    num = den = 0.0
    for _, v, w, rv in cand:
        num += w * (rv - um[v])
        den += w
    if den == 0:
        return np.nan, 0
    return min(5.0, max(1.0, um[u] + num / den)), len(cand)

Htr, umtr, IRtr = blocks(training)
SDtr = mc_simdict(Htr, umtr)
Hf, umf, IRf = blocks(fit_part)
SDf = mc_simdict(Hf, umf)                     # ~10-15s
test_pairs = test[test["user_id"].isin(target_set)][["user_id", "item_id", "rating"]].reset_index(drop=True)
valid_pairs = valid[valid["user_id"].isin(target_set)][["user_id", "item_id", "rating"]].reset_index(drop=True)
print("test pairs:", len(test_pairs), "| validation pairs:", len(valid_pairs))

# ## Tasks 1 and 2: accuracy and coverage across k = 5, 10, 20, 40

def evaluate(pairs, SD, um, IR, k):
    actual = pairs["rating"].to_numpy(float)
    out = [predict(int(r.user_id), int(r.item_id), k, SD, um, IR) for r in pairs.itertuples()]
    pred = np.array([o[0] for o in out])
    used = np.array([o[1] for o in out])
    mask = ~np.isnan(pred)
    return {"MAE": np.mean(np.abs(pred[mask] - actual[mask])),
            "RMSE": math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)),
            "coverage_%": 100 * mask.mean(),
            "mean_neighbors_used": used[mask].mean()}

rows = []
for k in KS:
    t = evaluate(test_pairs, SDtr, umtr, IRtr, k)
    v = evaluate(valid_pairs, SDf, umf, IRf, k)
    rows.append({"k": k, "test_MAE": t["MAE"], "test_RMSE": t["RMSE"],
                 "test_coverage_%": t["coverage_%"], "mean_neighbors_used": t["mean_neighbors_used"],
                 "validation_RMSE": v["RMSE"]})
by_k = pd.DataFrame(rows)
by_k.to_csv(RESULTS / "cs3_accuracy_by_k.csv", index=False)
print(by_k.round(4))

# **Interpretation (Tasks 1-2)**
# | k | test MAE | test RMSE | coverage | validation RMSE |
# |---|---|---|---|---|
# | 5 | 0.712 | 0.917 | 99.91% | 0.919 |
# | 10 | 0.687 | 0.884 | 99.91% | 0.878 |
# | 20 | 0.680 | 0.878 | 99.91% | 0.866 |
# | 40 | 0.684 | 0.879 | 99.91% | 0.855 |
#
# - Accuracy improves sharply from k = 5 to k = 20, then flattens. On the **test** set the best RMSE is at **k = 20 (0.878)**, with k = 40 essentially tied (0.879).
# - On the **validation** set RMSE keeps falling to **k = 40 (0.855)**, so the two sets disagree only at the very top - a sign the gain beyond k = 20 is within noise.
# - **Coverage is flat at 99.91%** for every k: once a pair has any positive neighbour, adding more does not change whether it can be predicted, only how it is predicted.

# ## Task 3: users for whom increasing k worsens accuracy
# Per-user test MAE at k = 5 vs k = 40.

def per_user_mae(k):
    actual = test_pairs["rating"].to_numpy(float)
    pred = np.array([predict(int(r.user_id), int(r.item_id), k, SDtr, umtr, IRtr)[0]
                     for r in test_pairs.itertuples()])
    d = test_pairs.assign(err=np.abs(pred - actual)).dropna(subset=["err"])
    return d.groupby("user_id")["err"].mean()

mae5, mae40 = per_user_mae(5), per_user_mae(40)
compare = pd.DataFrame({"mae_k5": mae5, "mae_k40": mae40})
compare["worse_at_k40"] = compare["mae_k40"] > compare["mae_k5"] + 1e-9
compare["change"] = compare["mae_k40"] - compare["mae_k5"]
compare.to_csv(RESULTS / "cs3_per_user_k5_vs_k40.csv")
worse = compare[compare["worse_at_k40"]].sort_values("change", ascending=False)
print(f"Users where k=40 is worse than k=5: {len(worse)} of {len(compare)}")
print(worse.round(3))

# **Interpretation (Task 3)**
# For **8 of the 30 targets** a larger neighbourhood (k = 40) gives a **higher** MAE than k = 5 (e.g. users 510, 564, 2438, 3679, 4320). These tend to be users with distinctive taste: their few closest neighbours agree well, and the extra, weaker neighbours added at large k pull the prediction toward the crowd and away from the user. For the majority, more neighbours still help - but "bigger is better" does not hold for everyone.

# ## Task 4: do more neighbours always provide more rating evidence?
# At k = 40, the mean discounted similarity (DS) of the neighbours actually used, grouped by their rank.

bands = {"rank 1-5": [], "rank 6-20": [], "rank 21-40": []}
reached = []
for r in test_pairs.itertuples():
    u, i = int(r.user_id), int(r.item_id)
    raters = IRtr.get(i, {})
    cand = []
    for v, (s, n) in SDtr[u].items():
        if v not in raters or s is None or (isinstance(s, float) and math.isnan(s)) or s <= 0:
            continue
        cand.append(s * min(n, BEST_BETA) / BEST_BETA)
    cand.sort(reverse=True)
    cand = cand[:40]
    reached.append(len(cand))
    for idx, w in enumerate(cand, 1):
        bands["rank 1-5" if idx <= 5 else "rank 6-20" if idx <= 20 else "rank 21-40"].append(w)

evidence = pd.DataFrame([{"rank_band": b, "mean_DS": np.mean(v), "slots": len(v)} for b, v in bands.items()])
evidence.to_csv(RESULTS / "cs3_evidence_by_rank.csv", index=False)
print(evidence.round(4))
print(f"Predictions that reach a full 40 neighbours: {100 * np.mean(np.array(reached) >= 40):.1f}%"
      f" (mean available {np.mean(reached):.1f})")

# **Interpretation (Task 4)**
# More neighbours do **not** mean more useful evidence. The neighbourhoods do fill up - 97.7% of predictions reach a full 40 neighbours - but each added neighbour is **weaker**: mean DS falls from **0.53 (ranks 1-5)** to **0.45 (ranks 6-20)** to **0.40 (ranks 21-40)**. So enlarging k adds lower-similarity, lower-evidence neighbours, which is why test accuracy stops improving (and slightly reverses) past k = 20 even though coverage and neighbour count keep rising.

# ## Task 5: recommended neighbourhood size

rec = by_k.copy()
rec["val_gain_over_prev"] = -rec["validation_RMSE"].diff()
rec["recommended"] = np.where(rec["k"] == 20, "<-- balance of accuracy and cost", "")
rec.to_csv(RESULTS / "cs3_recommendation.csv", index=False)
print(rec.round(4))
print("Validation-optimal k is 40, but the gain from k=20 to k=40 is only",
      f"{rec.loc[rec.k==20,'validation_RMSE'].iloc[0] - rec.loc[rec.k==40,'validation_RMSE'].iloc[0]:.4f}",
      "RMSE while the neighbourhood (and cost) doubles.")

# **Interpretation (Task 5): recommend k = 20.**
# - **Accuracy:** k = 20 already gives the best test RMSE (0.878) and almost all of the validation gain; k = 40 is validation-optimal (0.855) but only 0.011 RMSE better than k = 20 while using twice as many neighbours.
# - **Evidence (Task 4):** neighbours beyond rank 20 have clearly lower DS (0.40 vs 0.45-0.53), so they add cost and noise more than signal.
# - **Per-user risk (Task 3):** larger k hurts 8 of 30 users, and that share grows with k.
# - **Coverage:** unchanged at every k, so a larger k buys nothing on coverage.
#
# So **k = 20** is the best trade-off: essentially peak accuracy at half the neighbourhood size of the validation-optimal k = 40. If pure validation RMSE is the only criterion, k = 40 is defensible, but the observed trade-offs favour k = 20.

# ## Question Q2.8
# (Same question as Case Study 2, answered here from this notebook's mean-centered similarities.)

# Q2.8: can discounting shrink |negative similarity| while raising its numerical value?
B = 20
S = pd.DataFrame([(t, v, s, n) for t in targets for v, (s, n) in SDtr[t].items()],
                 columns=["target", "neighbor", "mc_cos", "common"])
cand = S[(S["mc_cos"] <= -0.9) & (S["common"] <= 5)]       # strong negative on small overlap
row = cand.iloc[0]
t, v = int(row["target"]), int(row["neighbor"])

g = S[S["target" ] == t].copy()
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
example.to_csv(RESULTS / "q2_8_negative_discount_ranking.csv", index=False)
print(f"Mean-centered similarity of users {t} and {v} on {int(r['common'])} common items:")
print(f"  value:   {r['mc_cos']:.4f}  ->  {r['ds']:.4f}   (increased, i.e. closer to 0)")
print(f"  |value|: {abs(r['mc_cos']):.4f}  ->  {abs(r['ds']):.4f}   (absolute value reduced)")
print(f"  rank by value: {int(r['rank_by_value_before'])} -> {int(r['rank_by_value_after'])}; "
      f"rank by magnitude: {int(r['rank_by_magnitude_before'])} -> {int(r['rank_by_magnitude_after'])}")

#
# Example (users 88 and 6, 2 common items): mean-centered similarity $-1.0000\to-0.1000$ at $\beta=20$. The **size** falls from 1.0 to 0.1, while the **value** rises from $-1.0$ to $-0.1$.
#
# **Effect on neighbour ranking.** The two orderings move opposite ways:
# - Ranked by **numerical value** (most positive first), it moves **up** (rank 5196 -> 4359 of 5225) because it is now less negative.
# - Ranked by **magnitude** $|DS|$ (strength of relationship), it drops sharply from near the top down to about rank 2409 - an under-supported "perfect disagreement" on 2 items is correctly treated as weak evidence.
#
# In this study neighbour selection keeps **positive similarities only**, so the neighbour is excluded regardless; the discount just makes that demotion explicit. A signed scheme ranking by $|DS|$ would push it far down the list.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(len(saved), "files saved in", RESULTS.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)
