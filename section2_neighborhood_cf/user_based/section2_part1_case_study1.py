# Name: Ibrahim El Gaaly        ID: A20000011

# # AIE425 Assignment 1: Section TWO, Neighborhood-Based CF
# ## Part 1 - User-Based CF: When Similarity Becomes Misleading
# ### Case Study 1: Similarity Ranking Reversal (Tasks 1-4)
# Raw cosine, mean-centered cosine and Pearson are computed on the 80% training split (seed 425)
# for the same 30 target users used throughout the assignment.

# AIE425 Assignment 1 - Section TWO, Part 1, Case Study 1: Similarity Ranking Reversal

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425          # same split as Section 1 Part 2 and the rest of Section 2
MIN_COMMON = 2      # a similarity needs at least 2 co-rated items to be defined
K = 10              # neighbourhood size for this case study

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

RESULTS = ROOT / "results" / "section2_part1_cs1"
RESULTS.mkdir(parents=True, exist_ok=True)

# Save everything printed to a text file as well as showing it
_log_file = open(RESULTS / "cs1_console_output.txt", "w", encoding="utf-8")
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
# Identical to Section 1 Part 2, so the target users and training data match.

data = ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)
rng = np.random.default_rng(SEED)

def hold_out(frame, n_out, rng):
    """Pick n_out random rows so every user and item keeps at least one row behind."""
    order = frame.index.to_numpy()[rng.permutation(len(frame))]
    shuffled = frame.loc[order]
    protected = (set(shuffled.drop_duplicates("user_id").index) |
                 set(shuffled.drop_duplicates("item_id").index))
    free = [i for i in order if i not in protected]
    return free[:n_out]

test_rows = hold_out(data, round(0.20 * len(data)), rng)
remaining = data.drop(test_rows)
valid_rows = hold_out(remaining, round(0.20 * len(remaining)), rng)
data["split"] = "train"
data.loc[test_rows, "split"] = "test"
data.loc[valid_rows, "split"] = "validation"

training = data[data["split"] != "test"]      # 80%: used for similarities
fit_part = data[data["split"] == "train"]      # 64%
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
pd.DataFrame({"target_user": targets}).to_csv(RESULTS / "cs1_target_users.csv", index=False)
print(len(targets), "target users:", targets)

# ## Tasks 1 and 2: the three user-user similarity measures
# For two users on their **co-rated items** only (at least 2 shared items):

# A similarity is left **undefined** (not 0) when a centered vector is constant.

# Tasks 1-2: compute all three similarities for every target against every eligible candidate
histories = {u: dict(zip(g["item_id"], g["rating"]))
             for u, g in training.groupby("user_id")}        # training ratings only
user_mean = {u: float(np.mean(list(h.values()))) for u, h in histories.items()}

def similarities(t, v):
    """Raw cosine, mean-centered cosine and Pearson on the co-rated items of users t and v."""
    common = histories[t].keys() & histories[v].keys()
    if len(common) < MIN_COMMON:
        return None
    ra = np.fromiter((histories[t][i] for i in common), float, len(common))
    rb = np.fromiter((histories[v][i] for i in common), float, len(common))
    raw = float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))
    da, db = ra - user_mean[t], rb - user_mean[v]            # overall-mean centring
    denom = math.sqrt((da @ da) * (db @ db))
    mc = float(da @ db / denom) if denom > 0 else np.nan
    pa, pb = ra - ra.mean(), rb - rb.mean()                  # common-item centring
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
sim.to_csv(RESULTS / "cs1_user_similarities.csv", index=False)

MEASURES = ["raw_cos", "mc_cos", "pearson"]
defined = pd.DataFrame({m: {"defined": int(sim[m].notna().sum()),
                            "positive": int((sim[m] > 0).sum()),
                            "negative": int((sim[m] < 0).sum())} for m in MEASURES}).T
print("Candidate pairs with >= 2 co-rated items:", len(sim))
print(defined)

# **Interpretation (Tasks 1-2)**
# - Raw cosine is **always positive** on these data (every value > 0), so it can never reject a neighbour by sign.
# - Mean-centered cosine and Pearson both produce **negative** similarities (tens of thousands each), because centring lets a user sit below another user's baseline. This is what lets them tell opposite raters apart.
# - A smaller number of pairs are **undefined** for the centered measures (a constant centered vector), and those are excluded, never treated as 0.

# ## Task 3: top k = 10 positively similar eligible neighbours per method
# Eligible = at least 2 co-rated items and a **positive** similarity. Ties are broken by similarity
# (rounded to 12 decimals, descending) then by neighbour ID, so the lists are reproducible.

def top_k(group, measure):
    d = group.dropna(subset=[measure])
    d = d[d[measure] > 0].copy()
    d["_rounded"] = d[measure].round(12)
    d = d.sort_values(["_rounded", "neighbor"], ascending=[False, True])
    return d.head(K)["neighbor"].tolist()

top = {m: {} for m in MEASURES}
for t in targets:
    g = sim[sim["target"] == t]
    for m in MEASURES:
        top[m][t] = top_k(g, m)

records = []
for t in targets:
    for m in MEASURES:
        for rank, nb in enumerate(top[m][t], 1):
            s = sim[(sim["target"] == t) & (sim["neighbor"] == nb)].iloc[0]
            records.append({"target": t, "method": m, "rank": rank, "neighbor": nb,
                            "common_items": int(s["common"]), "similarity": s[m]})
top10 = pd.DataFrame(records)
top10.to_csv(RESULTS / "cs1_top10_neighbors.csv", index=False)

# show the three top-10 lists for the first target as an example
example = targets[0]
wide = (top10[top10["target"] == example]
        .pivot(index="rank", columns="method", values="neighbor"))[MEASURES]
print(f"Top-10 neighbours of target {example} by each method:")
print(wide)

# ## Task 4: cases where the nearest neighbours change substantially between methods
# For each target we count how many of the top-10 neighbours two methods share, then rank the
# targets by total divergence to pick the five strongest ranking reversals.

overlap = []
for t in targets:
    r, m, p = set(top["raw_cos"][t]), set(top["mc_cos"][t]), set(top["pearson"][t])
    overlap.append({
        "target": t,
        "shared_raw_mc": len(r & m),
        "shared_mc_pearson": len(m & p),
        "shared_raw_pearson": len(r & p),
        "shared_all_three": len(r & m & p),
        "same_top1_neighbor": len({top[x][t][0] for x in MEASURES if top[x][t]}) <= 1,
        "divergence": (K - len(r & m)) + (K - len(m & p)) + (K - len(r & p))})
overlap = pd.DataFrame(overlap)
overlap.to_csv(RESULTS / "cs1_neighbor_overlap.csv", index=False)

cases = overlap.sort_values(["divergence", "target"], ascending=[False, True]).head(5)
cases.to_csv(RESULTS / "cs1_ranking_reversal_cases.csv", index=False)

print("Average shared neighbours (out of 10): "
      f"raw & mc = {overlap['shared_raw_mc'].mean():.2f}, "
      f"mc & pearson = {overlap['shared_mc_pearson'].mean():.2f}, "
      f"raw & pearson = {overlap['shared_raw_pearson'].mean():.2f}")
print("Targets whose nearest (top-1) neighbour differs across methods:",
      int((~overlap["same_top1_neighbor"]).sum()), "of", len(targets))
print("\nFive strongest ranking-reversal cases:")
print(cases)

# **Interpretation (Task 4)**
# - The three measures disagree sharply. On average two top-10 lists share only **4.2 neighbours (raw vs mean-centered)**, **2.5 (raw vs Pearson)** and **0.4 (mean-centered vs Pearson)** out of 10 - so mean-centered cosine and Pearson almost never pick the same neighbours.
# - For **all 30 targets** the single nearest (top-1) neighbour is **not the same** across the three methods.
# - The five strongest reversals (targets 510, 323, 1014, 5262, 88) share at most 4 of 10 neighbours between any two methods and 0 across all three.
# - The disagreement is widest when overlaps are small, exactly where Section 1 warned that similarities are least reliable. This motivates mean-centring and significance weighting in the next case studies.

# ## Task 5: two worked cases (ratings, centering, similarity, neighbour ranking)
# We show the two test items whose three predictions disagree the most, so the effect of the
# ranking reversal on the prediction is visible.

# Build fast lookups from the similarities already computed, plus the prediction function
simdict = {t: {} for t in targets}
for r in sim.itertuples():
    simdict[r.target][r.neighbor] = (r.raw_cos, r.mc_cos, r.pearson)

item_raters = {}                                   # item -> {user: rating} in the training data
for u, h in histories.items():
    for i, rr in h.items():
        item_raters.setdefault(i, {})[u] = rr

NAMES = {"raw_cos": "raw cosine", "mc_cos": "mean-centered cosine", "pearson": "Pearson"}

def neighbours_used(u, i, mi):
    """Top-K positive neighbours of user u that rated item i, for measure index mi."""
    raters = item_raters.get(i, {})
    cand = []
    for v, sv in simdict[u].items():
        s = sv[mi]
        if v in raters and s is not None and not (isinstance(s, float) and math.isnan(s)) and s > 0:
            cand.append((round(s, 12), v, s, raters[v]))
    cand.sort(key=lambda x: (-x[0], x[1]))
    return cand[:K]

def predict(u, i, mi):
    """Neighbourhood prediction of user u for item i (mi: 0 raw, 1 mean-centered, 2 Pearson)."""
    nb = neighbours_used(u, i, mi)
    if not nb:
        return np.nan
    num = den = 0.0
    for _, v, s, rv in nb:
        num += s * rv if mi == 0 else s * (rv - user_mean[v])
        den += s
    if den == 0:
        return np.nan
    pred = num / den if mi == 0 else user_mean[u] + num / den
    return min(5.0, max(1.0, pred))               # clip to the 1-5 rating range

def show_case(u, i, actual, store):
    print("=" * 70)
    print(f"Target user {u}  |  test item {i}  |  actual rating {actual:.0f}")
    print(f"User {u} overall training mean = {user_mean[u]:.3f}")
    for mi, m in enumerate(MEASURES):
        nb = neighbours_used(u, i, mi)
        print(f"\n  {NAMES[m]}: {len(nb)} neighbours used (top {K} positive that rated item {i})")
        tab = pd.DataFrame([{"neighbor": v, "similarity": round(s, 4), "rating_on_item": rv,
                             "neighbor_mean": round(user_mean[v], 3),
                             "centered": round(rv - user_mean[v], 3)} for _, v, s, rv in nb])
        print(tab)
        for row in tab.itertuples():
            store.append({"case": f"user {u}, item {i}", "method": NAMES[m], "neighbor": row.neighbor,
                          "similarity": row.similarity, "rating_on_item": row.rating_on_item,
                          "neighbor_mean": row.neighbor_mean, "centered": row.centered})
        p = predict(u, i, mi)
        formula = "Σ sim·r / Σ sim" if m == "raw_cos" else "mean_u + Σ sim·(r - mean_v) / Σ sim"
        print(f"  prediction = {formula} = {p:.3f}")

# pick the two test items whose three predictions differ the most
testpairs = test[test["user_id"].isin(targets)][["user_id", "item_id", "rating"]].reset_index(drop=True)
spread = []
for r in testpairs.itertuples():
    ps = [predict(int(r.user_id), int(r.item_id), mi) for mi in range(3)]
    if all(not np.isnan(x) for x in ps):
        spread.append((max(ps) - min(ps), int(r.user_id), int(r.item_id), r.rating))
spread.sort(reverse=True)

worked = []
for _, u, i, a in spread[:2]:
    show_case(u, i, a, worked)
pd.DataFrame(worked).to_csv(RESULTS / "cs1_worked_examples.csv", index=False)

# **Interpretation (Task 5)**
# In both worked cases the three methods draw on **different neighbours**, because the rankings reverse (Task 4). For user 1248, item 3176 all ten neighbours sit at similarity 1.0 yet each method still selects a different set of users; for user 157, item 1240 the neighbours differ in both identity and similarity. Centring then pulls the prediction toward each user's own baseline, so for the same item the three predictions differ by more than a point (user 1248, item 3176: 4.40 with raw cosine, 3.97 with mean-centered cosine and 2.86 with Pearson). The choice of similarity, not just the neighbours' raw ratings, decides the predicted value.

# ## Task 6: predictions for the target users' eligible test items


predictions = testpairs.rename(columns={"user_id": "target", "item_id": "item", "rating": "actual"})
for mi, m in enumerate(MEASURES):
    predictions["pred_" + m] = [predict(int(r.target), int(r.item), mi)
                                for r in predictions.itertuples()]
predictions.to_csv(RESULTS / "cs1_predictions.csv", index=False)
print(f"Eligible test pairs: {len(predictions)}")
print(predictions.head(10).round(3))

# Every target test rating is an eligible pair (E). A pair counts as predicted (P) when at least one positive neighbour rated the item.
#

# ## Task 7: MAE, RMSE and prediction coverage for the three methods

E = len(predictions)
rows = []
for m in MEASURES:
    pred = predictions["pred_" + m].to_numpy()
    actual = predictions["actual"].to_numpy(float)
    mask = ~np.isnan(pred)
    P = int(mask.sum())
    rows.append({"method": NAMES[m],
                 "MAE": np.mean(np.abs(pred[mask] - actual[mask])),
                 "RMSE": math.sqrt(np.mean((pred[mask] - actual[mask]) ** 2)),
                 "predictions_P": P, "eligible_E": E, "coverage_%": 100 * P / E})
accuracy = pd.DataFrame(rows)
accuracy.to_csv(RESULTS / "cs1_accuracy.csv", index=False)
print(accuracy.round(4))

# **Interpretation (Task 7)**
# On the 1,091 eligible target test pairs:
#
# | Method | MAE | RMSE | Coverage |
# |---|---|---|---|
# | Raw cosine | 0.766 | 0.973 | 100.00% |
# | Mean-centered cosine | 0.742 | 0.930 | 99.91% |
# | Pearson | 0.748 | 0.937 | 99.91% |
#
# - **Mean-centered cosine is the most accurate** (lowest MAE and RMSE), with Pearson close behind.
# - **Raw cosine is the least accurate** even though it is the only method with 100% coverage - it predicts every pair but, by ignoring each user's rating level, makes larger errors.
# - The two centered methods leave one pair unpredicted (a target item whose only neighbours had undefined centered similarity), so their coverage is 99.91%.
# - Accuracy and coverage pull in opposite directions here, which is exactly why significance weighting and neighbourhood size are studied in the next case studies.

_log_file.flush()
saved = sorted(f.name for f in RESULTS.iterdir())
print(len(saved), "files saved in", RESULTS.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

import shutil
zip_path = shutil.make_archive(str(RESULTS), "zip", RESULTS)
print("\nAll results also zipped to:", zip_path)

# ## Questions Q2.1 - Q2.3

# Q2.1: raw cosine near +1 while Pearson is strongly negative
q21 = sim.dropna(subset=["pearson"])
q21 = q21[q21["pearson"] <= -0.99].sort_values("raw_cos", ascending=False)
print(f"Pairs with Pearson <= -0.99: {len(q21)}; highest raw cosine among them: {q21['raw_cos'].max():.4f}")

r = q21.iloc[0]
t, v = int(r.target), int(r.neighbor)
common = sorted(histories[t].keys() & histories[v].keys())
example = pd.DataFrame({"item": common,
                        f"rating_user_{t}": [histories[t][i] for i in common],
                        f"rating_user_{v}": [histories[v][i] for i in common]})
example[f"centered_{t}"] = example[f"rating_user_{t}"] - example[f"rating_user_{t}"].mean()
example[f"centered_{v}"] = example[f"rating_user_{v}"] - example[f"rating_user_{v}"].mean()
example.to_csv(RESULTS / "q2_1_raw_pos_pearson_neg.csv", index=False)
print(f"Example users {t} and {v}: raw cosine = {r.raw_cos:.4f}, Pearson = {r.pearson:.4f}")
print(example)

# ### Q2.1 Can raw cosine be close to +1 while Pearson is strongly negative?
# **Yes** - 2,763 target-candidate pairs have Pearson $\le -0.99$, and the highest raw cosine among them is **0.984**.
#
# Example (users 3737 and 1971, 5 co-rated items): ratings (5,4,4,4,4) and (4,5,5,5,5), raw cosine **0.9842**, Pearson **-1.0000**.
#
# **Mathematical reason.** Raw cosine uses the ratings as they are. All of them are 4s and 5s - large positive numbers pointing in almost the same direction - so the angle between the vectors is tiny and the cosine is near 1. Pearson first subtracts each user's **common-item mean** (4.2 and 4.8). After centring the two vectors become $(0.8, -0.2, -0.2, -0.2, -0.2)$ and $(-0.8, 0.2, 0.2, 0.2, 0.2)$ - exact negatives of each other - so the correlation is $-1$. Raw cosine measures the rating **level**; Pearson measures agreement about which items are above or below each user's own average, and here they are exactly opposite.

# Q2.2: does mean-centering always help? Compare raw vs mean-centered errors
p = predictions.dropna(subset=["pred_raw_cos", "pred_mc_cos"]).copy()
p["raw_err"] = (p["pred_raw_cos"] - p["actual"]).abs()
p["mc_err"] = (p["pred_mc_cos"] - p["actual"]).abs()
raw_better = p["raw_err"] < p["mc_err"] - 1e-9
print(f"Raw cosine is closer than mean-centered on {int(raw_better.sum())} of {len(p)} pairs "
      f"({100 * raw_better.mean():.1f}%)")

per_user = p.groupby("target").agg(raw_mae=("raw_err", "mean"), mc_mae=("mc_err", "mean"),
                                   pairs=("raw_err", "size"))
per_user["raw_better"] = per_user["raw_mae"] < per_user["mc_mae"]
per_user.to_csv(RESULTS / "q2_2_mean_centering_not_always.csv")
print(f"Users where raw MAE < mean-centered MAE: {int(per_user['raw_better'].sum())} of {len(per_user)}")
print("\nUsers with the largest raw-cosine advantage:")
print(per_user.sort_values("mc_mae", ascending=False)
        .assign(gap=per_user["mc_mae"] - per_user["raw_mae"])
        .sort_values("gap", ascending=False).head(3).round(3))

ex = p[raw_better & (p["raw_err"] <= 0.3) & (p["mc_err"] >= 1.0)].head(1)
if len(ex) > 0:
    e = ex.iloc[0]
    u_id = int(float(e["target"]))
    i_id = int(float(e["item"]))
    print(f"\nExample: user {u_id} item {i_id} actual {e['actual']:.0f} -> "
          f"raw {e['pred_raw_cos']:.2f} (err {e['raw_err']:.2f}), mean-centered {e['pred_mc_cos']:.2f} "
          f"(err {e['mc_err']:.2f})")

# ### Q2.2 Does mean-centering always improve prediction accuracy?
# **No.** Although mean-centered cosine wins overall (Task 7), raw cosine is closer on **48.4% of the test pairs**, and for **13 of the 30 target users** raw cosine has the lower MAE. The clearest case is user 4700 (raw MAE 0.82 vs mean-centered 1.08).
#
# Example: user 1014, item 1196, actual 4 - raw cosine predicts 4.30 (error 0.30) but mean-centered predicts 2.91 (error 1.09).
#
# **Possible reasons.** Mean-centring subtracts each neighbour's own mean and adds the target's mean. When a high-rating user genuinely likes an item that their neighbours also rated highly, the neighbours' *deviations* above their own means are small, so centring drags the prediction down toward the user's average and underestimates a true 5. Centring also relies on per-user means estimated from few co-rated items, which adds noise. It helps when rating-level bias is the main problem and hurts when the raw agreement was already correct.

# Q2.3: similarity measure changes the neighbour ranking but barely the prediction
cases = []
for row in predictions.itertuples():
    u, i = int(row.target), int(row.item)
    n_mc = [w for _, w, _, _ in neighbours_used(u, i, 1)]
    n_pe = [w for _, w, _, _ in neighbours_used(u, i, 2)]
    if len(n_mc) >= 3 and len(n_pe) >= 3 and set(n_mc) != set(n_pe):
        p_mc, p_pe = predict(u, i, 1), predict(u, i, 2)
        if not (np.isnan(p_mc) or np.isnan(p_pe)) and abs(p_mc - p_pe) < 0.01:
            cases.append({"target": u, "item": i, "shared_neighbors": len(set(n_mc) & set(n_pe)),
                          "pred_mean_centered": round(p_mc, 4), "pred_pearson": round(p_pe, 4),
                          "abs_diff": round(abs(p_mc - p_pe), 4)})
cases = pd.DataFrame(cases)
cases.to_csv(RESULTS / "q2_3_ranking_change_same_prediction.csv", index=False)
print(f"{len(cases)} test pairs where mean-centered and Pearson pick different neighbours "
      f"but predict within 0.01")
print(cases.head(5))

# ### Q2.3 Can changing the similarity measure alter the neighbour ranking without changing the prediction?
# **Yes.** Several test pairs have mean-centered and Pearson top-10 lists that differ in identity yet predict almost the same value. Example: user 157, item 318 - the two lists share only 7 of 10 neighbours, but the predictions are 4.4124 and 4.4066 (difference 0.006).
#
# **When this happens.** The prediction is a **similarity-weighted average** of neighbour deviations, not a single pick. If the neighbours that get swapped in and out carry similar weights and similar centered ratings (here many neighbours cluster near the same high similarity and agree on the item), the weighted average barely moves even though the ordering and membership change. In other words, the ranking is sensitive to small similarity differences, but the prediction is robust to them whenever the exchanged neighbours contribute near-equal, same-direction evidence.
