# AIE425 Assignment 1 - Section ONE, Part 2: Co-Rating Evidence and Similarity Reliability
# Name: Ahmed Wael Tayea        ID: B2000006
#
# Objective: investigate whether the number of common ratings is sufficient evidence
# for trusting similarity scores (Tasks 1-7 and Q1.4-Q1.6).
#
# How to run (from anywhere):
#     python section1_part2.py
# Run section1_part1.py FIRST: the Section ONE summary at the end reads Part 1's saved
# CSVs from ./results/section1_part1/. Part 2 reads the dataset from ../dataset/ and
# writes to ./results/section1_part2/.
# Similarities use ONLY the 80% training portion of the data (split with seed 425).

import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#2a78d6"

# ---------------------------------------------------------------------------
# Relative paths resolved from THIS file (see section1_part1.py for the layout).
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "dataset"   # repository dataset/ folder (relative path)
DATA_PATH = DATA_DIR / "ratings.csv"
RESULTS_DIR2 = BASE_DIR / "results" / "section1_part2"
PART1_DIR = BASE_DIR / "results" / "section1_part1"
RESULTS_DIR2.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

# Save everything that is printed to a text file, as well as showing it on screen
_log_file = open(RESULTS_DIR2 / "part2_console_output.txt", "w", encoding="utf-8")


class _Tee:
    def write(self, text):
        sys.__stdout__.write(text)
        _log_file.write(text)
        return len(text)

    def flush(self):
        sys.__stdout__.flush()
        _log_file.flush()


sys.stdout = _Tee()


def display(obj):
    """Stand-in for the notebook's display(): print tables to console + log."""
    print(obj)


ratings = pd.read_csv(DATA_PATH).rename(
    columns={"userId": "user_id", "movieId": "item_id"})
assert not ratings.duplicated(["user_id", "item_id"]).any()
assert ratings["rating"].isin([1, 2, 3, 4, 5]).all()
print(len(ratings), "ratings loaded")


# ===========================================================================
# Preparation 1: fixed train / validation / test split (seed 425)
# ===========================================================================
SEED = 425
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


test_rows = hold_out(data, round(0.20 * len(data)), rng)             # 20% of all ratings
remaining = data.drop(test_rows)
valid_rows = hold_out(remaining, round(0.20 * len(remaining)), rng)  # 20% of the rest

data["split"] = "train"
data.loc[test_rows, "split"] = "test"
data.loc[valid_rows, "split"] = "validation"

training = data[data["split"] != "test"]      # full 80% (train + validation)
fit_part = data[data["split"] == "train"]     # 64%
test = data[data["split"] == "test"]

# Every held-out user and item must still appear in the data used to learn
for held, learn in [(test, training), (test, fit_part),
                    (data[data["split"] == "validation"], fit_part)]:
    assert set(held["user_id"]) <= set(learn["user_id"])
    assert set(held["item_id"]) <= set(learn["item_id"])

data[["user_id", "item_id", "split"]].to_csv(
    RESULTS_DIR2 / "ratings_split_seed425.csv", index=False)
split_summary = data["split"].value_counts().reindex(["train", "validation", "test"])
display(pd.DataFrame({"ratings": split_summary,
                      "percent": split_summary / len(data) * 100}).round(2))


# ===========================================================================
# Preparation 2: 30 target users (10 low, 10 medium, 10 high activity)
# ===========================================================================
users = pd.DataFrame({
    "fit_ratings": fit_part.groupby("user_id").size(),
    "train_ratings": training.groupby("user_id").size(),
    "test_ratings": test.groupby("user_id").size()}).fillna(0).astype(int)

eligible_users = users[(users["fit_ratings"] >= 20) & (users["test_ratings"] >= 10)].copy()
eligible_users["activity"] = pd.qcut(eligible_users["train_ratings"].rank(method="first"), 3,
                                     labels=["low", "medium", "high"])

target_rng = np.random.default_rng(SEED)
chosen = []
for level in ["low", "medium", "high"]:
    pool = eligible_users.index[eligible_users["activity"] == level].to_numpy()
    chosen.extend(sorted(target_rng.choice(pool, size=10, replace=False)))
targets = eligible_users.loc[chosen].rename_axis("user_id").reset_index()
targets.to_csv(RESULTS_DIR2 / "target_users.csv", index=False)

print("Eligible users:", len(eligible_users), "of", len(users))
display(eligible_users.groupby("activity", observed=True)["train_ratings"]
        .agg(["count", "min", "max"]))
display(targets)

# --- Interpretation: split procedure and target users ---------------------
# - Records are sorted by user and item, then put in random order with seed 425. One
#   rating of every user and of every item is reserved, and the first 20% of all
#   ratings from the remaining ones become the TEST set (200,042). The same step on
#   the other 80% gives the VALIDATION set (160,033), leaving 640,134 for training.
#   Because reserved ratings are never held out, every test user and item is still
#   represented in training.
# - Part 2 uses only the 80% TRAINING portion (train + validation). The test set is
#   not used here.
# - Eligible users have at least 20 ratings in the 64% training part and at least 10
#   test ratings: 4,254 of 6,040.
# - They are divided into three equal-sized activity groups by training ratings: low
#   (21-83), medium (83-175) and high (175-1,899); ties at a boundary are split by
#   user ID order. 10 users are drawn at random from each group with seed 425. "Low"
#   means low among eligible users.


# ===========================================================================
# Task 1: co-rated items between each target user and every candidate neighbour
# ===========================================================================
histories = {u: dict(zip(g["item_id"], g["rating"]))
             for u, g in training.groupby("user_id")}      # training data only

rows = []
for t in targets["user_id"]:
    for v in histories:
        if v != t:
            rows.append((t, v, len(histories[t].keys() & histories[v].keys())))
overlap = pd.DataFrame(rows, columns=["target", "neighbor", "common"])
overlap = overlap.merge(targets[["user_id", "activity"]].rename(columns={"user_id": "target"}))

# Eligible candidate neighbour: another user with at least one co-rated item
pairs = overlap[overlap["common"] >= 1].copy()

per_target = overlap.groupby("target").agg(
    candidates=("common", lambda c: int((c >= 1).sum())),
    no_overlap=("common", lambda c: int((c == 0).sum())))
stats = pairs.groupby("target")["common"].agg(["median", "mean", "max"])
few = pairs.assign(few=pairs["common"] <= 5).groupby("target")["few"].mean() * 100
per_target = (targets.set_index("user_id")[["activity", "train_ratings"]]
              .join(per_target).join(stats).assign(pct_candidates_1_to_5=few))

overlap.to_csv(RESULTS_DIR2 / "task1_corated_counts.csv", index=False)
per_target.to_csv(RESULTS_DIR2 / "task1_summary_per_target.csv")
display(per_target.round(2))

by_activity = pairs.groupby("activity", observed=True)["common"].agg(["count", "median", "mean", "max"])
by_activity["pct_1_to_5"] = (pairs.assign(few=pairs["common"] <= 5)
                             .groupby("activity", observed=True)["few"].mean() * 100)
by_activity.to_csv(RESULTS_DIR2 / "task1_summary_by_activity.csv")
display(by_activity.round(2))
print("Target-candidate pairs:", len(overlap), "| with at least 1 co-rated item:", len(pairs))
print(f"All eligible pairs: median common = {pairs['common'].median():.0f}, "
      f"1 to 5 common = {(pairs['common'] <= 5).mean() * 100:.2f}%")
print(f"Share of pairs with at least 1 co-rated item: {len(pairs) / len(overlap) * 100:.2f}%")

# --- Interpretation (Task 1) ----------------------------------------------
# An eligible candidate neighbour is any other user with at least one item co-rated
# with the target.
# - 176,361 of 181,170 target-candidate pairs (97.35%) are eligible, but their median
#   overlap is only 11 items, and 28.83% share just 1 to 5.
# - Overlap grows with activity: the median is 6, 12 and 18 items for low, medium and
#   high activity targets, and the share of pairs with 1 to 5 items falls from 49.38%
#   to 25.24% and 13.00%.
# - Low-activity targets have 176 to 698 users with no common item, against 1 to 100
#   for high-activity targets.
# - Many similarity values therefore rest on very little evidence, especially for
#   low-activity users.


# ===========================================================================
# Task 2: small overlap but high raw cosine similarity
# ===========================================================================
def compare(a, b):
    """Raw cosine and mean absolute rating difference, using co-rated items only."""
    common = histories[a].keys() & histories[b].keys()
    dot = sum(histories[a][i] * histories[b][i] for i in common)
    norm_a = sum(histories[a][i] ** 2 for i in common)
    norm_b = sum(histories[b][i] ** 2 for i in common)
    gap = sum(abs(histories[a][i] - histories[b][i]) for i in common) / len(common)
    return dot / math.sqrt(norm_a * norm_b), gap


values = [compare(a, b) for a, b in zip(pairs["target"], pairs["neighbor"])]
pairs["raw_cosine"] = [v[0] for v in values]
pairs["mean_abs_diff"] = [v[1] for v in values]
pairs.to_csv(RESULTS_DIR2 / "pair_similarities.csv", index=False)

SMALL_MIN, SMALL_MAX = 2, 5      # 1 common item is excluded: its cosine is always 1
HIGH_COSINE = 0.99
qualify = pairs[pairs["common"].between(SMALL_MIN, SMALL_MAX) &
                (pairs["raw_cosine"] >= HIGH_COSINE)]

# Strongest counterexamples: largest rating gap, one pair per target user
small5 = (qualify.sort_values(["mean_abs_diff", "common", "target", "neighbor"],
                              ascending=[False, True, True, True])
          .drop_duplicates("target").head(5).reset_index(drop=True))


def shared_ratings(a, b):
    common = sorted(histories[a].keys() & histories[b].keys())
    return "; ".join(f"item {i}: {histories[a][i]} vs {histories[b][i]}" for i in common)


small5["ratings_target_vs_neighbor"] = [shared_ratings(a, b)
    for a, b in zip(small5["target"], small5["neighbor"])]
small5.to_csv(RESULTS_DIR2 / "task2_small_overlap_pairs.csv", index=False)
display(small5.round(4))

one = pairs[pairs["common"] == 1]
small_all = pairs[pairs["common"].between(SMALL_MIN, SMALL_MAX)]
print(f"Pairs with 1 common item: {len(one)}, all with cosine 1: {np.isclose(one['raw_cosine'], 1).all()}")
print(f"Pairs with {SMALL_MIN}-{SMALL_MAX} common items: {len(small_all)}, "
      f"cosine >= {HIGH_COSINE}: {len(qualify)} ({len(qualify) / len(small_all) * 100:.2f}%)")
top_gap = qualify[qualify["mean_abs_diff"] == qualify["mean_abs_diff"].max()]
print(f"Pairs tied at the largest gap of {qualify['mean_abs_diff'].max():.0f}: "
      f"{len(top_gap)}, from {top_gap['target'].nunique()} target users")

# --- Interpretation (Task 2) ----------------------------------------------
# Definitions: small overlap = 2 to 5 co-rated items; high similarity = raw cosine of
# at least 0.99, using co-rated items only. Pairs with one common item are left out
# because their cosine is always 1 (all 9,084 such pairs).
# - Of 41,756 pairs with 2 to 5 common items, 11,441 (27.40%) reach 0.99.
# - Selection rule: largest mean absolute rating difference, one pair per target. 15
#   pairs from 11 targets tie at the maximum difference of 4, so the five with the
#   lowest target IDs are shown.
# - All five have cosine 1.0 although every shared rating is 5 against 1, for example
#   user 510 and 5214 on Star Wars Episodes IV (260) and VI (1210).
# - Reason: (5, 5) and (1, 1) point in the same direction:
#   (5*1 + 5*1)/(sqrt(50) sqrt(2)) = 10/10 = 1. Raw cosine measures the angle, not the
#   rating level.
# - These are deliberately chosen extreme counterexamples, not typical pairs.


# ===========================================================================
# Task 3: pairs with much larger overlap (same five target users as Task 2)
# ===========================================================================
large5 = (pairs[pairs["target"].isin(small5["target"])]
          .sort_values(["common", "neighbor"], ascending=[False, True])
          .drop_duplicates("target")
          .set_index("target").loc[small5["target"]].reset_index())
large5.to_csv(RESULTS_DIR2 / "task3_large_overlap_pairs.csv", index=False)
display(large5.round(4))

cols = ["target", "neighbor", "common", "raw_cosine", "mean_abs_diff"]
side = small5[cols].merge(large5[cols], on="target", suffixes=("_small", "_large"))
side.to_csv(RESULTS_DIR2 / "task3_side_by_side.csv", index=False)
display(side.round(4))

# The same comparison over all target-candidate pairs, grouped by overlap size
pairs["overlap_group"] = pd.cut(pairs["common"], [0, 1, 5, 20, 50, np.inf],
                                labels=["1", "2-5", "6-20", "21-50", "51+"])
grouped = pairs.groupby("overlap_group", observed=True)
by_overlap = grouped["raw_cosine"].agg(["count", "mean", "median", "min", "max", "std"])
by_overlap["pct_cosine_0_99_up"] = grouped["raw_cosine"].apply(lambda s: (s >= HIGH_COSINE).mean() * 100)
by_overlap["mean_rating_gap"] = grouped["mean_abs_diff"].mean()
by_overlap.to_csv(RESULTS_DIR2 / "task3_cosine_by_overlap.csv")
display(by_overlap.round(4))

# --- Interpretation (Task 3) ----------------------------------------------
# For the same five target users, the neighbour with the most co-rated items was
# selected (30 to 133 items).
# - Their cosine is LOWER (0.944 to 0.969) than the 1.0 of the small-overlap pairs,
#   but their ratings agree FAR BETTER (mean difference 0.81 to 1.20 instead of 4).
#   Ranking by raw cosine alone would place the opposite neighbour first.
# - User 4169 is the largest-overlap neighbour for two targets (564 and 928).
# - Over all eligible pairs, mean cosine hardly changes with overlap (0.957, 0.952,
#   0.951, 0.951 for 2-5, 6-20, 21-50 and 51+ items). Its spread shrinks (standard
#   deviation 0.050 to 0.022) and the share at 0.99 or above falls from 27.40% to 0.04%.
# - Even pairs with more than 50 common items differ by 0.94 points on average. Raw
#   cosine is high at every level because all ratings are positive.
# - Conclusion: more co-rated items make the value more stable, but neither a high
#   cosine nor the overlap count alone shows that two users agree.


# ===========================================================================
# Task 4: Jaccard similarity of the selected user pairs (sets of rated items)
# ===========================================================================
items_of = {u: set(h) for u, h in histories.items()}


def jaccard(a, b):
    """Items rated by both users divided by items rated by at least one of them."""
    return len(items_of[a] & items_of[b]) / len(items_of[a] | items_of[b])


pairs["jaccard"] = [jaccard(a, b) for a, b in zip(pairs["target"], pairs["neighbor"])]

selected = pd.concat([small5.assign(type="small overlap"), large5.assign(type="large overlap")])
task4 = pd.DataFrame([{
    "type": kind, "target": a, "neighbor": b,
    "target_items": len(items_of[a]), "neighbor_items": len(items_of[b]),
    "common": len(items_of[a] & items_of[b]), "union": len(items_of[a] | items_of[b]),
    "jaccard": jaccard(a, b),
    "max_possible_jaccard": (min(len(items_of[a]), len(items_of[b])) /
                             max(len(items_of[a]), len(items_of[b]))),
    "raw_cosine": compare(a, b)[0]}
    for kind, a, b in zip(selected["type"], selected["target"], selected["neighbor"])])
task4.to_csv(RESULTS_DIR2 / "task4_jaccard_selected_pairs.csv", index=False)
display(task4.round(4))
print(f"All eligible pairs: median Jaccard = {pairs['jaccard'].median():.4f}, "
      f"maximum = {pairs['jaccard'].max():.4f}")

# --- Interpretation (Task 4) ----------------------------------------------
# J(A,B) = |I_A & I_B| / |I_A | I_B|, using the items each user rated in training.
# - All ten selected pairs have a LOW Jaccard (0.0099 to 0.1235) although all have a
#   HIGH cosine (0.944 to 1.0). Cosine looks only at the common items; Jaccard
#   compares them with everything either user rated.
# - More common items do not guarantee a higher Jaccard: users 564 and 4169 share 30
#   items but score 0.0157, below the 2-item pair 564 and 1102 (0.0351).
# - Jaccard cannot exceed the smaller history divided by the larger one. For 564 and
#   4169 that limit is only 0.0205, because one user rated 39 items and the other 1,899.
# - Across all eligible pairs the median Jaccard is 0.0490 and the maximum 0.2941.


# ===========================================================================
# Task 5: raw cosine against the number of co-rated items
# ===========================================================================
LOW_MAX, HIGH_MIN = 5, 30      # low overlap: 1-5 items, high overlap: 30 or more
groups = [
    ("Intermediate (6-29)", pairs["common"].between(LOW_MAX + 1, HIGH_MIN - 1), "#b8b8b8", "o"),
    (f"Low overlap (1-{LOW_MAX})", pairs["common"] <= LOW_MAX, "#eb6834", "o"),
    (f"High overlap ({HIGH_MIN}+)", pairs["common"] >= HIGH_MIN, "#2a78d6", "o")]

fig, ax = plt.subplots(figsize=(10, 6))
for label, mask, colour, marker in groups:
    ax.scatter(pairs.loc[mask, "common"], pairs.loc[mask, "raw_cosine"], s=7, alpha=0.25,
               color=colour, marker=marker, edgecolors="none", rasterized=True,
               label=f"{label}: {mask.sum():,} pairs")
ax.scatter(small5["common"], small5["raw_cosine"], s=90, marker="X", color="black",
           label="Task 2 pairs (all five at 2 items, 1.0)", zorder=5, clip_on=False)
ax.scatter(large5["common"], large5["raw_cosine"], s=70, marker="D", facecolors="none",
           edgecolors="black", linewidths=1.5, label="Task 3 pairs", zorder=5)
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 30, 50, 100, 200],
              ["1", "2", "5", "10", "20", "30", "50", "100", "200"])
ax.set_title("Raw Cosine Similarity vs Number of Co-rated Items (30 target users)")
ax.set_xlabel("Number of co-rated items (log scale)")
ax.set_ylabel("Raw cosine similarity (co-rated items)")
legend = ax.legend(frameon=False, loc="lower right")
for handle in legend.legend_handles[:3]:
    handle.set_alpha(1)
    handle.set_sizes([30])
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_DIR2 / "task5_cosine_vs_overlap.png", dpi=200)
plt.close(fig)

rows = []
for label, mask, _, _ in groups:
    s = pairs.loc[mask, "raw_cosine"]
    rows.append({"group": label, "pairs": len(s), "min": s.min(), "mean": s.mean(),
                 "max": s.max(), "std": s.std(),
                 "pct_below_0_90": (s < 0.90).mean() * 100})
task5 = pd.DataFrame(rows).iloc[[1, 0, 2]]
task5.to_csv(RESULTS_DIR2 / "task5_overlap_groups.csv", index=False)
display(task5.round(4))

# --- Interpretation (Task 5) ----------------------------------------------
# Low overlap = 1 to 5 co-rated items, high overlap = 30 or more; the rest intermediate.
# - The points form a FUNNEL: cosine varies widely when few items are shared and
#   becomes concentrated as overlap grows (standard deviation 0.049 for low and 0.023
#   for high overlap; minimum 0.428 against 0.679).
# - Low-overlap pairs reach the extremes: many sit at exactly 1.0, and 9.22% fall
#   below 0.90, against 3.36% of high-overlap pairs.
# - More co-rated items do NOT raise cosine: the mean is 0.965 for low and 0.951 for
#   high overlap, and no high-overlap pair reaches 1.0 (maximum 0.9948).
# - A high cosine from a few items is therefore much weaker evidence. The plot covers
#   pairs of the 30 target users only.


# ===========================================================================
# Task 6: do high cosine and high Jaccard occur together?
# ===========================================================================
HIGH_JACCARD = pairs["jaccard"].quantile(0.90)     # top 10% of Jaccard values


def pearson(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    return (dx * dy).sum() / math.sqrt((dx ** 2).sum() * (dy ** 2).sum())


rows = []
for label, p in [("all eligible pairs", pairs),
                 ("pairs with 20+ common items", pairs[pairs["common"] >= 20])]:
    hc = p["raw_cosine"] >= HIGH_COSINE
    hj = p["jaccard"] >= HIGH_JACCARD
    rows.append({"group": label, "pairs": len(p), "high_cosine": int(hc.sum()),
                 "high_jaccard": int(hj.sum()), "both": int((hc & hj).sum()),
                 "pct_of_high_cosine_with_high_jaccard": (hc & hj).sum() / hc.sum() * 100,
                 "pct_of_high_jaccard_with_high_cosine": (hc & hj).sum() / hj.sum() * 100,
                 "pct_of_all_with_high_jaccard": hj.mean() * 100,
                 "pearson_cosine_jaccard": pearson(p["raw_cosine"], p["jaccard"])})
task6 = pd.DataFrame(rows)
task6.to_csv(RESULTS_DIR2 / "task6_cosine_vs_jaccard.csv", index=False)
print(f"High cosine: >= {HIGH_COSINE} | High Jaccard: >= {HIGH_JACCARD:.4f}")
display(task6.set_index("group").T.round(4))

cols = ["target", "neighbor", "common", "raw_cosine", "jaccard", "mean_abs_diff"]
high_cos = pairs[(pairs["raw_cosine"] >= HIGH_COSINE) & (pairs["common"] >= 2)]
high_jac = pairs[pairs["jaccard"] >= HIGH_JACCARD]
examples = pd.concat([
    high_cos.sort_values(["jaccard", "target", "neighbor"]).head(1)
        .assign(case="high cosine, lowest Jaccard"),
    high_jac.sort_values(["raw_cosine", "target", "neighbor"]).head(1)
        .assign(case="high Jaccard, lowest cosine"),
    pairs.sort_values(["jaccard", "target", "neighbor"], ascending=[False, True, True]).head(1)
        .assign(case="highest Jaccard of all")])[["case"] + cols]
examples.to_csv(RESULTS_DIR2 / "task6_counterexamples.csv", index=False)
display(examples.round(4))

# --- Interpretation (Task 6) ----------------------------------------------
# High cosine = at least 0.99; high Jaccard = top 10% of pairs (at least 0.1146).
# - NO, they do not necessarily occur together. Of 23,817 high-cosine pairs only 66
#   (0.28%) also have a high Jaccard, far below the 10% share among all pairs. The
#   correlation between the two measures is close to zero (-0.089).
# - Much of this comes from tiny overlaps. Among pairs with at least 20 common items,
#   17.30% of high-cosine pairs have a high Jaccard, still below the 30.53% share in
#   that group, and the correlation is only 0.090.
# - High cosine, low Jaccard: users 2051 and 3754 share 2 items, rated identically
#   (cosine 1.0, Jaccard 0.0045).
# - High Jaccard, lower cosine: users 2258 and 2744 share 51 items (Jaccard 0.141) but
#   have cosine 0.751 and differ by 2.41 points on average.
# - Cosine measures how the ratings on shared items point; Jaccard measures how much
#   of the histories is shared.


# ===========================================================================
# Task 7: high agreement on common items, low overlap relative to full histories
# ===========================================================================
MIN_AGREE_COMMON = 10    # enough shared items for agreement to mean something
MAX_GAP = 0.25           # high agreement: mean absolute difference of at most 0.25
LOW_JACCARD = 0.05       # low relative overlap: at most 5% of the combined items shared
MAX_SHARE = 0.20         # ...and at most 20% of EACH user's own history

agree = pairs[(pairs["common"] >= MIN_AGREE_COMMON) & (pairs["mean_abs_diff"] <= MAX_GAP)]
size_t = agree["target"].map(lambda u: len(items_of[u]))
size_n = agree["neighbor"].map(lambda u: len(items_of[u]))
found = agree[(agree["jaccard"] <= LOW_JACCARD) &
              (agree["common"] / size_t <= MAX_SHARE) &
              (agree["common"] / size_n <= MAX_SHARE)].copy()

task7 = (found.sort_values(["mean_abs_diff", "common", "jaccard", "target", "neighbor"],
                           ascending=[True, False, True, True, True])
         .drop_duplicates("target").head(5).reset_index(drop=True))
task7["target_items"] = [len(items_of[u]) for u in task7["target"]]
task7["neighbor_items"] = [len(items_of[u]) for u in task7["neighbor"]]
task7["pct_of_target_history"] = task7["common"] / task7["target_items"] * 100
task7["pct_of_neighbor_history"] = task7["common"] / task7["neighbor_items"] * 100
task7["identical_ratings"] = [
    sum(histories[a][i] == histories[b][i] for i in items_of[a] & items_of[b])
    for a, b in zip(task7["target"], task7["neighbor"])]
task7 = task7[["target", "neighbor", "common", "identical_ratings", "mean_abs_diff",
               "raw_cosine", "jaccard", "target_items", "neighbor_items",
               "pct_of_target_history", "pct_of_neighbor_history"]]
task7.to_csv(RESULTS_DIR2 / "task7_agree_low_overlap.csv", index=False)
print(f"Pairs with {MIN_AGREE_COMMON}+ common items and gap <= {MAX_GAP}: {len(agree)}")
print(f"Of these, with low relative overlap: {len(found)} pairs from "
      f"{found['target'].nunique()} target users")
display(task7.round(4))

# --- Interpretation (Task 7) ----------------------------------------------
# Criteria: at least 10 common items, mean absolute difference at most 0.25 (high
# agreement), Jaccard at most 0.05 and common items at most 20% of each user's history
# (low relative overlap). The five cases have the smallest differences, one per target.
# - 133 pairs have 10 or more common items and a difference of at most 0.25; 13 of them
#   (from 10 target users) also have low relative overlap.
#     Users      Common  Identical  Jaccard  Share of each history
#     2051, 5464   13       12       0.045    6.5% and 12.7%
#     2258, 1288   10        9       0.026    3.4% and 10.0%
#     4440, 5874   10        9       0.034    17.5% and 4.1%
#     323,  5182   14       12       0.043    14.1% and 5.8%
#     1586, 5768   11        9       0.030    3.4% and 19.0%
# - These users agree on what they share, but that is a small part of what each has
#   rated. The agreement does not show that they agree, or would agree, on the rest.
# - These are deliberately selected cases. Agreement on common items alone should be
#   reported together with the overlap count and Jaccard.


# ===========================================================================
# Q1.4: cosine 1.0 together with a very low Jaccard
# ===========================================================================
def cosine_of(x, y):
    """Raw cosine of two equal-length rating lists."""
    return (sum(a * b for a, b in zip(x, y)) /
            math.sqrt(sum(a * a for a in x) * sum(b * b for b in y)))


# Constructed example (not data): 2 shared items, 1,000 rated items each
shared_n, history_n = 2, 1000
example_cos = cosine_of([4, 5], [4, 5])
example_jac = shared_n / (history_n + history_n - shared_n)
print(f"Constructed: cosine = {example_cos:.4f}, Jaccard = {example_jac:.6f}")

# Real pairs from the dataset
perfect = pairs[np.isclose(pairs["raw_cosine"], 1, rtol=0, atol=1e-12) & (pairs["common"] >= 2)]
low = perfect[perfect["jaccard"] < 0.01]
q14 = low[low["mean_abs_diff"] == 0].sort_values(["jaccard", "target", "neighbor"]).head(1)
q14 = q14[["target", "neighbor", "common", "raw_cosine", "jaccard"]].assign(
    target_items=lambda d: [len(items_of[u]) for u in d["target"]],
    neighbor_items=lambda d: [len(items_of[u]) for u in d["neighbor"]])
q14.to_csv(RESULTS_DIR2 / "q1_4_cosine1_low_jaccard.csv", index=False)
print(f"Pairs with 2+ common items and cosine 1: {len(perfect)}, of which Jaccard < 0.01: {len(low)}")
display(q14.round(4))

# --- Q1.4 Can cosine be 1.0 while Jaccard is very low? ---------------------
# YES. By the Cauchy-Schwarz inequality, positive rating vectors have cosine = 1 iff
# b_i = c*a_i (c>0) on all common items. This condition concerns only the common items.
# Jaccard depends on the full histories: J = k / (|I_A| + |I_B| - k), where k is the
# number of common items. For fixed k, J -> 0 as the histories grow, while cosine
# stays 1.
# - Constructed example: A = B = (4, 5) on 2 shared items, 1,000 items each:
#   cos = 41/41 = 1 and J = 2/1998 = 0.001001.
# - Real pair: users 2051 and 3754 share 2 items, with 199 and 245 rated items:
#   cos = 1 and J = 2/442 = 0.0045.
# - Among pairs with at least 2 common items, 2,694 have cosine 1, and 266 of them have
#   Jaccard below 0.01.


# ===========================================================================
# Q1.5: is a neighbour with 30 common items always better than one with 3?
# ===========================================================================
three = pairs[(pairs["common"] == 3) & (pairs["mean_abs_diff"] == 0)]   # identical on 3 items
thirty = pairs[pairs["common"] == 30]

# For targets that have both, take the 30-item neighbour that disagrees the most
worst30 = (thirty[thirty["target"].isin(three["target"])]
           .sort_values(["mean_abs_diff", "target", "neighbor"], ascending=[False, True, True])
           .head(1))
t = worst30["target"].iloc[0]
best3 = three[three["target"] == t].sort_values("neighbor").head(1)

cols = ["target", "neighbor", "common", "mean_abs_diff", "raw_cosine", "jaccard"]
q15 = pd.concat([best3.assign(user="A (3 common)"), worst30.assign(user="B (30 common)")])
q15 = q15[["user"] + cols]
q15.to_csv(RESULTS_DIR2 / "q1_5_three_vs_thirty.csv", index=False)
display(q15.round(4))
a, b = best3["neighbor"].iloc[0], worst30["neighbor"].iloc[0]
for name, v in [("A", a), ("B", b)]:
    print(name, [(histories[t][i], histories[v][i]) for i in sorted(items_of[t] & items_of[v])])
print("Items B rated 1:", sum(histories[b][i] == 1 for i in items_of[t] & items_of[b]), "of 30")

group = pairs[pairs["common"].isin([3, 30])].groupby("common")
q15_groups = group["raw_cosine"].agg(["count", "std"]).assign(mean_gap=group["mean_abs_diff"].mean())
q15_groups.to_csv(RESULTS_DIR2 / "q1_5_groups.csv")
display(q15_groups.round(4))

# --- Q1.5 Should a neighbour sharing 30 ratings always be preferred to one
#          sharing 3? ------------------------------------------------------
# NO. The count measures how much evidence there is, not whether the users agree.
#     Neighbour of user 1141  Common  Mean difference  Raw cosine
#     A (user 574)              3        0.00            1.000
#     B (user 2744)            30        2.63            0.679
# - B rated 28 of the 30 shared items 1, so its larger overlap is strong evidence of
#   DISAGREEMENT in rating level.
# - A is not automatically trustworthy either: all three shared ratings are 5 against
#   5. With no variation, Pearson is undefined, and three items can match by chance.
#   This case was deliberately selected.
# - Over all target-candidate pairs, 30-item pairs have a more stable cosine than
#   3-item pairs (standard deviation 0.026 against 0.053) but only slightly closer
#   ratings (mean difference 0.96 against 1.04).
# - A good choice considers the similarity value, the amount of evidence (for example
#   significance weighting, tested in Section 2), rating habits, and whether the
#   neighbour rated the item to be predicted.


# ===========================================================================
# Q1.6: does adding co-rated items always increase cosine?
# ===========================================================================
# Constructed example (not data): add one item on which the users disagree
before = cosine_of([5, 4], [5, 4])
after = cosine_of([5, 4, 1], [5, 4, 5])
print(f"Constructed: 2 items = {before:.4f}, after adding (1, 5) = {after:.4f}")

# Real pair (first Task 3 pair): add its common items one at a time, in item-ID order
a, b = int(large5["target"].iloc[0]), int(large5["neighbor"].iloc[0])
common = sorted(items_of[a] & items_of[b])
trace = pd.DataFrame({"items_used": range(1, len(common) + 1)})
trace["added_item"] = common
trace["rating_a"] = [histories[a][i] for i in common]
trace["rating_b"] = [histories[b][i] for i in common]
trace["raw_cosine"] = [cosine_of([histories[a][i] for i in common[:k]],
                                 [histories[b][i] for i in common[:k]])
                       for k in range(1, len(common) + 1)]
trace.to_csv(RESULTS_DIR2 / "q1_6_cosine_trace.csv", index=False)

step = trace["raw_cosine"].diff().dropna()
ups, downs = int((step > 1e-12).sum()), int((step < -1e-12).sum())
print(f"Users {a} and {b}: {len(common)} common items")
print(f"Added items that raised cosine: {ups}, lowered it: {downs}, "
      f"no change: {len(step) - ups - downs}")
display(trace[trace["items_used"].isin([1, 2, 3, 5, 10, 20, 30, len(common)])].round(4))

# --- Q1.6 Does increasing the number of co-rated items always increase cosine? -
# NO. Adding an item rated (a, b) changes the value from D/sqrt(N_A N_B) to
# (D+ab)/sqrt((N_A+a^2)(N_B+b^2)), where D is the dot product and N the sums of
# squares. This can be larger or smaller.
# - Counterexample (constructed): (5, 4) and (5, 4) give 1.0. Adding an item rated 1 by
#   A and 5 by B gives 46/(sqrt(42) sqrt(66)) = 0.8737.
# - Real data: for users 88 and 1285, adding their 42 common items one at a time
#   (item-ID order) raised cosine 21 times and lowered it 20 times, from 1.0 with one
#   item to 0.9445 with all 42. The path depends on the order; the final value does not.
# - Across different pairs, mean cosine is also lower for high overlap (0.951) than for
#   low overlap (0.965).


# ===========================================================================
# Save every result file, then zip the folder
# ===========================================================================
_log_file.flush()
saved = sorted(f.name for f in RESULTS_DIR2.iterdir())
print(len(saved), "result files saved in", RESULTS_DIR2.resolve(), ":\n")
print("\n".join(saved))
_log_file.flush()

zip_path = shutil.make_archive(str(BASE_DIR / "section1_part2_results"), "zip", RESULTS_DIR2)
print("\nZipped to:", zip_path)


# ===========================================================================
# Section ONE output: five counterexamples + diagnostic conclusion
# Reads Part 1 CSVs from results/section1_part1/ and the Part 2 CSVs saved above.
# ===========================================================================
def read1(name):
    for folder in (PART1_DIR, BASE_DIR):
        if (folder / name).exists():
            return pd.read_csv(folder / name)
    raise FileNotFoundError(
        f"Run section1_part1.py first: Part 1 file '{name}' not found in {PART1_DIR}/")


def read2(name):
    return pd.read_csv(RESULTS_DIR2 / name)


# ---- inputs ----
comparisons = read1("three_users_comparisons.csv")
user_stats = read1("user_stats.csv")
sparsity = read1("density_sparsity.csv")["sparsity_pct"].iloc[0]
top_share = read1("top10pct_share.csv")["share_pct"].iloc[0]

small5 = read2("task2_small_overlap_pairs.csv")
large5 = read2("task3_large_overlap_pairs.csv")
q14 = read2("q1_4_cosine1_low_jaccard.csv")
q15 = read2("q1_5_three_vs_thirty.csv")
trace = read2("q1_6_cosine_trace.csv")
pair_df = read2("pair_similarities.csv")
by_act = read2("task1_summary_by_activity.csv").set_index("activity")
split = read2("ratings_split_seed425.csv")

mean_of = user_stats.set_index("user_id")["avg_rating"]
step = trace["raw_cosine"].diff().dropna()
downs = int((step < -1e-12).sum())
near = q15[q15["user"].str.startswith("A")].iloc[0]
far = q15[q15["user"].str.startswith("B")].iloc[0]

# ---- five counterexamples ----
c1 = comparisons.loc[comparisons["pearson_common_items"].idxmin()]
u1, u2 = map(int, c1["pair"].split("-"))
c2 = small5.iloc[0]
c3 = q14.iloc[0]
first_user, second_user = int(large5["target"].iloc[0]), int(large5["neighbor"].iloc[0])

counterexamples = pd.DataFrame([
    {"no": 1, "claim_tested": "Nearly equal averages mean similar preferences",
     "users": f"{u1} and {u2}", "data": "all ratings",
     "evidence": f"means {mean_of[u1]:.2f} and {mean_of[u2]:.2f}; "
                 f"Pearson {c1['pearson_common_items']:.3f} on {int(c1['common_items'])} common items"},
    {"no": 2, "claim_tested": "Cosine 1.0 means the two users agree",
     "users": f"{int(c2['target'])} and {int(c2['neighbor'])}", "data": "80% training",
     "evidence": f"cosine {c2['raw_cosine']:.4f}; {c2['ratings_target_vs_neighbor']}"},
    {"no": 3, "claim_tested": "High cosine comes with high Jaccard",
     "users": f"{int(c3['target'])} and {int(c3['neighbor'])}", "data": "80% training",
     "evidence": f"cosine {c3['raw_cosine']:.4f}; Jaccard {c3['jaccard']:.4f}; "
                 f"{int(c3['common'])} common of {int(c3['target_items'])} and "
                 f"{int(c3['neighbor_items'])} rated items"},
    {"no": 4, "claim_tested": "The neighbour with more common items agrees more",
     "users": f"target {int(near['target'])}; neighbours {int(near['neighbor'])} and "
              f"{int(far['neighbor'])}", "data": "80% training",
     "evidence": f"{int(near['common'])} items: mean difference {near['mean_abs_diff']:.2f}; "
                 f"{int(far['common'])} items: mean difference {far['mean_abs_diff']:.2f}"},
    {"no": 5, "claim_tested": "Each added common item increases cosine",
     "users": f"{first_user} and {second_user}", "data": "80% training",
     "evidence": f"cosine {trace['raw_cosine'].iloc[0]:.4f} with 1 item, "
                 f"{trace['raw_cosine'].iloc[-1]:.4f} with {len(trace)}; "
                 f"{downs} of {len(step)} additions lowered it"},
])
counterexamples.to_csv(RESULTS_DIR2 / "section1_five_counterexamples.csv", index=False)
display(counterexamples)

# ---- diagnostic conclusion ----
train_item_counts = split[split["split"] != "test"].groupby("item_id").size()
ratings_high_pct = (ratings["rating"] >= 4).mean() * 100     # uses the ratings loaded at the top
diagnostics = pd.DataFrame([
    ("Sparsity", "missing user-item cells (%)", sparsity),
    ("Sparsity", "median common items, target-candidate pairs", pair_df["common"].median()),
    ("Sparsity", "pairs with 1-5 common items (%)", (pair_df["common"] <= 5).mean() * 100),
    ("Rating habits", "lowest user average", user_stats["avg_rating"].min()),
    ("Rating habits", "highest user average", user_stats["avg_rating"].max()),
    ("Rating habits", "ratings of 4 or 5 (%)", ratings_high_pct),
    ("Raw cosine", "mean over all pairs", pair_df["raw_cosine"].mean()),
    ("Raw cosine", "pairs at 0.90 or higher (%)", (pair_df["raw_cosine"] >= 0.90).mean() * 100),
    ("Long tail", "share of ratings held by top 10% items (%)", top_share),
    ("Long tail", "items with fewer than 10 training ratings", (train_item_counts < 10).sum()),
    ("Long tail", "items present in training", len(train_item_counts)),
    ("Activity", "median ratings per user", user_stats["num_ratings"].median()),
    ("Activity", "maximum ratings per user", user_stats["num_ratings"].max()),
    ("Activity", "median overlap, low-activity targets", by_act.loc["low", "median"]),
    ("Activity", "median overlap, high-activity targets", by_act.loc["high", "median"]),
], columns=["characteristic", "measure", "value"])
diagnostics.to_csv(RESULTS_DIR2 / "section1_diagnostics.csv", index=False)
display(diagnostics.round(2))

# Refresh the zip so it includes the Section ONE summary files written above
zip_path = shutil.make_archive(str(BASE_DIR / "section1_part2_results"), "zip", RESULTS_DIR2)
print("\nSection ONE summary added. Re-zipped to:", zip_path)

# --- Section ONE: five documented counterexamples -------------------------
# Each case was deliberately selected to disprove one claim. It shows that something
# CAN happen, not how often.
#
# 1. Claim: nearly equal averages mean similar preferences. FALSE.
#    Users 2556 and 4028 average 3.49 and 3.50, yet their Pearson correlation on 14
#    common items is -0.641. An average does not show how each item was rated.
#    Implication: similarity must compare ratings item by item. Limit: only 14 items.
#
# 2. Claim: cosine 1.0 means the users agree. FALSE.
#    Users 88 and 5334 rated items 908 and 1961 as 5 against 1, and their raw cosine is
#    1.0. The vectors (5, 5) and (1, 1) point in the same direction, so raw cosine
#    ignores the rating level. Pearson on these two items is undefined because both
#    vectors are constant. Implication: such pairs need a minimum-overlap or weighting
#    rule.
#
# 3. Claim: high cosine comes with high Jaccard. FALSE.
#    Users 2051 and 3754 have cosine 1.0 and Jaccard 2/442 = 0.0045. Cosine uses only
#    the 2 common items, while they rated 199 and 245 items. Implication: report the
#    overlap with every similarity value.
#
# 4. Claim: the neighbour with more common items agrees more. FALSE.
#    For user 1141, neighbour 574 (3 common items) differs by 0.00 on average, while
#    neighbour 2744 (30 items) differs by 2.63. Overlap measures the amount of
#    evidence, not agreement. Limit: all 3 shared ratings are 5, which is still weak
#    evidence. Over all pairs, 30-item neighbours agree slightly more on average (0.96
#    against 1.04), so this case is an exception.
#
# 5. Claim: each added common item increases cosine. FALSE.
#    For users 88 and 1285, cosine goes from 1.0 with 1 item to 0.9445 with 42, and 20
#    of 41 additions lowered it. A new item changes the dot product and both vector
#    lengths. Limit: the path depends on the item order; the final value does not.

# --- Section ONE diagnostic conclusion ------------------------------------
# Characteristics most likely to affect later experiments, in our judged order of
# importance:
#   1. Sparsity and small overlap: 95.53% missing; median 11 common items; 28.83% of
#      pairs share 1-5. -> Unreliable similarities and possible failed predictions:
#      test significance weighting and report coverage.
#   2. High raw cosine almost everywhere: mean 0.955; 93.07% of pairs at 0.90 or
#      higher. -> Weak separation between neighbours: compare with mean-centred
#      similarity.
#   3. Different rating habits: user averages 1.02 to 4.96; 57.52% of ratings are 4 or
#      5. -> Rating levels are not comparable: centre ratings by user mean.
#   4. Long tail: top 10% of items hold 44.45%; 482 of 3,706 training items have fewer
#      than 10 ratings. -> Little evidence for rare items: check item-based accuracy
#      and coverage.
#   5. Uneven activity: median 96 and maximum 2,314 ratings; median overlap 6 (low
#      activity) against 18 (high). -> Report results by activity group; clustering may
#      leave low-activity users too few neighbours.
# Overlap and cosine values come from the 30 target users on the 80% training data;
# user averages, rating shares and activity totals use all ratings. These effects are
# expectations from descriptive analysis, which Sections 2 and 3 still have to test.

_log_file.flush()
