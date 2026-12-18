# AIE425 Assignment 1 - Section ONE, Part 1: Rating Distribution and User Behavior
# Name: Mazen Hossam        ID: 221100514
#
# Objective: investigate whether rating distributions and rating habits can mislead
# similarity calculations (Tasks 1-8 and Q1.1-Q1.3).
#
# How to run (from anywhere):
#     python section1_part1.py
# The script reads the dataset from ../dataset/ (relative to this file) and writes every
# table, plot and intermediate file to ./results/section1_part1/ next to this script.
# Missing ratings are absent rows; they are never filled with zeros.

import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures to files without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

BLUE = "#2a78d6"

# ---------------------------------------------------------------------------
# Project layout:
#   AIE425-Assignment-Group1/
#   |-- dataset/ratings.csv, movies.csv, users.csv
#   |-- section1_statistical_analysis/section1_part1.py  (this file)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "dataset"   # repository dataset/ folder (relative path)
DATA_PATH = DATA_DIR / "ratings.csv"
MOVIES_PATH = DATA_DIR / "movies.csv"
RESULTS_DIR = BASE_DIR / "results" / "section1_part1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Show full tables and mirror everything printed into a saved log file.
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

_log_file = open(RESULTS_DIR / "part1_console_output.txt", "w", encoding="utf-8")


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


def display(obj):
    """Stand-in for the notebook's display(): print tables to console + log."""
    print(obj)


# ===========================================================================
# Load and validate the data
# ===========================================================================
ratings = pd.read_csv(DATA_PATH, usecols=["userId", "movieId", "rating", "timestamp"])
ratings = ratings.rename(columns={"userId": "user_id", "movieId": "item_id"})
assert list(ratings.columns) == ["user_id", "item_id", "rating", "timestamp"]

raw_rows = len(ratings)
missing_values = int(ratings.isna().sum().sum())
invalid_ratings = int((~ratings["rating"].isin([1, 2, 3, 4, 5])).sum())
duplicate_pairs = int(ratings.duplicated(["user_id", "item_id"]).sum())

print("Rows:", raw_rows)
print("Missing values:", missing_values)
print("Ratings outside 1-5:", invalid_ratings)
print("Duplicate user-item pairs:", duplicate_pairs)

# Stop rather than silently continue if the file is not clean
assert missing_values == 0 and invalid_ratings == 0 and duplicate_pairs == 0


# ===========================================================================
# Preprocessing A: invalid and duplicate records
# ===========================================================================
items = pd.read_csv(MOVIES_PATH, usecols=["movieId", "title"]).rename(columns={"movieId": "item_id"})

# Titles whose accented letters were damaged when the file was converted to CSV
damaged = items[items["title"].str.contains("ï¿½|�", regex=True)]

checks = {
    "exact duplicate rows": int(ratings.duplicated().sum()),
    "duplicate user-item ID pairs": int(ratings.duplicated(["user_id", "item_id"]).sum()),
    "non-positive user or item IDs": int(((ratings[["user_id", "item_id"]] <= 0).any(axis=1)).sum()),
    "item IDs not listed in movies.csv": int((~ratings["item_id"].isin(items["item_id"])).sum()),
    "non-positive timestamps": int((ratings["timestamp"] <= 0).sum()),
    "duplicate item IDs in movies.csv": int(items["item_id"].duplicated().sum()),
    "titles stored under 2+ item IDs": int(items.loc[items["title"].duplicated(keep=False), "title"].nunique()),
    "movies listed in movies.csv": len(items),
    "listed movies with no ratings": int((~items["item_id"].isin(ratings["item_id"])).sum()),
    "titles with damaged characters": len(damaged),
}

report = pd.DataFrame({"check": list(checks), "count": list(checks.values())})
report.to_csv(RESULTS_DIR / "cleaning_report.csv", index=False)
damaged.to_csv(RESULTS_DIR / "damaged_titles.csv", index=False)
display(report)


# ===========================================================================
# Preprocessing B: sparse user-item rating matrix
# ===========================================================================
user_ids = np.sort(ratings["user_id"].unique())
item_ids = np.sort(ratings["item_id"].unique())
rows = np.searchsorted(user_ids, ratings["user_id"])   # user ID -> row number
cols = np.searchsorted(item_ids, ratings["item_id"])   # item ID -> column number

# Only observed ratings are stored. An unstored cell means MISSING, not a rating of 0.
R = csr_matrix((ratings["rating"].to_numpy(dtype=np.float64), (rows, cols)),
               shape=(len(user_ids), len(item_ids)))

assert R.nnz == len(ratings)                      # every observed rating stored once
assert R.data.min() >= 1 and R.data.max() <= 5    # no stored zeros
assert np.array_equal(np.diff(R.indptr), ratings.groupby("user_id").size().to_numpy())
assert np.array_equal(R.toarray()[rows, cols], ratings["rating"].to_numpy())

save_npz(RESULTS_DIR / "rating_matrix.npz", R)
pd.DataFrame({"row": range(len(user_ids)), "user_id": user_ids}
             ).to_csv(RESULTS_DIR / "user_index.csv", index=False)
pd.DataFrame({"column": range(len(item_ids)), "item_id": item_ids}
             ).to_csv(RESULTS_DIR / "item_index.csv", index=False)

dense_bytes = R.shape[0] * R.shape[1] * 8
sparse_bytes = R.data.nbytes + R.indices.nbytes + R.indptr.nbytes
print("Shape:", R.shape, "| stored ratings:", R.nnz)
print(f"Dense 64-bit matrix: {dense_bytes / 1024 ** 2:.2f} MiB")
print(f"Sparse (CSR) matrix: {sparse_bytes / 1024 ** 2:.2f} MiB")

# --- Interpretation: preprocessing decisions ------------------------------
# - No missing values, out-of-range ratings, exact duplicate rows or duplicate
#   user-item ID pairs were found, so NO record was removed (1,000,209 kept).
# - No title appears under two item IDs.
# - 50 movie titles have damaged accented characters from the CSV conversion.
#   Ratings and IDs are not affected, so the titles are left unchanged.
# - movies.csv lists 3,883 movies, but 177 have no ratings, so the rating matrix
#   has 3,706 items.
# - The matrix is stored in sparse (CSR) form (11.47 MiB vs 170.78 MiB dense).
#   Unstored cells are missing ratings and are never used as zeros.


# ===========================================================================
# Equations used in Part 1 (reference)
# ---------------------------------------------------------------------------
# N_r = observed ratings, m = users, n = items. Missing ratings never enter any sum.
#   Average of a user/item: mean of its observed ratings.
#   Density  = N_r / (m*n) * 100 ;  Sparsity = 100 - density.
#   Skewness = m3 / m2**1.5, with mk = mean((r-mu)**k).
#   Rater limits: mu_u +/- 0.5*sigma_u (mean and population SD of user averages).
#   Pearson r = sum((x-xbar)(y-ybar)) / sqrt(sum((x-xbar)^2) sum((y-ybar)^2)).
#     Task 7: x, y over all users. A pair of users (Task 8, Q1.1, Q1.2): sums and
#     means use ONLY their common items.
#   Spearman: Pearson on ranks (ties get average rank). t = r*sqrt((N-2)/(1-r^2)).
#   Least-squares slope = sum((x-xbar)(y-ybar)) / sum((x-xbar)^2).
#   Jaccard = |Ia & Ib| / |Ia | Ib|. Raw cosine = sum(ab)/sqrt(sum(a^2) sum(b^2)).
#   Q1.2 prediction (one neighbour B): rhat = rbarA + s*(rB-rbarB)/|s|.
#   Q1.3 bound: ratings in [1,5] have sigma <= 2, so standard error <= 2/sqrt(n).
#   Undefined values (constant vector / too few common items) are excluded, never 0.
# ===========================================================================


# ===========================================================================
# Task 1: Ratings per user and per item, averages, global distribution
# ===========================================================================
def count_and_average(data, key):
    """Number of observed ratings and mean rating (sum / count) for each key."""
    grouped = data.groupby(key)["rating"]
    table = pd.DataFrame({"num_ratings": grouped.count(), "rating_sum": grouped.sum()})
    table["avg_rating"] = table["rating_sum"] / table["num_ratings"]
    return table.drop(columns="rating_sum").reset_index()


user_stats = count_and_average(ratings, "user_id")
item_stats = count_and_average(ratings, "item_id")

N_r = len(ratings)
global_dist = (ratings["rating"].value_counts().sort_index()
               .rename_axis("rating").reset_index(name="count"))
global_dist["percentage"] = global_dist["count"] / N_r * 100
global_mean = ratings["rating"].sum() / N_r

user_stats.to_csv(RESULTS_DIR / "user_stats.csv", index=False)
item_stats.to_csv(RESULTS_DIR / "item_stats.csv", index=False)
global_dist.to_csv(RESULTS_DIR / "global_rating_distribution.csv", index=False)

display(user_stats.head().round(2))
display(item_stats.head().round(2))
display(global_dist.round(2))
print(f"Global mean rating: {global_mean:.2f}")
print(f"Median rating: {ratings['rating'].median():.0f}")

summary = pd.DataFrame({
    "ratings_per_user": user_stats["num_ratings"].describe(),
    "user_average": user_stats["avg_rating"].describe(),
    "ratings_per_item": item_stats["num_ratings"].describe(),
    "item_average": item_stats["avg_rating"].describe(),
})
summary.to_csv(RESULTS_DIR / "summary_statistics.csv")
display(summary.round(2))
print("Items with exactly 1 rating:", int((item_stats["num_ratings"] == 1).sum()))
print("Items with fewer than 10 ratings:", int((item_stats["num_ratings"] < 10).sum()))
single_avgs = item_stats.loc[item_stats["num_ratings"] == 1, "avg_rating"]
print(f"Averages of single-rating items: {single_avgs.min():.2f} to {single_avgs.max():.2f}")

# --- Interpretation (Task 1) ----------------------------------------------
# - A user gives 165.60 ratings on average (median 96), while an item receives
#   269.89 (median 123.5). In both cases the mean is well above the median, so a
#   minority of very active users and very popular items raises the mean.
# - Activity ranges from 20 to 2,314 ratings per user and from 1 to 3,428 per item.
# - User averages range from 1.02 to 4.96, so users apply the 1-5 scale differently.
#   This can mislead similarity measures that ignore each user's mean.
# - 114 items have a single rating. Their averages (from 1.00 to 5.00) rest on very
#   little evidence.


# ===========================================================================
# Task 2: Density and sparsity
# ===========================================================================
m = ratings["user_id"].nunique()   # users
n = ratings["item_id"].nunique()   # items

density = N_r / (m * n) * 100
sparsity = (1 - N_r / (m * n)) * 100

pd.DataFrame([{"users_m": m, "items_n": n, "observed_N_r": N_r, "possible_m_x_n": m * n,
               "density_pct": density, "sparsity_pct": sparsity}]
             ).to_csv(RESULTS_DIR / "density_sparsity.csv", index=False)

print(f"m = {m}, n = {n}, N_r = {N_r}, m x n = {m * n}")
print(f"Density  = {density:.4f}%")
print(f"Sparsity = {sparsity:.4f}%")
print(f"Sum      = {density + sparsity:.1f}%")

# --- Interpretation (Task 2) ----------------------------------------------
# Only 4.47% of the 22,384,240 possible ratings are observed; 95.53% are missing.
# Many user pairs may therefore share few rated items, which would make their
# similarity scores less reliable. Section 1 Part 2 tests this directly.


# ===========================================================================
# Task 3: Rating frequency distribution and its shape
# ---------------------------------------------------------------------------
# J-shaped: the highest rating (5) is the most frequent, concentrated at that extreme.
# U-shaped: both extremes (1 and 5) are more frequent than every middle rating.
# ===========================================================================
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(global_dist["rating"], global_dist["count"], width=0.7, color=BLUE)
ax.bar_label(bars, labels=[f"{c:,}\n({p:.2f}%)" for c, p in
                           zip(global_dist["count"], global_dist["percentage"])], padding=3)
ax.set_title("MovieLens 1M: Rating Frequency Distribution")
ax.set_xlabel("Rating")
ax.set_ylabel("Number of observed ratings")
ax.set_ylim(0, global_dist["count"].max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rating_distribution.png", dpi=200)
plt.close(fig)

freq = dict(zip(global_dist["rating"], global_dist["count"]))
mode_rating = max(freq, key=freq.get)

is_j = mode_rating == 5
is_u = min(freq[1], freq[5]) > max(freq[2], freq[3], freq[4])

# Population skewness: third central moment / (second central moment ^ 1.5)
deviation = ratings["rating"] - global_mean
skewness = (deviation ** 3).mean() / (deviation ** 2).mean() ** 1.5

shape = "J-shaped" if is_j else "U-shaped" if is_u else "Another shape"
low_share = (freq[1] + freq[2]) / N_r * 100
high_share = (freq[4] + freq[5]) / N_r * 100

print("Most frequent rating:", mode_rating)
print("J-shaped criterion met:", is_j)
print("U-shaped criterion met:", is_u)
print(f"Skewness: {skewness:.4f}")
print(f"Ratings 1-2: {low_share:.2f}% | Ratings 4-5: {high_share:.2f}%")
print("Classification:", shape)

pd.DataFrame([{"mode": mode_rating, "is_j": is_j, "is_u": is_u, "skewness": skewness,
               "low_share_pct": low_share, "high_share_pct": high_share, "shape": shape}]
             ).to_csv(RESULTS_DIR / "distribution_shape.csv", index=False)

# --- Interpretation (Task 3) ----------------------------------------------
# The distribution is NEITHER J-shaped NOR U-shaped. It is unimodal and negatively
# (left) skewed: it rises from rating 1 to a peak at 4 (34.89%) and then falls at
# 5 (22.63%).
# - Not J-shaped: 5 is not the most frequent rating and rating 1 is the least frequent.
# - Not U-shaped: both extremes are not above the middle ratings.
# - Clear positive bias: ratings 4-5 make up 57.52%, against 16.37% for ratings 1-2
#   (skewness -0.55, mean 3.58).
# A possible explanation is that people tend to watch, and then rate, movies they
# expect to like. The data alone cannot prove this.


# ===========================================================================
# Task 4: Top 10% most frequently rated items
# ---------------------------------------------------------------------------
# 10% of the rated items, rounded UP. Equal counts ordered by item ID; ties at the
# cut-off are reported.
# ===========================================================================
ranked = item_stats.sort_values(["num_ratings", "item_id"],
                                ascending=[False, True]).reset_index(drop=True)
n_top = math.ceil(0.10 * n)
top_items = ranked.head(n_top)

top_count = int(top_items["num_ratings"].sum())
top_share = top_count / N_r * 100

cutoff = int(top_items["num_ratings"].iloc[-1])
with_ties = ranked[ranked["num_ratings"] >= cutoff]
ties_share = with_ties["num_ratings"].sum() / N_r * 100

top_items.to_csv(RESULTS_DIR / "top10pct_items.csv", index=False)
pd.DataFrame([{"n_top": n_top, "ratings_in_top": top_count, "share_pct": top_share,
               "cutoff_count": cutoff, "n_with_ties": len(with_ties),
               "share_with_ties_pct": ties_share}]
             ).to_csv(RESULTS_DIR / "top10pct_share.csv", index=False)

print(f"Top 10% = {n_top} items")
print(f"Their ratings: {top_count:,} of {N_r:,} = {top_share:.2f}%")
print(f"Cut-off: {cutoff} ratings")
print(f"Including ties: {len(with_ties)} items = {ties_share:.2f}%")
display(top_items.head(10).round(2))

rank = range(1, len(ranked) + 1)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rank, ranked["num_ratings"], color=BLUE, linewidth=2)
ax.fill_between(list(rank[:n_top]), ranked["num_ratings"].iloc[:n_top], color=BLUE, alpha=0.2)
ax.axvline(n_top, color="gray", linestyle="--", linewidth=1)
ax.annotate(f"Top 10% ({n_top} items)\n{top_share:.2f}% of ratings",
            xy=(n_top, cutoff), xytext=(n_top + 150, ranked["num_ratings"].max() * 0.7),
            arrowprops={"arrowstyle": "->", "color": "gray"})
ax.set_title("MovieLens 1M: Item Popularity (Long Tail)")
ax.set_xlabel("Item rank (most to least rated)")
ax.set_ylabel("Number of ratings per item")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "item_long_tail.png", dpi=200)
plt.close(fig)

is_top = ratings["item_id"].isin(top_items["item_id"])
mean_top = ratings.loc[is_top, "rating"].mean()
mean_rest = ratings.loc[~is_top, "rating"].mean()
bottom_half_share = ranked["num_ratings"].iloc[n // 2:].sum() / N_r * 100

print(f"Mean rating, top 10% items: {mean_top:.2f}")
print(f"Mean rating, other items:   {mean_rest:.2f}")
print(f"Share of ratings held by the least-rated 50% of items: {bottom_half_share:.2f}%")

# --- Interpretation (Task 4) ----------------------------------------------
# - The top 10% of items (371) receive 44.45% of all ratings, while the least-rated
#   half of the items receives only 7.63%. This is a long-tail distribution.
# - No other item ties at the cut-off of 730 ratings, so the group of 371 items is
#   unambiguous.
# - Popular items have a higher mean rating (3.85 against 3.37). This is an
#   association and does not show that popularity causes higher ratings.
# - Popular items are likely to dominate co-rated sets, while rare items offer little
#   evidence for similarity.


# ===========================================================================
# Tasks 5 and 6: Rater categories
# ---------------------------------------------------------------------------
# Reference: mean of the user averages and their population standard deviation.
#   Strict:   average < mean - 0.5 SD
#   Moderate: within mean +/- 0.5 SD
#   Generous: average > mean + 0.5 SD
# ===========================================================================
mu_users = user_stats["avg_rating"].mean()
sd_users = (((user_stats["avg_rating"] - mu_users) ** 2).mean()) ** 0.5

K_SD = 0.5
strict_limit = mu_users - K_SD * sd_users
generous_limit = mu_users + K_SD * sd_users


def rater_category(avg):
    if avg < strict_limit:
        return "Strict"
    if avg > generous_limit:
        return "Generous"
    return "Moderate"


user_stats["category"] = user_stats["avg_rating"].apply(rater_category)
user_stats.to_csv(RESULTS_DIR / "user_categories.csv", index=False)

print(f"Mean of user averages: {mu_users:.4f}")
print(f"SD of user averages:   {sd_users:.4f}")
print(f"Strict:   average < {strict_limit:.4f}")
print(f"Moderate: {strict_limit:.4f} <= average <= {generous_limit:.4f}")
print(f"Generous: average > {generous_limit:.4f}")

ORDER = ["Strict", "Moderate", "Generous"]
grouped = user_stats.groupby("category")

category_summary = pd.DataFrame({
    "users": grouped.size(),
    "mean_user_average": grouped["avg_rating"].mean(),
    "mean_ratings": grouped["num_ratings"].mean(),
    "median_ratings": grouped["num_ratings"].median(),
    "min_ratings": grouped["num_ratings"].min(),
    "max_ratings": grouped["num_ratings"].max(),
    "total_ratings": grouped["num_ratings"].sum(),
}).reindex(ORDER)

category_summary["user_pct"] = category_summary["users"] / len(user_stats) * 100
category_summary["rating_pct"] = category_summary["total_ratings"] / N_r * 100
category_summary.to_csv(RESULTS_DIR / "category_summary.csv")
display(category_summary.T.round(2))

# How much do the proportions depend on the chosen width?
rows = []
for k in [0.25, 0.5, 1.0]:
    strict = (user_stats["avg_rating"] < mu_users - k * sd_users).mean() * 100
    generous = (user_stats["avg_rating"] > mu_users + k * sd_users).mean() * 100
    rows.append({"k": k, "Strict_pct": strict,
                 "Moderate_pct": 100 - strict - generous, "Generous_pct": generous})
sensitivity = pd.DataFrame(rows)
sensitivity.to_csv(RESULTS_DIR / "category_sensitivity.csv", index=False)
display(sensitivity.round(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

bars = axes[0].bar(ORDER, category_summary["users"], color=BLUE, width=0.6)
axes[0].bar_label(bars, labels=[f"{int(u)} ({p:.2f}%)" for u, p in
                  zip(category_summary["users"], category_summary["user_pct"])], padding=3)
axes[0].set_title("Users per Rater Category")
axes[0].set_ylabel("Number of users")
axes[0].set_ylim(0, category_summary["users"].max() * 1.15)

axes[1].boxplot([user_stats.loc[user_stats["category"] == c, "num_ratings"] for c in ORDER])
axes[1].set_xticks([1, 2, 3], ORDER)
axes[1].set_yscale("log")
axes[1].set_title("Rating Activity per Category")
axes[1].set_ylabel("Ratings per user (log scale)")

for ax in axes:
    ax.set_xlabel("Rater category")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rater_categories.png", dpi=200)
plt.close(fig)

# --- Interpretation (Tasks 5 and 6) ---------------------------------------
# - Moderate raters form the largest group (2,395 users, 39.65%), followed by
#   generous (1,954, 32.35%) and strict (1,691, 28.00%).
# - Activity falls from strict to moderate to generous raters: mean ratings 228.31,
#   163.37 and 114.06; medians 137, 99 and 71.
# - The boxes overlap widely, so the category alone says little about how active a
#   particular user is.
# - The proportions depend on the chosen width: the moderate share is 20.58% with
#   0.25 SD and 70.89% with 1 SD.


# ===========================================================================
# Task 7: Do more active users rate higher or lower?
# ===========================================================================
def pearson(x, y):
    """Pearson correlation computed from deviations about the means."""
    dx, dy = x - x.mean(), y - y.mean()
    return (dx * dy).sum() / (((dx ** 2).sum() * (dy ** 2).sum()) ** 0.5)


x = user_stats["num_ratings"].astype(float)
y = user_stats["avg_rating"]
n_users = len(user_stats)

r_pearson = pearson(x, y)
r_spearman = pearson(x.rank(), y.rank())          # Spearman = Pearson on ranks
r_log = pearson(x.apply(math.log10), y)
keep = y >= 2                                      # check the effect of extreme users
r_without_low = pearson(x[keep], y[keep])
slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
intercept = y.mean() - slope * x.mean()
t_stat = r_pearson * math.sqrt((n_users - 2) / (1 - r_pearson ** 2))
t_spearman = r_spearman * math.sqrt((n_users - 2) / (1 - r_spearman ** 2))

correlations = pd.DataFrame([{"pearson": r_pearson, "spearman": r_spearman,
    "pearson_log_activity": r_log, "r_squared": r_pearson ** 2,
    "slope_per_100_ratings": slope * 100, "intercept": intercept, "t_statistic": t_stat,
    "t_spearman": t_spearman, "users_below_2": int((~keep).sum()),
    "pearson_without_them": r_without_low}])
correlations.to_csv(RESULTS_DIR / "activity_vs_average.csv", index=False)
display(correlations.T.round(4))

user_stats["activity_quartile"] = pd.qcut(user_stats["num_ratings"], 4,
                                          labels=["Q1 low", "Q2", "Q3", "Q4 high"])
quartiles = user_stats.groupby("activity_quartile", observed=True).agg(
    users=("user_id", "size"), min_ratings=("num_ratings", "min"),
    max_ratings=("num_ratings", "max"), mean_user_average=("avg_rating", "mean"))
quartiles.to_csv(RESULTS_DIR / "activity_quartiles.csv")
display(quartiles.round(2))

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(x, y, s=16, color=BLUE, alpha=0.45, edgecolors="none", label="User")
line_x = pd.Series([x.min(), x.max()])
ax.plot(line_x, intercept + slope * line_x, color="#222222", linewidth=2,
        label="Least-squares line")
ax.set_title(f"User Activity vs Average Rating (Pearson r = {r_pearson:.3f})")
ax.set_xlabel("Number of ratings given by the user")
ax.set_ylabel("User average rating")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "activity_vs_average.png", dpi=200)
plt.close(fig)

# --- Interpretation (Task 7) ----------------------------------------------
# - There is a WEAK NEGATIVE association: more active users tend to give lower
#   averages (Pearson r = -0.242, slope -0.054 rating points per 100 ratings).
# - Activity explains only about 5.9% of the variation in user averages (r2 = 0.059).
# - The rank correlation agrees (Spearman -0.209). Both are significant at the 5%
#   level (t = -19.41 and -16.63), but with 6,040 users even a weak association is
#   significant, so this does not make it strong.
# - Removing the 7 users with averages below 2 barely changes Pearson r (-0.249),
#   so they do not drive the result.
# - The quartile means (3.77, 3.77, 3.73, 3.54) fall as activity rises. The first
#   two are almost equal and the largest drop is in the most active quartile.
# - This is an association, not evidence that rating more makes a user stricter.


# ===========================================================================
# Task 8: Three users with nearly identical averages but different histories
# ---------------------------------------------------------------------------
# Selection rule: averages within 0.01 of each other and at least 10 co-rated items
# for every pair. Among all such triples, take the one with the largest average
# disagreement (mean absolute difference) on co-rated items.
# ===========================================================================
from itertools import combinations

MAX_MEAN_GAP = 0.01    # "nearly identical" averages
MIN_COMMON = 10        # every pair needs enough shared items to be compared

histories = {u: dict(zip(g["item_id"], g["rating"]))
             for u, g in ratings.groupby("user_id")}
ordered = user_stats.sort_values(["avg_rating", "user_id"])
ids = ordered["user_id"].tolist()
means = dict(zip(ordered["user_id"], ordered["avg_rating"]))

# Pairs with close averages and enough co-rated items
pair_gap = {}
for i, a in enumerate(ids):
    for b in ids[i + 1:]:
        if means[b] - means[a] > MAX_MEAN_GAP:
            break
        common = histories[a].keys() & histories[b].keys()
        if len(common) >= MIN_COMMON:
            pair_gap[frozenset((a, b))] = (
                sum(abs(histories[a][i_] - histories[b][i_]) for i_ in common) / len(common))

# Choose the triple that disagrees the most on shared items
best_score, best_triple = -1.0, None
for i, a in enumerate(ids):
    window = []
    for b in ids[i + 1:]:
        if means[b] - means[a] > MAX_MEAN_GAP:
            break
        if frozenset((a, b)) in pair_gap:
            window.append(b)
    for b, c in combinations(window, 2):
        keys = [frozenset((a, b)), frozenset((a, c)), frozenset((b, c))]
        if all(k in pair_gap for k in keys):
            score = sum(pair_gap[k] for k in keys) / 3
            if score > best_score:
                best_score, best_triple = score, sorted((a, b, c))

print("Selected users:", best_triple)
print(f"Average pairwise mean absolute difference: {best_score:.4f}")

profiles = []
for u in best_triple:
    values = pd.Series(list(histories[u].values()))
    row = {"user_id": u, "num_ratings": len(values), "avg_rating": values.mean(),
           "std_dev": (((values - values.mean()) ** 2).mean()) ** 0.5}
    for score in range(1, 6):
        row[f"pct_rating_{score}"] = (values == score).mean() * 100
    profiles.append(row)
profiles = pd.DataFrame(profiles)

comparisons = []
for a, b in combinations(best_triple, 2):
    common = sorted(histories[a].keys() & histories[b].keys())
    va = pd.Series([histories[a][i] for i in common], dtype=float)
    vb = pd.Series([histories[b][i] for i in common], dtype=float)
    union = len(histories[a].keys() | histories[b].keys())
    constant = va.nunique() == 1 or vb.nunique() == 1   # correlation undefined
    comparisons.append({"pair": f"{a}-{b}", "common_items": len(common),
        "jaccard": len(common) / union,
        "mean_abs_diff": (va - vb).abs().mean(),
        "differ_by_2_or_more_pct": ((va - vb).abs() >= 2).mean() * 100,
        "pearson_common_items": float("nan") if constant else pearson(va, vb)})
comparisons = pd.DataFrame(comparisons)

shared = sorted(set.intersection(*(set(histories[u]) for u in best_triple)))
shared_table = pd.DataFrame({f"user_{u}": [histories[u][i] for i in shared]
                             for u in best_triple},
                            index=pd.Index(shared, name="item_id"))

profiles.to_csv(RESULTS_DIR / "three_users_profiles.csv", index=False)
comparisons.to_csv(RESULTS_DIR / "three_users_comparisons.csv", index=False)
shared_table.to_csv(RESULTS_DIR / "three_users_shared_items.csv")

display(profiles.round(2))
display(comparisons.round(3))
print("Items rated by all three:", len(shared))
display(shared_table)
shared_titles = items.set_index("item_id").loc[shared, ["title"]]
display(shared_titles)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (_, row) in zip(axes, profiles.iterrows()):
    ax.bar(range(1, 6), [row[f"pct_rating_{s}"] for s in range(1, 6)], color=BLUE, width=0.7)
    ax.set_title(f"User {int(row['user_id'])}: mean {row['avg_rating']:.3f}, "
                 f"n = {int(row['num_ratings'])}")
    ax.set_xlabel("Rating")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Share of the user's ratings (%)")
fig.suptitle("Nearly Identical Averages, Different Rating Histories")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "three_users.png", dpi=200)
plt.close(fig)

# --- Interpretation (Task 8) ----------------------------------------------
# - Users 1676, 2556 and 4028 have almost the same average (3.49, 3.49, 3.50) but
#   rated 865, 47 and 537 items.
# - Their item sets overlap little (Jaccard 0.01 to 0.22).
# - Their rating spreads differ: user 4028 uses the extremes (47.86% fives, 26.07%
#   ones; SD 1.70), unlike user 1676 (SD 1.06).
# - User 2556 disagrees strongly with the other two: ratings differ by 2 or more
#   points on 72.73% (with 1676) and 71.43% (with 4028) of co-rated items, and the
#   correlations are negative (-0.45 and -0.64).
# - Users 1676 and 4028 share 257 items but show almost no linear agreement
#   (correlation -0.04).
# - On Jurassic Park (480) and Fight Club (2959), users 1676 and 4028 gave 5 while
#   user 2556 gave 1.
# - An average compresses a whole history into one number. It ignores which items
#   were rated and how each one was judged, so equal averages do not imply similar
#   preferences.
# - Caution: this triple was deliberately chosen as a contrasting case, so it is a
#   counterexample and not typical behaviour. Two pairs share only 11 and 14 items.


# ===========================================================================
# Q1.1: do users who share a rating distribution also agree with each other?
# Same Pearson formula on co-rated items, in matrix form so all pairs run quickly.
# ===========================================================================
MIN_Q_COMMON = 20
BLOCK = 500                                   # users processed at a time


def pair_evidence(selected_users):
    """Pearson correlation on co-rated items for every pair with enough overlap."""
    row_numbers = np.searchsorted(np.unique(ratings["user_id"]), np.sort(selected_users))
    X = R[row_numbers].toarray().astype(np.float32)
    M = (X > 0).astype(np.float32)            # 1 = rated; unrated cells never enter a sum
    X2 = X * X
    level = {v: (X == v).astype(np.float32) for v in range(1, 6)}
    parts = []
    for start in range(0, len(X), BLOCK):
        b = slice(start, start + BLOCK)
        n_ = (M[b] @ M.T).astype(np.float64)     # number of co-rated items
        sx = (X[b] @ M.T).astype(np.float64)     # sum of first user's ratings on them
        sy = (M[b] @ X.T).astype(np.float64)     # sum of second user's ratings on them
        sxy = (X[b] @ X.T).astype(np.float64)
        qx = (X2[b] @ M.T).astype(np.float64)
        qy = (M[b] @ X2.T).astype(np.float64)
        gap = sum(level[v][b] @ sum(level[w] for w in range(1, 6) if abs(v - w) >= 2).T
                  for v in range(1, 6))          # co-rated items differing by 2+
        cov = n_ * sxy - sx * sy
        var_x = n_ * qx - sx ** 2
        var_y = n_ * qy - sy ** 2
        first = np.arange(start, start + len(n_))[:, None]
        valid = ((np.arange(len(X))[None, :] > first)      # each pair once
                 & (n_ >= MIN_Q_COMMON)
                 & (var_x > 0) & (var_y > 0))              # undefined, not zero
        parts.append(pd.DataFrame({
            "common": n_[valid].astype(np.int32),
            "pearson": cov[valid] / np.sqrt(var_x[valid] * var_y[valid]),
            "gap2": gap[valid].astype(np.int32)}))
    return pd.concat(parts, ignore_index=True)


# Users who mostly give high ratings (at least 60% of their ratings are 4 or 5)
high_share_user = ratings.assign(high=ratings["rating"] >= 4).groupby("user_id")["high"].mean()
positive_users = high_share_user[high_share_user >= 0.60].index.tolist()

evidence = []
for label, group in [("All users", user_stats["user_id"].tolist()),
                     ("Mostly-high raters", positive_users)]:
    p = pair_evidence(group)
    evidence.append({"group": label, "users": len(group), "valid_pairs": len(p),
        "median_pearson": p["pearson"].median(),
        "negative_pct": (p["pearson"] < 0).mean() * 100,
        "above_0_5_pct": (p["pearson"] > 0.5).mean() * 100,
        "ratings_differ_2plus_pct": p["gap2"].sum() / p["common"].sum() * 100})
q11 = pd.DataFrame(evidence)
q11.to_csv(RESULTS_DIR / "q1_1_pair_agreement.csv", index=False)
display(q11.round(3))

# --- Q1.1 Does a strong J-shaped distribution mean most users have similar
#          preferences? ---------------------------------------------------
# NO, not necessarily. The distribution counts how often each rating value occurs.
# It does not show WHICH items received those values or whether two users agree on
# the same item. Two users can both give mostly 5s while giving their 5s and low
# ratings to opposite items.
#
# Evidence from our dataset. MovieLens 1M is not J-shaped (Task 3), but it leans
# positive (57.52% of ratings are 4 or 5), so we examined the 3,500 users with at
# least 60% of their ratings at 4 or 5. Among their 1,565,291 pairs with at least
# 20 co-rated items and a defined correlation:
#   - the median Pearson correlation is only 0.145;
#   - 23.19% of pairs are negatively correlated;
#   - only 3.60% have a correlation above 0.5;
#   - 17.65% of co-rated item comparisons differ by 2 or more points.
# So a shared tendency to rate highly does not imply shared preferences. This is
# evidence from a positively skewed subgroup, not from a truly J-shaped dataset,
# and correlations based on about 20 items are noisy.


# ===========================================================================
# Q1.2: constructed example (illustration only, NOT dataset records)
# ===========================================================================
A = pd.Series([5, 4, 2, 1], dtype=float)
B = pd.Series([1, 2, 4, 5], dtype=float)
raw_cosine = (A * B).sum() / (((A ** 2).sum() * (B ** 2).sum()) ** 0.5)
print("Mean A:", A.mean(), "| Mean B:", B.mean())
print(f"Pearson: {pearson(A, B):.4f}")
print(f"Raw cosine: {raw_cosine:.4f}")

# Mean-centred prediction for a new item I5 that B rates 5 (one neighbour)
s_ab, rating_b_new = pearson(A, B), 5
prediction = A.mean() + s_ab * (rating_b_new - B.mean()) / abs(s_ab)
print(f"Predicted rating of A for I5: {prediction:.2f}")

# --- Q1.2 Can two users have identical averages but opposite preferences? --
# YES. Constructed example (not dataset records):
#     User  I1 I2 I3 I4  Mean
#     A      5  4  2  1    3
#     B      1  2  4  5    3
# Mean-centred: A = (2, 1, -1, -2), B = (-2, -1, 1, 2).
#   Pearson  r_AB = (-4-1-1-4)/(sqrt(10) sqrt(10)) = -1
#   Cosine   cos(A,B) = (5+8+8+5)/(sqrt(46) sqrt(46)) = 26/46 = 0.565
#
# Implications for collaborative filtering:
# - Equal averages say nothing about agreement.
# - Raw cosine is positive (0.565) although preferences are exactly opposite, because
#   all ratings are positive numbers. It could wrongly select B as a neighbour of A.
# - Pearson (-1) detects the opposition. If B then rates a new item I5 with 5, a
#   signed mean-centred prediction gives 3 + (-1)(5 - 3)/|-1| = 1, not a high rating.
# - A system that keeps only positive neighbours would exclude B instead.
# A real case from Task 8: users 2556 and 4028 (means 3.49 and 3.50) have correlation
# -0.64 on 14 co-rated items.


# ===========================================================================
# Q1.3: is 5.0 from 2 users more reliable than 4.3 from 500 users?
# ===========================================================================
perfect = item_stats[item_stats["avg_rating"] == 5.0]
near_43 = item_stats[item_stats["avg_rating"].between(4.25, 4.35)]
most_rated_43 = near_43.sort_values("num_ratings", ascending=False).head(5)

print("Items averaging exactly 5.0:", len(perfect))
print("Largest number of ratings among them:", int(perfect["num_ratings"].max()))
print("\nMost-rated items averaging 4.25 to 4.35:")
display(most_rated_43.round(3))

# Effect of ONE additional rating of 1 on the two products in the question
sensitivity_q13 = pd.DataFrame([
    {"average": avg, "users": n_, "after_one_rating_of_1": (avg * n_ + 1) / (n_ + 1)}
    for avg, n_ in [(5.0, 2), (4.3, 500)]])
sensitivity_q13["drop"] = sensitivity_q13["average"] - sensitivity_q13["after_one_rating_of_1"]
sensitivity_q13.to_csv(RESULTS_DIR / "q1_3_one_extra_rating.csv", index=False)
perfect.to_csv(RESULTS_DIR / "q1_3_items_averaging_5.csv", index=False)
display(sensitivity_q13.round(3))

# Largest possible standard error: ratings in [1, 5] have standard deviation at most 2
se_bound = pd.DataFrame({"users": [2, 500]})
se_bound["max_standard_error"] = (5 - 1) / 2 / se_bound["users"] ** 0.5
se_bound.to_csv(RESULTS_DIR / "q1_3_standard_error_bound.csv", index=False)
display(se_bound.round(3))

# --- Q1.3 Is 5.0 from 2 users more reliable than 4.3 from 500 users? -------
# NO. A higher average is not higher reliability. The 4.3 average rests on far more
# evidence.
# - Sensitivity: one extra rating of 1 moves the first product from 5.0 to 3.667, but
#   the second only from 4.3 to 4.293.
# - Uncertainty: ratings between 1 and 5 have a standard deviation of at most 2, so
#   the standard error is at most 2/sqrt(500) = 0.089 for 500 ratings, against a
#   bound of 2/sqrt(2) = 1.41 for 2 ratings (assuming independent ratings from a
#   random sample). Two identical ratings show zero observed variance, which does not
#   mean certainty.
# - Our data: all 10 items averaging exactly 5.0 have at most 3 ratings, while items
#   averaging 4.25 to 4.35 include some with 3,428, 2,990 and 2,653 ratings.
#
# CAN be concluded: the first product has the higher observed average; the second
#   average is much more stable.
# CANNOT be concluded: which product is truly better, that the first is worse, or
#   that either group of raters represents all users. Who chose to rate (selection
#   bias) and how the 500 ratings are spread are unknown.


# ===========================================================================
# List every saved result file, then zip the folder
# ===========================================================================
print("\nSaved files in", RESULTS_DIR.resolve(), ":\n")
for file in sorted(RESULTS_DIR.iterdir()):
    print(" ", file.name)

_log_file.flush()
archive = shutil.make_archive(str(BASE_DIR / "section1_part1_results"), "zip", RESULTS_DIR)
print("\nZipped to:", archive)

_log_file.flush()
