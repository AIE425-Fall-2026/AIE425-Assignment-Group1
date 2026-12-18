# AIE425 Assignment 1 - Shared utilities (utils/splitting.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# The ONE fixed data split (seed 425) and the target-user / target-item draws.
# Every section reuses exactly this procedure so all methods are compared on the
# same training, validation and test observations.
#
# Split procedure (assignment Section 2.3):
#   * Sort ratings by (user_id, item_id) for a deterministic starting order.
#   * Hold out 20% of all observations as the test set, keeping at least one
#     rating of every user and every item in the training portion.
#   * Hold out 20% of the REMAINING observations as validation.
#   * training = everything that is not test (80%); fit = train only (64%).
#   * Missing ratings are never treated as zeros.

import numpy as np
import pandas as pd

from .config import (MIN_TEST_RATINGS, MIN_TRAIN_RATINGS, N_TARGETS_PER_ACTIVITY,
                     SEED, TEST_FRACTION, VALIDATION_FRACTION)


def hold_out(frame: pd.DataFrame, n_out: int, rng: np.random.Generator) -> list:
    """Pick `n_out` row labels at random while keeping at least one row of every
    user and every item behind (so no user/item disappears from training)."""
    order = frame.index.to_numpy()[rng.permutation(len(frame))]
    shuffled = frame.loc[order]
    protected = (set(shuffled.drop_duplicates("user_id").index) |
                 set(shuffled.drop_duplicates("item_id").index))
    free = [i for i in order if i not in protected]
    return free[:n_out]


def make_split(ratings: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return a copy of `ratings` with a `split` column of
    {"train", "validation", "test"} produced by the fixed seed-425 procedure."""
    data = ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)

    test_rows = hold_out(data, round(TEST_FRACTION * len(data)), rng)
    remaining = data.drop(test_rows)
    valid_rows = hold_out(remaining, round(VALIDATION_FRACTION * len(remaining)), rng)

    data["split"] = "train"
    data.loc[test_rows, "split"] = "test"
    data.loc[valid_rows, "split"] = "validation"
    return data


def split_frames(data: pd.DataFrame):
    """Convenience views over a frame carrying a `split` column.

    Returns (training, fit, validation, test):
      training  = train + validation (80%)  -> used to compute similarities
      fit       = train only         (64%)  -> used to tune parameters
      validation                     (16%)
      test                           (20%)
    """
    training = data[data["split"] != "test"]
    fit = data[data["split"] == "train"]
    validation = data[data["split"] == "validation"]
    test = data[data["split"] == "test"]
    return training, fit, validation, test


def user_activity_table(data: pd.DataFrame) -> pd.DataFrame:
    """Per-user counts of fit / training / test ratings (index = user_id)."""
    training, fit, _, test = split_frames(data)
    return pd.DataFrame({
        "fit_ratings": fit.groupby("user_id").size(),
        "train_ratings": training.groupby("user_id").size(),
        "test_ratings": test.groupby("user_id").size(),
    }).fillna(0).astype(int)


def select_target_users(data: pd.DataFrame, seed: int = SEED,
                        per_group: int = N_TARGETS_PER_ACTIVITY) -> list:
    """Choose target users exactly as the assignment specifies: eligible users
    (>= 20 fit ratings and >= 10 test ratings) are split into low/medium/high
    activity thirds and `per_group` are drawn at random (seed 425) from each,
    giving 30 target users covering the activity range."""
    users = user_activity_table(data)
    eligible = users[(users["fit_ratings"] >= MIN_TRAIN_RATINGS) &
                     (users["test_ratings"] >= MIN_TEST_RATINGS)].copy()
    eligible["activity"] = pd.qcut(eligible["train_ratings"].rank(method="first"), 3,
                                   labels=["low", "medium", "high"])
    rng = np.random.default_rng(seed)
    targets = []
    for level in ["low", "medium", "high"]:
        pool = eligible.index[eligible["activity"] == level].to_numpy()
        targets.extend(int(u) for u in sorted(rng.choice(pool, size=per_group, replace=False)))
    return targets


def select_target_items(data: pd.DataFrame, seed: int = SEED, per_group: int = 10,
                        frequent_min: int = 800, infreq_lo: int = 30, infreq_hi: int = 60) -> list:
    """Choose target items for item-based CF: `per_group` frequently rated items
    (>= frequent_min training raters) and `per_group` infrequently rated items
    (infreq_lo..infreq_hi training raters), drawn with seed 425."""
    training, _, _, _ = split_frames(data)
    counts = training.groupby("item_id").size()
    frequent = counts.index[counts >= frequent_min].to_numpy()
    infrequent = counts.index[(counts >= infreq_lo) & (counts <= infreq_hi)].to_numpy()
    rng = np.random.default_rng(seed)
    freq_targets = sorted(int(i) for i in rng.choice(frequent, per_group, replace=False))
    infreq_targets = sorted(int(i) for i in rng.choice(infrequent, per_group, replace=False))
    return freq_targets + infreq_targets
