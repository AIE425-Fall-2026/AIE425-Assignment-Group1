# AIE425 Assignment 1 - Shared utilities (utils/similarity.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# The similarity measures used across Section 1 and Section 2, implemented from
# their mathematical definitions (no library similarity functions). Every
# measure operates on the CO-RATED items / COMMON raters only.
#
# Centering conventions (stated so comparisons stay consistent):
#   * mean-centered cosine : subtract each user's OVERALL training mean.
#   * Pearson              : subtract each user's mean over the CO-RATED items.
#   * adjusted cosine      : subtract each user's OVERALL training mean (item-item).
#
# Undefined cases (too few common items, or a constant centered vector giving a
# zero denominator) return NaN. They must NOT be silently turned into 0.

import math

import numpy as np

from .config import MIN_COMMON

NAN = float("nan")


def _as_array(values):
    return np.asarray(list(values), dtype=float)


def raw_cosine(ra, rb) -> float:
    """Raw cosine of two equal-length co-rated rating vectors."""
    ra, rb = _as_array(ra), _as_array(rb)
    if len(ra) < MIN_COMMON:
        return NAN
    denom = math.sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb) / denom if denom > 0 else NAN


def mean_centered_cosine(ra, rb, mean_a: float, mean_b: float) -> float:
    """Cosine after subtracting each user's OVERALL mean (mean_a, mean_b)."""
    ra, rb = _as_array(ra), _as_array(rb)
    if len(ra) < MIN_COMMON:
        return NAN
    da, db = ra - mean_a, rb - mean_b
    denom = math.sqrt(float(da @ da) * float(db @ db))
    return float(da @ db) / denom if denom > 0 else NAN


def pearson(ra, rb) -> float:
    """Pearson correlation: cosine after subtracting the mean over the CO-RATED
    items of each vector."""
    ra, rb = _as_array(ra), _as_array(rb)
    if len(ra) < MIN_COMMON:
        return NAN
    da, db = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float(da @ da) * float(db @ db))
    return float(da @ db) / denom if denom > 0 else NAN


def adjusted_cosine(ci, cj) -> float:
    """Adjusted cosine for item-item similarity, given the already
    user-mean-centered ratings of two items over their common raters."""
    ci, cj = _as_array(ci), _as_array(cj)
    if len(ci) < MIN_COMMON:
        return NAN
    denom = math.sqrt(float(ci @ ci) * float(cj @ cj))
    return float(ci @ cj) / denom if denom > 0 else NAN


def jaccard(items_a, items_b) -> float:
    """Jaccard similarity of two users' SETS of rated items (ignores ratings)."""
    a, b = set(items_a), set(items_b)
    union = a | b
    return len(a & b) / len(union) if union else NAN


def significance_discount(sim: float, n_common: int, beta: int) -> float:
    """Significance weighting (discount factor): DS = sim * min(n, beta) / beta.

    Pairs with fewer than `beta` co-rated items are shrunk towards 0, so a high
    similarity resting on little evidence loses influence. NaN similarities stay
    NaN."""
    if sim is None or (isinstance(sim, float) and math.isnan(sim)) or beta <= 0:
        return NAN if sim is None else sim
    return sim * min(n_common, beta) / beta


def is_usable(sim) -> bool:
    """True if a similarity is defined (not None / NaN)."""
    return sim is not None and not (isinstance(sim, float) and math.isnan(sim))
