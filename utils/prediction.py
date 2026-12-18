# AIE425 Assignment 1 - Shared utilities (utils/prediction.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Neighbourhood prediction equations for user-based and item-based CF.
# Only neighbours with USABLE evidence (defined, positive similarity that rated
# the target) contribute. If no such neighbour exists the prediction is missing
# (NaN) and is reported as uncovered, never silently replaced by a mean.

import math

import numpy as np

from .config import RATING_MAX, RATING_MIN
from .similarity import is_usable


def _clip(value: float) -> float:
    """Clip a prediction to the 1..5 rating range."""
    return min(RATING_MAX, max(RATING_MIN, value))


def predict_user_based(neighbours, user_mean: float, centered: bool = True) -> float:
    """User-based neighbourhood prediction.

    `neighbours` is an iterable of (similarity, neighbour_rating, neighbour_mean)
    for the top-k positive neighbours that rated the target item.

    centered=False : raw weighted average       sum(s * r_v) / sum(s)
    centered=True  : mean-centred form          mean_u + sum(s * (r_v - mean_v)) / sum(s)
    Returns NaN when there is no usable neighbour or the weights sum to 0.
    """
    num = den = 0.0
    used = 0
    for sim, rating, nb_mean in neighbours:
        if not is_usable(sim) or sim <= 0:
            continue
        num += sim * (rating - nb_mean) if centered else sim * rating
        den += sim
        used += 1
    if used == 0 or den == 0:
        return float("nan")
    pred = (user_mean + num / den) if centered else (num / den)
    return _clip(pred)


def predict_item_based(neighbours, user_mean: float) -> float:
    """Item-based prediction for user u on item i:
        mean_u + sum(adjcos(i, j) * (r_uj - mean_u)) / sum(adjcos(i, j))
    over the user's rated items j most similar (positive) to i.

    `neighbours` is an iterable of (similarity, user_rating_on_j). Returns NaN
    when no usable neighbour exists or the weights sum to 0.
    """
    num = den = 0.0
    used = 0
    for sim, rating in neighbours:
        if not is_usable(sim) or sim <= 0:
            continue
        num += sim * (rating - user_mean)
        den += sim
        used += 1
    if used == 0 or den == 0:
        return float("nan")
    return _clip(user_mean + num / den)


def top_k_neighbours(candidates, k: int):
    """Select the top-k by similarity from an iterable of (similarity, *payload)
    tuples, keeping only defined POSITIVE similarities. Ties are broken on the
    similarity rounded to 12 decimals (descending) then the remaining payload,
    so the selection is reproducible."""
    usable = [c for c in candidates if is_usable(c[0]) and c[0] > 0]
    usable.sort(key=lambda c: (-round(c[0], 12),) + tuple(c[1:]))
    return usable[:k]
