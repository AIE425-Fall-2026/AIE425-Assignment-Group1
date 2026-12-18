# AIE425 Assignment 1 - Shared utilities (utils/clustering.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Feature construction and standardisation for Section 3 K-means clustering.
# Features and standardisation parameters are derived from TRAINING observations
# only, as the assignment requires.
#
# Each eligible user (>= 2 training ratings, so the std is defined) gets:
#   X_u = [ mean rating, log(1 + number of ratings), rating standard deviation ]
# and each feature is Z-score normalised independently with the POPULATION std
# (divide by N), so no feature dominates the Euclidean distance used by K-means.

import numpy as np
import pandas as pd

FEATURE_COLS = ["mean_rating", "log_count", "rating_std"]


def build_user_features(training: pd.DataFrame, min_ratings: int = 2) -> pd.DataFrame:
    """Return a frame indexed by user_id with the three raw clustering features
    (and n_ratings), using training observations only."""
    g = training.groupby("user_id")["rating"]
    features = pd.DataFrame({
        "mean_rating": g.mean(),
        "n_ratings": g.size(),
        "rating_std": g.std(ddof=0),           # population std (divide by N)
    })
    eligible = features[features["n_ratings"] >= min_ratings].copy()
    eligible["log_count"] = np.log1p(eligible["n_ratings"])   # log(1 + n_u)
    return eligible[FEATURE_COLS + ["n_ratings"]]


def zscore_standardize(features: pd.DataFrame, cols=FEATURE_COLS):
    """Z-score each column independently (population std). Returns
    (Z ndarray, mu, sigma) so the same transform can be reapplied if needed."""
    X = features[cols].to_numpy(float)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)                       # population std (divide by N)
    sigma_safe = np.where(sigma == 0, 1.0, sigma)
    Z = (X - mu) / sigma_safe
    return Z, mu, sigma


def wcss(Z: np.ndarray, labels: np.ndarray, centroids: np.ndarray | None = None) -> float:
    """Within-cluster sum of squares for a labelling of Z (K-means objective).
    If centroids are not supplied they are taken as each cluster's mean."""
    total = 0.0
    for c in np.unique(labels):
        members = Z[labels == c]
        centre = members.mean(axis=0) if centroids is None else centroids[c]
        total += float(((members - centre) ** 2).sum())
    return total


def cluster_sizes(labels: np.ndarray, k: int | None = None) -> np.ndarray:
    """Number of users in each cluster."""
    k = (labels.max() + 1) if k is None else k
    return np.bincount(labels, minlength=k)


# ===========================================================================
# Hand-written K-means and silhouette score (NO scikit-learn)
# ---------------------------------------------------------------------------
# Section 3's clustering is implemented from scratch. `KMeans` runs Lloyd's
# algorithm (assign -> update) with k-means++ seeding and n_init random
# restarts, keeping the restart with the lowest within-cluster sum of squares
# (WCSS = inertia). `silhouette_score` computes the mean silhouette coefficient
# directly from pairwise Euclidean distances. Both are deterministic given
# random_state, so every script that reuses them rebuilds the identical
# clustering. The small call surface (fit_predict, .inertia_, .labels_,
# .cluster_centers_, silhouette_score(Z, labels)) matches the few scikit-learn
# features this project previously used.
# ===========================================================================
def _kmeans_plus_plus(Z, k, rng):
    """k-means++ seeding: spread the initial centres out, sampling each new one
    with probability proportional to its squared distance to the nearest centre."""
    n = Z.shape[0]
    centres = np.empty((k, Z.shape[1]), dtype=float)
    centres[0] = Z[int(rng.integers(n))]                 # first centre: uniform at random
    d2 = ((Z - centres[0]) ** 2).sum(axis=1)             # squared dist to nearest centre so far
    for c in range(1, k):
        total = d2.sum()
        if total == 0:                                   # all points coincide with a centre
            centres[c] = Z[int(rng.integers(n))]
        else:
            target = rng.random() * total                # roulette-wheel on squared distance
            idx = int(np.searchsorted(np.cumsum(d2), target))
            centres[c] = Z[min(idx, n - 1)]
        d2 = np.minimum(d2, ((Z - centres[c]) ** 2).sum(axis=1))
    return centres


def _lloyd(Z, centres, max_iter, tol):
    """One Lloyd run from given centres: alternate (1) assign each point to its
    nearest centre and (2) move each centre to its members' mean, until the
    labels stop changing or the centre shift falls below tol."""
    n, k = Z.shape[0], centres.shape[0]
    labels = None
    for _ in range(max_iter):
        d2 = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)   # n x k squared distances
        new_labels = d2.argmin(axis=1)                   # assignment step
        new_centres = centres.copy()
        for c in range(k):                               # update step
            in_c = new_labels == c
            if in_c.any():
                new_centres[c] = Z[in_c].mean(axis=0)
            else:                                        # empty cluster: reseat to the farthest point
                far = int(d2[np.arange(n), new_labels].argmax())
                new_centres[c] = Z[far]
                new_labels[far] = c
        shift = float(((new_centres - centres) ** 2).sum())
        centres = new_centres
        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            break                                        # converged: assignment stable
        labels = new_labels
        if shift <= tol:
            break                                        # converged: centres barely moved
    d2 = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    inertia = float(d2[np.arange(n), labels].sum())      # WCSS of the final labelling
    return labels, centres, inertia


class KMeans:
    """Minimal hand-written K-means, Lloyd's algorithm with k-means++ seeding."""

    def __init__(self, n_clusters, random_state=0, n_init=10, max_iter=300, tol=1e-4):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol

    def fit_predict(self, Z):
        Z = np.asarray(Z, dtype=float)
        tol = self.tol * float(Z.var(axis=0).mean())     # scale tol by data variance (as sklearn does)
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31 - 1, size=self.n_init)
        best = None
        for s in seeds:                                  # n_init independent restarts
            rng = np.random.default_rng(int(s))
            centres0 = _kmeans_plus_plus(Z, self.n_clusters, rng)
            labels, centres, inertia = _lloyd(Z, centres0, self.max_iter, tol)
            if best is None or inertia < best[2]:        # keep the lowest-WCSS restart
                best = (labels, centres, inertia)
        self.labels_, self.cluster_centers_, self.inertia_ = best
        return self.labels_

    def fit(self, Z):
        self.fit_predict(Z)
        return self


def silhouette_score(Z, labels):
    """Mean silhouette coefficient over all points, from Euclidean distances:
    s(i) = (b - a) / max(a, b), where a = mean distance from point i to the
    other members of its own cluster and b = the smallest mean distance from i
    to any other cluster. Points in singleton clusters score 0. This reproduces
    sklearn.metrics.silhouette_score with metric='euclidean'."""
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    n = len(labels)
    clusters = np.unique(labels)
    col = {c: j for j, c in enumerate(clusters)}
    own = np.array([col[l] for l in labels])
    sizes = np.array([int((labels == c).sum()) for c in clusters])
    sq = (Z ** 2).sum(axis=1)
    mean_to = np.empty((n, len(clusters)), dtype=float)   # mean dist from each point to each cluster
    for j, c in enumerate(clusters):
        M = Z[labels == c]
        d2 = sq[:, None] + (M ** 2).sum(axis=1)[None, :] - 2.0 * (Z @ M.T)
        mean_to[:, j] = np.sqrt(np.maximum(d2, 0.0)).mean(axis=1)
    idx = np.arange(n)
    own_size = sizes[own]
    a = mean_to[idx, own] * own_size / np.maximum(own_size - 1, 1)   # drop the point's own 0 distance
    other = mean_to.copy()
    other[idx, own] = np.inf                              # exclude the own cluster from the b search
    b = other.min(axis=1)
    denom = np.maximum(a, b)
    sil = np.where(denom > 0, (b - a) / denom, 0.0)
    sil[own_size <= 1] = 0.0                              # singleton clusters contribute 0
    return float(sil.mean())
