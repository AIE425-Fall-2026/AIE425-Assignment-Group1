# AIE425 Assignment 1 - Shared utilities package (utils/__init__.py)
# Group 1 - Track D (Whole Group: integration, formatting, shared code)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Reusable building blocks shared by Section 1, Section 2 and Section 3. These
# centralise the single fixed data split (seed 425), the similarity measures,
# the prediction equations, the evaluation metrics and the clustering features,
# so every section computes them the same way and results stay comparable.
#
# The essential mathematical operations (similarity, discounting, prediction,
# WCSS, K-means clustering and the silhouette score) are implemented here from
# their definitions; only data handling and plotting rely on libraries.
#
# Usage from a section script (utils/ sits at the project root):
#     import sys
#     from pathlib import Path
#     sys.path.append(str(Path(__file__).resolve().parents[?]))  # reach the root
#     from utils import load_ratings, make_split, select_target_users
#     from utils import raw_cosine, mean_centered_cosine, pearson, adjusted_cosine
#     from utils import predict_user_based, predict_item_based, evaluate

from .config import (BETAS, CHOSEN_K, CLUSTER_SIZES, DEFAULT_K, MIN_COMMON,
                     NEIGHBOURHOOD_SIZES, RATING_MAX, RATING_MIN, SEED,
                     dataset_dir, find_project_root, results_dir)
from .io_utils import Tee, load_movies, load_ratings, load_users, tee_stdout
from .splitting import (hold_out, make_split, select_target_items,
                        select_target_users, split_frames, user_activity_table)
from .similarity import (adjusted_cosine, is_usable, jaccard,
                         mean_centered_cosine, pearson, raw_cosine,
                         significance_discount)
from .prediction import predict_item_based, predict_user_based, top_k_neighbours
from .metrics import coverage, evaluate, mae, rmse
from .clustering import (FEATURE_COLS, KMeans, build_user_features,
                         cluster_sizes, silhouette_score, wcss,
                         zscore_standardize)

__all__ = [
    # config
    "SEED", "MIN_COMMON", "RATING_MIN", "RATING_MAX", "BETAS", "DEFAULT_K",
    "NEIGHBOURHOOD_SIZES", "CLUSTER_SIZES", "CHOSEN_K",
    "find_project_root", "dataset_dir", "results_dir",
    # io
    "load_ratings", "load_movies", "load_users", "Tee", "tee_stdout",
    # splitting
    "hold_out", "make_split", "split_frames", "user_activity_table",
    "select_target_users", "select_target_items",
    # similarity
    "raw_cosine", "mean_centered_cosine", "pearson", "adjusted_cosine",
    "jaccard", "significance_discount", "is_usable",
    # prediction
    "predict_user_based", "predict_item_based", "top_k_neighbours",
    # metrics
    "mae", "rmse", "coverage", "evaluate",
    # clustering
    "build_user_features", "zscore_standardize", "wcss", "cluster_sizes",
    "FEATURE_COLS", "KMeans", "silhouette_score",
]
