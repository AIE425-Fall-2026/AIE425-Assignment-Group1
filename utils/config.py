# AIE425 Assignment 1 - Shared utilities (utils/config.py)
# Group 1 - Track D (Whole Group: integration, formatting, shared code)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Project-wide constants and RELATIVE path resolution. Every path used by the
# assignment is derived from the project root, which is located by walking up
# from this file, so nothing here depends on an absolute path such as C:\...
# (the assignment forbids absolute paths in submitted code).

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility: the assignment fixes a single random seed of 425 for every
# split, every target-user / target-item draw and every K-means run.
# ---------------------------------------------------------------------------
SEED = 425

# Similarity needs at least this many co-rated items / common raters to be
# defined. Fewer than this -> the similarity is left UNDEFINED (NaN), never 0.
MIN_COMMON = 2

# The 1-5 rating scale predictions are clipped to.
RATING_MIN = 1.0
RATING_MAX = 5.0

# Split fractions: 20% test, then 20% of the remaining 80% as validation.
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.20

# Target-user selection thresholds (primary experiments): a target user needs
# at least 20 training ratings and 10 eligible test ratings, and 30 users are
# chosen (10 each from low-, medium- and high-activity groups).
MIN_TRAIN_RATINGS = 20
MIN_TEST_RATINGS = 10
N_TARGETS_PER_ACTIVITY = 10          # -> 30 target users in total

# Significance-weighting (discount) thresholds tested in Section 2.
BETAS = (5, 10, 20, 40)

# Neighbourhood sizes swept for user- and item-based CF.
NEIGHBOURHOOD_SIZES = (5, 10, 20, 40)
DEFAULT_K = 10                       # default neighbourhood size

# K-means cluster counts swept in Section 3, and the configuration the later
# parts build on (Part 2 / Part 3 use K = 10).
CLUSTER_SIZES = (5, 10, 15, 20, 30, 50)
CHOSEN_K = 10

# ---------------------------------------------------------------------------
# Path resolution (all relative to the project root)
# ---------------------------------------------------------------------------
# Name of the dataset folder on disk. The repository ships it in lowercase as
# "dataset", so the code runs unchanged on case-sensitive (Linux) and
# case-insensitive (Windows) file systems.
_DATASET_DIR_NAMES = ("dataset",)


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: this file) until the folder that holds the
    dataset is found, and return it. Falls back to two levels up from utils/."""
    start = (start or Path(__file__)).resolve()
    for base in (start, *start.parents):
        for name in _DATASET_DIR_NAMES:
            if (base / name / "ratings.csv").exists():
                return base
    # Fallback: utils/ sits directly under the project root.
    return Path(__file__).resolve().parent.parent


def dataset_dir(root: Path | None = None) -> Path:
    """Return the dataset folder (whichever casing exists on disk)."""
    root = root or find_project_root()
    for name in _DATASET_DIR_NAMES:
        if (root / name).exists():
            return root / name
    return root / "dataset"


def results_dir(name: str = "", root: Path | None = None) -> Path:
    """Return <root>/results[/name], creating it if necessary."""
    root = root or find_project_root()
    path = root / "results"
    if name:
        path = path / name
    path.mkdir(parents=True, exist_ok=True)
    return path
