# AIE425 Assignment 1 - Shared utilities (utils/io_utils.py)
# Group 1 - Track D (Whole Group)
#   Member 1: Mazen Hossam          ID: 221100514
#   Member 2: Ahmed Wael Tayea      ID: B2000006
#   Member 3: Ibrahim El Gaaly      ID: A20000011
#
# Data loading and console logging helpers used across all three sections.

import sys
from pathlib import Path

import pandas as pd

from .config import dataset_dir

# Columns the loader standardises to across the whole project.
_RENAME = {"userId": "user_id", "movieId": "item_id"}


def load_ratings(validate: bool = True) -> pd.DataFrame:
    """Load ratings.csv and return a frame with columns
    [user_id, item_id, rating, timestamp].

    Missing ratings are simply absent rows; they are NEVER filled with zeros.
    With validate=True the loader asserts there are no duplicate (user, item)
    pairs and that every rating is an integer in 1..5.
    """
    path = dataset_dir() / "ratings.csv"
    ratings = pd.read_csv(path).rename(columns=_RENAME)
    keep = [c for c in ("user_id", "item_id", "rating", "timestamp") if c in ratings.columns]
    ratings = ratings[keep]
    if validate:
        assert not ratings.duplicated(["user_id", "item_id"]).any(), "duplicate user-item pairs"
        assert ratings["rating"].isin([1, 2, 3, 4, 5]).all(), "ratings outside 1..5"
    return ratings


def load_movies() -> pd.DataFrame:
    """Load movies.csv with columns [item_id, title, genres] (genres if present)."""
    path = dataset_dir() / "movies.csv"
    movies = pd.read_csv(path).rename(columns=_RENAME)
    return movies


def load_users() -> pd.DataFrame:
    """Load users.csv (demographics) with user_id standardised."""
    path = dataset_dir() / "users.csv"
    return pd.read_csv(path).rename(columns=_RENAME)


class Tee:
    """Mirror everything printed to stdout into a log file as well, so every
    section can save a `*_console_output.txt` alongside its result tables."""

    def __init__(self, log_path: Path):
        self._log = open(log_path, "w", encoding="utf-8")
        self._stdout = sys.__stdout__

    def write(self, text):
        self._stdout.write(text)
        self._log.write(text)
        return len(text)

    def flush(self):
        self._stdout.flush()
        self._log.flush()

    def close(self):
        self._log.close()


def tee_stdout(log_path: Path) -> Tee:
    """Redirect stdout through a Tee writing to `log_path`; return the Tee."""
    tee = Tee(Path(log_path))
    sys.stdout = tee
    try:                                  # print math symbols on a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    return tee
