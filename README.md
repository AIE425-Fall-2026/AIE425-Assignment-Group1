# AIE425 Intelligent Recommender Systems — Assignment 1
### Neighborhood and Clustering-Based Collaborative Filtering Under Real-World Constraints

Fall Semester 2026–2027 · Group 1

This repository contains the full, reproducible implementation for Assignment 1:
a statistical study of rating reliability (Section 1), neighborhood-based
collaborative filtering with significance weighting (Section 2), and
clustering-based CF with a computational-cost analysis (Section 3). Every
numerical result in the report is produced by the Python code here.

---

## Group members and responsibilities

| Track | Member | Student ID | Parts led |
|-------|--------|-----------|-----------|
| A | Mazen Hossam | 221100514 | Section 1 Part 1; Section 3 Part 3 |
| B | Ahmed Wael Tayea | B2000006 | Section 1 Part 2; Section 3 Part 2 |
| C | Ibrahim El Gaaly | A20000011 | Section 2 Part 1; Section 3 Part 1 |
| D | Whole group | — | Section 2 Part 2; Section 3 Part 4; integration, formatting, `utils/`, final upload |

> Each submitted `.py` file also carries its author's name and ID in a header comment.

---

## Dataset

**Name:** MovieLens 1M (ML-1M)

**Primary source (used here):** <https://www.kaggle.com/datasets/shikharg97/movielens-1m>
**Original publisher:** GroupLens Research — <https://grouplens.org/datasets/movielens/>

The Kaggle mirror ships the three MovieLens files already converted to CSV
(`ratings.csv`, `movies.csv`, `users.csv`), which is why this project reads CSV
rather than the original `::`-delimited `.dat` files.

### Statistics (computed from the shipped `ratings.csv`)

| Property | Value | Minimum required | Met? |
|----------|------:|-----------------:|:---:|
| Users | 6,040 | 1,000 |
| Items (rated movies) | 3,706 | 500 | 
| Observed ratings | 1,000,209 | 100,000 | 
| Rating scale | 1–5 integers | numeric, convertible to 1–5 | 
| Density | 4.47 % | — | — |
| Sparsity | 95.53 % | matrix must contain missing entries | 

Density and sparsity follow the assignment definition with `m = 6040`,
`n = 3706`, `N_r = 1,000,209`:
`Density = N_r / (m·n) × 100`, `Sparsity = (1 − N_r/(m·n)) × 100`.
Missing ratings are **absent entries**, never zeros.

### Dataset files

| File | Columns |
|------|---------|
| `ratings.csv` | `userId, movieId, rating, timestamp` |
| `movies.csv`  | `movieId, title, genres` |
| `users.csv`   | `userId, gender, age, occupation, zip` |

The code standardises `userId → user_id` and `movieId → item_id` on load.

### How to download the dataset

1. Open <https://www.kaggle.com/datasets/shikharg97/movielens-1m> (a free Kaggle
   account is required) and click **Download**.
2. Unzip it and place `ratings.csv`, `movies.csv`, `users.csv` inside the
   `dataset/` folder at the root of this repository (see **Dataset placement**
   below). The dataset is included in the submission ZIP, so this step is only
   needed when cloning a fresh copy of the repository.

---

## Repository structure

```
AIE425-Assignment-Group1/
├── dataset/                               # ratings.csv, movies.csv, users.csv
├── section1_statistical_analysis/
│   ├── section1_part1.py                  # Part 1: rating distribution & user behavior
│   └── section1_part2.py                  # Part 2: co-rating evidence & similarity reliability
├── section2_neighborhood_cf/
│   ├── user_based/
│   │   ├── section2_part1_case_study1.py  # CS1: similarity ranking reversal
│   │   └── section2_part1_case_study3.py  # CS3: neighborhood size k vs prediction quality
│   ├── item_based/
│   │   └── section2_part2_case_study1.py  # CS1: adjusted cosine & item relationships
│   ├── significance_weighting/
│   │   ├── section2_part1_case_study2.py  # CS2: the discount factor (user-based)
│   │   └── section2_part2_case_study2.py  # CS2: item-based significance weighting
│   └── Section_TWO_Consolidated_Comparison_and_Final_Recommendation.py
├── section3_clustering_cf/
│   ├── kmeans/section3_part1.py           # Part 1: clustering quality vs recommendation quality
│   ├── neighbor_preservation/section3_part2.py  # Part 2: the missing-neighbor problem
│   └── complexity/section3_part3.py       # Part 3: computational complexity challenge
├── utils/                                 # shared, reusable building blocks (see below)
├── results/                               # all generated tables, plots, logs, saved matrices
├── report/                               # written report (PDF + Word) — add before submission
├── README.md
└── requirements.txt
```

> The folder names follow the assignment specification exactly
> (`section1_statistical_analysis`, `section3_clustering_cf`, and the lowercase
> `user_based` / `item_based` / `significance_weighting`).

---

## Environment setup

All code is written in **Python** and developed in **Visual Studio Code**. It was
last run with **Python 3.14** on Windows; any **Python 3.10+** works.



Dependencies: `numpy`, `pandas`, `scipy`, `matplotlib`. The core mathematics
(similarity, significance weighting, prediction, WCSS, MAE/RMSE/coverage, and —
in Section 3 — the **K-means clustering and the silhouette score**) is
implemented by us from scratch; libraries are used only for data handling and
plotting. No `scikit-learn` is required: K-means (Lloyd's algorithm with
k-means++ seeding and `n_init` restarts) and the silhouette coefficient are
hand-written in each Section 3 script and in `utils/clustering.py`.

### Dataset placement (please read)

All code uses **relative paths only** — nothing depends on a machine-specific
location, so the project runs unchanged after cloning.

* **Section 1** reads the CSVs from the repository's `dataset/` folder
  (`BASE_DIR.parent / "dataset"`, relative to each script).
* **Section 2 and Section 3** locate the dataset automatically: they walk up from
  the script until they find a `dataset/ratings.csv`. The shipped `dataset/`
  folder satisfies this on every system: the loader tries the lowercase
  `dataset/` first, so it works on both case-insensitive (Windows) and
  case-sensitive (Linux/macOS) file systems.
* The reusable loader in `utils/` also resolves the dataset relatively, so new
  code can simply use `from utils import load_ratings`.

---

## How to run

Run from the repository root with the virtual environment active. Each script is
self-contained, prints its progress, mirrors the console into a
`*_console_output.txt` log, and writes its tables/plots to a `results/` subfolder.

**Run Section 1 Part 1 first** — Part 2 reuses the rating matrix and indices it
saves. The remaining scripts each rebuild the fixed split from `ratings.csv`, so
they can be run in any order (run the consolidated comparison last).

# Section 1 — Statistical Analysis
py -3 section1_statistical_analysis\section1_part1.py
py -3 section1_statistical_analysis\section1_part2.py

# Section 2 — Neighborhood-Based CF
py -3 section2_neighborhood_cf\user_based\section2_part1_case_study1.py
py -3 section2_neighborhood_cf\significance_weighting\section2_part1_case_study2.py
py -3 section2_neighborhood_cf\user_based\section2_part1_case_study3.py
py -3 section2_neighborhood_cf\item_based\section2_part2_case_study1.py
py -3 section2_neighborhood_cf\significance_weighting\section2_part2_case_study2.py
py -3 section2_neighborhood_cf\Section_TWO_Consolidated_Comparison_and_Final_Recommendation.py

# Section 3 — Clustering-Based CF
py -3 section3_clustering_cf\kmeans\section3_part1.py
py -3 section3_clustering_cf\neighbor_preservation\section3_part2.py
py -3 section3_clustering_cf\complexity\section3_part3.py
```

(`py -3` is the Windows launcher; use `python` inside an activated venv on any OS.)

ML-1M has one million ratings, so the similarity-heavy scripts take a few minutes
each; this is expected.

---

## Reproducibility

* A single fixed random seed, **425**, is used for every data split, every
  target-user / target-item draw, and every K-means run.
* **Data split:** 20 % of observations are held out as a fixed test set (keeping
  every user and item represented in training), then 20 % of the remainder is
  held out as validation, leaving a 64 % fit / 16 % validation / 20 % test
  division. `training` = fit + validation (80 %) is used for similarities.
* **Target users:** the 30 users with ≥ 20 training and ≥ 10 test ratings,
  drawn 10 each from low-, medium- and high-activity thirds.
* MAE and RMSE are computed **only** on test pairs that received a prediction;
  **coverage is reported separately**, so methods are never ranked by error
  alone. Undefined similarities and missing predictions are handled explicitly
  and never silently converted to 0.
* Intermediate values keep full precision; displayed numbers are rounded to two
  decimals.

---

## `utils/` — shared building blocks

A small package that centralises everything the three sections have in common,
so each computes it the same way and results stay comparable.

| Module | Contents |
|--------|----------|
| `config.py` | Seed (425), thresholds, β / k / K sweeps, and **relative** path resolution (`find_project_root`, `dataset_dir`, `results_dir`). |
| `io_utils.py` | `load_ratings` / `load_movies` / `load_users`, and `tee_stdout` console-logging. |
| `splitting.py` | The fixed seed-425 split (`make_split`, `split_frames`) and `select_target_users` / `select_target_items`. |
| `similarity.py` | `raw_cosine`, `mean_centered_cosine`, `pearson`, `adjusted_cosine`, `jaccard`, and `significance_discount` (DS = sim · min(n, β)/β). |
| `prediction.py` | `predict_user_based`, `predict_item_based`, `top_k_neighbours` (predictions clipped to 1–5). |
| `metrics.py` | `mae`, `rmse`, `coverage`, and a combined `evaluate`. |
| `clustering.py` | `build_user_features` `[mean, log(1+n), std]`, `zscore_standardize`, `wcss`, `cluster_sizes`, and the hand-written `KMeans` (Lloyd + k-means++, `n_init` restarts) and `silhouette_score`. |

Example:

```python
import sys; from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))   # reach the repo root
from utils import load_ratings, make_split, select_target_users, evaluate

ratings = load_ratings()
data = make_split(ratings)                 # adds a 'split' column (seed 425)
targets = select_target_users(data)        # the 30 target users
```

---

## Generated outputs (maps to the required results R1–R10)

Running the scripts fills `results/` with the consolidated evidence the
assignment asks for:

| Output | Where |
|--------|-------|
| R1 — Dataset profile (stats, sparsity, rating distribution) | `results/section1_part1/` |
| R2 — Similarity counterexamples | `results/section1_part2/` |
| R3 — User-based CF (predictions, MAE/RMSE, coverage) | `results/section2_part1_cs1/`, `.../cs3/` |
| R4 — Significance weighting (results across β) | `results/section2_part1_cs2/` |
| R5 — Item-based CF (adjusted cosine, comparison to user CF) | `results/section2_part2_cs1/`, `.../cs2/` |
| R6 — K-means evaluation (WCSS, silhouette, cluster sizes) | `results/section3_part1/` |
| R7 — Neighbor preservation (preserved/excluded neighbors) | `results/section3_part2/` |
| R8 — Computational efficiency (comparison counts, runtime, memory) | `results/section3_part3/` |
| R9 — Final comparison under consistent evaluation | `results/section2_consolidated/` |
| R10 — Final recommendation | consolidated results + report |

Each subfolder also contains a `*_console_output.txt` log; plots are saved as
`.png`.

> Section 1 scripts write under `section1_statistical_analysis/results/`. Copy those
> subfolders into the root `results/` so every output sits in one place before
> zipping the submission.

---

## Academic integrity and AI assistance

AI assistants (e.g. ChatGPT, Claude, Copilot) were used for learning, debugging,
and drafting documentation, and this use is acknowledged in the dedicated
section of the written report. The group remains responsible for the correctness,
originality and reproducibility of the implementation, and each member can
explain the algorithms and findings associated with their track.

---

## Submission checklist

- [ ] Run all scripts top to bottom and confirm `results/` is fully populated.
- [ ] Add the written report (PDF + Word) under `report/`.
- [ ] Zip as `AIE425_Assignment_Group1.zip` and submit on CANVAS; push the
      public repo `AIE425-Assignment-Group1` and add the instructor & TA.
