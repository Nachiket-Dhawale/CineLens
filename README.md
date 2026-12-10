# CineLens 🎬

An **explainable** content-based movie recommender. Search a movie (or describe a mood) and
get 10 recommendations that tell you *why* they were chosen — shared genres, shared keywords,
same director, shared cast, and a per-field similarity bar.

> **Status:** 🚧 under construction. This README will be rewritten for recruiters once the
> pipeline is finished. Metrics shown here at the end will come straight from
> `reports/metrics.json` — nothing is estimated or invented.

---

## 1. Get the data (do this first)

**Dataset:** TMDB 5000 Movie Dataset — <https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata>

You need a free Kaggle account.

1. Open the link above and click **Download** (≈ 5 MB zip). Accept the terms if prompted.
2. Unzip it. You should get two files:
   - `tmdb_5000_movies.csv` (~4,803 rows)
   - `tmdb_5000_credits.csv` (~4,803 rows)
3. Put **both files directly** in `data/raw/`, so the tree looks like:

```
data/
└── raw/
    ├── tmdb_5000_movies.csv
    └── tmdb_5000_credits.csv
```

The filenames must match exactly — the loader in `src/cinelens/data.py` looks for these
names. `data/raw/` is gitignored, so the raw CSVs never get committed.

**Why two files?** Kaggle split the TMDB export in two because the credits table is large:
`tmdb_5000_movies.csv` has the movie itself (title, overview, genres, keywords, budget,
revenue, popularity, vote_average, vote_count, release_date...) and
`tmdb_5000_credits.csv` has the cast and crew. They share the `id` column, so we merge them
in Step 2.

---

## 2. Environment

Uses an existing Conda environment called `movierec` (Python 3.11). No venv.

```powershell
conda run -n movierec python --version          # should print Python 3.11.x
conda run -n movierec pip install -r requirements.txt
```

---

## 3. Run the pipeline

```powershell
conda run -n movierec python -m src.cinelens.export
```

Then open `web/index.html` in a browser.

---

## 4. Project layout

```
data/raw/            raw Kaggle CSVs (gitignored)
data/processed/      cleaned + parsed movies table
notebooks/           01_eda, 02_preprocessing, 03_similarity, 04_evaluation
src/cinelens/        final, importable logic
api/                 optional FastAPI service
web/                 static HTML/CSS/JS demo (works on GitHub Pages)
reports/             metrics.json + figures
tests/               pytest
docs/                MODEL_CARD.md
```

---

## 5. Results

_Filled in at the end, from `reports/metrics.json`._

---

## 6. Limitations

_Documented at the end — popularity bias, English-heavy data, cold start, no collaborative
signal, and the fact that TMDB has no user ratings so all recommendation metrics are
**proxies**, not accuracy._
