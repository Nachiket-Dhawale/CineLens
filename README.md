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

#### Verified file fingerprints

Every number in this repo was computed from files matching these SHA-256 hashes. Run
`Get-FileHash data/raw/tmdb_5000_movies.csv -Algorithm SHA256` to confirm yours match.

| File | Size | SHA-256 |
|---|---|---|
| `tmdb_5000_movies.csv` | 5,698,602 bytes | `1E0584A8DD374120E4ED4F2B81F0D2BD0EB95A554708E4A350D00ED5C46D2825` |
| `tmdb_5000_credits.csv` | 40,044,293 bytes | `9D0050599FF88D40366C4841204B1489862BCA346BFA46C20B05A65D14508435` |

Verified shape: **4,803 movie rows × 20 columns**, **4,803 credit rows × 4 columns**, and the
`id`/`movie_id` sets match exactly (4,803/4,803). Faster mirror used during development:
`https://github.com/DishaBasu/MOVIE_LENS` — bit-identical to a second independent mirror,
so the data is the authentic Kaggle export. Prefer the Kaggle link above when you can.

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
# 1. build the cleaned table -> data/processed/movies.csv
conda run -n movierec python -m src.cinelens.data

# 2. precompute top-20 neighbours + export web/data/*.json (takes ~2 minutes)
conda run -n movierec python -m src.cinelens.export
```

Serve the static site over HTTP — browsers block `fetch()` from `file://` pages, so opening
`web/index.html` directly will show a loading error:

```powershell
conda run -n movierec python -m http.server 8000 --directory web
```

Then open <http://localhost:8000> (or the deployed GitHub Pages URL), search a film, and try
`?movie=Inception` for a shareable link.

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
