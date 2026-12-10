# CineLens 🎬

An **explainable** content-based movie recommender. Search a movie and get 10 recommendations
that tell you *why* they were chosen — shared genres, shared keywords, same director, shared
cast, and a per-field similarity bar.

> **Status:** ✅ complete pipeline (Steps 0–9 + evaluation). Every number in §5 is copied from
> `reports/metrics.json`, computed by `src/cinelens/evaluate.py` — nothing is estimated or
> invented. TMDB has no user ratings, so all quality numbers are **proxies** (see §5–6),
> never "accuracy".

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

# 3. save the fitted model artifact + run the test suite
conda run -n movierec python -m src.cinelens.artifacts
conda run -n movierec python -m pytest -q

# 4. recompute evaluation metrics -> reports/metrics.json (~2 minutes)
conda run -n movierec python -m src.cinelens.evaluate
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
notebooks/           01_eda · 02_preprocessing (merge/parse/text) · 03_features (soup)
                     04_similarity (TF-IDF/cosine) · 05_recommend · 06_export
                     07_save_test · 08_evaluation
src/cinelens/        final, importable logic (data, text, model, export, artifacts, evaluate)
api/                 optional FastAPI service (not required for the static demo)
web/                 static HTML/CSS/JS demo (works on GitHub Pages)
reports/             metrics.json + figures
tests/               pytest (57 tests over synthetic + real-output guards)
docs/                MODEL_CARD.md
```

---

## 5. Results

Source: `reports/metrics.json` (computed over all 4,803 films; `python -m src.cinelens.evaluate`).
**These are proxy metrics from metadata overlap — TMDB has no user ratings, so this is not
accuracy.** Genre/director hit-rates are circular for variants that weight those fields heavily;
read the table across all columns.

**Ablation @10** (field weights: plain = all 1s · weighted = shipped
`{genres 1, keywords 2, cast 2, director 4, overview 1}` · Step-4 hypothesis = original guess):

| Variant | Genre precision | Genre Jaccard | Director hits | Cast overlap | Keyword Jaccard | Coverage | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | 76.5% | 0.356 | 4.8% | 12.8% | 0.053 | 98.5% | 0.950 |
| **weighted (shipped)** | **76.3%** | **0.341** | **28.8%** | **30.6%** | **0.059** | **98.1%** | **0.941** |
| Step-4 hypothesis (genres×3) | 89.9% | 0.484 | 9.9% | 32.5% | 0.074 | 97.7% | 0.935 |
| genre-only baseline | 100% | 0.941 | 0.5% | 2.0% | 0.013 | 73.4% | 0.025 |

How to read it honestly:

- **Genre-only’s perfect genre scores are circular** — it can only see genres. Its director hits
  (0.5%), cast overlap (2.0%), diversity (0.025) and coverage (73.4%) show what the other fields add.
- **The shipped weights trade broad overlap for identity signal.** Vs plain: director hits 28.8% vs
  4.8% (6.1×) and cast overlap 30.6% vs 12.8%, at near-identical genre precision (76.3% vs 76.5%)
  and coverage (98.1% vs 98.5%). The Step-4 hypothesis beats the shipped model on genre/keyword
  overlap but surfaces far fewer same-director films (9.9%) — Step 5’s decomposition showed its
  genre weight acted as a floor under every score (e.g. zero Nolan films in *Inception*’s top 10).
- **MMR (exact, weighted model):** diversity 0.941 → **0.949** at λ=0.5 for a −1.2% mean-relevance
  cost (0.12431 → 0.12276). Baseline lists are already diverse, so the average gain is small;
  MMR mainly separates sequel-heavy cases.
- **Latency:** median **8.9 ms**, p95 **12.2 ms** for a full explained `recommend(title, k=10)`
  call in Python (n=300, seed 42, warmup excluded — see `metrics.json`). The static web demo does
  no model computation at request time at all.
- **Popularity exposure (weighted):** mean recommendation popularity is 1.18× the catalogue mean;
  2.9% of recommendations come from the global top-100 most popular films. Mild, measured, not debiased.

**Features:** fuzzy title search (typo-tolerant, year disambiguation for remakes), per-result
explanations with per-field contribution bars, Similar↔Acclaimed quality slider (Bayesian rating),
Diversity slider (MMR), card-to-card exploration, shareable `?movie=` URLs, dark/light mode,
keyboard navigation, mobile-responsive static site.

---

## 6. Limitations

- **No ground-truth ratings.** All quality numbers are metadata-overlap proxies. A real
  precision/recall evaluation needs MovieLens-style ratings + collaborative filtering (stretch goal,
  not claimed here).
- **Circular proxies.** Genre precision favours genre-heavy models; director hit-rate favours
  director weight. The ablation table mitigates by showing all columns together.
- **Popularity bias.** Famous films have richer metadata and attract more recommendations
  (popularity ratio 1.18× catalogue mean for the shipped model). No debiasing applied.
- **English-heavy, older-skewing catalogue.** 93.8% of films are English-language (EDA); non-English
  cinema is thinly covered and harder to match.
- **Cold start / metadata-thin films.** Films with almost no metadata (e.g. *Food Chains*, a
  2-token soup) get weak, genre-only matches at very low scores. New films with no keywords/cast
  likewise enter with thin vectors.
- **No collaborative signal.** Content only — it cannot learn "people who liked X also liked Y",
  and near-identical content by the same director can dominate a list (diversity slider mitigates).
- **Text-processing limits.** Bag-of-words discards word order/negation; hyphenated overview tokens
  (e.g. `dream-sharing`) are currently dropped wholesale by the tokenizer filter; 238 pure-digit
  tokens from overview numbers sit in the vocabulary. Both are pinned, documented ablation candidates.
- **Browser MMR is approximate.** Pair similarities come from the exported top-20 neighbour table,
  not full TF-IDF cosines; exact diversity is measured in Python (§5).
- **Snapshot export.** `web/data/*.json` is stale until `python -m src.cinelens.export` is re-run
  after data/model changes (schema `version` marks the format).
