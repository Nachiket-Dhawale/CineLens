# CineLens — Model Card

## Model details
- **Type:** content-based recommender (TF-IDF + cosine similarity) with decomposed, per-field explanations.
- **Pipeline:** TMDB 5000 merge/parse → per-field text normalisation (lowercase, name collapsing,
  stopwords + Porter stemming for prose/keywords only) → weighted bag-of-words "soup" →
  `TfidfVectorizer(norm="l2")` → cosine similarity (= dot product of unit vectors).
- **Shipped field weights:** `{genres: 1, keywords: 2, cast: 2, director: 4, overview: 1}`
  (revised in Step 5 after score decomposition exposed a genre floor; evaluated in Step 10).
- **Runtime artifacts:** `artifacts/recommender.joblib` (11.14 MB, gitignored, rebuilt by
  `python -m src.cinelens.artifacts`); static web export in `web/data/*.json` (top-20 neighbours/film).

## Intended use
- Portfolio/demo: search a film, receive 10 similar films with reasons; explore via Similar↔Acclaimed
  (Bayesian quality blend) and Diversity (MMR) sliders.
- Not intended for production ranking, personalised recommendation, or any decision about people.

## Data
- TMDB 5000 Movie Dataset (Kaggle `tmdb/tmdb-movie-metadata`): 4,803 films after conservative
  deduplication (duplicate id, or duplicate title+year). Raw CSVs are gitignored; fingerprints in README.
- Features per film: overview, genres (pipe-separated), keywords, top-5 cast by billing, all directors,
  plus ratings/popularity/runtime/language for quality blending and filters.
- Known gaps carried forward: 28 films without genres, 412 without keywords, 43 without cast,
  30 without director, 3 with empty overview, 1 without a release year.

## Metrics (proxies — read this before quoting any number)
Computed by `src/cinelens/evaluate.py` into `reports/metrics.json` over all 4,803 films.
**TMDB has no user ratings; these are metadata-overlap proxies, not accuracy.**

| Variant | Genre precision@10 | Director hits@10 | Cast overlap@10 | Coverage@10 | Diversity |
|---|---:|---:|---:|---:|---:|
| plain (all weights 1) | 76.5% | 4.8% | 12.8% | 98.5% | 0.950 |
| weighted (shipped) | 76.3% | 28.8% | 30.6% | 98.1% | 0.941 |
| Step-4 hypothesis (genres×3) | 89.9% | 9.9% | 32.5% | 97.7% | 0.935 |
| genre-only | 100% | 0.5% | 2.0% | 73.4% | 0.025 |

- Exact MMR (λ=0.5, weighted): diversity 0.941 → 0.949, mean relevance −1.2%.
- Latency (Python `recommend`, explained, k=10): median 8.9 ms, p95 12.2 ms (n=300, seed 42).
- Genre/director hit-rates are circular for variants weighting those fields; see README §5.

## Limitations & biases
- Popularity exposure: weighted recommendations average 1.18× catalogue mean popularity;
  2.9% of recommendations are global top-100 films. No debiasing applied.
- Catalogue is 93.8% English-language; non-English cinema is under-covered.
- Cold start: metadata-thin films (few/no keywords, cast or genres) match weakly.
- No collaborative signal; content twins (sequels, same-director filmographies) can dominate —
  the diversity slider mitigates, browser-side approximately.
- Bag-of-words loses word order/negation; hyphenated overview tokens are dropped by the current
  tokenizer filter (pinned limitation, ablation candidate); 238 pure-digit tokens remain in vocab.
- Web export is a snapshot (`version`-marked); rebuild after any data/model change.

## Reproducibility
```powershell
conda run -n movierec python -m src.cinelens.data       # processed table
conda run -n movierec python -m src.cinelens.export     # web JSON (~2 min)
conda run -n movierec python -m src.cinelens.artifacts  # joblib model
conda run -n movierec python -m src.cinelens.evaluate   # reports/metrics.json (~2 min)
conda run -n movierec python -m pytest -q               # 57 tests
conda run -n movierec python -m http.server 8000 --directory web   # demo at localhost:8000
```
Export outputs are deterministic (byte-identical across runs, SHA-256 verified in Step 7).
Security: only load joblib artifacts built from this repository (pickle can execute code).
