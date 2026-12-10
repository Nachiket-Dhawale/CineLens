"""Evaluation with proxy metrics — because TMDB has no user ratings.

Honesty contract
================
TMDB gives us films, not people who watched them. There is no held-out
"users who liked X also liked Y" ground truth, so **no number in this module
is accuracy**. Every metric here is a *proxy* — a measurable property of the
recommendation lists that a reasonable recommender should have:

* genre-overlap precision@10 / genre Jaccard — do results share the query's genres?
* director / cast / keyword overlap rates — do results share the strong signals?
* coverage — what fraction of the catalogue is ever recommended?
* intra-list diversity — how dissimilar are the 10 films from *each other*?
* popularity exposure — are recommendations just the famous films again?
* latency — median/p95 milliseconds for one explained `recommend()` call.

Some proxies are circular for some variants (genre precision favours the
genre-only model by construction; director hit-rate favours director weight).
That is stated wherever the numbers are presented, and the ablation table
must be read across *all* columns, never cherry-picked from one.

The MMR block measures exact greedy MMR (full TF-IDF cosines, Python) on the
weighted model — the browser slider from Step 8 approximates this from the
exported top-20 table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import REPO_ROOT, load_processed, pipe_to_list
from .model import Recommender, VectorSpace, fit, top_k
from .text import DEFAULT_WEIGHTS, PLAIN_WEIGHTS, build_soup

REPORTS_DIR = REPO_ROOT / "reports"
METRICS_JSON = REPORTS_DIR / "metrics.json"

#: Step 4's original guessed weights, frozen. Step 5 measured two of them wrong
#: (genres 3 acted as a floor under every score; director 2 was invisible).
#: Included in the ablation so the revision is evaluated, not just narrated.
STEP4_HYPOTHESIS_WEIGHTS: dict[str, int] = {
    "genres": 3, "keywords": 2, "cast": 2, "director": 2, "overview": 1,
}

#: Diversity strengths for the exact-MMR measurement (0 = relevance only).
MMR_LAMBDAS = (0.3, 0.5, 0.7)

TOP_K = 10
POOL_K = 20


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def genre_only_soup(cleaned: pd.DataFrame) -> pd.Series:
    """Soup built from genres alone — the deliberately weak ablation baseline."""
    return cleaned["genres"].map(lambda tokens: " ".join(tokens))


def _mean_pairwise_diversity(space: VectorSpace, candidate_indices: list[int]) -> float | None:
    """1 − mean pairwise cosine among the candidates (None if fewer than 2)."""
    if len(candidate_indices) < 2:
        return None
    sub = space.matrix[candidate_indices]
    pair = np.asarray((sub @ sub.T).toarray())
    upper = pair[np.triu_indices(len(candidate_indices), k=1)]
    return float(np.mean(1.0 - upper))


def evaluate_space(
    space: VectorSpace,
    movies: pd.DataFrame,
    *,
    query_indices: list[int] | None = None,
    n_recommendations: int = TOP_K,
) -> dict[str, object]:
    """Proxy metrics for one fitted vector space over all (or sampled) queries."""
    genres = [set(pipe_to_list(c)) for c in movies["genres"]]
    directors = [set(pipe_to_list(c)) for c in movies["director"]]
    casts = [set(pipe_to_list(c)) for c in movies["cast"]]
    keywords = [set(pipe_to_list(c)) for c in movies["keywords"]]
    popularity = movies["popularity"].astype(float).to_numpy()
    top100_popular = set(np.argsort(-popularity)[:100].tolist())
    catalogue_mean_popularity = float(np.mean(popularity))

    queries = list(range(space.n_documents)) if query_indices is None else list(query_indices)

    coverage: set[int] = set()
    total_recs = 0
    queries_with_recs = 0
    sim_sum = 0.0
    pop_sum = 0.0
    top100_hits = 0

    genre_hits = genre_entries = 0
    genre_jac_sum = 0.0
    director_hits = director_entries = 0
    cast_hits = cast_entries = 0
    keyword_jac_sum = 0.0
    keyword_entries = 0
    diversity_values: list[float] = []

    for qi in queries:
        sims = space.similarity_to(qi)
        neighbours = [(j, s) for j, s in top_k(sims, n_recommendations, skip=qi) if s > 0]
        if not neighbours:
            continue
        queries_with_recs += 1
        cand_idx = [j for j, _ in neighbours]
        coverage.update(cand_idx)
        total_recs += len(neighbours)

        diversity = _mean_pairwise_diversity(space, cand_idx)
        if diversity is not None:
            diversity_values.append(diversity)

        for j, score in neighbours:
            sim_sum += float(score)
            pop_sum += float(popularity[j])
            if j in top100_popular:
                top100_hits += 1

            if genres[qi]:
                genre_entries += 1
                genre_hits += bool(genres[qi] & genres[j])
                genre_jac_sum += _jaccard(genres[qi], genres[j])
            if directors[qi]:
                director_entries += 1
                director_hits += bool(directors[qi] & directors[j])
            if casts[qi]:
                cast_entries += 1
                cast_hits += bool(casts[qi] & casts[j])
            if keywords[qi]:
                keyword_entries += 1
                keyword_jac_sum += _jaccard(keywords[qi], keywords[j])

    def rate(hits: int, entries: int) -> float | None:
        return hits / entries if entries else None

    return {
        "n_queries": len(queries),
        "queries_with_recommendations": queries_with_recs,
        "mean_recommendations": _round(total_recs / queries_with_recs) if queries_with_recs else 0.0,
        "genre_precision_at_10_any_shared": _round(rate(genre_hits, genre_entries)),
        "mean_genre_jaccard_at_10": _round(genre_jac_sum / genre_entries) if genre_entries else None,
        "director_hit_rate_at_10": _round(rate(director_hits, director_entries)),
        "cast_overlap_rate_at_10": _round(rate(cast_hits, cast_entries)),
        "mean_keyword_jaccard_at_10": _round(keyword_jac_sum / keyword_entries) if keyword_entries else None,
        "mean_similarity_of_recommendations": _round(sim_sum / total_recs) if total_recs else None,
        "coverage_at_10": _round(len(coverage) / space.n_documents),
        "coverage_count": len(coverage),
        "mean_intra_list_diversity": _round(float(np.mean(diversity_values))) if diversity_values else None,
        "mean_popularity_of_recommendations": _round(pop_sum / total_recs, 4) if total_recs else None,
        "popularity_ratio_vs_catalogue": _round((pop_sum / total_recs) / catalogue_mean_popularity) if total_recs else None,
        "top100_popularity_share": _round(top100_hits / total_recs) if total_recs else None,
    }


def _mmr_select(
    relevance_norm: np.ndarray,
    pair_cosine: np.ndarray,
    *,
    diversity: float,
    k: int,
) -> list[int]:
    """Greedy MMR over pool positions. Returns pool positions in selection order."""
    selected: list[int] = []
    remaining = list(range(len(relevance_norm)))
    while len(selected) < k and remaining:
        best_pos, best_value = remaining[0], -np.inf
        for pos in remaining:
            redundancy = max((pair_cosine[pos, chosen] for chosen in selected), default=0.0)
            value = (1.0 - diversity) * relevance_norm[pos] - diversity * float(redundancy)
            if value > best_value:
                best_pos, best_value = pos, value
        selected.append(best_pos)
        remaining.remove(best_pos)
    return selected


def evaluate_mmr(
    space: VectorSpace,
    *,
    lambdas: tuple[float, ...] = MMR_LAMBDAS,
    n_recommendations: int = TOP_K,
    pool_k: int = POOL_K,
) -> dict[str, object]:
    """Exact-MMR diversity/relevance before vs after, over the whole catalogue."""
    relevance_before: list[float] = []
    diversity_before: list[float] = []
    after: dict[float, dict[str, list[float]]] = {
        lam: {"relevance": [], "diversity": []} for lam in lambdas
    }

    for qi in range(space.n_documents):
        sims = space.similarity_to(qi)
        pool = [(j, s) for j, s in top_k(sims, pool_k, skip=qi) if s > 0]
        if len(pool) < n_recommendations:
            continue
        pool_idx = [j for j, _ in pool]
        pool_scores = np.array([s for _, s in pool], dtype=float)
        sub = space.matrix[pool_idx]
        pair = np.asarray((sub @ sub.T).toarray())

        lo, hi = float(pool_scores.min()), float(pool_scores.max())
        relevance_norm = (pool_scores - lo) / (hi - lo) if hi > lo else np.full(len(pool), 0.5)

        def diversity_of(positions: list[int]) -> float:
            if len(positions) < 2:
                return 0.0
            vals = [1.0 - pair[a, b] for i, a in enumerate(positions) for b in positions[i + 1:]]
            return float(np.mean(vals))

        before_pos = list(range(n_recommendations))          # pool is already score-sorted
        relevance_before.append(float(np.mean(pool_scores[:n_recommendations])))
        diversity_before.append(diversity_of(before_pos))

        for lam in lambdas:
            chosen = _mmr_select(relevance_norm, pair, diversity=lam, k=n_recommendations)
            after[lam]["relevance"].append(float(np.mean(pool_scores[chosen])))
            after[lam]["diversity"].append(diversity_of(chosen))

    result: dict[str, object] = {
        "before": {
            "mean_relevance": _round(float(np.mean(relevance_before))),
            "mean_diversity": _round(float(np.mean(diversity_before))),
            "n_queries": len(relevance_before),
        },
        "after": {},
    }
    for lam, values in after.items():
        result["after"][str(lam)] = {                        # type: ignore[index]
            "mean_relevance": _round(float(np.mean(values["relevance"]))),
            "mean_diversity": _round(float(np.mean(values["diversity"]))),
        }
    return result


def measure_latency(
    recommender: Recommender,
    *,
    sample_size: int = 300,
    seed: int = 42,
    k: int = 10,
) -> dict[str, object]:
    """Median/p95 wall-clock of full explained `recommend()` calls (warmup excluded)."""
    rng = np.random.default_rng(seed)
    picked = rng.choice(recommender.space.n_documents, size=min(sample_size, recommender.space.n_documents), replace=False)

    for index in picked[:5]:                                  # warm caches/JIT-ish paths
        recommender.recommend(recommender.titles[int(index)], k=k)

    timings_ms: list[float] = []
    for index in picked:
        started = time.perf_counter()
        recommender.recommend(recommender.titles[int(index)], k=k)
        timings_ms.append((time.perf_counter() - started) * 1000.0)

    return {
        "sample_size": len(timings_ms),
        "seed": seed,
        "median_ms": _round(float(np.median(timings_ms)), 3),
        "p95_ms": _round(float(np.percentile(timings_ms, 95)), 3),
        "mean_ms": _round(float(np.mean(timings_ms)), 3),
        "method": "Recommender.recommend(title, k=10, explain=True), warmup excluded",
    }


def run_evaluation(save: bool = True) -> dict[str, object]:
    """Compute every metric and (by default) write ``reports/metrics.json``."""
    started = time.perf_counter()
    movies = load_processed()
    recommender = Recommender(movies)
    cleaned = recommender.cleaned

    spaces: dict[str, VectorSpace] = {
        "plain": fit(build_soup(cleaned, PLAIN_WEIGHTS)),
        "weighted": recommender.space,
        "step4_hypothesis": fit(build_soup(cleaned, STEP4_HYPOTHESIS_WEIGHTS)),
        "genre_only": fit(genre_only_soup(cleaned)),
    }
    weights_report = {
        "plain": dict(PLAIN_WEIGHTS),
        "weighted": dict(DEFAULT_WEIGHTS),
        "step4_hypothesis": dict(STEP4_HYPOTHESIS_WEIGHTS),
        "genre_only": {"genres": 1, "keywords": 0, "cast": 0, "director": 0, "overview": 0},
    }

    variants = {
        name: evaluate_space(spaces[name], movies)
        for name in ["plain", "weighted", "step4_hypothesis", "genre_only"]
    }
    mmr = evaluate_mmr(spaces["weighted"])
    latency = measure_latency(recommender)

    payload: dict[str, object] = {
        "generated_by": "src/cinelens/evaluate.py",
        "proxy_warning": (
            "TMDB has no user ratings, so these are proxy metrics computed from "
            "metadata overlap — not accuracy. Director/genre hit-rates are "
            "circular for variants that weight those fields heavily; read the "
            "ablation across all columns."
        ),
        "dataset": {
            "n_movies": int(space_n := spaces["weighted"].n_documents),
            "vocabulary_weighted": int(spaces["weighted"].n_features),
            "vocabulary_plain": int(spaces["plain"].n_features),
            "vocabulary_genre_only": int(spaces["genre_only"].n_features),
        },
        "weights": weights_report,
        "variants": variants,
        "mmr_exact_weighted_model": mmr,
        "latency": latency,
        "elapsed_s": _round(time.perf_counter() - started, 1),
    }
    assert space_n == len(movies)

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = run_evaluation(save=True)
    print(f"wrote {METRICS_JSON}")
    print(f"{'variant':18} {'genreP@10':>10} {'genreJac':>9} {'direct':>7} {'cast':>6} {'kwJac':>7} {'cover':>7} {'divers':>7}")
    for name, metrics in payload["variants"].items():  # type: ignore[union-attr]
        print(
            f"{name:18} {metrics['genre_precision_at_10_any_shared']:>10} "
            f"{metrics['mean_genre_jaccard_at_10']:>9} {metrics['director_hit_rate_at_10']:>7} "
            f"{metrics['cast_overlap_rate_at_10']:>6} {metrics['mean_keyword_jaccard_at_10']:>7} "
            f"{metrics['coverage_at_10']:>7} {metrics['mean_intra_list_diversity']:>7}"
        )
    mmr = payload["mmr_exact_weighted_model"]  # type: ignore[index]
    print(f"MMR diversity before={mmr['before']['mean_diversity']} after(0.5)={mmr['after']['0.5']['mean_diversity']}")
    lat = payload["latency"]  # type: ignore[index]
    print(f"latency: median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms (n={lat['sample_size']})")
    print(f"elapsed: {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
