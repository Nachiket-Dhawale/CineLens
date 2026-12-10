"""Evaluation helpers: proxy metrics on the synthetic catalogue, MMR, latency."""

import numpy as np
import pytest

from src.cinelens.evaluate import (
    _jaccard,
    _mmr_select,
    evaluate_space,
    genre_only_soup,
    measure_latency,
)
from src.cinelens.model import fit
from src.cinelens.text import PLAIN_WEIGHTS, build_soup, clean_frame


def test_jaccard_basics():
    assert _jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert _jaccard(set(), set()) == 0.0
    assert _jaccard({"a"}, {"a"}) == 1.0


def test_genre_only_soup_contains_only_genre_tokens(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    soup = genre_only_soup(cleaned)
    inception = soup[synthetic_movies["title"] == "Inception"].iloc[0]
    assert set(inception.split()) == {"action", "sciencefiction"}


def test_evaluate_space_on_synthetic(recommender, synthetic_movies):
    plain_space = fit(build_soup(clean_frame(synthetic_movies), PLAIN_WEIGHTS))
    # k=3 on a 12-film catalogue: at k=10 almost every film is recommended and
    # hit-rates saturate, which would hide exactly the difference being tested.
    plain = evaluate_space(plain_space, synthetic_movies, n_recommendations=3)
    weighted = evaluate_space(recommender.space, synthetic_movies, n_recommendations=3)

    for metrics in (plain, weighted):
        assert metrics["n_queries"] == len(synthetic_movies)
        assert 0.0 <= metrics["coverage_at_10"] <= 1.0
        assert 0.0 <= metrics["mean_intra_list_diversity"] <= 1.0
        assert metrics["director_hit_rate_at_10"] is not None

    # On this hand-wired catalogue the weighted model (director x4) must surface
    # far more same-director hits than the plain all-ones soup.
    assert weighted["director_hit_rate_at_10"] > plain["director_hit_rate_at_10"]


def test_evaluate_space_genre_only_is_circular_on_genre_metric(recommender, synthetic_movies):
    genre_space = fit(genre_only_soup(clean_frame(synthetic_movies)))
    metrics = evaluate_space(genre_space, synthetic_movies, n_recommendations=3)
    weighted = evaluate_space(recommender.space, synthetic_movies, n_recommendations=3)
    # By construction every recommendation shares a genre: precision 1.0 is the
    # circularity warning made concrete — while its director hit-rate stays far
    # below the weighted model's (measured on the full catalogue: 0.005 vs 0.288).
    assert metrics["genre_precision_at_10_any_shared"] == pytest.approx(1.0)
    assert metrics["director_hit_rate_at_10"] < weighted["director_hit_rate_at_10"]
    # Genre-only lists are near-identical genre vectors (full catalogue: 0.025
    # vs weighted 0.941); on this tiny fixture only the ordering is assertable.
    assert metrics["mean_intra_list_diversity"] < weighted["mean_intra_list_diversity"]


def test_mmr_select_avoids_redundant_second_pick():
    # Candidates 0 and 1 are near-duplicates (cosine 0.99); 2 is diverse.
    relevance = np.array([1.0, 0.95, 0.80])
    pair = np.array([
        [1.00, 0.99, 0.10],
        [0.99, 1.00, 0.10],
        [0.10, 0.10, 1.00],
    ])
    relevance_only = _mmr_select(relevance, pair, diversity=0.0, k=2)
    assert relevance_only[:2] == [0, 1]

    diverse = _mmr_select(relevance, pair, diversity=0.7, k=2)
    assert diverse[0] == 0
    assert diverse[1] == 2          # skipped the near-duplicate despite relevance


def test_measure_latency_returns_distribution(recommender):
    result = measure_latency(recommender, sample_size=12, seed=1)
    assert result["sample_size"] == 12
    assert result["median_ms"] > 0
    assert result["p95_ms"] >= result["median_ms"]
