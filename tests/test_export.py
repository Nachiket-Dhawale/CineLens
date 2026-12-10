"""Export: Bayesian rating, movie records, neighbour entries, JSON files."""

import json

import pytest

from src.cinelens.export import (
    build_movie_records,
    build_neighbors,
    bayesian_parameters,
    export,
    weighted_rating,
)
from src.cinelens.text import SOUP_FIELDS


def test_weighted_rating_shrinks_low_vote_films():
    # Parameters measured on the real catalogue in Step 7 (m = p70, C = mean).
    assert weighted_rating(9.8, 3, 581.0, 6.092172) == pytest.approx(6.111, abs=0.01)
    assert weighted_rating(8.0, 3000, 581.0, 6.092172) == pytest.approx(7.690, abs=0.01)
    # The trap, defused: 3 ecstatic voters must not outrank 3,000 viewers.
    assert weighted_rating(9.8, 3, 581.0, 6.092172) < weighted_rating(8.0, 3000, 581.0, 6.092172)


def test_bayesian_parameters_from_data(synthetic_movies):
    m, c = bayesian_parameters(synthetic_movies)
    assert m == pytest.approx(synthetic_movies["vote_count"].quantile(0.7))
    assert c == pytest.approx(synthetic_movies["vote_average"].mean())


def test_build_movie_records_handles_nulls(synthetic_movies):
    records, meta = build_movie_records(synthetic_movies)
    assert len(records) == len(synthetic_movies)
    assert set(meta) == {"m", "global_mean"}

    undated = next(r for r in records if r["title"] == "Undated Film")
    assert undated["year"] is None
    assert undated["runtime"] is None
    assert undated["genres"] == ["Documentary"]
    assert 0 < undated["weighted_rating"] <= 10

    inception = next(r for r in records if r["title"] == "Inception")
    assert inception["genres"] == ["Action", "Science Fiction"]
    assert inception["cast"][0] == "Leonardo DiCaprio"
    assert inception["director"] == ["Christopher Nolan"]


def test_build_neighbors_is_sorted_bounded_and_self_free(recommender):
    neighbors = build_neighbors(recommender, top_k_value=3)
    ids = [int(value) for value in recommender.movies["id"]]
    assert set(neighbors) == {str(i) for i in ids}
    for query_id, entries in neighbors.items():
        assert 0 < len(entries) <= 3
        scores = [entry[1] for entry in entries]
        assert scores == sorted(scores, reverse=True)
        assert all(score > 0 for score in scores)
        assert all(entry[0] != int(query_id) for entry in entries)
        for cand_id, score, summary, contributions in entries:
            assert cand_id in ids
            assert summary.strip()
            assert len(contributions) == len(SOUP_FIELDS)
            # 4-decimal rounding: parts may differ from the score by ~1e-3 at most.
            assert abs(sum(contributions) - score) < 1e-3


def test_export_writes_loadable_json(tmp_path, recommender):
    report = export(out_dir=tmp_path, top_k_value=3, recommender=recommender)
    assert report["movies"] == recommender.space.n_documents
    assert report["neighbor_entries"] <= 3 * recommender.space.n_documents

    movies_payload = json.loads((tmp_path / "movies.json").read_text(encoding="utf-8"))
    neighbors_payload = json.loads((tmp_path / "neighbors.json").read_text(encoding="utf-8"))
    assert movies_payload["version"] == 1
    assert neighbors_payload["version"] == 1
    assert neighbors_payload["field_order"] == list(SOUP_FIELDS)
    assert set(neighbors_payload["weights"]) == set(SOUP_FIELDS)
    first = movies_payload["movies"][0]
    assert neighbors_payload["neighbors"][str(first["id"])]
