"""Guards on the committed real-data outputs: processed CSV and web JSON.

These are deliberately the facts measured in earlier steps (4803×16 table,
unique ids, exactly 20 neighbours/film). If a future data change alters them,
these tests fail loudly instead of letting the website drift from the model.
"""

from src.cinelens.data import OUTPUT_COLUMNS, TEXT_COLUMNS


def test_processed_table_shape_and_dtypes(processed_movies):
    assert processed_movies.shape == (4803, 16)
    assert list(processed_movies.columns) == OUTPUT_COLUMNS
    assert processed_movies["id"].is_unique
    assert not processed_movies["title"].isna().any()
    assert str(processed_movies["release_year"].dtype) == "Int64"
    assert processed_movies["runtime"].dtype.kind == "f"
    for column in TEXT_COLUMNS:
        assert processed_movies[column].isna().sum() == 0, column


def test_processed_known_gaps_are_unchanged(processed_movies):
    # Measured in Step 2 and carried forward honestly ever since.
    assert int(processed_movies["release_year"].isna().sum()) == 1
    assert int((processed_movies["overview"] == "").sum()) == 3
    assert int((processed_movies["genres"] == "").sum()) == 28
    assert int((processed_movies["runtime"].isna()).sum()) == 37


def test_web_movies_match_processed_ids(web_movies_payload, processed_movies):
    movies = web_movies_payload["movies"]
    assert len(movies) == 4803
    assert [m["id"] for m in movies] == processed_movies["id"].tolist()
    assert web_movies_payload["bayesian"]["m"] == 581.0
    assert all(0 < m["weighted_rating"] <= 10 for m in movies)


def test_web_neighbors_contract(web_movies_payload, web_neighbors_payload):
    neighbors = web_neighbors_payload["neighbors"]
    movie_ids = {m["id"] for m in web_movies_payload["movies"]}
    assert web_neighbors_payload["top_k"] == 20
    assert set(neighbors) == {str(i) for i in movie_ids}

    for query_id, entries in neighbors.items():
        assert len(entries) == 20, query_id
        scores = [entry[1] for entry in entries]
        assert scores == sorted(scores, reverse=True), query_id
        for cand_id, score, summary, contributions in entries:
            assert cand_id in movie_ids
            assert cand_id != int(query_id)
            assert score > 0
            assert summary.strip()
            assert len(contributions) == 5
            assert abs(sum(contributions) - score) < 1e-3
