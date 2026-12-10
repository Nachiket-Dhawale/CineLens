"""The user-facing contract: fuzzy lookup, graceful failure, explanations."""

import pytest

from src.cinelens.model import Recommender


def test_recommend_exact_synthetic_cluster(recommender):
    result = recommender.recommend("Inception", k=5)
    assert result.ok
    assert result.matched_title == "Inception"
    assert 0 < len(result.recommendations) <= 5
    assert all(item.index != result.matched_index for item in result.recommendations)
    assert all(item.score > 0 for item in result.recommendations)
    scores = [item.score for item in result.recommendations]
    assert scores == sorted(scores, reverse=True)
    titles = [item.title for item in result.recommendations]
    assert "Interstellar" in titles      # same director + shared genre
    assert "The Prestige" in titles      # same director


def test_recommend_typo_resolves(recommender):
    result = recommender.recommend("incepton", k=3)
    assert result.ok and result.matched_title == "Inception"
    assert result.match_score >= 70


def test_recommend_year_disambiguates_remakes(recommender):
    for query, expected_year in [("Batman 1966", 1966), ("Batman 1989", 1989)]:
        result = recommender.recommend(query, k=2)
        assert result.ok
        assert recommender.years[result.matched_index] == expected_year


def test_recommend_unknown_is_a_result_not_an_exception(recommender):
    for query in ["xyzzy not a film", "", "   "]:
        result = recommender.recommend(query)
        assert not result.ok
        assert result.matched_index is None
        assert result.recommendations == []
        assert result.message


def test_recommend_rejects_nonpositive_k(recommender):
    with pytest.raises(ValueError):
        recommender.recommend("Inception", k=0)


def test_explanations_are_exact_and_readable(recommender):
    result = recommender.recommend("Inception", k=5)
    for item in result.recommendations:
        explanation = item.explanation
        assert sum(explanation.contributions.values()) == pytest.approx(item.score, abs=1e-9)
        assert explanation.total == pytest.approx(item.score, abs=1e-9)
        assert explanation.shared                      # something to show
        flat = [value for items in explanation.shared.values() for value in items]
        assert "christophernolan" not in flat          # stems never leak to the UI

    first = result.recommendations[0]
    if "director" in first.explanation.shared:
        assert "Christopher Nolan" in first.explanation.shared["director"]
        assert "same director" in first.explanation.summary()


def test_missing_year_film_labels_without_crashing(recommender):
    result = recommender.recommend("Undated Film", k=3)
    # Matched and labelled fine; with only one positive neighbour (< k) the
    # result carries an explanatory message, which makes .ok False by design.
    assert result.matched_index is not None
    assert result.matched_title == "Undated Film"
    assert result.message and "Only 1 film(s)" in result.message
    assert recommender.label(result.matched_index) == "Undated Film"   # no "(None)"/NA crash
    assert all(isinstance(item.label, str) for item in result.recommendations)


def test_search_returns_best_match_first(recommender):
    hits = recommender.search("Inception", limit=3)
    assert hits
    assert recommender.titles[hits[0][0]] == "Inception"
    assert recommender.search("") == []


def test_recommend_without_explanations(recommender):
    result = recommender.recommend("Toy Story", k=3, explain=False)
    assert result.ok
    assert all(item.explanation.total == 0.0 for item in result.recommendations)
    assert result.recommendations[0].title == "Toy Story 2"
