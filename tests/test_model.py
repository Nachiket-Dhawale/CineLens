"""Vector space invariants: normalisation, cosine=dot, top_k, decomposition."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from src.cinelens.model import (
    field_contributions,
    index_of,
    memory_report,
    shared_tokens,
    title_scorer,
    top_k,
    vector_composition,
)
from src.cinelens.text import token_field_map


def test_rows_are_unit_vectors(recommender):
    matrix = recommender.space.matrix
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    assert np.allclose(norms, 1.0)


def test_cosine_equals_dot_product_after_normalisation(recommender):
    space = recommender.space
    i = index_of(recommender.movies["title"], "Inception")
    j = index_of(recommender.movies["title"], "Interstellar")
    dot = float(space.matrix[i].dot(space.matrix[j].T).toarray().ravel()[0])
    cos = float(cosine_similarity(space.matrix[i], space.matrix[j])[0, 0])
    assert dot == pytest.approx(cos, abs=1e-12)
    assert space.similarity_to(i)[j] == pytest.approx(dot, abs=1e-12)


def test_index_of_exact_unknown_and_ambiguous(recommender):
    titles = recommender.movies["title"]
    assert titles.iloc[index_of(titles, "Toy Story")] == "Toy Story"
    with pytest.raises(KeyError, match="no movie titled"):
        index_of(titles, "Definitely Not A Film")
    with pytest.raises(KeyError, match="ambiguous"):
        index_of(titles, "Batman")            # 1966 and 1989


def test_top_k_sorted_excludes_skip_and_never_leaks_placeholder():
    scores = np.array([0.9, 0.1, 0.7, 0.0, 0.4])
    top = top_k(scores, 2, skip=0)
    assert [i for i, _ in top] == [2, 4]
    assert all(np.isfinite(s) for _, s in top)

    everything = top_k(scores, 100, skip=0)   # k > catalogue size
    assert len(everything) == 4               # the -inf placeholder must not leak
    assert all(i != 0 for i, _ in everything)

    with pytest.raises(ValueError):
        top_k(scores, 0)


def test_shared_tokens_sum_to_similarity(recommender):
    space = recommender.space
    i = index_of(recommender.movies["title"], "Inception")
    j = index_of(recommender.movies["title"], "The Dark Knight")
    total = sum(value for _, value in shared_tokens(space, i, j))
    assert total == pytest.approx(space.similarity_to(i)[j], abs=1e-12)


def test_field_contributions_sum_and_composition_total(recommender):
    space = recommender.space
    owner = token_field_map(recommender.cleaned)
    i = index_of(recommender.movies["title"], "Toy Story")
    j = index_of(recommender.movies["title"], "Toy Story 2")
    parts = field_contributions(space, i, j, owner)
    assert sum(parts.values()) == pytest.approx(space.similarity_to(i)[j], abs=1e-12)
    assert "cast" in parts                    # Tom Hanks + Tim Allen shared

    composition = vector_composition(space, i, owner)
    assert sum(composition.values()) == pytest.approx(100.0, abs=0.6)


def test_memory_report_measures_density(recommender):
    report = memory_report(recommender.space)
    assert report["documents"] == recommender.space.n_documents
    assert report["vocabulary"] == recommender.space.n_features
    assert 0 < report["density_pct"] < 100
    expected_density = 100 * report["non_zero"] / (report["documents"] * report["vocabulary"])
    assert report["density_pct"] == pytest.approx(expected_density, abs=1e-3)
    assert report["sparse_mb"] < report["dense_mb"]
    # (Pairwise size is not asserted against the sparse matrix here: on a
    # 12-film fixture both round to 0.00 MB. The real-catalogue comparison —
    # 176 MB pairwise vs 2.3 MB sparse — was measured in Step 5.)


def test_title_scorer_prefers_whole_title_over_fragment():
    correct = title_scorer("the godfater", "The Godfather")
    fragment = title_scorer("the godfater", "Pirates of the Caribbean: At World's End")
    assert correct > fragment
    assert correct > 85
    assert title_scorer("story toy", "Toy Story") > 85   # word order tolerated
