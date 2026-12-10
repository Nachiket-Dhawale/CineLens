"""Text normalisation: per-field pipelines, soup building, weight guards."""

import pandas as pd
import pytest

from src.cinelens.data import pipe_to_list
from src.cinelens.text import (
    DEFAULT_WEIGHTS,
    PLAIN_WEIGHTS,
    build_soup,
    clean_concept,
    clean_frame,
    clean_identity,
    clean_prose,
    normalize,
    soup_token_counts,
    stem,
    token_field_map,
    vocabulary,
)


def test_normalize_lowercases_splits_and_keeps_accents():
    assert normalize("Sci-Fi & ACTION!") == ["sci", "fi", "action"]
    assert normalize("Léa Seydoux") == ["léa", "seydoux"]
    assert normalize(None) == []


def test_stem_unifies_word_forms():
    assert stem("running") == "run"
    assert stem("loved") == stem("loving") == stem("loves") == "love"
    assert stem("addiction") == stem("addicted") == "addict"


def test_clean_identity_collapses_but_never_stems_or_stopwords():
    assert clean_identity("Sam Worthington") == "samworthington"
    # "don" is an NLTK stopword — removing it would erase half the identity.
    assert clean_identity("Don Cheadle") == "doncheadle"
    assert clean_identity("André the Giant") == "andréthegiant"
    assert clean_identity("Robert Downey Jr.") == "robertdowneyjr"
    assert clean_identity("Tom Holland") != clean_identity("Tom Hollander")


def test_clean_concept_stems_by_default_and_collapses():
    assert clean_concept("Science Fiction", stem_words=False) == "sciencefiction"
    assert clean_concept("Science Fiction") == "sciencfiction"   # scienc + fiction
    assert clean_concept("addicted") == "addict"


def test_clean_prose_removes_stopwords_and_stems():
    cleaned = clean_prose("A thief who steals corporate secrets through dream sharing technology.")
    assert cleaned == "thief steal corpor secret dream share technolog"
    assert clean_prose("") == ""
    # Pinned limitation (see clean_prose docstring): a hyphenated compound is
    # one tokenizer token, fails the word filter, and is dropped wholesale.
    assert clean_prose("dream-sharing") == ""


def test_clean_frame_never_loses_or_duplicates_values(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    assert list(cleaned.columns) == ["overview", "genres", "keywords", "cast", "director"]
    for field in ["genres", "keywords", "cast", "director"]:
        for raw_cell, tokens in zip(synthetic_movies[field], cleaned[field]):
            raw_values = pipe_to_list(raw_cell)
            assert len(tokens) == len(raw_values), (field, raw_cell, tokens)
            assert len(tokens) == len(set(tokens)), (field, tokens)  # no stemming dupes
            assert all(" " not in token for token in tokens)         # single tokens


def test_clean_frame_dedupes_tags_merged_by_stemming():
    df = pd.DataFrame({
        "overview": ["A story about addiction."],
        "genres": ["Drama"],
        "keywords": ["addicted|addiction|dream"],   # both stem to "addict"
        "cast": ["Jane Doe"],
        "director": ["John Smith"],
    })
    cleaned = clean_frame(df)
    assert cleaned.loc[0, "keywords"] == ["addict", "dream"]


def test_build_soup_plain_and_weighted_share_vocabulary(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    plain = build_soup(cleaned, PLAIN_WEIGHTS)
    weighted = build_soup(cleaned, DEFAULT_WEIGHTS)
    assert vocabulary(plain) == vocabulary(weighted)
    assert soup_token_counts(weighted).sum() >= soup_token_counts(plain).sum()
    assert (plain == "").sum() == 0                     # Undated Film still has text
    assert not plain.str.contains("  ", regex=False).any()


def test_build_soup_partial_weights_default_missing_fields_to_one(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    partial = build_soup(cleaned, {"genres": 3})
    explicit = build_soup(
        cleaned, {"genres": 3, "keywords": 1, "cast": 1, "director": 1, "overview": 1}
    )
    pd.testing.assert_series_equal(partial, explicit)


def test_build_soup_rejects_bad_weights(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    for bad in [{"genres": 0}, {"genres": 2.5}, {"cast": -1}]:
        with pytest.raises(ValueError):
            build_soup(cleaned, bad)
    with pytest.raises(KeyError):
        build_soup(cleaned, {"actors": 2})


def test_soup_preserves_every_field_token(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    plain = build_soup(cleaned, PLAIN_WEIGHTS)
    for i in cleaned.index:
        expected = set()
        for field in ["genres", "keywords", "cast", "director", "overview"]:
            value = cleaned.loc[i, field]
            expected.update(value.split() if isinstance(value, str) else value)
        assert expected == set(plain.loc[i].split())


def test_token_field_map_attributes_tokens_to_fields(synthetic_movies):
    cleaned = clean_frame(synthetic_movies)
    owner = token_field_map(cleaned)
    assert owner["christophernolan"] == "director"
    assert owner["leonardodicaprio"] == "cast"
    assert owner["action"] == "genres"        # genres come first in SOUP_FIELDS
