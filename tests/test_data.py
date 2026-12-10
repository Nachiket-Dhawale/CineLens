"""Data pipeline: parsing JSON-in-a-string cells, merging, cleaning rules."""

import pandas as pd
import pytest

from src.cinelens.data import (
    add_derived_fields,
    add_parsed_fields,
    clean,
    merge_tables,
    parse_cast,
    parse_directors,
    parse_names,
    pipe_to_list,
    to_pipe,
)


GENRES_CELL = '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
CAST_CELL = (
    '[{"cast_id": 1, "character": "Cobb", "credit_id": "a", "gender": 2, '
    '"id": 6193, "name": "Leonardo DiCaprio", "order": 1}, '
    '{"cast_id": 2, "character": "Arthur", "credit_id": "b", "gender": 2, '
    '"id": 24045, "name": "Joseph Gordon-Levitt", "order": 0}]'
)
CREW_CELL = (
    '[{"credit_id": "a", "department": "Directing", "gender": 2, "id": 525, '
    '"job": "Director", "name": "Christopher Nolan"}, '
    '{"credit_id": "b", "department": "Writing", "gender": 2, "id": 95458, '
    '"job": "Screenplay", "name": "Jonathan Nolan"}, '
    '{"credit_id": "c", "department": "Directing", "gender": 1, "id": 999, '
    '"job": "Director", "name": "Second Director"}]'
)


def test_parse_names_reads_literal_and_drops_ids():
    assert parse_names(GENRES_CELL) == ["Action", "Adventure"]


def test_literal_eval_refuses_code_but_parser_degrades_to_empty():
    # ast.literal_eval only accepts literals; anything else becomes [] rather
    # than executing or raising through the whole pipeline.
    assert parse_names("2 + 3") == []
    assert parse_names("__import__('os').system('echo hi')") == []
    assert parse_names("") == []
    assert parse_names(None) == []
    assert parse_names("not json at all") == []


def test_parse_cast_orders_by_billing_and_truncates():
    # order 0 (Gordon-Levitt) must come before order 1 (DiCaprio).
    assert parse_cast(CAST_CELL) == ["Joseph Gordon-Levitt", "Leonardo DiCaprio"]
    assert parse_cast(CAST_CELL, top_n=1) == ["Joseph Gordon-Levitt"]


def test_parse_directors_keeps_all_directors_only():
    assert parse_directors(CREW_CELL) == ["Christopher Nolan", "Second Director"]


def test_to_pipe_escapes_separator_inside_values():
    # The real catalogue contains a director literally named "张立 | Zhang Li";
    # the internal pipe must not split one person into two on reload.
    cell = to_pipe(["张立 | Zhang Li", "Jackie Chan", "Jackie Chan", ""])
    assert cell == "张立 / Zhang Li|Jackie Chan"
    assert pipe_to_list(cell) == ["张立 / Zhang Li", "Jackie Chan"]


def test_pipe_roundtrip_plain_values():
    values = ["Action", "Science Fiction", "Drama"]
    assert pipe_to_list(to_pipe(values)) == values
    assert pipe_to_list("") == []
    assert pipe_to_list(None) == []


def _raw_tables():
    movies = pd.DataFrame({
        "id": [1, 2, 3],
        "title": ["Alpha", "Beta", "Gamma"],
    })
    credits = pd.DataFrame({
        "movie_id": [1, 2],
        "title": ["Alpha", "Beta"],
        "cast": [CAST_CELL, CAST_CELL],
        "crew": [CREW_CELL, CREW_CELL],
    })
    return movies, credits


def test_merge_tables_left_join_keeps_movie_without_credits():
    movies, credits = _raw_tables()
    merged = merge_tables(movies, credits)
    assert len(merged) == 3                     # Gamma survives with no credits row
    assert merged.loc[merged["title"] == "Gamma", "cast"].isna().all()


def test_merge_tables_rejects_orphan_credit_and_duplicate_keys():
    movies, credits = _raw_tables()
    orphan = pd.concat([credits, credits.iloc[[0]].assign(movie_id=999)], ignore_index=True)
    with pytest.raises(ValueError, match="no matching movie id"):
        merge_tables(movies, orphan)

    duplicated = pd.concat([credits, credits.iloc[[0]]], ignore_index=True)
    with pytest.raises(Exception):              # pandas MergeError from validate=
        merge_tables(movies, duplicated)


def test_add_parsed_and_derived_fields():
    df = pd.DataFrame({
        "genres": [GENRES_CELL],
        "keywords": ['[{"id": 1, "name": "dream"}]'],
        "cast": [CAST_CELL],
        "crew": [CREW_CELL],
        "release_date": ["2010-07-16"],
        "runtime": [0],
    })
    parsed = add_derived_fields(add_parsed_fields(df))
    assert parsed.loc[0, "genres"] == "Action|Adventure"
    assert parsed.loc[0, "cast"] == "Joseph Gordon-Levitt|Leonardo DiCaprio"
    assert parsed.loc[0, "director"] == "Christopher Nolan|Second Director"
    assert parsed.loc[0, "release_year"] == 2010
    assert pd.isna(parsed.loc[0, "runtime"])     # 0-minute sentinel -> NaN
    assert parsed["runtime"].dtype.kind == "f"  # ...while staying numeric


def _cleanable(rows):
    base = {
        "overview": "some text", "genres": "Drama", "keywords": "x",
        "cast": "Someone", "director": "Director",
    }
    return [base | row for row in rows]


def test_clean_dedupe_rules():
    df = pd.DataFrame(_cleanable([
        {"id": 1, "title": "Keep Me", "release_year": 2000},
        {"id": 1, "title": "Duplicate Id", "release_year": 2001},      # dup id -> drop
        {"id": 2, "title": "keep me", "release_year": 2000},          # same title+year -> drop
        {"id": 3, "title": "Keep Me", "release_year": 2011},          # remake -> keep
        {"id": 4, "title": "Keep Me", "release_year": None},          # unprovable -> keep
        {"id": 5, "title": "   ", "release_year": 2000},              # blank title -> drop
        {"id": 6, "title": "Empty", "release_year": 2000,             # no text at all -> drop
         "overview": "", "genres": "", "keywords": "", "cast": "", "director": ""},
    ]))
    df["release_year"] = df["release_year"].astype("Int64")

    steps: list[dict] = []
    out = clean(df, steps)

    assert sorted(out["id"].tolist()) == [1, 3, 4]
    # Every removal is accounted for in the step log.
    total_removed = sum(step["rows_removed"] for step in steps)
    assert total_removed == len(df) - len(out) == 4
