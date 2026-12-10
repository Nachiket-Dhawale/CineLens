"""Load, parse, merge and clean the TMDB 5000 tables.

This module is the single implementation of the cleaning rules. The notebook
``notebooks/02_preprocessing.ipynb`` walks through it step by step and shows the
row counts; nothing important lives only in the notebook.

Design rules
------------
1. **Never raise on a single bad cell.** One malformed row must not kill the
   pipeline; it yields an empty value instead and the loss is reported.
2. **Multi-valued fields are stored pipe-separated** (``"Action|Drama"``) so that
   reloading the processed CSV needs no parsing at all.
3. **Every cleaning step is logged** with row counts before and after, so no row
   disappears silently.
4. **Deduplicate conservatively.** A repeated title is only dropped when the
   release year also matches — remakes legitimately share a title.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Paths — derived from this file's own location, never from the working
# directory, so `python -m src.cinelens.data` works from anywhere.
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent      # .../src/cinelens
REPO_ROOT = PACKAGE_DIR.parents[1]                 # repository root

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

MOVIES_CSV = RAW_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = RAW_DIR / "tmdb_5000_credits.csv"
PROCESSED_CSV = PROCESSED_DIR / "movies.csv"
STEPS_JSON = REPORTS_DIR / "preprocessing_steps.json"

#: Separator used for multi-valued fields. Safe here: no genre, keyword or
#: person name in this dataset contains a pipe (verified in the notebook).
PIPE = "|"

#: What a separator found *inside* a value is rewritten to. See ``to_pipe``.
PIPE_SUBSTITUTE = "/"

#: The text columns that must be ``""`` (never NaN) when a movie lacks a value.
TEXT_COLUMNS = ["overview", "genres", "keywords", "cast", "director"]

#: How many billed actors to keep per movie. The median movie lists 16 and the
#: largest lists 224; past ~5 the tail is background cast with no signal.
TOP_N_CAST = 5

#: Column order of the processed table.
OUTPUT_COLUMNS = [
    "id",
    "title",
    "release_date",
    "release_year",
    "overview",
    "genres",
    "keywords",
    "cast",
    "director",
    "runtime",
    "vote_average",
    "vote_count",
    "popularity",
    "original_language",
    "budget",
    "revenue",
]


# ===========================================================================
# Parsing helpers
# ===========================================================================
def _to_list(cell: Any) -> list[dict[str, Any]]:
    """Turn one JSON-in-a-string CSV cell into a list of dicts. Never raises.

    TMDB stores lists inside single CSV cells, e.g.::

        '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'

    ``ast.literal_eval`` reads that *text* as a real Python list. It only accepts
    literals (strings, numbers, lists, dicts, True/False/None) and refuses
    anything that would *execute* code, which is what makes it safe.

    Any cell we cannot read becomes ``[]``. That is a deliberate trade-off: a
    single malformed row loses its own genres, but the run still completes.
    """
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError, TypeError):
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def parse_names(cell: Any, key: str = "name") -> list[str]:
    """Extract the ``name`` of every entry, ignoring ids and empty names."""
    return [str(item[key]).strip() for item in _to_list(cell) if item.get(key)]


def _billing_order(item: dict[str, Any]) -> int:
    """Sort key for cast: TMDB's ``order`` = billing position (0 is top-billed)."""
    order = item.get("order")
    return order if isinstance(order, int) else 10**6      # unknown -> last


def parse_cast(cell: Any, top_n: int = TOP_N_CAST) -> list[str]:
    """Return the ``top_n`` most prominently billed actors, in billing order."""
    items = sorted(_to_list(cell), key=_billing_order)
    return [str(i["name"]).strip() for i in items if i.get("name")][:top_n]


def parse_directors(crew_cell: Any) -> list[str]:
    """Return every crew member whose job is exactly ``Director``.

    Always a list, never a single string: 308 movies in this dataset have
    co-directors (the Russo brothers, the Wachowskis, Pixar's paired directors),
    so collapsing to one name would silently discard real signal.
    """
    return [
        str(item["name"]).strip()
        for item in _to_list(crew_cell)
        if item.get("job") == "Director" and item.get("name")
    ]


def to_pipe(values: list[str]) -> str:
    """Join a list into a pipe string, dropping blanks and repeats, keeping order.

    Any separator character found *inside* a value is rewritten to ``"/"`` so the
    encoding stays unambiguous by construction. This is not hypothetical: TMDB
    credits the director ``'张立 | Zhang Li'``, whose name literally contains the
    separator. Without this line, splitting that field would invent a phantom
    director called ``'Zhang Li'``.
    """
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        value = str(raw).strip().replace(PIPE, PIPE_SUBSTITUTE)
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return PIPE.join(out)


def pipe_to_list(cell: Any) -> list[str]:
    """Split a pipe string back into a list. Exists so the round trip is testable."""
    if not isinstance(cell, str) or not cell:
        return []
    return [part for part in cell.split(PIPE) if part]


# ===========================================================================
# Pipeline
# ===========================================================================
def _log(steps: list[dict], step: str, before: int, after: int, note: str = "") -> None:
    """Record one cleaning step so no row vanishes without a number attached."""
    steps.append(
        {
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "note": note,
        }
    )


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both raw CSVs, with a helpful error if they are missing."""
    missing = [p.name for p in (MOVIES_CSV, CREDITS_CSV) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw file(s): {missing}. Expected in {RAW_DIR}. "
            "Download https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata"
        )
    return pd.read_csv(MOVIES_CSV), pd.read_csv(CREDITS_CSV)


def merge_tables(movies: pd.DataFrame, credits: pd.DataFrame) -> pd.DataFrame:
    """Left-join credits onto movies using ``id`` / ``movie_id``."""
    # Sanity: the two tables must describe the same films, or a left join would
    # quietly produce rows full of NaN cast/crew.
    ids_only_right = set(credits["movie_id"]) - set(movies["id"])
    if ids_only_right:
        raise ValueError(f"{len(ids_only_right)} credit rows have no matching movie id")

    creds = credits.rename(columns={"movie_id": "id"}).drop(columns=["title"])
    merged = movies.merge(creds, on="id", how="left", validate="one_to_one")
    return merged


def add_parsed_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the four JSON-in-a-string columns into pipe-separated strings."""
    out = df.copy()
    out["genres"] = out["genres"].apply(lambda c: to_pipe(parse_names(c)))
    out["keywords"] = out["keywords"].apply(lambda c: to_pipe(parse_names(c)))
    out["cast"] = out["cast"].apply(lambda c: to_pipe(parse_cast(c)))
    out["director"] = out["crew"].apply(lambda c: to_pipe(parse_directors(c)))
    return out


def add_derived_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Add release_year; normalise 'unknown' sentinels to NaN."""
    out = df.copy()

    # release_date -> release_year. errors="coerce": unparseable becomes NaT.
    out["release_year"] = pd.to_datetime(
        out["release_date"], errors="coerce"
    ).dt.year.astype("Int64")

    # TMDB writes "unknown" as 0 for runtime. A 0-minute film does not exist, so
    # keeping it would drag every later statistic down.
    # .where keeps the dtype numeric (float64) and turns the zeros into NaN,
    # unlike .replace(0, pd.NA) which would silently turn the column into objects.
    out["runtime"] = out["runtime"].where(out["runtime"] != 0)
    return out


def clean(df: pd.DataFrame, steps: list[dict]) -> pd.DataFrame:
    """Apply the row-level cleaning rules, logging the count at every stage."""
    out = df.copy()

    # --- 1. blank titles ---------------------------------------------------
    before = len(out)
    title_ok = out["title"].notna() & (out["title"].astype(str).str.strip() != "")
    out = out[title_ok]
    _log(steps, "drop rows with a missing/blank title", before, len(out),
         "title is the lookup key, an empty one is unusable")

    # --- 2. duplicate ids --------------------------------------------------
    before = len(out)
    out = out.drop_duplicates(subset=["id"], keep="first")
    _log(steps, "drop duplicate ids (keep first)", before, len(out),
         "one row per TMDB id")

    # --- 3. duplicate titles, but ONLY with the same release year -----------
    before = len(out)
    key = pd.DataFrame(
        {
            "title_key": out["title"].str.strip().str.casefold(),
            "year_key": out["release_year"],
        }
    )
    is_dup = key.duplicated(keep="first")
    # A row with an unknown year can never be *proven* to be a duplicate, so we
    # keep it. Remakes share a title but not a year and must survive.
    is_drop = is_dup & out["release_year"].notna()
    n_same_title_other_year = int(
        key["title_key"].duplicated(keep=False).sum() - is_drop.sum()
    )
    out = out[~is_drop]
    _log(steps, "drop duplicate (title + release_year)", before, len(out),
         f"kept {n_same_title_other_year} rows sharing a title with a different "
         "year (remakes / different films)")

    # --- 4. rows with no usable content at all ------------------------------
    before = len(out)
    has_any_text = (
        out["overview"].fillna("").str.strip().ne("")
        | out["genres"].ne("")
        | out["keywords"].ne("")
        | out["cast"].ne("")
        | out["director"].ne("")
    )
    out = out[has_any_text]
    _log(steps, "drop rows with no usable text at all", before, len(out),
         "a movie with empty everything can never be recommended")

    return out


def build_dataset(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the whole pipeline. Returns ``(movies_df, steps_df)``.

    Parameters
    ----------
    save:
        Write ``data/processed/movies.csv`` and ``reports/preprocessing_steps.json``.
    """
    steps: list[dict] = []

    movies, credits = load_raw()
    _log(steps, "load raw tmdb_5000_movies.csv", len(movies), len(movies), "raw rows")

    merged = merge_tables(movies, credits)
    _log(
        steps,
        "merge movies + credits on id",
        len(movies),
        len(merged),
        f"credits has {len(credits):,} rows; ids match 1:1, so no row is gained or lost",
    )

    parsed = add_parsed_fields(merged)
    parsed = add_derived_fields(parsed)

    # Missing overview is not missing *movie*: we keep the row and note it.
    n_no_overview = int(parsed["overview"].isna().sum())
    parsed["overview"] = parsed["overview"].fillna("")
    n_no_date = int(parsed["release_date"].isna().sum())

    cleaned = clean(parsed, steps)

    final = cleaned[OUTPUT_COLUMNS].reset_index(drop=True)

    # --- coverage facts, logged as notes rather than silent edits -----------
    steps.append(
        {
            "step": "fields filled in place (no rows removed)",
            "rows_before": len(final),
            "rows_after": len(final),
            "rows_removed": 0,
            "note": (
                f"overview missing -> '' ({n_no_overview}); release_date missing ({n_no_date}); "
                f"no genres {(final['genres'] == '').sum()}, "
                f"no keywords {(final['keywords'] == '').sum()}, "
                f"no cast {(final['cast'] == '').sum()}, "
                f"no director {(final['director'] == '').sum()}"
            ),
        }
    )

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        final.to_csv(PROCESSED_CSV, index=False, encoding="utf-8")
        STEPS_JSON.write_text(json.dumps(steps, indent=2), encoding="utf-8")

    return final, pd.DataFrame(steps)


def load_processed() -> pd.DataFrame:
    """Load the cleaned table with **no parsing needed** — pipes stay strings.

    Two CSV caveats handled explicitly, because both bite silently otherwise:

    1. A nullable integer written to CSV is stored as ``2010.0`` and read back as
       ``float64``, since plain CSV has no "integer with a blank" type. We pin
       ``release_year`` back to ``Int64``.
    2. An empty text cell and a missing value are the *same bytes* in a CSV, so
       pandas reads ``""`` back as ``NaN``. We restore ``""`` for the text
       columns so the reloaded frame is identical to the one that was saved.

    (Both of these are what Parquet would have given us for free.)
    """
    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(
            f"{PROCESSED_CSV} not found. Run `python -m src.cinelens.data` first."
        )
    df = pd.read_csv(
        PROCESSED_CSV,
        dtype={"release_year": "Int64", "runtime": "float64"},
    )
    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna("")
    return df


if __name__ == "__main__":
    df, steps = build_dataset()
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 80)
    print(steps.to_string(index=False))
    print(f"\nwrote {PROCESSED_CSV.relative_to(REPO_ROOT)}  "
          f"({len(df):,} rows x {df.shape[1]} columns)")
    print(f"wrote {STEPS_JSON.relative_to(REPO_ROOT)}")
