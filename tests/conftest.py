"""Shared fixtures: a small synthetic catalogue with known overlaps.

The synthetic films mirror the *processed* schema (pipe-separated fields)
and are wired so the expected behaviour is knowable by hand: a Nolan cluster
(Inception / Interstellar / The Prestige / The Dark Knight), a Lasseter
cluster (Toy Story ×2 / Cars), two Batmans (1966/1989), one disjoint romance,
one numeric-titled war film, and one undated film with missing runtime.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cinelens.data import load_processed  # noqa: E402
from src.cinelens.model import Recommender  # noqa: E402

WEB_DATA = REPO_ROOT / "web" / "data"


def _row(**overrides):
    row = {
        "id": 0,
        "title": "",
        "release_date": "2000-01-01",
        "release_year": 2000,
        "overview": "",
        "genres": "",
        "keywords": "",
        "cast": "",
        "director": "",
        "runtime": 100.0,
        "vote_average": 7.0,
        "vote_count": 1000,
        "popularity": 10.0,
        "original_language": "en",
        "budget": 0,
        "revenue": 0,
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="session")
def synthetic_movies() -> pd.DataFrame:
    rows = [
        _row(id=101, title="Inception", release_date="2010-07-16", release_year=2010,
             overview="A thief steals secrets from dreams.",
             genres="Action|Science Fiction", keywords="dream|heist|subconsciousness",
             cast="Leonardo DiCaprio|Joseph Gordon-Levitt", director="Christopher Nolan",
             runtime=148.0, vote_average=8.8, vote_count=30000),
        _row(id=102, title="Interstellar", release_date="2014-11-07", release_year=2014,
             overview="Explorers travel through a wormhole to save humanity.",
             genres="Adventure|Drama|Science Fiction", keywords="space|time travel",
             cast="Matthew McConaughey|Michael Caine", director="Christopher Nolan",
             runtime=169.0, vote_average=8.7, vote_count=28000),
        _row(id=103, title="The Prestige", release_date="2006-10-20", release_year=2006,
             overview="Two magicians feud over the perfect illusion.",
             genres="Drama|Mystery", keywords="magic|obsession",
             cast="Christian Bale|Hugh Jackman|Michael Caine", director="Christopher Nolan",
             runtime=130.0, vote_average=8.5, vote_count=15000),
        _row(id=104, title="The Dark Knight", release_date="2008-07-18", release_year=2008,
             overview="Batman faces the Joker as chaos spreads through Gotham.",
             genres="Action|Crime|Drama", keywords="superhero|chaos|joker",
             cast="Christian Bale|Michael Caine", director="Christopher Nolan",
             runtime=152.0, vote_average=9.0, vote_count=32000),
        _row(id=201, title="Toy Story", release_date="1995-11-22", release_year=1995,
             overview="A cowboy doll feels replaced by a flashy new toy.",
             genres="Animation|Comedy", keywords="toy|friendship|jealousy",
             cast="Tom Hanks|Tim Allen", director="John Lasseter",
             runtime=81.0, vote_average=8.3, vote_count=14000),
        _row(id=202, title="Toy Story 2", release_date="1999-11-24", release_year=1999,
             overview="Toys rescue Woody from a collector who wants to sell him.",
             genres="Animation|Comedy", keywords="toy|rescue|collector",
             cast="Tom Hanks|Tim Allen", director="John Lasseter",
             runtime=93.0, vote_average=7.9, vote_count=9000),
        _row(id=203, title="Cars", release_date="2006-06-09", release_year=2006,
             overview="A race car learns humility in a small desert town.",
             genres="Animation|Comedy|Adventure", keywords="car|racing|small town",
             cast="Owen Wilson|Paul Newman", director="John Lasseter",
             runtime=117.0, vote_average=7.2, vote_count=8000),
        _row(id=301, title="Batman", release_date="1966-07-30", release_year=1966,
             overview="A camp superhero fights villains in Gotham City.",
             genres="Action|Adventure", keywords="superhero|parody|camp",
             cast="Adam West|Burt Ward", director="Leslie H. Martinson",
             runtime=104.0, vote_average=6.5, vote_count=900),
        _row(id=302, title="Batman", release_date="1989-06-23", release_year=1989,
             overview="A dark superhero faces the Joker in Gotham.",
             genres="Action|Crime", keywords="superhero|dark|joker",
             cast="Michael Keaton|Jack Nicholson", director="Tim Burton",
             runtime=126.0, vote_average=7.5, vote_count=11000),
        _row(id=401, title="Amelie", release_date="2001-04-25", release_year=2001,
             overview="A shy waitress quietly improves lives in Paris.",
             genres="Romance|Comedy", keywords="paris|whimsical|waitress",
             cast="Audrey Tautou", director="Jean-Pierre Jeunet",
             original_language="fr", runtime=122.0, vote_average=8.3, vote_count=13000),
        _row(id=501, title="1917", release_date="2019-12-25", release_year=2019,
             overview="Two soldiers cross enemy territory on a wartime mission.",
             genres="War|History", keywords="war|mission|trenches",
             cast="George MacKay|Dean-Charles Chapman", director="Sam Mendes",
             runtime=119.0, vote_average=8.0, vote_count=6000),
        _row(id=601, title="Undated Film", release_date=None, release_year=None,
             overview="An obscure documentary about mountain rescuers.",
             genres="Documentary", keywords="mountain|rescue",
             cast="Ada Lovelace", director="Dana White",
             runtime=float("nan"), vote_average=9.8, vote_count=3),
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def recommender(synthetic_movies: pd.DataFrame) -> Recommender:
    return Recommender(synthetic_movies)


@pytest.fixture(scope="session")
def processed_movies() -> pd.DataFrame:
    if not (REPO_ROOT / "data" / "processed" / "movies.csv").exists():
        pytest.skip("data/processed/movies.csv not built")
    return load_processed()


@pytest.fixture(scope="session")
def web_movies_payload() -> dict:
    path = WEB_DATA / "movies.json"
    if not path.exists():
        pytest.skip("web/data/movies.json not exported")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def web_neighbors_payload() -> dict:
    path = WEB_DATA / "neighbors.json"
    if not path.exists():
        pytest.skip("web/data/neighbors.json not exported")
    return json.loads(path.read_text(encoding="utf-8"))
