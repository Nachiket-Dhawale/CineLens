"""Text normalisation: turning human-readable fields into model-ready tokens.

The rule this module follows
============================
Two kinds of text live in this dataset, and they need *different* treatment.

**Identities** — cast and director. A person is a fixed thing. ``"Tom Holland"`` and
``"Tom Hollander"`` are different people, so stemming must never touch them. Stopword
removal is worse: ``"Don Cheadle"`` would become ``cheadle``, because "don" is a
stopword. Both were measured on the real data, not assumed.

**Concepts** — genres, keywords and the overview. Here morphological variants really are
the same idea: ``addicted`` / ``addiction`` / ``addict``. Stemming them together is a win.

So:

===========  =========  ============  ======  ============
field        lowercase  stopwords     stem    collapse
===========  =========  ============  ======  ============
overview     yes        yes           yes     no (prose)
genres       yes        no            no      yes
keywords     yes        no            yes     yes
cast         yes        no            no      yes
director     yes        no            no      yes
===========  =========  ============  ======  ============

"Collapse" means removing the spaces inside a phrase so it becomes a **single token**:
``"Sam Worthington"`` -> ``"samworthington"``. A person or a curated tag is one thing, so
it should be one token.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from .data import pipe_to_list

#: Matches runs of letters/digits, Unicode-aware, excluding underscores.
#: This is how we drop punctuation without throwing away accented names:
#: "Léa Seydoux" stays "léa seydoux", "Robert Downey Jr." loses only the full stop.
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STEMMER = PorterStemmer()

#: Which pipeline each stored field goes through. Read by ``clean_frame``.
IDENTITY_FIELDS = ("cast", "director")
CONCEPT_FIELDS = ("genres", "keywords")
PROSE_FIELDS = ("overview",)
STOPWORD_FREE_CONCEPT_FIELDS = ("keywords",)      # concepts that benefit from stemming


class MissingNLTKData(RuntimeError):
    """Raised when NLTK's downloaded corpora are absent."""


# ---------------------------------------------------------------------------
# NLTK resources (loaded once, lazily)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def stopword_set() -> frozenset[str]:
    """The 198 English stopwords, loaded once per process."""
    try:
        return frozenset(stopwords.words("english"))
    except LookupError as exc:                     # pragma: no cover - env issue
        raise MissingNLTKData(
            "NLTK stopwords are not downloaded. Run:\n"
            "  conda run -n movierec python -c "
            "\"import nltk; nltk.download(['stopwords','punkt','punkt_tab'])\""
        ) from exc


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def normalize(text: object) -> list[str]:
    """Lowercase and split into alphanumeric word chunks, discarding punctuation.

    >>> normalize("Sci-Fi & Action!")
    ['sci', 'fi', 'action']
    """
    if text is None:
        return []
    return _WORD_RE.findall(str(text).lower())


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    """Porter-stem a single word: running -> run, addicted -> addict.

    Cached because the same overview words recur across thousands of films;
    stemming is the slowest part of cleaning.
    """
    return _STEMMER.stem(word)


def remove_stopwords(words: list[str]) -> list[str]:
    """Drop words carrying no distinguishing information."""
    stops = stopword_set()
    return [w for w in words if w not in stops]


# ---------------------------------------------------------------------------
# The three cleaning pipelines
# ---------------------------------------------------------------------------
@lru_cache(maxsize=200_000)
def clean_concept(phrase: str, stem_words: bool = True) -> str:
    """Turn one multi-word tag into a **single** token.

    Stemming runs *before* collapsing, so plurals still unify, but the result is a
    stem-form::

    >>> clean_concept("Science Fiction", stem_words=False)
    'sciencefiction'
    >>> clean_concept("Science Fiction")          # default stems: scienc + fiction
    'sciencfiction'
    >>> clean_concept("addicted")
    'addict'
    """
    words = normalize(phrase)
    if stem_words:
        words = [_STEMMER.stem(w) for w in words]
    return "".join(words)


@lru_cache(maxsize=200_000)
def clean_identity(name: str) -> str:
    """Turn a person's name into a single token, **never** stemmed or stopworded.

    >>> clean_identity("Sam Worthington")
    'samworthington'
    >>> clean_identity("Don Cheadle")     # "don" is a stopword; we keep it
    'doncheadle'
    """
    return "".join(normalize(name))


@lru_cache(maxsize=100_000)
def clean_prose(text: str) -> str:
    """Clean free text: tokenize, drop stopwords and punctuation, stem, rejoin.

    >>> clean_prose("A thief who steals secrets through dream sharing.")
    'thief steal secret dream share'

    Known limitation, pinned by tests: a hyphenated compound such as
    ``dream-sharing`` arrives from ``word_tokenize`` as ONE token, fails the
    ``fullmatch`` word filter below, and is dropped wholesale rather than split
    into ``dream`` + ``sharing``. Fixing that would change the vocabulary (and
    every downstream similarity) built in Steps 5-8, so it is documented here
    instead of silently "fixed" mid-project.
    """
    if not text:
        return ""
    try:
        tokens = word_tokenize(str(text).lower())
    except LookupError as exc:                     # pragma: no cover - env issue
        raise MissingNLTKData(
            "NLTK 'punkt_tab' tokenizer data is missing. Run:\n"
            "  conda run -n movierec python -c "
            "\"import nltk; nltk.download(['stopwords','punkt','punkt_tab'])\""
        ) from exc

    # word_tokenize keeps punctuation as its own tokens; fullmatch keeps only words.
    words = [tok for tok in tokens if _WORD_RE.fullmatch(tok)]
    return " ".join(stem(word) for word in remove_stopwords(words))


# ---------------------------------------------------------------------------
# Field-level helpers
# ---------------------------------------------------------------------------
def clean_tags(pipe_cell: str, *, stem_words: bool) -> list[str]:
    """Clean a pipe-separated field into a list of single-token tags.

    ``stem_words`` is True for concept tags (keywords) and False for identities
    (cast, director) and for genres (a closed vocabulary with no variants).

    Duplicates are removed while preserving original order. That matters because
    stemming can collapse two distinct tags onto one token — a movie tagged both
    ``addicted`` and ``addiction`` would otherwise produce ``["addict", "addict"]``
    and the term would be counted twice by TF-IDF, inflating its weight.
    """
    tokens: list[str] = []
    seen: set[str] = set()
    for value in pipe_to_list(pipe_cell):
        token = clean_concept(value, stem_words)
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def clean_frame(movies: pd.DataFrame) -> pd.DataFrame:
    """Clean every text field. Raw columns are left untouched for explanations.

    Returns a new frame with the same index and five columns of cleaned values:
    ``overview`` is a token string, the four tag columns are lists of tokens.
    """
    missing = [c for c in (*PROSE_FIELDS, *CONCEPT_FIELDS, *IDENTITY_FIELDS)
               if c not in movies.columns]
    if missing:
        raise KeyError(f"clean_frame is missing required columns: {missing}")

    cleaned = pd.DataFrame(index=movies.index)
    cleaned["overview"] = movies["overview"].map(clean_prose)
    cleaned["genres"] = movies["genres"].map(lambda c: clean_tags(c, stem_words=False))
    cleaned["keywords"] = movies["keywords"].map(lambda c: clean_tags(c, stem_words=True))
    cleaned["cast"] = movies["cast"].map(lambda c: clean_tags(c, stem_words=False))
    cleaned["director"] = movies["director"].map(lambda c: clean_tags(c, stem_words=False))
    return cleaned


def vocabulary(tokens: pd.Series) -> set[str]:
    """Distinct tokens in a column of lists or token strings. Used for reporting."""
    seen: set[str] = set()
    for value in tokens:
        seen.update(value.split() if isinstance(value, str) else value)
    return seen


# ---------------------------------------------------------------------------
# Assembling the "soup"
# ---------------------------------------------------------------------------
#: Fields combined into the soup, in concatenation order.
SOUP_FIELDS = ("genres", "keywords", "cast", "director", "overview")

#: Every field counts once — the "plain" soup. This is the honest baseline.
PLAIN_WEIGHTS: dict[str, int] = {field: 1 for field in SOUP_FIELDS}

#: Weights for the weighted soup.
#:
#: **These were revised in Step 5 after measuring them.** The original Step 4 guess was
#: ``{genres: 3, keywords: 2, cast: 2, director: 2, overview: 1}`` and it was wrong in two
#: ways that only became visible once the vectors existed:
#:
#: 1. ``genres: 3`` was actively harmful. Every pair of films shares a genre or two, so
#:    genre overlap became a *floor* under every similarity score and swamped the real
#:    signal: 60-100% of the score for most top-10 neighbours, and matches like a parody
#:    film ranking next to *Inception* purely on shared Action/Adventure. Genre overlap is
#:    necessary but nowhere near sufficient, so it now contributes ~0.6% of the vector.
#:
#: 2. ``director: 2`` made the strongest single signal invisible. A movie has one director
#:    token and ~7.5 keyword tokens; since a field's contribution to the L2-normalised
#:    vector grows with token count, the director needed roughly
#:    ``2 * sqrt(7.52 / 1.08) ~= 5`` times the keyword weight just to be visible. At weight
#:    2, *Inception* returned no Christopher Nolan films at all. At 4 it accounts for ~21%
#:    of the vector and returns six.
#:
#: The remaining values are still reasoned guesses. A proper ablation over the whole
#: catalogue (genre-overlap precision@10) is the evaluation step's job, not five
#: hand-picked films.
DEFAULT_WEIGHTS: dict[str, int] = {
    "genres": 1,
    "keywords": 2,
    "cast": 2,
    "director": 4,
    "overview": 1,
}


def _as_tokens(value: object) -> list[str]:
    """Accept either a token string (overview) or a list of tokens (tag fields)."""
    if isinstance(value, str):
        return value.split()
    return list(value)  # type: ignore[arg-type]


def build_soup(
    cleaned: pd.DataFrame,
    weights: dict[str, int] | None = None,
) -> pd.Series:
    """Concatenate the cleaned fields into one bag-of-words string per movie.

    Parameters
    ----------
    cleaned:
        Output of :func:`clean_frame`.
    weights:
        Multiplier per field. Omitted -> :data:`PLAIN_WEIGHTS` (everything counts once).

    Notes
    -----
    Weighting is implemented as **term repetition**: a field with weight 3 contributes its
    tokens three times, which raises their term frequency. That is the only way to express
    weight inside a single bag-of-words string, and it is why the weights must be integers.

    Fractional weights need a separate TF-IDF matrix per field, scaled and hstacked. That
    is the ablation upgrade, not something a single concatenated string can express.
    """
    requested = dict(weights) if weights is not None else dict(PLAIN_WEIGHTS)

    unknown = set(requested) - set(SOUP_FIELDS)
    if unknown:
        raise KeyError(f"unknown soup field(s): {sorted(unknown)}")
    missing = [field for field in SOUP_FIELDS if field not in cleaned.columns]
    if missing:
        raise KeyError(f"cleaned frame is missing: {missing}")

    invalid = {
        field: requested.get(field, 1)
        for field in SOUP_FIELDS
        if not isinstance(requested.get(field, 1), int) or requested.get(field, 1) < 1
    }
    if invalid:
        raise ValueError(f"weights must be integers >= 1, got {invalid}")

    blocks = [
        cleaned[field].map(lambda v, w=requested.get(field, 1): " ".join(_as_tokens(v) * w))
        for field in SOUP_FIELDS
    ]

    soup = blocks[0]
    for block in blocks[1:]:
        soup = soup.str.strip() + " " + block
    # Empty fields leave double spaces, which would create empty tokens.
    return soup.str.replace(r"\s+", " ", regex=True).str.strip()


def soup_token_counts(soup: pd.Series) -> pd.Series:
    """Number of tokens per movie in a soup."""
    return soup.str.split().str.len()


def token_field_map(cleaned: pd.DataFrame) -> dict[str, str]:
    """Map every token in the vocabulary to the field that introduced it.

    When a token appears in more than one field, the first field in
    :data:`SOUP_FIELDS` order wins. That is an arbitrary but *stable* choice, and
    it is only used for reporting — which field a similarity score came from.

    Used to answer "why is this recommended?" without recomputing anything: the
    score is a sum of per-token products, so grouping those products by owner
    field turns one number into an explanation.
    """
    owner: dict[str, str] = {}
    for field in SOUP_FIELDS:
        for value in cleaned[field]:
            tokens = value.split() if isinstance(value, str) else value
            for token in tokens:
                owner.setdefault(token, field)
    return owner

