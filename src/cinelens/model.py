"""The vector space: TF-IDF weighting and cosine similarity.

Two ideas, one goal
===================
The soup from Step 4 is text. To compare two movies we need numbers, and the
numbers must encode one thing: **how much evidence of shared identity does this
token carry?**

TF-IDF gives each token a weight:

    tf-idf = tf * idf = (count in this movie) * log(N / (1 + movies containing it))

The ``tf`` half says "this token is present here". The ``idf`` half says "and
that is worth something, because not every movie has it". A token in every single
movie contributes nothing — the recommender should not reward two films for both
being films.

Cosine similarity then answers "how aligned are two movies' evidence?" by taking
the cosine of the angle between their vectors:

    cos(a, b) = (a . b) / (|a| |b|)

Because :class:`TfidfVectorizer` L2-normalises every row by default, ``|a| = 1``
and the cosine collapses to a plain dot product. That is why ``X @ X[i]`` is a
correct and very fast similarity query.

Everything here is deliberately computed **on demand for one movie** rather than
materialising a 4,803 x 4,803 similarity table. See
:func:`memory_report` for the measured reason.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import pipe_to_list
from .text import (
    DEFAULT_WEIGHTS,
    SOUP_FIELDS,
    build_soup,
    clean_concept,
    clean_frame,
    clean_identity,
    stem,
    token_field_map,
)

#: We already tokenized in ``text.py``, so the vectorizer must not re-tokenize.
#:
#: * ``tokenizer=str.split``  - the soup is space-separated tokens already.
#: * ``token_pattern=None``   - silences sklearn and skips its regex entirely.
#: * ``lowercase=False``      - everything is already lowercase; redoing it costs time.
#: * ``norm="l2"``            - scale every row to unit length, which makes
#:   cosine similarity equal to a dot product (see the module docstring).
TFIDF_PARAMS: dict[str, object] = {
    "tokenizer": str.split,
    "preprocessor": None,
    "token_pattern": None,
    "lowercase": False,
    "norm": "l2",
}


@dataclass(frozen=True)
class VectorSpace:
    """A fitted TF-IDF model plus the sparse matrix it produced.

    Attributes
    ----------
    vectorizer:
        The fitted :class:`TfidfVectorizer`. Kept so the same vocabulary can
        score a *new* document later (the mood-search feature needs this).
    matrix:
        CSR matrix of shape ``(n_movies, n_vocabulary)``, L2-normalised rows.
    """

    vectorizer: TfidfVectorizer
    matrix: sparse.csr_matrix

    @cached_property
    def names(self) -> np.ndarray:
        """Token for each column, built once.

        ``get_feature_names_out()`` allocates and sorts the whole vocabulary, so
        calling it per token or per query is a silent performance disaster — it
        made ``recommend()`` take 641 ms instead of 6 ms. Cached here so every
        caller shares one array.
        """
        return self.vectorizer.get_feature_names_out()

    @property
    def n_documents(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_features(self) -> int:
        return self.matrix.shape[1]

    def vocabulary(self) -> dict[str, int]:
        """Token -> column index."""
        return self.vectorizer.vocabulary_

    def idf(self, token: str) -> float:
        """The IDF weight the vectorizer assigned to ``token``."""
        column = self.vectorizer.vocabulary_[token]
        return float(self.vectorizer.idf_[column])

    def similarity_to(self, index: int) -> np.ndarray:
        """Cosine similarity of document ``index`` against **every** document.

        Returns a dense array of length ``n_documents``. Cheap because the rows
        are unit vectors, so this is one sparse-times-sparse product whose result
        is only 1 x n and immediately becomes dense.

        Note the explicit ``.toarray()``: ``np.asarray`` on a scipy sparse matrix
        gives a 0-d *object* array holding the matrix, not the numbers inside it.
        """
        row = self.matrix[index]
        product = row @ self.matrix.T
        return np.asarray(product.toarray()).ravel()


def index_of(titles: pd.Series, title: str) -> int:
    """Positional index of an exact title. Raises if absent or ambiguous.

    Deliberately exact: fuzzy matching belongs in Step 6, where it is a
    user-facing feature with its own tests. This helper is for the notebook and
    for code that already knows the title.
    """
    hits = np.flatnonzero(titles.to_numpy() == title)
    if len(hits) == 0:
        raise KeyError(f"no movie titled {title!r}")
    if len(hits) > 1:
        raise KeyError(f"{title!r} is ambiguous: {len(hits)} rows share that title")
    return int(hits[0])


def fit(soup: pd.Series) -> VectorSpace:
    """Fit TF-IDF on the soup and return the vector space.

    Parameters
    ----------
    soup:
        One token string per movie, from :func:`cinelens.text.build_soup`.
    """
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    matrix = vectorizer.fit_transform(soup)
    # CSR is the right layout for row-wise access (one query against everything).
    return VectorSpace(vectorizer=vectorizer, matrix=matrix.tocsr())


def top_k(similarities: np.ndarray, k: int = 10, *, skip: int | None = None) -> list[tuple[int, float]]:
    """The ``k`` highest-scoring documents as ``(index, score)``, best first.

    ``skip`` excludes one index — normally the query movie itself, which is
    always its own nearest neighbour at similarity 1.0 and would otherwise
    occupy the top slot of every result list.
    """
    if k < 1:
        raise ValueError("k must be >= 1")

    scores = np.array(similarities, dtype=float, copy=True)
    if skip is not None:
        scores[skip] = -np.inf          # -inf, not 0: a real 0.0 score is still a candidate

    # argpartition is O(n) for the top-k set; only that set gets sorted.
    if k < len(scores):
        candidates = np.argpartition(-scores, k - 1)[:k]
    else:
        candidates = np.arange(len(scores))

    # A skipped document is parked at -inf so it cannot win a slot. When k is
    # larger than the catalogue, the candidate set is "everything", so the
    # placeholder would otherwise be returned as a result. Drop non-finite
    # scores (which also discards any NaN that slipped in).
    candidates = candidates[np.isfinite(scores[candidates])]

    order = candidates[np.argsort(-scores[candidates])]
    return [(int(i), float(scores[i])) for i in order]


# ---------------------------------------------------------------------------
# Explaining a score
# ---------------------------------------------------------------------------
def _row_weights(matrix: sparse.csr_matrix, index: int) -> dict[int, float]:
    """``{column: weight}`` for one row, as a plain dict."""
    row = matrix[index].tocoo()
    return {int(col): float(val) for col, val in zip(row.col, row.data)}


def shared_tokens(
    space: VectorSpace,
    first: int,
    second: int,
) -> list[tuple[str, float]]:
    """Tokens present in both documents, with their contribution to the dot product.

    The cosine similarity of two L2-normalised rows is ``sum(a_t * b_t)`` over
    shared tokens only — so these contributions add up to the score exactly.
    Sorting them descending gives the reasons, largest reason first.
    """
    a = _row_weights(space.matrix, first)
    b = _row_weights(space.matrix, second)
    names = space.names
    contributions = [(str(names[col]), a[col] * b[col]) for col in a.keys() & b.keys()]
    contributions.sort(key=lambda pair: -pair[1])
    return contributions


def field_contributions(
    space: VectorSpace,
    first: int,
    second: int,
    owner: dict[str, str],
) -> dict[str, float]:
    """Group a similarity score by which field each shared token came from.

    Returns raw contributions (they sum to the cosine similarity). Divide by the
    total for shares. A field that never overlaps simply does not appear.
    """
    totals: dict[str, float] = {}
    for token, value in shared_tokens(space, first, second):
        field = owner.get(token, "other")
        totals[field] = totals.get(field, 0.0) + value
    return dict(sorted(totals.items(), key=lambda pair: -pair[1]))


def vector_composition(space: VectorSpace, index: int, owner: dict[str, str]) -> dict[str, float]:
    """Which fields make up a single movie's vector, as percentages of its mass.

    The row is unit length, so the squared weight of each token is its share of
    the vector. This is the diagnostic that showed genres were dominating.
    """
    totals: dict[str, float] = {}
    names = space.names
    for column, value in _row_weights(space.matrix, index).items():
        token = str(names[column])
        field_name = owner.get(token, "other")
        totals[field_name] = totals.get(field_name, 0.0) + value * value
    total = sum(totals.values()) or 1.0
    return {field_name: round(100 * value / total, 1)
            for field_name, value in sorted(totals.items(), key=lambda pair: -pair[1])}


def memory_report(space: VectorSpace, dtype: type = np.float64) -> dict[str, float | int | str]:
    """Measure what the two possible similarity strategies actually cost.

    Report, all measured rather than estimated:

    * the sparse TF-IDF matrix and its density
    * the same matrix if stored densely
    * the full pairwise similarity table (which we deliberately never build)
    """
    matrix = space.matrix
    rows, cols = matrix.shape
    nnz = int(matrix.nnz)

    dense_bytes = rows * cols * np.dtype(dtype).itemsize
    pairwise_bytes = rows * rows * np.dtype(dtype).itemsize
    sparse_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)

    return {
        "documents": rows,
        "vocabulary": cols,
        "non_zero": nnz,
        "density_pct": round(100 * nnz / (rows * cols), 4),
        "sparse_mb": round(sparse_bytes / 1024**2, 2),
        "dense_mb": round(dense_bytes / 1024**2, 2),
        "pairwise_mb": round(pairwise_bytes / 1024**2, 2),
        "compression_x": round(dense_bytes / sparse_bytes, 1),
        "dtype": np.dtype(dtype).name,
    }


# ===========================================================================
# Turning a title into recommendations
# ===========================================================================
#: A trailing ``(1989)`` or ``1989`` at the end of a query, used to disambiguate
#: remakes that share a title. Only ever applied to break a tie — see
#: :meth:`Recommender.resolve`.
_YEAR_RE = re.compile(r"[\(\[]?(\d{4})[\)\]]?\s*$")

#: Below this fuzzy score we refuse to guess. 70 lets `incepton` (82) and
#: `the godfater` (85 against the right answer) through while rejecting
#: unrelated words.
DEFAULT_CUTOFF = 70.0


def title_scorer(query: str, choice: str, **_: object) -> float:
    """Length-normalised similarity that tolerates typos *and* word order.

    Why not ``fuzz.WRatio``, the usual default? WRatio takes the **maximum** of
    several scorers including ``partial_ratio``, which compares the query against
    substrings of the candidate. That is right for "find this person's name inside
    a long address", and wrong for titles: it made ``'the godfater'`` score 85.5
    against *Pirates of the Caribbean: At World's End* and beat *The Godfather*,
    and it turned ``'1917'`` into *9*.

    Both scorers below are symmetric ratio comparisons over the whole string:

    * ``ratio`` — Levenshtein distance, length-normalised. Catches typos.
    * ``token_sort_ratio`` — sorts the words first, so ``"story toy"`` still
      matches ``"Toy Story"``.

    Neither can be inflated by matching a fragment, because neither looks at
    fragments.
    """
    query_text = query.casefold()
    choice_text = choice.casefold()
    return max(
        fuzz.ratio(query_text, choice_text),
        fuzz.token_sort_ratio(query_text, choice_text),
    )


def _title_key(text: str) -> str:
    """Normalise a title for exact matching: case, punctuation and spacing ignored."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def token_glossary(
    raw_values: Iterable[str],
    to_token: Callable[[str], str],
) -> dict[str, str]:
    """Map a cleaned token back to the most common human-readable original.

    The model works on stems (`subconsci`, `leonardodicaprio`), which are useless
    in a UI. This builds the reverse index *from the data*, so explanations show
    `subconsciousness` and `Leonardo DiCaprio` while the score is still computed
    on the stem.

    Where several originals collapse onto one stem — `addicted` and `addiction`
    both become `addict` — the most frequent original wins. There is no correct
    answer for which to display, so the commonest is the least surprising.
    """
    counts: dict[str, Counter[str]] = {}
    for raw in raw_values:
        token = to_token(raw)
        if token:
            counts.setdefault(token, Counter())[raw] += 1
    return {token: counter.most_common(1)[0][0] for token, counter in counts.items()}


@dataclass(frozen=True)
class Explanation:
    """Why one movie was recommended for another.

    ``contributions`` are exact — they sum to the cosine similarity. ``shared``
    holds the readable versions of the same overlaps, grouped by field.
    """

    contributions: dict[str, float]
    shared: dict[str, list[str]]
    total: float

    def share(self, field_name: str) -> float:
        """Fraction of the score contributed by one field, 0-1."""
        return self.contributions.get(field_name, 0.0) / self.total if self.total else 0.0

    def summary(self) -> str:
        """One sentence, largest reason first, e.g. ``same director: Christopher Nolan``."""
        if not self.shared:
            return "no shared metadata"
        parts: list[str] = []
        for field_name, items in self.shared.items():
            shown = ", ".join(items[:3])
            if field_name == "director":
                parts.append(f"same director: {shown}")
            elif field_name == "cast":
                parts.append(f"shared cast: {shown}")
            elif field_name == "genres":
                parts.append(f"shared genres: {shown}")
            elif field_name == "keywords":
                extra = f" +{len(items) - 3} more" if len(items) > 3 else ""
                parts.append(f"shared keywords: {shown}{extra}")
            else:
                parts.append(f"similar plot words: {shown}")
        return "; ".join(parts)


@dataclass(frozen=True)
class Recommendation:
    """One result: the movie, its score, and the reason for it."""

    index: int
    title: str
    release_year: int | None
    score: float
    explanation: Explanation

    @property
    def label(self) -> str:
        # pd.isna guards a manually built Recommendation carrying pd.NA.
        if self.release_year is None or pd.isna(self.release_year):
            return self.title
        return f"{self.title} ({self.release_year})"


@dataclass(frozen=True)
class RecommendationResult:
    """Everything the caller needs to render a response, success or not.

    A failed lookup is a *result*, not an exception: the web app has to show
    "no film called that" rather than crash, so the failure carries suggestions.
    """

    query: str
    matched_index: int | None
    matched_title: str | None
    match_score: float
    recommendations: list[Recommendation] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    message: str | None = None

    @property
    def ok(self) -> bool:
        return self.matched_index is not None and self.message is None


class Recommender:
    """The whole model behind one object: titles in, explained results out.

    Holds the readable table *and* the cleaned token view, because the score is
    computed on tokens while the explanation must be shown in words.
    """

    def __init__(self, movies: pd.DataFrame, weights: dict[str, int] | None = None) -> None:
        self.movies = movies.reset_index(drop=True)
        self.cleaned = clean_frame(self.movies)
        self.soup = build_soup(self.cleaned, weights or DEFAULT_WEIGHTS)
        self.space = fit(self.soup)

        self.titles = self.movies["title"].fillna("").astype(str).to_list()
        # Normalise once to plain int|None. The processed table stores a missing
        # year as pd.NA, whose boolean value is ambiguous ("if year:" raises
        # TypeError) — one real film has no year, and label() must not crash on it.
        self.years: list[int | None] = [
            None if pd.isna(year) else int(year)
            for year in self.movies["release_year"].tolist()
        ]
        self.owner = token_field_map(self.cleaned)

        # Exact-title lookup. Normalising case and punctuation means the common
        # path never reaches fuzzy matching at all.
        exact_titles: dict[str, list[int]] = {}
        for index, title in enumerate(self.titles):
            exact_titles.setdefault(_title_key(title), []).append(index)
        self._exact_titles = exact_titles

        # Field-specific glossaries. Keeping them separate matters: one cleaned
        # token can be a capitalised genre (`Thriller`) in one field and a
        # stemmed keyword in another, and a merged glossary would show whichever
        # happened to be written last.
        people: list[str] = []
        for column in ("cast", "director"):
            for cell in self.movies[column]:
                people.extend(pipe_to_list(cell))
        self.people_glossary = token_glossary(people, clean_identity)
        self.genre_glossary = token_glossary(
            (g for cell in self.movies["genres"] for g in pipe_to_list(cell)),
            lambda value: clean_concept(value, False),
        )
        self.keyword_glossary = token_glossary(
            (k for cell in self.movies["keywords"] for k in pipe_to_list(cell)),
            lambda value: clean_concept(value, True),
        )

        overview_words: list[str] = []
        for text in self.movies["overview"]:
            overview_words.extend(re.findall(r"[^\W_]+", str(text), flags=re.UNICODE))
        self.overview_glossary = token_glossary(
            overview_words,
            lambda value: stem(value.casefold()),
        )

        self.field_glossaries: dict[str, dict[str, str]] = {
            "genres": self.genre_glossary,
            "keywords": self.keyword_glossary,
            "cast": self.people_glossary,
            "director": self.people_glossary,
            "overview": self.overview_glossary,
        }

    # -- lookup ------------------------------------------------------------
    def search(self, query: str, limit: int = 8, cutoff: float = DEFAULT_CUTOFF) -> list[tuple[int, float]]:
        """Fuzzy title matches as ``(index, score)``, best first. For autocomplete."""
        text = (query or "").strip()
        if not text:
            return []
        results = process.extract(
            text, self.titles, scorer=title_scorer, limit=limit, score_cutoff=cutoff
        )
        return [(int(match[2]), float(match[1])) for match in results]

    def resolve(self, query: str, cutoff: float = DEFAULT_CUTOFF) -> tuple[int | None, float, list[str]]:
        """Find the movie the user meant. Returns ``(index, score, suggestions)``.

        Ties are broken by an explicit year, never overridden by one: `Blade
        Runner 2049` scores 100 against itself, so the trailing number is part of
        the title and must not be read as a year. `Batman 1989` scores identically
        against both Batmans, and only there does the year decide.
        """
        text = (query or "").strip()
        if not text:
            return None, 0.0, []

        # Exact normalised titles win outright. This also protects titles whose
        # final number is part of the name (`Blade Runner 2049`, `2012`) from
        # being mistaken for a year qualifier.
        exact = self._exact_titles.get(_title_key(text), [])
        if exact:
            suggestions = [self.label(index) for index in exact[:3]]
            if len(exact) == 1:
                return exact[0], 100.0, suggestions
            year_match = _YEAR_RE.search(text)
            if year_match:
                wanted_year = int(year_match.group(1))
                for index in exact:
                    if self.years[index] == wanted_year:
                        return index, 100.0, suggestions
            return exact[0], 100.0, suggestions

        # `Batman (1989)`: the whole query is not a title, but its base is.
        year_match = _YEAR_RE.search(text)
        if year_match:
            base = self._exact_titles.get(
                _title_key(text[:year_match.start()]), []
            )
            wanted_year = int(year_match.group(1))
            for index in base:
                if self.years[index] == wanted_year:
                    suggestions = [self.label(i) for i in base[:3]]
                    return index, 100.0, suggestions

        # Short strings produce misleadingly high ratios (``the`` vs ``They``
        # scores 86), and pure numbers are years more often than titles
        # (``1917`` vs ``1941`` scores 75). Exact matches have already returned
        # above, so fuzzy resolution demands near-certainty for short queries.
        compact_length = len(_title_key(text).replace(" ", ""))
        effective_cutoff = max(cutoff, 90.0) if compact_length <= 4 else cutoff

        matches = process.extract(text, self.titles, scorer=title_scorer, limit=10)
        if not matches:
            return None, 0.0, []

        best_score = float(matches[0][1])
        suggestions = [
            self.label(int(m[2])) for m in matches[:3] if m[1] >= effective_cutoff
        ]

        if best_score < effective_cutoff:
            return None, best_score, suggestions

        # Candidates essentially tied with the best score.
        tied = [(int(m[2]), float(m[1])) for m in matches if best_score - m[1] < 0.5]

        if year_match and len(tied) > 1:
            year = int(year_match.group(1))
            for index, score in tied:
                if self.years[index] == year:
                    return index, score, suggestions

        index, score = tied[0]
        return index, score, suggestions

    def label(self, index: int) -> str:
        year = self.years[index]
        title = self.titles[index]
        return f"{title} ({year})" if year else title

    # -- explanation -------------------------------------------------------
    def explain(self, query_index: int, candidate_index: int) -> Explanation:
        """Decompose the similarity between two movies into readable reasons."""
        # One pass over the shared tokens feeds both the numeric contributions
        # and the readable reasons, so the two can never disagree.
        pairs = shared_tokens(self.space, query_index, candidate_index)
        totals: dict[str, float] = {}
        shared: dict[str, list[str]] = {}
        for token, contribution in pairs:
            source = self.owner.get(token, "overview")
            totals[source] = totals.get(source, 0.0) + contribution
            readable = self.field_glossaries.get(source, {}).get(token) or token
            items = shared.setdefault(source, [])
            if readable not in items:
                items.append(readable)

        # Order fields by how much they actually contributed, so the first reason
        # shown is the strongest one.
        ordered_names = sorted(totals, key=lambda name: -totals[name])
        return Explanation(
            contributions={name: totals[name] for name in ordered_names},
            shared={name: shared[name] for name in ordered_names},
            total=float(sum(totals.values())),
        )

    # -- the public entry point -------------------------------------------
    def recommend(
        self,
        title: str,
        k: int = 10,
        *,
        cutoff: float = DEFAULT_CUTOFF,
        explain: bool = True,
    ) -> RecommendationResult:
        """Recommendations for ``title``, each with its reason attached.

        A title that cannot be matched returns a result with ``message`` set and
        ``suggestions`` populated — never an exception, because a web request
        must be able to render a friendly answer.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        index, score, suggestions = self.resolve(title, cutoff=cutoff)
        if index is None:
            return RecommendationResult(
                query=title,
                matched_index=None,
                matched_title=None,
                match_score=score,
                suggestions=suggestions,
                message=(
                    f"No film in the catalogue matches {title!r}."
                    if suggestions
                    else f"No film in the catalogue matches {title!r}, and nothing similar exists."
                ),
            )

        similarities = self.space.similarity_to(index)
        neighbours = top_k(similarities, min(k, self.space.n_documents), skip=index)
        # A zero score means no shared token at all, which is not a recommendation.
        neighbours = [(i, s) for i, s in neighbours if s > 0][:k]

        recommendations = [
            Recommendation(
                index=candidate,
                title=self.titles[candidate],
                release_year=self.years[candidate],
                score=similarity,
                explanation=(
                    self.explain(index, candidate) if explain else _EMPTY_EXPLANATION
                ),
            )
            for candidate, similarity in neighbours
        ]

        message = None
        if len(recommendations) < k:
            message = (
                f"Only {len(recommendations)} film(s) in the catalogue share any metadata "
                f"with {self.titles[index]!r}."
            )

        return RecommendationResult(
            query=title,
            matched_index=index,
            matched_title=self.titles[index],
            match_score=score,
            recommendations=recommendations,
            suggestions=[],
            message=message,
        )


_EMPTY_EXPLANATION = Explanation(contributions={}, shared={}, total=0.0)
