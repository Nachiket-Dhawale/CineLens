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

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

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
    names = space.vectorizer.get_feature_names_out()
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
    for column, value in _row_weights(space.matrix, index).items():
        token = str(space.vectorizer.get_feature_names_out()[column])
        field = owner.get(token, "other")
        totals[field] = totals.get(field, 0.0) + value * value
    total = sum(totals.values()) or 1.0
    return {field: round(100 * value / total, 1)
            for field, value in sorted(totals.items(), key=lambda pair: -pair[1])}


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
