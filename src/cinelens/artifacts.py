"""Persist the fitted recommender with joblib, so callers need not refit it.

The whole :class:`~cinelens.model.Recommender` is pickled — movies table,
cleaned token fields, soup, TF-IDF vector space, glossaries and title index.
Measured on the full catalogue: ~11.5 MB on disk, ~1 s to load, versus
~10 s to rebuild. Recommendations from the loaded object are identical to
the original's (asserted in ``tests/test_artifacts.py``).

Rebuild whenever the data, cleaning, weights or classes change — a pickle is
tied to the code that defined it. Artifacts are gitignored
(``artifacts/``, ``*.joblib``) and rebuilt by::

    conda run -n movierec python -m src.cinelens.artifacts

Security note: joblib.load is pickle under the hood and can execute code.
Only ever load artifacts you built yourself from this repository.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib

from .data import REPO_ROOT, load_processed
from .model import Recommender

#: Where fitted artifacts live by default (gitignored; rebuilt, not versioned).
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "recommender.joblib"


def save_recommender(recommender: Recommender, path: Path = MODEL_PATH) -> Path:
    """Write ``recommender`` to ``path``, creating parent folders as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(recommender, path)
    return path


def load_recommender(path: Path = MODEL_PATH) -> Recommender:
    """Load a recommender saved by :func:`save_recommender`.

    Raises a helpful error when the artifact is missing (run the module as a
    script to build it) or when the file contains something else.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No fitted recommender at {path}. Build it with:\n"
            "  conda run -n movierec python -m src.cinelens.artifacts"
        )
    loaded = joblib.load(path)
    if not isinstance(loaded, Recommender):
        raise TypeError(
            f"{path} contains a {type(loaded).__name__}, expected a Recommender. "
            "Rebuild it with: conda run -n movierec python -m src.cinelens.artifacts"
        )
    return loaded


def main() -> None:
    started = time.perf_counter()
    recommender = Recommender(load_processed())
    path = save_recommender(recommender)
    size_mb = path.stat().st_size / 1024**2

    # Smoke-check the artifact we just wrote by reloading it fresh.
    loaded = load_recommender(path)
    sample = loaded.recommend("Inception", k=3)

    print(f"saved {path} ({size_mb:.2f} MB)")
    print(f"films: {loaded.space.n_documents:,}  vocabulary: {loaded.space.n_features:,}")
    print("smoke test (reloaded):", sample.matched_title)
    for item in sample.recommendations:
        print(f"  {item.score:.4f}  {item.label}")
    print(f"elapsed: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
