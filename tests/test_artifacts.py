"""Joblib artifacts: save/load round-trip must reproduce recommendations."""

import joblib
import pytest

from src.cinelens.artifacts import load_recommender, save_recommender
from src.cinelens.model import Recommender


def test_save_load_roundtrip_preserves_recommendations(tmp_path, recommender):
    path = save_recommender(recommender, tmp_path / "model.joblib")
    assert path.exists() and path.stat().st_size > 0

    loaded = load_recommender(path)
    assert isinstance(loaded, Recommender)
    assert loaded.space.matrix.shape == recommender.space.matrix.shape
    assert loaded.space.vocabulary() == recommender.space.vocabulary()

    before = recommender.recommend("Inception", k=5)
    after = loaded.recommend("Inception", k=5)
    assert [n.label for n in after.recommendations] == [n.label for n in before.recommendations]
    assert [n.score for n in after.recommendations] == pytest.approx(
        [n.score for n in before.recommendations]
    )
    assert [n.explanation.summary() for n in after.recommendations] == [
        n.explanation.summary() for n in before.recommendations
    ]


def test_load_missing_artifact_gives_rebuild_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="No fitted recommender"):
        load_recommender(tmp_path / "missing.joblib")


def test_load_rejects_wrong_object_type(tmp_path):
    path = tmp_path / "not_a_recommender.joblib"
    joblib.dump({"not": "a recommender"}, path)
    with pytest.raises(TypeError, match="expected a Recommender"):
        load_recommender(path)
