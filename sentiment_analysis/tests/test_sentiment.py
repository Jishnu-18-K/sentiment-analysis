"""Edge-case tests for preprocessing and prediction."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import preprocess
from predict import predict_text


def test_preprocess_basic():
    out = preprocess("I LOVED this movie!!! It was AMAZING.")
    assert "love" in out          # lemmatized
    assert "amaze" in out       # lemmatized
    assert "!" not in out
    assert out == out.lower()


def test_preprocess_empty_and_whitespace():
    assert preprocess("") == ""
    assert preprocess("   \n\t  ") == ""


def test_preprocess_removes_stopwords_and_numbers():
    out = preprocess("The 3 dogs were in the park")
    assert "the" not in out.split()
    assert "3" not in out.split()
    assert "dog" in out.split()   # lemmatized plural


def test_preprocess_invalid_type():
    with pytest.raises(TypeError):
        preprocess(123)
    with pytest.raises(TypeError):
        preprocess(None)


def test_predict_rejects_empty(tmp_path):
    model_path = Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"
    if not model_path.exists():
        pytest.skip("Model not trained yet — run src/train.py")
    import joblib
    model = joblib.load(model_path)
    with pytest.raises(ValueError):
        predict_text(model, "   ")
    with pytest.raises(ValueError):
        predict_text(model, "")


def test_predict_valid_returns_known_label(tmp_path):
    model_path = Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"
    if not model_path.exists():
        pytest.skip("Model not trained yet — run src/train.py")
    import joblib
    model = joblib.load(model_path)
    label, conf = predict_text(model, "This was a fantastic and wonderful experience!")
    assert label in {"positive", "negative", "neutral"}
