import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ML = ROOT / "python_ml"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PYTHON_ML))

from scripts.train_sample_model import train_sample_model
from utils.preprocessor import TextPreprocessor


def test_preprocessor_cleans_url_and_tokenizes_chinese():
    preprocessor = TextPreprocessor()

    result = preprocessor.process("这部电影很好看 https://example.com @someone")

    assert "http" not in result
    assert "someone" not in result
    assert result


def test_train_sample_model_creates_local_artifacts():
    result = train_sample_model()

    models_dir = Path(result["models_dir"])
    assert result["samples"] >= 9
    assert (models_dir / "tfidf_vectorizer.pkl").exists()
    assert (models_dir / "svm_model.pkl").exists()


def test_flask_health_and_predict_after_sample_training():
    train_sample_model()

    sentiment_api = importlib.import_module("api.sentiment_api")
    sentiment_api.load_models()
    client = sentiment_api.app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["models_loaded"] is True

    empty = client.post("/api/predict", json={"text": ""})
    assert empty.status_code == 400

    response = client.post("/api/predict", json={"text": "节奏很顺，表演自然"})
    payload = response.get_json()
    assert response.status_code == 200
    assert payload["success"] is True
    assert payload["data"]["sentiment"] in {"positive", "negative", "neutral"}
