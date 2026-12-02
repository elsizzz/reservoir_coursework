"""Интеграционные тесты ML-оценщика, слоя БД и веб-приложения FastAPI."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import web_app
from src.database import DatabaseManager
from src.exceptions import InvalidParameterError, ModelTrainingError
from src.ml_evaluator import MLEvaluator


def test_ml_evaluator_synthetic_pipeline() -> None:
    evaluator = MLEvaluator(test_size=300)
    res = evaluator.run_synthetic(
        algorithm="stratified_r",
        stream_size=2000,
        reservoir_size=200,
        minority_ratio=0.15,
        seed=42,
    )

    assert res.stream_size == 2000
    assert res.reservoir_size == 200
    assert 0.0 <= res.accuracy <= 1.0
    assert 0.0 <= res.f1_score <= 1.0
    assert res.sampling_time_ms >= 0.0


def test_ml_evaluator_raises_when_k_exceeds_n() -> None:
    evaluator = MLEvaluator()
    with pytest.raises(InvalidParameterError):
        evaluator.run_synthetic("algorithm_r", stream_size=100, reservoir_size=200)


def test_ml_evaluator_single_class_csv_raises(tmp_path: Path) -> None:
    one_class_csv = tmp_path / "single_class.csv"
    rows = ["f1,f2,label"] + [f"{i}.0,{i+1}.0,0" for i in range(40)]
    one_class_csv.write_text("\n".join(rows), encoding="utf-8")

    evaluator = MLEvaluator()
    with pytest.raises(ModelTrainingError):
        evaluator.run_csv(one_class_csv, algorithm="algorithm_r", reservoir_size=20)


def test_database_crud_operations() -> None:
    db = DatabaseManager("sqlite:///:memory:")
    evaluator = MLEvaluator(test_size=200)
    result = evaluator.run_synthetic("algorithm_r", 1000, 100, 0.2, seed=10)

    saved = db.save_experiment(result)
    assert saved.id is not None

    records = db.list_experiments()
    assert len(records) == 1
    assert records[0].algorithm == "algorithm_r"

    deleted = db.clear_experiments()
    assert deleted == 1
    assert db.list_experiments() == []


def test_fastapi_endpoints(monkeypatch) -> None:
    test_db = DatabaseManager("sqlite:///:memory:")
    monkeypatch.setattr(web_app, "db_manager", test_db)
    monkeypatch.setattr(web_app, "last_subsample", [])
    client = TestClient(web_app.app)

    # Проверка health
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Экспорт до запуска выборки -> 400
    empty_export = client.get("/api/experiments/export-subsample")
    assert empty_export.status_code == 400

    # Запуск эксперимента
    run_resp = client.post(
        "/api/experiments/run",
        json={
            "algorithm": "algorithm_l",
            "stream_size": 1500,
            "reservoir_size": 150,
            "minority_ratio": 0.2,
            "seed": 42,
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["algorithm"] == "algorithm_l"
    assert len(body["preview"]) == 150

    # Экспорт сформированной подвыборки в CSV -> 200
    export_resp = client.get("/api/experiments/export-subsample")
    assert export_resp.status_code == 200
    assert "text/csv" in export_resp.headers["content-type"]
    assert len(export_resp.text.strip().splitlines()) == 151  # заголовок + 150 строк

    # Получение истории
    hist = client.get("/api/experiments")
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    # Невалидные параметры (k > N) -> 400
    bad_resp = client.post(
        "/api/experiments/run",
        json={
            "algorithm": "algorithm_r",
            "stream_size": 100,
            "reservoir_size": 500,
            "minority_ratio": 0.2,
            "seed": 42,
        },
    )
    assert bad_resp.status_code == 400

    # Очистка истории
    clear_resp = client.delete("/api/experiments")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["deleted"] == 1