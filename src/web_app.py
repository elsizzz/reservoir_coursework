"""Веб-версия приложения на FastAPI с полным функционалом десктопного GUI."""

from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.algorithms import DataSample
from src.database import DatabaseManager
from src.exceptions import ReservoirAppError
from src.ml_evaluator import MLEvaluator

app = FastAPI(
    title="Reservoir Sampling ML Studio",
    description="Веб-версия приложения для формирования обучающей подвыборки алгоритмами резервуарной выборки.",
    version="1.0.0",
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

evaluator = MLEvaluator()
db_manager = DatabaseManager()
last_subsample: List[DataSample] = []


class RunExperimentRequest(BaseModel):
    """Параметры запуска синтетического эксперимента через REST API."""

    algorithm: str = Field(default="algorithm_r")
    stream_size: int = Field(default=10_000, ge=50, le=500_000)
    reservoir_size: int = Field(default=500, ge=10, le=50_000)
    minority_ratio: float = Field(default=0.15, ge=0.02, le=0.50)
    seed: int = Field(default=42, ge=0)


def _serialize_preview(subsample: List[DataSample], limit: int = 200) -> List[Dict[str, Any]]:
    """Подготовка превью подвыборки (до 200 строк) для таблицы в веб-интерфейсе."""
    return [
        {"features": list(item.features), "label": item.label}
        for item in subsample[:limit]
    ]


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Главная страница веб-интерфейса."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"db_backend": db_manager.backend_name},
    )


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    """Проверка доступности веб-сервиса и БД."""
    return {"status": "ok", "database": db_manager.backend_name}


@app.get("/api/experiments")
def get_experiments() -> List[Dict[str, Any]]:
    """Получить историю всех экспериментов из БД."""
    try:
        return [rec.to_dict() for rec in db_manager.list_experiments()]
    except ReservoirAppError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/experiments/run")
def run_experiment(payload: RunExperimentRequest) -> Dict[str, Any]:
    """Запустить резервуарную выборку на синтетическом потоке и обучить модель."""
    global last_subsample
    try:
        result = evaluator.run_synthetic(
            algorithm=payload.algorithm,
            stream_size=payload.stream_size,
            reservoir_size=payload.reservoir_size,
            minority_ratio=payload.minority_ratio,
            seed=payload.seed,
        )
        saved = db_manager.save_experiment(result)
        last_subsample = result.subsample

        response = saved.to_dict()
        response["preview"] = _serialize_preview(result.subsample)
        return response
    except ReservoirAppError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/experiments/upload-csv")
async def run_csv_experiment(
    file: UploadFile = File(...),
    algorithm: str = Form("algorithm_r"),
    reservoir_size: int = Form(500),
    seed: int = Form(42),
) -> Dict[str, Any]:
    """Запустить резервуарную выборку на загруженном CSV-файле."""
    global last_subsample
    tmp_path: Path | None = None
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        result = evaluator.run_csv(
            csv_path=tmp_path,
            algorithm=algorithm,
            reservoir_size=reservoir_size,
            seed=seed,
        )
        result.source_name = file.filename or "uploaded.csv"
        saved = db_manager.save_experiment(result)
        last_subsample = result.subsample

        response = saved.to_dict()
        response["preview"] = _serialize_preview(result.subsample)
        return response
    except ReservoirAppError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


@app.get("/api/experiments/export-subsample")
def export_subsample() -> Response:
    """Экспортировать последнюю сформированную обучающую подвыборку в CSV."""
    if not last_subsample:
        raise HTTPException(
            status_code=400,
            detail="Сначала выполните выборку, чтобы экспортировать подвыборку.",
        )

    output = io.StringIO()
    writer = csv.writer(output)
    n_features = len(last_subsample[0].features)
    writer.writerow([f"f{i + 1}" for i in range(n_features)] + ["label"])
    for item in last_subsample:
        writer.writerow([*item.features, item.label])

    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="exported_subsample.csv"'
        },
    )


@app.delete("/api/experiments")
def clear_experiments() -> Dict[str, int]:
    """Очистить историю экспериментов в БД и кэш последней подвыборки."""
    global last_subsample
    try:
        deleted = db_manager.clear_experiments()
        last_subsample = []
        return {"deleted": deleted}
    except ReservoirAppError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc