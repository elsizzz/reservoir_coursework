"""Слой хранения истории экспериментов (SQLAlchemy ORM: PostgreSQL / SQLite)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from src.exceptions import DatabaseOperationError
from src.ml_evaluator import ExperimentResult

load_dotenv()


class Base(DeclarativeBase):
    """Базовый класс моделей SQLAlchemy."""


class ExperimentRecord(Base):
    """ORM-модель сохранённого запуска резервуарной выборки."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    stream_size: Mapped[int] = mapped_column(Integer, nullable=False)
    reservoir_size: Mapped[int] = mapped_column(Integer, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    minority_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    sampling_time_ms: Mapped[float] = mapped_column(Float, nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    stream_distribution_json: Mapped[str] = mapped_column(Text, nullable=False)
    sample_distribution_json: Mapped[str] = mapped_column(Text, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        """Преобразование ORM-записи в словарь для API и GUI."""
        return {
            "id": self.id,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S")
            if self.created_at
            else "",
            "algorithm": self.algorithm,
            "source_name": self.source_name,
            "stream_size": self.stream_size,
            "reservoir_size": self.reservoir_size,
            "seed": self.seed,
            "minority_ratio": self.minority_ratio,
            "sampling_time_ms": self.sampling_time_ms,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "stream_distribution": json.loads(self.stream_distribution_json),
            "sample_distribution": json.loads(self.sample_distribution_json),
        }


class DatabaseManager:
    """Менеджер CRUD-операций с базой данных экспериментов."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or os.getenv(
            "DATABASE_URL", "sqlite:///reservoir_app.db"
        )
        try:
            engine_kwargs: Dict[str, Any] = {"echo": False, "future": True}
            if self.database_url.startswith("sqlite"):
                engine_kwargs["connect_args"] = {"check_same_thread": False}
                if ":memory:" in self.database_url:
                    engine_kwargs["poolclass"] = StaticPool

            self.engine = create_engine(self.database_url, **engine_kwargs)
            Base.metadata.create_all(self.engine)
            self._session_factory = sessionmaker(
                bind=self.engine, expire_on_commit=False
            )
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(
                f"Не удалось инициализировать БД ({self.database_url}): {exc}"
            ) from exc

    @property
    def backend_name(self) -> str:
        """Короткое имя используемой СУБД для отображения в интерфейсе."""
        return "PostgreSQL" if "postgresql" in self.database_url else "SQLite"

    def save_experiment(self, result: ExperimentResult) -> ExperimentRecord:
        """Сохранить результат эксперимента в БД."""
        try:
            with self._session_factory() as session:
                record = ExperimentRecord(
                    algorithm=result.algorithm,
                    source_name=result.source_name,
                    stream_size=result.stream_size,
                    reservoir_size=result.reservoir_size,
                    seed=result.seed,
                    minority_ratio=result.minority_ratio,
                    sampling_time_ms=result.sampling_time_ms,
                    accuracy=result.accuracy,
                    f1_score=result.f1_score,
                    stream_distribution_json=json.dumps(result.stream_distribution),
                    sample_distribution_json=json.dumps(result.sample_distribution),
                )
                session.add(record)
                session.commit()
                session.refresh(record)
                return record
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(
                f"Ошибка сохранения эксперимента: {exc}"
            ) from exc

    def list_experiments(self, limit: int = 200) -> List[ExperimentRecord]:
        """Получить список сохранённых экспериментов (от новых к старым)."""
        try:
            with self._session_factory() as session:
                stmt = (
                    select(ExperimentRecord)
                    .order_by(ExperimentRecord.id.desc())
                    .limit(limit)
                )
                return list(session.scalars(stmt).all())
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(
                f"Ошибка чтения истории экспериментов: {exc}"
            ) from exc

    def clear_experiments(self) -> int:
        """Удалить все записи из таблицы экспериментов."""
        try:
            with self._session_factory() as session:
                res = session.execute(delete(ExperimentRecord))
                session.commit()
                return int(res.rowcount or 0)
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(
                f"Ошибка очистки истории экспериментов: {exc}"
            ) from exc