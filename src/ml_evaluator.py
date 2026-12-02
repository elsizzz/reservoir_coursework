"""Формирование обучающей подвыборки и оценка качества ML-модели."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.algorithms import (
    CSVDataStream,
    DataSample,
    SyntheticDataStream,
    create_sampler,
)
from src.exceptions import InvalidParameterError, ModelTrainingError


@dataclass
class ExperimentResult:
    """Результат одного эксперимента по формированию обучающей подвыборки."""

    algorithm: str
    source_name: str
    stream_size: int
    reservoir_size: int
    seed: int
    minority_ratio: float
    sampling_time_ms: float
    accuracy: float
    f1_score: float
    stream_distribution: Dict[str, int]
    sample_distribution: Dict[str, int]
    subsample: List[DataSample]


class MLEvaluator:
    """Проводит эксперимент: резервуарная выборка -> обучение модели -> расчёт метрик."""

    def __init__(self, test_size: int = 600) -> None:
        self.test_size = test_size

    def run_synthetic(
        self,
        algorithm: str,
        stream_size: int,
        reservoir_size: int,
        minority_ratio: float = 0.15,
        seed: int = 42,
    ) -> ExperimentResult:
        """Запуск эксперимента на синтетическом потоке данных."""
        if reservoir_size > stream_size:
            raise InvalidParameterError(
                f"Размер резервуара k ({reservoir_size}) не должен превышать размер потока N ({stream_size})."
            )

        train_stream = SyntheticDataStream(
            total_size=stream_size,
            minority_ratio=minority_ratio,
            seed=seed,
        )
        # Независимый контрольный набор из того же распределения (сбалансированный/реалистичный тест)
        test_stream = list(
            SyntheticDataStream(
                total_size=self.test_size,
                minority_ratio=minority_ratio,
                seed=seed + 10_000,
            )
        )
        return self._evaluate_streams(
            algorithm=algorithm,
            source_name="synthetic_stream",
            train_stream=train_stream,
            test_samples=test_stream,
            reservoir_size=reservoir_size,
            minority_ratio=minority_ratio,
            seed=seed,
        )

    def run_csv(
        self,
        csv_path: str | Path,
        algorithm: str,
        reservoir_size: int,
        seed: int = 42,
    ) -> ExperimentResult:
        """Запуск эксперимента на пользовательском CSV-файле (потоковое разделение train/test 80/20)."""
        path = Path(csv_path)
        csv_stream = CSVDataStream(path)
        test_samples: List[DataSample] = []

        def train_generator() -> Iterable[DataSample]:
            # Каждая 5-я строка уходит в отложенную тестовую выборку (до test_size записей)
            for idx, item in enumerate(csv_stream):
                if idx % 5 == 0 and len(test_samples) < self.test_size:
                    test_samples.append(item)
                else:
                    yield item

        return self._evaluate_streams(
            algorithm=algorithm,
            source_name=path.name,
            train_stream=train_generator(),
            test_samples=test_samples,
            reservoir_size=reservoir_size,
            minority_ratio=0.0,
            seed=seed,
        )

    def _evaluate_streams(
        self,
        algorithm: str,
        source_name: str,
        train_stream: Iterable[DataSample],
        test_samples: List[DataSample],
        reservoir_size: int,
        minority_ratio: float,
        seed: int,
    ) -> ExperimentResult:
        sampler = create_sampler(
            algorithm=algorithm,
            reservoir_size=reservoir_size,
            seed=seed,
        )

        start = time.perf_counter()
        subsample = sampler.sample(train_stream)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if len(test_samples) < 2:
            raise ModelTrainingError(
                "Недостаточно данных для формирования тестовой выборки (требуется >= 2 записей)."
            )

        X_train = np.array([s.features for s in subsample], dtype=float)
        y_train = np.array([s.label for s in subsample], dtype=int)

        if len(np.unique(y_train)) < 2:
            raise ModelTrainingError(
                "В сформированную обучающую подвыборку попал только один класс. "
                "Увеличьте размер резервуара k или выберите стратифицированный алгоритм."
            )

        X_test = np.array([s.features for s in test_samples], dtype=float)
        y_test = np.array([s.label for s in test_samples], dtype=int)

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        sample_counts = Counter(s.label for s in subsample)
        stream_dist = {str(k): int(v) for k, v in sorted(sampler.stream_class_counts.items())}
        sample_dist = {str(k): int(v) for k, v in sorted(sample_counts.items())}

        actual_ratio = minority_ratio
        if actual_ratio == 0.0 and sampler.items_seen > 0:
            min_cls_count = min(sampler.stream_class_counts.values())
            actual_ratio = round(min_cls_count / sampler.items_seen, 4)

        return ExperimentResult(
            algorithm=algorithm,
            source_name=source_name,
            stream_size=sampler.items_seen,
            reservoir_size=len(subsample),
            seed=seed,
            minority_ratio=actual_ratio,
            sampling_time_ms=round(elapsed_ms, 3),
            accuracy=round(acc, 4),
            f1_score=round(f1, 4),
            stream_distribution=stream_dist,
            sample_distribution=sample_dist,
            subsample=subsample,
        )