"""Реализация алгоритмов резервуарной выборки и потоковых источников данных."""

from __future__ import annotations

import csv
import math
import random
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from src.exceptions import (
    DataFormatError,
    EmptyStreamError,
    InvalidParameterError,
)


@dataclass(frozen=True)
class DataSample:
    """Одна запись из потока данных (признаки и метка класса)."""

    features: Tuple[float, ...]
    label: int


class BaseReservoirSampler(ABC):
    """Абстрактный базовый класс для алгоритмов резервуарной выборки."""

    name: str = "base"

    def __init__(self, reservoir_size: int, seed: Optional[int] = None) -> None:
        if reservoir_size <= 0:
            raise InvalidParameterError(
                f"Размер резервуара k должен быть положительным, получено: {reservoir_size}"
            )
        self.reservoir_size = reservoir_size
        self.seed = seed
        self._rng = random.Random(seed)
        self.items_seen: int = 0
        self.stream_class_counts: Counter[int] = Counter()

    @abstractmethod
    def sample(self, stream: Iterable[DataSample]) -> List[DataSample]:
        """Сформировать выборку фиксированного размера из потока данных."""

    def reset(self) -> None:
        """Сбросить внутреннее состояние и генератор случайных чисел."""
        self._rng = random.Random(self.seed)
        self.items_seen = 0
        self.stream_class_counts = Counter()


class AlgorithmRSampler(BaseReservoirSampler):
    """Классический алгоритм R (Vitter, 1985). Сложность: O(N) по времени, O(k) по памяти."""

    name = "algorithm_r"

    def sample(self, stream: Iterable[DataSample]) -> List[DataSample]:
        self.reset()
        reservoir: List[DataSample] = []

        for idx, item in enumerate(stream):
            self.items_seen += 1
            self.stream_class_counts[item.label] += 1

            if idx < self.reservoir_size:
                reservoir.append(item)
            else:
                j = self._rng.randint(0, idx)
                if j < self.reservoir_size:
                    reservoir[j] = item

        if self.items_seen == 0:
            raise EmptyStreamError("Поток данных пуст: невозможно сформировать выборку.")

        return reservoir


class AlgorithmLSampler(BaseReservoirSampler):
    """Оптимальный алгоритм L (Li, 1994) с пропуском элементов за O(k(1 + log(N/k))) вызовов ГСЧ."""

    name = "algorithm_l"

    def sample(self, stream: Iterable[DataSample]) -> List[DataSample]:
        self.reset()
        iterator = iter(stream)
        reservoir: List[DataSample] = []

        # Шаг 1: заполняем начальный резервуар первыми k элементами
        for _ in range(self.reservoir_size):
            try:
                item = next(iterator)
            except StopIteration:
                break
            self.items_seen += 1
            self.stream_class_counts[item.label] += 1
            reservoir.append(item)

        if self.items_seen == 0:
            raise EmptyStreamError("Поток данных пуст: невозможно сформировать выборку.")

        if len(reservoir) < self.reservoir_size:
            return reservoir

        # Шаг 2: инициализация параметра W и геометрические прыжки по потоку
        u = max(self._rng.random(), 1e-15)
        w = math.exp(math.log(u) / self.reservoir_size)

        while True:
            u_skip = max(self._rng.random(), 1e-15)
            w_clamped = min(w, 1.0 - 1e-15)
            skip = int(math.floor(math.log(u_skip) / math.log(1.0 - w_clamped)))

            # Пропускаем skip элементов, параллельно ведя статистику потока
            exhausted = False
            for _ in range(skip):
                try:
                    skipped_item = next(iterator)
                    self.items_seen += 1
                    self.stream_class_counts[skipped_item.label] += 1
                except StopIteration:
                    exhausted = True
                    break

            if exhausted:
                break

            try:
                chosen_item = next(iterator)
            except StopIteration:
                break

            self.items_seen += 1
            self.stream_class_counts[chosen_item.label] += 1

            replace_idx = self._rng.randrange(self.reservoir_size)
            reservoir[replace_idx] = chosen_item

            u_next = max(self._rng.random(), 1e-15)
            w *= math.exp(math.log(u_next) / self.reservoir_size)

        return reservoir


class StratifiedReservoirSampler(BaseReservoirSampler):
    """Стратифицированная резервуарная выборка для сбалансированного обучения ML-моделей.

    Для каждого обнаруженного класса поддерживается независимый резервуар (Алгоритм R),
    после чего формируется итоговая подвыборка размера k с выравниванием долей классов.
    """

    name = "stratified_r"

    def sample(self, stream: Iterable[DataSample]) -> List[DataSample]:
        self.reset()
        class_reservoirs: Dict[int, List[DataSample]] = {}
        class_seen: Counter[int] = Counter()

        for item in stream:
            self.items_seen += 1
            cls = item.label
            self.stream_class_counts[cls] += 1
            idx_in_class = class_seen[cls]
            class_seen[cls] += 1

            bucket = class_reservoirs.setdefault(cls, [])
            if idx_in_class < self.reservoir_size:
                bucket.append(item)
            else:
                j = self._rng.randint(0, idx_in_class)
                if j < self.reservoir_size:
                    bucket[j] = item

        if self.items_seen == 0:
            raise EmptyStreamError("Поток данных пуст: невозможно сформировать выборку.")

        # Распределяем квоты по классам максимально равномерно в пределах доступных элементов
        classes = sorted(class_reservoirs.keys())
        target_total = min(self.reservoir_size, self.items_seen)
        quotas: Dict[int, int] = {c: 0 for c in classes}
        remaining = target_total

        while remaining > 0:
            available = [c for c in classes if quotas[c] < len(class_reservoirs[c])]
            if not available:
                break
            share = max(1, remaining // len(available))
            for c in available:
                can_take = min(share, len(class_reservoirs[c]) - quotas[c], remaining)
                quotas[c] += can_take
                remaining -= can_take
                if remaining == 0:
                    break

        result: List[DataSample] = []
        for c in classes:
            bucket = class_reservoirs[c]
            self._rng.shuffle(bucket)
            result.extend(bucket[: quotas[c]])

        self._rng.shuffle(result)
        return result


def create_sampler(
    algorithm: str, reservoir_size: int, seed: Optional[int] = None
) -> BaseReservoirSampler:
    """Фабричный метод создания экземпляра алгоритма по его коду."""
    registry = {
        "algorithm_r": AlgorithmRSampler,
        "algorithm_l": AlgorithmLSampler,
        "stratified_r": StratifiedReservoirSampler,
    }
    if algorithm not in registry:
        raise InvalidParameterError(
            f"Неизвестный алгоритм '{algorithm}'. Доступны: {', '.join(registry)}"
        )
    return registry[algorithm](reservoir_size=reservoir_size, seed=seed)


class SyntheticDataStream:
    """Потоковый генератор синтетических данных для бинарной классификации с настраиваемым дисбалансом."""

    def __init__(
        self,
        total_size: int,
        minority_ratio: float = 0.15,
        n_features: int = 4,
        seed: int = 42,
    ) -> None:
        if total_size <= 0:
            raise InvalidParameterError(
                f"Размер потока N должен быть > 0, получено: {total_size}"
            )
        if not (0.01 <= minority_ratio <= 0.5):
            raise InvalidParameterError(
                f"Доля минорного класса должна быть в [0.01, 0.5], получено: {minority_ratio}"
            )
        self.total_size = total_size
        self.minority_ratio = minority_ratio
        self.n_features = n_features
        self.seed = seed

    def __iter__(self) -> Iterator[DataSample]:
        rng = random.Random(self.seed)
        for _ in range(self.total_size):
            label = 1 if rng.random() < self.minority_ratio else 0
            # Сдвиг центров распределений с перекрытием (шумом), чтобы классификация была нетривиальной
            shift = 1.15 if label == 1 else -1.15
            features = tuple(
                round(rng.gauss(shift if i < 2 else shift * 0.4, 1.35), 4)
                for i in range(self.n_features)
            )
            yield DataSample(features=features, label=label)


class CSVDataStream:
    """Потоковое построчное чтение CSV-файла (последний столбец — целочисленная метка класса)."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise DataFormatError(f"Файл не найден: {self.file_path}")

    def __iter__(self) -> Iterator[DataSample]:
        try:
            with self.file_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is None or len(header) < 2:
                    raise DataFormatError(
                        "CSV должен содержать минимум 2 столбца (признаки и целевую метку)."
                    )
                expected_cols = len(header)
                for line_num, row in enumerate(reader, start=2):
                    if not row:
                        continue
                    if len(row) != expected_cols:
                        raise DataFormatError(
                            f"Строка {line_num}: ожидалось {expected_cols} столбцов, получено {len(row)}."
                        )
                    try:
                        features = tuple(float(x) for x in row[:-1])
                        label = int(float(row[-1]))
                    except ValueError as exc:
                        raise DataFormatError(
                            f"Строка {line_num}: все признаки и метка должны быть числовыми."
                        ) from exc
                    yield DataSample(features=features, label=label)
        except OSError as exc:
            raise DataFormatError(f"Ошибка чтения файла {self.file_path}: {exc}") from exc