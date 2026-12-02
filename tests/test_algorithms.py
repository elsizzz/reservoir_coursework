"""Тесты алгоритмов резервуарной выборки, равномерности и исключений."""

from collections import Counter
from pathlib import Path

import pytest

from src.algorithms import (
    AlgorithmLSampler,
    AlgorithmRSampler,
    CSVDataStream,
    DataSample,
    StratifiedReservoirSampler,
    SyntheticDataStream,
    create_sampler,
)
from src.exceptions import (
    DataFormatError,
    EmptyStreamError,
    InvalidParameterError,
)


def _make_indexed_stream(n: int) -> list[DataSample]:
    return [DataSample(features=(float(i),), label=i % 2) for i in range(n)]


@pytest.mark.parametrize("algo_cls", [AlgorithmRSampler, AlgorithmLSampler])
def test_exact_reservoir_size_and_determinism(algo_cls) -> None:
    stream = _make_indexed_stream(500)
    s1 = algo_cls(reservoir_size=50, seed=123).sample(stream)
    s2 = algo_cls(reservoir_size=50, seed=123).sample(stream)

    assert len(s1) == 50
    assert s1 == s2


@pytest.mark.parametrize("algo_cls", [AlgorithmRSampler, AlgorithmLSampler])
def test_stream_smaller_than_reservoir(algo_cls) -> None:
    stream = _make_indexed_stream(12)
    sampler = algo_cls(reservoir_size=50, seed=7)
    res = sampler.sample(stream)

    assert len(res) == 12
    assert sampler.items_seen == 12


@pytest.mark.parametrize("algo_cls", [AlgorithmRSampler, AlgorithmLSampler])
def test_uniform_inclusion_probability(algo_cls) -> None:
    """Проверка статистической равномерности: каждый элемент попадает с вероятностью ~k/N."""
    n, k, trials = 20, 5, 4000
    expected_freq = trials * (k / n)  # 1000 попаданий на каждый элемент
    counts: Counter[int] = Counter()
    stream = _make_indexed_stream(n)

    for trial in range(trials):
        sampler = algo_cls(reservoir_size=k, seed=trial)
        sample = sampler.sample(stream)
        for item in sample:
            counts[int(item.features[0])] += 1

    assert len(counts) == n
    for elem_id, freq in counts.items():
        # Допустимое отклонение +-12% при 4000 испытаний (>3 sigma)
        assert abs(freq - expected_freq) / expected_freq < 0.12, (
            f"Элемент {elem_id} встречался {freq} раз вместо ~{expected_freq}"
        )


def test_stratified_sampler_balances_imbalanced_stream() -> None:
    stream = SyntheticDataStream(total_size=5000, minority_ratio=0.05, seed=42)
    sampler = StratifiedReservoirSampler(reservoir_size=200, seed=42)
    sample = sampler.sample(stream)

    assert len(sample) == 200
    counts = Counter(item.label for item in sample)
    assert counts[0] == 100
    assert counts[1] == 100


def test_invalid_parameters_and_empty_stream_raise_custom_exceptions() -> None:
    with pytest.raises(InvalidParameterError):
        AlgorithmRSampler(reservoir_size=0)

    with pytest.raises(InvalidParameterError):
        create_sampler("unknown_algo", reservoir_size=10)

    with pytest.raises(EmptyStreamError):
        AlgorithmRSampler(reservoir_size=10).sample([])

    with pytest.raises(EmptyStreamError):
        AlgorithmLSampler(reservoir_size=10).sample([])


def test_csv_stream_valid_and_invalid(tmp_path: Path) -> None:
    valid_csv = tmp_path / "valid.csv"
    valid_csv.write_text("f1,f2,label\n1.0,2.0,0\n3.5,4.5,1\n", encoding="utf-8")
    items = list(CSVDataStream(valid_csv))
    assert len(items) == 2
    assert items[1] == DataSample(features=(3.5, 4.5), label=1)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("f1,f2,label\nnot_a_number,2.0,0\n", encoding="utf-8")
    with pytest.raises(DataFormatError):
        list(CSVDataStream(bad_csv))