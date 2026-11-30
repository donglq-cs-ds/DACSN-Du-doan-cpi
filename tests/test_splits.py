"""Đảm bảo tập test luôn nằm sau tập train."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from cpi_forecast.evaluation.splits import (
    split_frame, time_train_test_split, time_train_valid_test_split,
)


def test_train_test_keeps_order():
    y = np.arange(10)
    train, test = time_train_test_split(y, 3)
    assert train.tolist() == list(range(7)) and test.tolist() == [7, 8, 9]


def test_train_valid_test_consecutive_and_complete():
    y = np.arange(20)
    train, valid, test = time_train_valid_test_split(y, 4, 5)
    assert (len(train), len(valid), len(test)) == (11, 4, 5)
    assert train.max() < valid.min() and valid.max() < test.min()
    assert np.concatenate([train, valid, test]).tolist() == y.tolist()


def test_invalid_sizes_raise():
    with pytest.raises(ValueError):
        time_train_valid_test_split(np.arange(10), 5, 5)


def test_split_frame_default_boundaries():
    df = pd.DataFrame({"x": range(250)}, index=pd.date_range("2006-01-01", periods=250, freq="MS"))
    parts = split_frame(df)
    assert [len(p) for p in parts.values()] == [180, 36, 34]
    assert parts["train"].index[-1] == pd.Timestamp("2020-12-01")
    assert (parts["valid"].index[0], parts["valid"].index[-1]) == (pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-01"))
    assert (parts["test"].index[0], parts["test"].index[-1]) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-10-01"))
    assert sum(len(p) for p in parts.values()) == len(df)


def test_split_frame_rejects_unsorted_index():
    df = pd.DataFrame({"x": range(5)}, index=pd.date_range("2020-01-01", periods=5, freq="MS")[::-1])
    with pytest.raises(ValueError):
        split_frame(df, 1, 1)
