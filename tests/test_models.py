"""Kiểm thử các mô hình trên chuỗi đơn giản và đánh giá cuốn chiếu."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from cpi_forecast.evaluation.rolling_origin import (
    evaluate_models, rolling_origin_eval, rolling_origin_forecasts,
)
from cpi_forecast.models.moving_average import MovingAverageForecaster
from cpi_forecast.models.naive import NaiveForecaster
from cpi_forecast.models.seasonal_naive import SeasonalNaiveForecaster
from cpi_forecast.models.trend_ols import TrendOLSForecaster


def test_naive():
    assert NaiveForecaster().fit([1, 2, 3]).predict(2).tolist() == [3, 3]


def test_seasonal_naive_repeats_last_cycle():
    pred = SeasonalNaiveForecaster(period=3).fit([1, 2, 3, 4, 5, 6]).predict(4)
    assert pred.tolist() == [4, 5, 6, 4]


def test_moving_average():
    assert MovingAverageForecaster(window=2).fit([1, 2, 3, 4]).predict(2).tolist() == [3.5, 3.5]
    assert MovingAverageForecaster(window=10).fit([1, 2, 3]).predict(1).tolist() == [2.0]  # ít dữ liệu


def test_trend_ols_recovers_line():
    y = 2 * np.arange(6) + 1
    assert np.allclose(TrendOLSForecaster().fit(y).predict(2), [13, 15])
    assert np.allclose(TrendOLSForecaster(window=3).fit(y).predict(1), [13])


def test_trend_ols_matches_numpy_polyfit():
    y = np.random.default_rng(0).normal(size=40)
    slope, intercept = np.polyfit(np.arange(40), y, 1)
    assert np.allclose(TrendOLSForecaster().fit(y).predict(1), intercept + slope * 40)


@pytest.mark.parametrize("model", [NaiveForecaster(), SeasonalNaiveForecaster(12),
                                   MovingAverageForecaster(3), TrendOLSForecaster()])
def test_rejects_empty_series(model):
    with pytest.raises(ValueError):
        model.fit([])


@pytest.mark.parametrize("model", [SeasonalNaiveForecaster(12), TrendOLSForecaster()])
def test_rejects_series_shorter_than_needed(model):
    with pytest.raises(ValueError):
        model.fit([1.0])


def test_rolling_origin_uses_only_past():
    y = np.arange(20, dtype=float)
    fc = rolling_origin_forecasts(y, NaiveForecaster, start=10, horizons=(1, 3))
    assert (fc.y_pred == fc.origin - 1).all()          # Naive tại gốc t chỉ biết y[t-1]
    assert (fc.target == fc.origin + fc.horizon - 1).all()
    assert fc.target.max() == 19 and fc.origin.min() == 10


def test_rolling_origin_respects_end():
    fc = rolling_origin_forecasts(np.arange(30.0), NaiveForecaster, start=10, end=20)
    assert fc.target.min() >= 10 and fc.target.max() == 19


def test_rolling_origin_zero_error_on_constant_series():
    res = rolling_origin_eval(np.full(30, 0.3), NaiveForecaster, start=20)
    assert (res["mae"] == 0).all() and res.loc[1, "n"] == 10


def test_evaluate_models_table_shape():
    res = evaluate_models(np.arange(40.0), {"naive": NaiveForecaster, "ma": lambda: MovingAverageForecaster(3)}, start=30)
    assert res.index.names == ["model", "horizon"] and len(res) == 6
