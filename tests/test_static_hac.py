"""OLS + Newey-West(swing_it.diagnostics.hac) — 손 계산 값과 경계."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swing_it.diagnostics.hac import NW_LAG, ols_hac, nw_t_rows

Y10 = np.array([0.3, -0.1, 0.4, 0.2, -0.5, 0.6, 0.1, -0.2, 0.3, 0.0])


def test_nw_t_rows_lag0_by_hand():
    # x=[1,2,3,4]: 평균 2.5, 분산(ddof 0) 1.25, se = sqrt(1.25/4) → t = 2.5/sqrt(0.3125) = 2·sqrt(5)
    t = nw_t_rows(np.array([[1.0, 2.0, 3.0, 4.0]]), lag=0)
    assert t[0] == pytest.approx(2.0 * math.sqrt(5.0))


def test_nw_t_rows_lag1_by_hand():
    # 자기공분산 합 Σd_t·d_{t−1} = 0.75 − 0.25 + 0.75 = 1.25, 가중 1 − 1/2 = 0.5
    # var = 1.25 + 2·0.5·1.25/4 = 1.5625 → se = sqrt(1.5625/4) = 0.625 → t = 2.5/0.625 = 4
    t = nw_t_rows(np.array([[1.0, 2.0, 3.0, 4.0]]), lag=1)
    assert t[0] == pytest.approx(4.0)


def test_nw_t_rows_constant_row_is_nan_and_rows_are_independent():
    t = nw_t_rows(np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0], [-1.0, -2.0, -3.0, -4.0]]), lag=0)
    assert t.shape == (3,)
    assert t[0] == pytest.approx(2.0 * math.sqrt(5.0))
    assert np.isnan(t[1])  # se = 0 → inf 가 아니라 NaN
    assert t[2] == pytest.approx(-2.0 * math.sqrt(5.0))


def test_default_lag_is_two():
    assert NW_LAG == 2
    x = np.array([[0.1, -0.3, 0.2, 0.5, -0.1, 0.4]])
    assert nw_t_rows(x)[0] == pytest.approx(nw_t_rows(x, lag=2)[0])


def test_ols_hac_recovers_an_exact_line():
    x = np.arange(10.0)
    res = ols_hac(1.0 + 2.0 * x, x)
    assert res["n"] == 10
    assert res["alpha"] == pytest.approx(1.0)
    assert res["beta"] == [pytest.approx(2.0)]
    assert res["r2"] == pytest.approx(1.0)


def test_ols_hac_zero_regressor_alpha_t_equals_row_nw_t():
    """상수만 의미 있는 회귀(X=0 열)의 α t 는 행 NW t 와 같다 — 자유도 보정 없음."""
    res = ols_hac(Y10, np.zeros(10), lag=2)
    assert res["alpha"] == pytest.approx(Y10.mean())
    assert res["t_alpha"] == pytest.approx(nw_t_rows(Y10[None, :], lag=2)[0], rel=1e-9)
    assert res["beta"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["r2"] == pytest.approx(0.0, abs=1e-12)


def test_ols_hac_too_few_rows_returns_nan_block():
    # 상수 + 1열: p = 2, lag 2 → n ≥ p + lag + 2 = 6 이 필요하다
    x = np.arange(5.0)
    res = ols_hac(x * 2.0, x, lag=2)
    assert res["n"] == 5
    assert np.isnan(res["alpha"]) and np.isnan(res["t_alpha"]) and np.isnan(res["r2"])
    assert len(res["beta"]) == 1 and np.isnan(res["beta"][0])
    assert len(res["t_beta"]) == 1 and np.isnan(res["t_beta"][0])


def test_ols_hac_boundary_row_count_is_enough():
    x = np.arange(6.0)
    res = ols_hac(1.0 + 0.5 * x, x, lag=2)
    assert res["n"] == 6 and res["alpha"] == pytest.approx(1.0) and res["beta"][0] == pytest.approx(0.5)


def test_ols_hac_drops_non_finite_rows_before_counting():
    x = np.arange(8.0)
    y = 3.0 - x
    y[2] = np.nan
    X = np.column_stack([x, x ** 2])
    X[5, 1] = np.inf
    res = ols_hac(y, X, lag=0)
    assert res["n"] == 6  # y NaN 1행 + X inf 1행 제거
    assert len(res["beta"]) == 2 and len(res["t_beta"]) == 2


def test_ols_hac_accepts_lists():
    res = ols_hac([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], lag=0)
    assert res["alpha"] == pytest.approx(1.0) and res["beta"][0] == pytest.approx(2.0)
