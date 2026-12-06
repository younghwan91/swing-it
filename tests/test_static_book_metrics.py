"""9단계 요약(swing_it.book.metrics)·8단계 비용 보조(swing_it.book.costs) — 손 계산 값."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_it.book.context import StepRec
from swing_it.book.costs import COMMISSION_BP, linear_bp, trailing_vol
from swing_it.book.metrics import (
    ANN_20,
    LABEL_IC0,
    book_summary,
    holding_intervals,
    ir,
    mask_ic_zero_folds,
    oos,
    payoff_ratio,
    step_returns,
)


def _rec(k: int, date: str, **kw) -> StepRec:
    base = dict(k=k, t=k, date=date, gross=0.0, cost1=0.0, bench=0.0, turnover=0.0, exante_20=0.04, factor_share=0.1)
    return StepRec(**{**base, **kw})


# --- step_returns / oos ------------------------------------------------------

def test_step_returns_by_hand_for_cost_multipliers():
    recs = [_rec(0, "2021-01-04", gross=0.02, cost1=0.001, bench=0.01)]
    one = step_returns(recs, 1.0)
    two = step_returns(recs, 2.0)
    # (1 − m·c)(1 + g) − 1: m=1 → 0.999·1.02 − 1 = 0.01898, m=2 → 0.998·1.02 − 1 = 0.01796
    assert one.loc[0, "net"] == pytest.approx(0.01898)
    assert two.loc[0, "net"] == pytest.approx(0.01796)
    assert one.loc[0, "a"] == pytest.approx(0.00898)
    assert list(one.columns) == ["t", "date", "net", "bench", "a"]


def test_step_returns_empty_has_columns():
    df = step_returns([], 1.0)
    assert len(df) == 0 and {"t", "date", "net", "bench", "a"} <= set(df.columns)


def test_oos_window_is_inclusive_and_reindexed():
    df = pd.DataFrame({"date": ["2020-12-31", "2021-01-04", "2021-06-30", "2021-07-01"], "a": [1.0, 2.0, 3.0, 4.0]})
    got = oos(df, ("2021-01-04", "2021-06-30"))
    assert got["a"].tolist() == [2.0, 3.0]
    assert list(got.index) == [0, 1]


# --- ir / payoff -------------------------------------------------------------

def test_ir_ignores_non_finite_and_guards_degenerate_samples():
    assert ir([0.1, np.nan, 0.2, np.inf], ann=1.0) == pytest.approx(0.15 / np.std([0.1, 0.2], ddof=1))
    assert np.isnan(ir([0.25, 0.25, 0.25]))  # 표준편차 0 (2진 정확값이라 평균도 정확)
    assert np.isnan(ir([]))
    assert np.isnan(ir([np.nan, 0.3]))  # 유한값 1개


def test_ir_default_annualises_twenty_day_steps():
    a = np.array([0.01, -0.02, 0.03])
    assert ANN_20 == pytest.approx(np.sqrt(252.0 / 20))
    assert ir(a) == pytest.approx(a.mean() / a.std(ddof=1) * np.sqrt(12.6))


def test_payoff_ratio_ignores_zeros_and_needs_both_signs():
    assert payoff_ratio([0.2, 0.0, -0.1, -0.3]) == pytest.approx(1.0)  # 0.2 / |−0.2|
    assert np.isnan(payoff_ratio([-0.1, -0.2]))
    assert np.isnan(payoff_ratio([]))
    assert np.isnan(payoff_ratio([0.0, 0.0]))


# --- holding_intervals -------------------------------------------------------

def test_holding_interval_closed_by_a_sale_pays_the_sell_cost():
    recs = [
        _rec(0, "2021-01-04", contrib=[(7, 0.5, 0.10, 0.001)]),
        _rec(1, "2021-02-01", contrib=[(7, 0.5, -0.02, 0.0)]),
        _rec(2, "2021-03-02", contrib=[(7, 0.0, 0.0, 0.002)]),
    ]
    # m=1: 0.05 − 0.001 = 0.049 → + (−0.01) = 0.039 → 매도 비용 0.002 → 0.037
    np.testing.assert_allclose(holding_intervals(recs, 1.0), [0.037])
    # m=2: 0.05 − 0.002 = 0.048 → 0.038 → − 0.004 = 0.034
    np.testing.assert_allclose(holding_intervals(recs, 2.0), [0.034])


def test_holding_interval_breaks_on_a_step_without_the_name():
    recs = [
        _rec(0, "2021-01-04", contrib=[(3, 0.2, 0.1, 0.0)]),
        _rec(1, "2021-02-01", contrib=[]),
        _rec(2, "2021-03-02", contrib=[(3, 0.2, 0.05, 0.0)]),
    ]
    # 1 스텝에 없으면 닫히고(0.02), 2 스텝에 새로 연다(끝까지 열린 0.01 도 낸다)
    np.testing.assert_allclose(holding_intervals(recs, 1.0), [0.02, 0.01])


def test_holding_interval_breaks_on_a_gap_in_step_numbers():
    recs = [_rec(0, "2021-01-04", contrib=[(1, 0.1, 0.1, 0.0)]),
            _rec(5, "2021-06-01", contrib=[(1, 0.1, 0.2, 0.0)])]
    np.testing.assert_allclose(holding_intervals(recs, 1.0), [0.01, 0.02])


def test_holding_intervals_empty():
    assert holding_intervals([], 1.0).size == 0
    assert holding_intervals([_rec(0, "2021-01-04")], 1.0).size == 0


# --- mask_ic_zero_folds ------------------------------------------------------

def test_mask_ic_zero_folds_labels_only_fold_entries():
    s = {"folds_IR_1x": {"2020": 0.5, "2021": 0.3}, "folds_IR_2x": {"2020": 0.4, "2021": 0.2}, "IR_1x": 0.4}
    out = mask_ic_zero_folds(s, [2021])
    assert out is s  # 제자리에서 바꾼다
    assert out["folds_IR_1x"] == {"2020": 0.5, "2021": LABEL_IC0}
    assert out["folds_IR_2x"] == {"2020": 0.4, "2021": LABEL_IC0}
    assert out["IR_1x"] == 0.4
    assert mask_ic_zero_folds({"folds_IR_1x": {"2020": 0.5}}, [], label="x") == {"folds_IR_1x": {"2020": 0.5}}


# --- book_summary ------------------------------------------------------------

def test_book_summary_counts_and_shares_by_hand():
    recs = [
        _rec(0, "2021-01-04", gross=0.02, cost1=0.001, bench=0.01, turnover=0.5, factor_share=0.1,
             est_cost=0.001, n_names=10, n_forced=1, u_excl=0.1),
        _rec(1, "2021-02-01", gross=-0.01, turnover=0.2, factor_share=0.3, status="optimal_inaccurate",
             lam_hit=False, lam_cause="up", est_cost=0.0, n_names=12, u_excl=0.3),
        _rec(2, "2022-03-02", gross=0.05, cost1=0.002, turnover=0.1, factor_share=0.05, exante_20=0.05,
             est_cost=0.0, n_forced=2, u_excl=0.2, max_w_frozen=0.07),
    ]
    s = book_summary(recs, ("2021-01-01", "2021-12-31"), [2021])
    a1 = np.array([0.01898 - 0.01, -0.01])  # 창 안 두 스텝의 초과(1배)
    assert s["oos_steps"] == 2
    assert s["EV_1x"] == pytest.approx(a1.mean())
    assert s["EV_2x"] == pytest.approx((0.01796 - 0.01 - 0.01) / 2)
    assert s["IR_1x"] == pytest.approx(a1.mean() / a1.std(ddof=1) * ANN_20)
    assert s["folds_IR_1x"]["2021"] == pytest.approx(s["IR_1x"])
    assert s["abs_net_mean_1x"] == pytest.approx((0.01898 - 0.01) / 2)
    assert s["optimal_share"] == pytest.approx(0.5)
    assert s["lam_fail_share"] == pytest.approx(0.5)
    assert s["lam_up_share"] == pytest.approx(0.5) and s["lam_fail_nonup_share"] == pytest.approx(0.0)
    assert s["lam_causes"] == {"up": 1, "down": 0, "gap": 0, "solver": 0}
    assert s["n_forced"] == 3  # 창과 무관하게 전 스텝 합
    assert s["factor_alarm_n"] == 1 and s["factor_alarm_dates"] == ["2021-02-01"]  # 0.3 > 0.20
    assert s["factor_share_q10_50_90"] == pytest.approx([0.06, 0.1, 0.26])  # [0.05, 0.1, 0.3] 선형 보간
    assert s["turnover_mean"] == pytest.approx(0.35) and s["cost1_mean"] == pytest.approx(0.0005)
    assert s["names_mean"] == pytest.approx(11.0) and s["exante_20_mean"] == pytest.approx(0.04)
    assert s["realized_over_exante"] == pytest.approx(s["sd_a_1x"] / 0.04)
    assert s["u_excl_mean"] == pytest.approx(0.2) and s["max_w_frozen_max"] == pytest.approx(0.07)
    assert np.isnan(s["interval_payoff_1x"])  # contrib 이 없어 보유 구간 없음


# --- costs -------------------------------------------------------------------

def test_trailing_vol_by_hand_and_min_obs():
    ret = np.array([[0.0, 0.02, 0.01, 0.03, 0.05],
                    [0.0, 0.0, np.nan, 0.01, np.nan]])
    v = trailing_vol(ret, 4, window=3, min_obs=2)
    assert v[0] == pytest.approx(0.02)  # std([0.01, 0.03, 0.05], ddof=1)
    assert np.isnan(v[1])  # 창 안 유한 관측 1개 < 2


def test_trailing_vol_window_clipped_at_the_panel_start():
    ret = np.array([[0.0, 0.02, 0.01, 0.03]])
    v = trailing_vol(ret, 1, window=3, min_obs=2)
    assert v[0] == pytest.approx(np.std([0.0, 0.02], ddof=1))


def test_linear_bp_empty_input_is_empty_and_buy_has_no_tax():
    day = pd.Timestamp("2023-06-01").date()
    assert linear_bp(np.array([], dtype=str), [], day, np.array([])).size == 0
    got = linear_bp(np.array(["BUY", "BUY"]), ["KOSPI", "KOSDAQ"], day, np.array([0.0, 7.5]))
    np.testing.assert_allclose(got, [COMMISSION_BP, COMMISSION_BP + 7.5])
