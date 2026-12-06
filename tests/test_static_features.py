"""피처 경계값 — technical·flows·volatility·universe (손으로 계산한 값만 단언한다)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_it.features.flows import net_to_volume, smart_money_net
from swing_it.features.technical import average_trade_value, moving_average, simple_return
from swing_it.features.universe import (
    m0_mask,
    rank_band_eligible,
    smallmid_universe,
    u_exclusion,
    u_exclusion_causes,
)
from swing_it.features.volatility import lowvol_signal_panel, realized_vol_panel

IDX4 = pd.date_range("2024-01-01", periods=4)


# --- technical ---------------------------------------------------------------

def test_moving_average_min_periods_one_gives_partial_means():
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0]}, index=IDX4)
    ma = moving_average(close, 3, min_periods=1)
    # [10], [10,11], [10,11,12], [11,12,13]
    assert ma["A"].tolist() == pytest.approx([10.0, 10.5, 11.0, 12.0])


def test_moving_average_nan_inside_window_blocks_the_value():
    close = pd.DataFrame({"A": [10.0, np.nan, 12.0, 13.0, 14.0]}, index=pd.date_range("2024-01-01", periods=5))
    ma = moving_average(close, 2)
    assert ma["A"].isna().tolist() == [True, True, True, False, False]
    assert ma["A"].iloc[3] == pytest.approx(12.5) and ma["A"].iloc[4] == pytest.approx(13.5)


def test_moving_average_columns_are_independent_and_shape_kept():
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [10.0, 20.0, 30.0, 40.0]}, index=IDX4)
    ma = moving_average(close, 2)
    assert ma.shape == close.shape and list(ma.columns) == ["A", "B"]
    assert ma["B"].iloc[3] == pytest.approx(35.0) and ma["A"].iloc[3] == pytest.approx(3.5)


def test_moving_average_on_empty_frame_is_empty():
    close = pd.DataFrame({"A": pd.Series([], dtype=float)})
    assert moving_average(close, 3).empty


def test_simple_return_zero_or_negative_previous_is_nan():
    close = pd.DataFrame({"A": [0.0, 5.0, 10.0], "B": [-5.0, 10.0, 12.0]}, index=IDX4[:3])
    r = simple_return(close)
    assert np.isnan(r.loc[IDX4[1], "A"])  # 직전 0 → NaN (inf 아님)
    assert r.loc[IDX4[2], "A"] == pytest.approx(1.0)  # 10/5 − 1
    assert np.isnan(r.loc[IDX4[1], "B"])  # 직전 음수 → NaN
    assert r.loc[IDX4[2], "B"] == pytest.approx(0.2)  # 12/10 − 1


def test_simple_return_multi_period():
    close = pd.DataFrame({"A": [10.0, 11.0, 15.0]}, index=IDX4[:3])
    r = simple_return(close, periods=2)
    assert r["A"].isna().tolist() == [True, True, False]
    assert r["A"].iloc[2] == pytest.approx(0.5)  # 15/10 − 1


def test_average_trade_value_default_window_needs_twenty_rows():
    tv = pd.DataFrame({"A": np.arange(1.0, 21.0)}, index=pd.date_range("2024-01-01", periods=20))
    out = average_trade_value(tv)
    assert out["A"].iloc[:19].isna().all()
    assert out["A"].iloc[19] == pytest.approx(10.5)  # mean(1..20)


# --- flows -------------------------------------------------------------------

def test_smart_money_net_keeps_an_all_unknown_date_as_a_row():
    """pivot_table 은 전부 NaN 인 날을 지운다 — 모름이 '행 없음'이 되면 안 된다."""
    sd = pd.DataFrame({
        "code": ["A", "B", "A"],
        "date": ["2024-01-03", "2024-01-02", "2024-01-02"],
        "foreign_": [1.0, np.nan, np.nan],
        "institution": [1.0, np.nan, 2.0],
    })
    net = smart_money_net(sd)
    assert list(net.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]  # 정렬됨
    assert net.loc[pd.Timestamp("2024-01-02")].isna().all()
    assert net.loc[pd.Timestamp("2024-01-03"), "A"] == 2.0


def test_smart_money_net_refuses_duplicate_code_date():
    sd = pd.DataFrame({"code": ["A", "A"], "date": ["2024-01-02", "2024-01-02"],
                       "foreign_": [1, 2], "institution": [0, 0]})
    with pytest.raises(ValueError):
        smart_money_net(sd)


def test_net_to_volume_reindexes_volume_and_drops_non_positive():
    net = pd.DataFrame({"A": [10.0, 10.0], "B": [5.0, 5.0]}, index=IDX4[:2])
    # 순서·여분 열이 다른 거래량 패널, B 는 없음 → NaN
    vol = pd.DataFrame({"C": [1.0, 1.0], "A": [-20.0, 40.0]}, index=IDX4[:2])
    r = net_to_volume(net, vol)
    assert list(r.columns) == ["A", "B"]
    assert np.isnan(r.loc[IDX4[0], "A"])  # 음수 거래량 → NaN
    assert r.loc[IDX4[1], "A"] == pytest.approx(0.25)
    assert r["B"].isna().all()


# --- volatility --------------------------------------------------------------

def test_realized_vol_hand_window_two():
    prices = pd.DataFrame({"code": ["A", "A", "A"], "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                           "close": [100.0, 110.0, 99.0]})
    out = realized_vol_panel(prices, window=2)
    # 수익 [+0.1, −0.1] 의 ddof=1 표준편차 = sqrt(0.02)
    assert len(out) == 1 and out.loc[0, "date"] == "2024-01-04"
    assert out.loc[0, "vol"] == pytest.approx(np.sqrt(0.02), rel=1e-9)


def test_realized_vol_uses_abs_close_and_casts_keys_to_str():
    base = [100.0, 110.0, 99.0, 104.0]
    signed = [100.0, -110.0, 99.0, -104.0]  # 키움은 부호로 방향을 표시한다
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    a = realized_vol_panel(pd.DataFrame({"code": [5930] * 4, "date": dates, "close": base}), window=2)
    b = realized_vol_panel(pd.DataFrame({"code": [5930] * 4, "date": dates, "close": signed}), window=2)
    np.testing.assert_allclose(a["vol"].to_numpy(), b["vol"].to_numpy())
    assert a["code"].tolist() == ["5930", "5930"]
    assert all(isinstance(d, str) for d in a["date"])


def test_realized_vol_sorts_unsorted_input_per_code():
    rows = pd.DataFrame({
        "code": ["B", "A", "B", "A", "A", "B"],
        "date": ["2024-01-04", "2024-01-04", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
        "close": [99.0, 99.0, 100.0, 100.0, 110.0, 110.0],
    })
    out = realized_vol_panel(rows, window=2)
    assert out["code"].tolist() == ["A", "B"] and out["date"].tolist() == ["2024-01-04", "2024-01-04"]
    assert list(out.index) == [0, 1]
    assert out["vol"].to_numpy() == pytest.approx([np.sqrt(0.02)] * 2, rel=1e-9)


def test_lowvol_signal_columns_and_sign():
    prices = pd.DataFrame({"code": ["A"] * 3, "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                           "close": [100.0, 110.0, 99.0]})
    sig = lowvol_signal_panel(prices, window=2)
    assert list(sig.columns) == ["code", "date", "signal"]
    assert sig["signal"].iloc[0] == pytest.approx(-np.sqrt(0.02), rel=1e-9)


# --- universe ----------------------------------------------------------------

def _arrays():
    sig = np.ones((5, 1))
    adv = np.full((5, 1), 30000.0)
    cap = np.array([[5.0], [9.0], [9.0], [np.nan], [1.0]])
    return sig, adv, cap, np.ones(5, bool)


def test_m0_mask_adv_floor_is_inclusive():
    sig = np.array([[1.0], [np.nan], [1.0], [1.0]])
    adv = np.array([[20000.0], [50000.0], [19999.0], [20000.0]])
    in_u = np.array([True, True, True, False])
    np.testing.assert_array_equal(m0_mask(0, sig, adv, in_u), [True, False, False, False])


def test_rank_band_ties_keep_row_order_and_nan_cap_is_out():
    sig, adv, cap, in_u = _arrays()
    # 시총 내림차순 9(행1), 9(행2), 5(행0), 1(행4) — 행3 은 시총 NaN
    np.testing.assert_array_equal(rank_band_eligible(0, sig, adv, cap, in_u, cap_rank=(0, 3)), [1, 2, 0])
    np.testing.assert_array_equal(rank_band_eligible(0, sig, adv, cap, in_u, cap_rank=(1, 10)), [2, 0, 4])


def test_rank_band_applies_liquidity_before_ranking():
    sig, adv, cap, in_u = _arrays()
    adv[1, 0] = 10.0  # 최대 시총 하나가 유동성 미달 → 순위가 한 칸씩 당겨진다
    np.testing.assert_array_equal(rank_band_eligible(0, sig, adv, cap, in_u, cap_rank=(0, 2)), [2, 0])
    in_u[2] = False
    np.testing.assert_array_equal(rank_band_eligible(0, sig, adv, cap, in_u, cap_rank=(0, 2)), [0, 4])


def test_u_exclusion_and_causes_by_hand():
    sig = np.array([[1.0], [1.0], [1.0], [1.0], [np.nan]])
    adv = np.full((5, 1), 30000.0)
    cap = np.array([[1.0], [np.nan], [np.nan], [2.0], [3.0]])
    in_u = np.array([True, False, True, False, False])
    # 분모 = 신호 유한 ∧ ADV 충족 = 행 0..3 (4)
    assert u_exclusion(0, sig, adv, in_u) == pytest.approx(0.5)
    c = u_exclusion_causes(0, sig, adv, cap, in_u)
    assert c == {"cap_missing": pytest.approx(0.25), "risk_model": pytest.approx(0.25),
                 "cap_missing_in_u": pytest.approx(0.25)}
    assert c["cap_missing"] + c["risk_model"] == pytest.approx(u_exclusion(0, sig, adv, in_u))


def test_u_exclusion_with_empty_base_is_nan():
    sig = np.full((3, 1), np.nan)
    adv = np.full((3, 1), 30000.0)
    in_u = np.ones(3, bool)
    assert np.isnan(u_exclusion(0, sig, adv, in_u))
    c = u_exclusion_causes(0, sig, adv, np.ones((3, 1)), in_u)
    assert set(c) == {"cap_missing", "risk_model", "cap_missing_in_u"} and all(np.isnan(v) for v in c.values())


def test_smallmid_cap_band_is_lo_inclusive_hi_exclusive_and_inner_join():
    cap = pd.DataFrame({"code": ["A", "B", "C", "D"], "date": ["2024-01-02"] * 4,
                        "market_cap": [3.0e11, 2.0e12, 2.9e11, 1.0e12]})
    adv = pd.DataFrame({"code": ["A", "B", "C"], "date": ["2024-01-02"] * 3, "adv": [10000.0, 50000.0, 50000.0]})
    out = smallmid_universe(cap, adv, cap_band=(3.0e11, 2.0e12))
    assert out["code"].tolist() == ["A", "B", "C"]  # D 는 ADV 행이 없어 빠진다
    assert out["eligible"].tolist() == [True, False, False]  # A: 하한 포함·ADV 문턱 포함, B: 상한 제외, C: 하한 미만
