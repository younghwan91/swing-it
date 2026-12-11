"""PEAD·헤지 재검증 스위치(사전등록 ``research/logs/survivorship_bias/REVERIFY_PREREG.md``).

각 스위치마다 두 가지를 못박는다.
- 기본값은 발표 수치 경로와 같은 숫자를 낸다(엔진·옛 식과 정확히 같음).
- 켜면 규약이 의도대로 바뀐다(A1 진입 지연, A2 폐지 청산, A3 실적 as-of, M9 ADV 당일 제외).
DB·네트워크 없이 합성 데이터만 쓴다.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from swing_it.engine.panels import price_arrays, resolve_signal
from swing_it.engine.sim_crosssectional import rank_ic, rank_tilt_backtest, staggered_tranche_backtest
from swing_it.features.earnings_asof import asof_known_dates
from swing_it.features.fundamentals import (
    blend_rank,
    combined_signal,
    earnings_yield_panel,
    earnings_yoy_panel,
)
from swing_it.strategies.hedge import universe_market_return
from swing_it.strategies.pead import (
    core_supports_delisting_exit,
    pead_backtest,
    pead_rank_ic,
    staggered_backtest,
)


def _same_summary(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            return False
    return True


def _lag1(a: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    out[:, 1:] = a[:, :-1]
    return out


def _synthetic(n_days=300, n_codes=60, seed=1):
    """신호가 높을수록 오르고, 거래대금이 종목·날짜마다 달라 ADV 하한이 실제로 걸리는 패널."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days).strftime("%Y-%m-%d").tolist()
    codes = [f"{i:06d}" for i in range(n_codes)]
    prows, erows, crows = [], [], []
    for i, c in enumerate(codes):
        rank = i / (n_codes - 1)
        price = 1000 * np.cumprod(1 + 0.002 * (rank - 0.5) + rng.normal(0, 0.01, n_days))
        tv = (i + 1) * 2000.0 * rng.uniform(0.5, 1.5, n_days)
        for d, p, v in zip(dates, price, tv):
            prows.append({"code": c, "date": d, "close": p, "trade_value": v})
            crows.append({"code": c, "date": d, "market_cap": (n_codes - i) * 1e9 * (1 + 0.1 * np.sin(len(crows)))})
        erows.append({"code": c, "avail_date": "20191201", "yoy": rank})
    return pd.DataFrame(prows), pd.DataFrame(erows), pd.DataFrame(crows), dates


KW = dict(horizon=60, step=20, top_n=5, adv_floor=30000.0, start_index=40, min_names=5, cap_rank=(5, 45))


# --- A1: 스태거드 진입 지연 ---

def test_entry_lag_default_is_the_published_engine_path():
    prices, earnings, cap, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    pa = price_arrays(prices)
    sig, _ = resolve_signal(panel, None, pa.codes, pa.dates)
    capm = (cap.pivot_table(index="code", columns="date", values="market_cap", aggfunc="first")
            .reindex(index=pa.codes, columns=pa.dates).to_numpy(float))
    p_eng, s_eng = staggered_tranche_backtest(pa.C, pa.V, sig, pa.dates, cap_array=capm, **KW)
    p_def, s_def = staggered_backtest(prices, panel, cap_panel=cap, **KW)
    p_zero, s_zero = staggered_backtest(prices, panel, cap_panel=cap, entry_lag=0, **KW)
    assert len(p_eng) > 3
    pd.testing.assert_frame_equal(p_def, p_eng, check_exact=True)
    pd.testing.assert_frame_equal(p_zero, p_eng, check_exact=True)
    assert _same_summary(s_def, s_eng) and _same_summary(s_zero, s_eng)


def test_entry_lag_one_is_the_engine_on_one_day_lagged_signal_volume_and_cap():
    prices, earnings, cap, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    pa = price_arrays(prices)
    sig, _ = resolve_signal(panel, None, pa.codes, pa.dates)
    capm = (cap.pivot_table(index="code", columns="date", values="market_cap", aggfunc="first")
            .reindex(index=pa.codes, columns=pa.dates).to_numpy(float))
    p_eng, s_eng = staggered_tranche_backtest(pa.C, _lag1(pa.V), _lag1(sig), pa.dates, cap_array=_lag1(capm), **KW)
    p_lag, s_lag = staggered_backtest(prices, panel, cap_panel=cap, entry_lag=1, **KW)
    p_def, _ = staggered_backtest(prices, panel, cap_panel=cap, **KW)
    assert len(p_lag) > 3
    pd.testing.assert_frame_equal(p_lag, p_eng, check_exact=True)
    assert _same_summary(s_lag, s_eng)
    assert not p_lag["net"].equals(p_def["net"])   # 스위치가 실제로 회계에 닿는다(GUARDRAILS §7.1)


def _same_day_filing_case(t0=60, n_days=200):
    """종목 X 의 실적이 t0 에 공시되고, 그 소식이 t0+1 에 +20% 로 반영된다. 나머지는 가격이 평평하다."""
    dates = pd.bdate_range("2021-01-04", periods=n_days).strftime("%Y-%m-%d").tolist()
    codes = [f"{i:06d}" for i in range(30)]
    prows = [{"code": c, "date": d, "close": 100.0, "trade_value": 1e5} for c in codes for d in dates]
    prows += [{"code": "999999", "date": d, "close": 100.0 if j <= t0 else 120.0, "trade_value": 1e5}
              for j, d in enumerate(dates)]
    erows = [{"code": c, "avail_date": "20201201", "yoy": i / 100} for i, c in enumerate(codes)]
    erows.append({"code": "999999", "avail_date": dates[t0], "yoy": 10.0})
    return pd.DataFrame(prows), earnings_yoy_panel(pd.DataFrame(erows), dates), dates


def test_entry_lag_one_does_not_buy_a_same_day_filing_at_that_close():
    """지연 0 은 t0 에 공시된 X 를 t0 종가에 사서 다음 날 반응을 먹는다(룩어헤드). 지연 1 은 t0+20 에야 산다."""
    t0 = 60
    prices, panel, dates = _same_day_filing_case(t0)
    kw = dict(horizon=20, step=20, top_n=1, adv_floor=0.0, start_index=40, min_names=5)
    p0, _ = staggered_backtest(prices, panel, **kw)
    p1, _ = staggered_backtest(prices, panel, entry_lag=1, **kw)
    n_uni = 31
    row0 = p0.set_index("date").loc[dates[t0]]
    assert row0["book"] == pytest.approx(0.2)
    assert row0["net"] == pytest.approx(0.2 - 0.2 / n_uni)
    assert len(p1) == len(p0)
    assert np.allclose(p1["net"].to_numpy(), 0.0, atol=1e-12)


def test_entry_lag_must_not_be_negative():
    prices, panel, _ = _same_day_filing_case()
    with pytest.raises(ValueError, match="entry_lag"):
        staggered_backtest(prices, panel, entry_lag=-1)


# --- A3: 실적 as-of ---

def test_asof_known_dates_is_the_next_trading_day_after_the_later_of_avail_and_filing():
    days = pd.bdate_range("2020-03-02", periods=20)
    ea = pd.DataFrame({"code": ["A", "B", "C"], "period": ["2020Q1"] * 3,
                       "avail_date": ["2020-03-04", "2020-03-10", "2020-03-04"], "yoy": [0.1, 0.2, 0.3]})
    per = pd.DataFrame([("A", "2020Q1", "2020-03-10"), ("B", "2020Q1", "2020-03-04")], columns=["code", "period", "per"])
    out, n_drop = asof_known_dates(ea, per, days)
    assert dict(zip(out["code"], out["known_date"])) == {"A": "2020-03-11", "B": "2020-03-11"}
    assert dict(zip(out["code"], out["yoy"])) == {"A": 0.1, "B": 0.2}   # 다른 열은 그대로 실린다
    assert n_drop == 1   # C: 2018Q4 이후 분기인데 정기보고서가 없다


def _two_names():
    dates = pd.bdate_range("2023-03-27", periods=12).strftime("%Y-%m-%d").tolist()
    earnings = pd.DataFrame({
        "code": ["A", "B"], "period": ["2022Q4", "2022Q4"],
        "avail_date": ["20230331", "20230331"], "yoy": [0.5, -0.2], "netinc": [100.0, 50.0],
    })
    mc = pd.DataFrame([{"code": c, "date": d, "market_cap": 1000.0} for c in ("A", "B") for d in dates])
    # A 의 사업보고서는 마감일 뒤(04-05)에, B 는 앞(03-30)에 접수됐다.
    per = pd.DataFrame([("A", "2022Q4", "2023-04-05"), ("B", "2022Q4", "2023-03-30")], columns=["code", "period", "per"])
    return earnings, mc, per, dates


def test_combined_signal_default_is_the_published_recipe():
    earnings, mc, _, dates = _two_names()
    expected = blend_rank(
        [earnings_yoy_panel(earnings.dropna(subset=["yoy"]), dates), earnings_yield_panel(earnings, mc)],
        [0.75, 0.25], value_cols=["yoy", "ep"])
    pd.testing.assert_frame_equal(combined_signal(earnings, mc, dates), expected, check_exact=True)


def test_combined_signal_known_date_waits_for_the_periodic_filing():
    earnings, mc, per, dates = _two_names()
    old = combined_signal(earnings, mc, dates)
    ea_k, _ = asof_known_dates(earnings, per, dates)
    new = combined_signal(ea_k, mc, dates, avail_col="known_date", tie_col="period")

    def names(sig, d):
        return set(sig.loc[sig["date"] == d, "code"])

    assert names(old, "2023-03-31") == {"A", "B"}          # avail_date 당일에 이미 쓴다(옛 규약)
    assert names(new, "2023-03-31") == set()               # 당일에는 아무도 못 쓴다
    assert names(new, "2023-04-03") == {"B"}               # B: max(03-31, 03-30) 다음 거래일
    assert names(new, "2023-04-05") == {"B"}               # A 는 접수일 당일에도 아직
    assert names(new, "2023-04-06") == {"A", "B"}          # A: 04-05 다음 거래일


# --- M9: 시장 대용치 ADV 당일 제외 ---

def _spike():
    """BBB 는 평소 거래대금 0 이다가 4번째 날 하루 몰리고 그날 +50% 오른다."""
    dates = pd.bdate_range("2021-01-04", periods=8).strftime("%Y-%m-%d").tolist()
    a = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
    b = [100.0, 100.0, 100.0, 100.0, 150.0, 150.0, 150.0, 150.0]
    btv = [0.0, 0.0, 0.0, 0.0, 100000.0, 0.0, 0.0, 0.0]
    rows = []
    for j, d in enumerate(dates):
        rows.append({"code": "AAA", "date": d, "close": a[j], "trade_value": 10000.0})
        rows.append({"code": "BBB", "date": d, "close": b[j], "trade_value": btv[j]})
    ra = [a[j] / a[j - 1] - 1 for j in range(1, 8)]
    return pd.DataFrame(rows), dates, ra


def test_market_proxy_default_keeps_the_same_day_adv():
    """옛 정의(당일 포함)를 손으로 푼 값과 같다 — 기본값이 발표 수치 경로임을 고정한다."""
    prices, dates, ra = _spike()
    m = universe_market_return(prices, adv_floor=1000.0, adv_window=2)
    expected = pd.Series(
        [ra[0], ra[1], ra[2], (ra[3] + 0.5) / 2, (ra[4] + 0.0) / 2, ra[5], ra[6]], index=dates[1:])
    assert list(m.index) == dates[1:]
    assert np.allclose(m.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)


def test_market_proxy_exclude_today_drops_a_name_that_only_clears_the_floor_on_its_own_spike_day():
    prices, dates, ra = _spike()
    m = universe_market_return(prices, adv_floor=1000.0, adv_window=2, adv_exclude_today=True)
    # AAA 도 ADV 가 하루 늦게 생긴다. BBB 는 급등 당일이 아니라 그 다음 이틀 동안만 들어간다.
    expected = pd.Series([ra[1], ra[2], ra[3], (ra[4] + 0.0) / 2, (ra[5] + 0.0) / 2, ra[6]], index=dates[2:])
    assert list(m.index) == dates[2:]
    assert np.allclose(m.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)
    assert m[dates[4]] == pytest.approx(ra[3])   # 급등일 +50% 가 시장 수익에 안 섞인다


# --- A2: 순위 틸트·순위 IC 의 폐지 청산(krx-quant-core 0.10.0 의 delisting_exit) ---

KW_TILT = dict(horizon=20, adv_floor=30000.0, start_index=40, min_names=5, long_only=True)
KW_IC = dict(horizon=20, adv_floor=30000.0, start_index=40, n_regimes=4)
_UNSET = object()


def _delisted(day=150):
    """신호 1등 종목(가장 많이 오르고 거래대금도 가장 큼)이 ``day`` 번째 날부터 가격 행이 없다(폐지)."""
    prices, earnings, _, dates = _synthetic()
    top = prices["code"].max()
    prices = prices[~((prices["code"] == top) & (prices["date"] >= dates[day]))].reset_index(drop=True)
    return prices, earnings_yoy_panel(earnings, dates)


def test_delisting_exit_default_is_the_published_core_call():
    """기본값·명시적 False 가 core 를 인자 없이 부른 것과 정확히 같다(설치된 core 가 무엇이든)."""
    prices, panel = _delisted()
    pa = price_arrays(prices)
    sig, age = resolve_signal(panel, None, pa.codes, pa.dates)
    p_eng, s_eng = rank_tilt_backtest(pa.C, pa.V, sig, pa.dates, age=age, **KW_TILT)
    p_def, s_def = pead_backtest(prices, panel, **KW_TILT)
    p_off, s_off = pead_backtest(prices, panel, delisting_exit=False, **KW_TILT)
    assert len(p_eng) > 3
    pd.testing.assert_frame_equal(p_def, p_eng)
    pd.testing.assert_frame_equal(p_off, p_eng)
    assert _same_summary(s_def, s_eng) and _same_summary(s_off, s_eng)

    ic_eng = rank_ic(pa.C, pa.V, sig, pa.dates, age=age, **KW_IC)
    ic_def = pead_rank_ic(prices, panel, **KW_IC)
    ic_off = pead_rank_ic(prices, panel, delisting_exit=False, **KW_IC)
    assert ic_eng["n_days"] > 20
    for k in ("ic_mean", "ic_nw_t", "n_days", "frac_positive"):
        assert ic_def[k] == ic_eng[k] and ic_off[k] == ic_eng[k]
    assert ic_def["regimes"] == ic_eng["regimes"] == ic_off["regimes"]


def _recording_core(calls: list):
    """``delisting_exit`` 를 받는 core 흉내. 넘어온 값(안 넘어왔으면 ``_UNSET``)을 적는다."""
    def tilt(C, V, sig, dates, *, delisting_exit=_UNSET, **kw):
        calls.append(("tilt", delisting_exit))
        return pd.DataFrame({"date": [], "gross": [], "turnover": [], "net": []}), {}

    def ic(C, V, sig, dates, *, delisting_exit=_UNSET, **kw):
        calls.append(("ic", delisting_exit))
        return {}

    return tilt, ic


def test_delisting_exit_reaches_core_only_when_switched_on(monkeypatch):
    import swing_it.strategies.pead as pead_mod

    calls: list = []
    tilt, ic = _recording_core(calls)
    monkeypatch.setattr(pead_mod, "rank_tilt_backtest", tilt)
    monkeypatch.setattr(pead_mod, "rank_ic", ic)
    assert pead_mod.core_supports_delisting_exit()
    prices, panel = _delisted()
    pead_mod.pead_backtest(prices, panel, **KW_TILT)
    pead_mod.pead_backtest(prices, panel, delisting_exit=False, **KW_TILT)
    pead_mod.pead_backtest(prices, panel, delisting_exit=True, **KW_TILT)
    pead_mod.pead_rank_ic(prices, panel, **KW_IC)
    pead_mod.pead_rank_ic(prices, panel, delisting_exit=False, **KW_IC)
    pead_mod.pead_rank_ic(prices, panel, delisting_exit=True, **KW_IC)
    assert calls == [("tilt", _UNSET), ("tilt", _UNSET), ("tilt", True),
                     ("ic", _UNSET), ("ic", _UNSET), ("ic", True)]


def test_delisting_exit_on_a_core_without_the_argument_is_a_clear_type_error(monkeypatch):
    """0.7.0 핀처럼 인자가 없는 core 에서는 켜는 호출만 막고, 기본 호출은 그대로 돈다."""
    import swing_it.strategies.pead as pead_mod

    calls: list = []

    def old_tilt(C, V, sig, dates, *, horizon=40, adv_floor=5000.0, adv_window=20, cost_one_way=0.0023,
                 min_names=30, start_index=130, fresh_days=0, long_only=False, borrow_cost_annual=0.0,
                 top_n=0, age=None):
        calls.append("tilt")
        return pd.DataFrame(), {}

    def old_ic(C, V, sig, dates, *, horizon=40, adv_floor=5000.0, adv_window=20, start_index=130,
               fresh_days=0, n_regimes=4, age=None):
        calls.append("ic")
        return {}

    monkeypatch.setattr(pead_mod, "rank_tilt_backtest", old_tilt)
    monkeypatch.setattr(pead_mod, "rank_ic", old_ic)
    assert not pead_mod.core_supports_delisting_exit()
    prices, panel = _delisted()
    pead_mod.pead_backtest(prices, panel, **KW_TILT)
    pead_mod.pead_rank_ic(prices, panel, **KW_IC)
    assert calls == ["tilt", "ic"]
    with pytest.raises(TypeError, match="0.10.0"):
        pead_mod.pead_backtest(prices, panel, delisting_exit=True, **KW_TILT)
    with pytest.raises(TypeError, match="0.10.0"):
        pead_mod.pead_rank_ic(prices, panel, delisting_exit=True, **KW_IC)
    assert calls == ["tilt", "ic"]


def test_delisting_exit_on_keeps_the_delisted_name_in_the_book_and_the_ic():
    """core 0.10.0 이상에서만 — 폐지 종목이 켜면 남고(숫자가 바뀌고), 끄면 빠진다."""
    if not core_supports_delisting_exit():
        pytest.skip("설치된 krx-quant-core 에 rank_tilt_backtest·rank_ic 의 delisting_exit 가 없다(0.10.0 전)")
    prices, panel = _delisted()
    p_off, _ = pead_backtest(prices, panel, **KW_TILT)
    p_on, _ = pead_backtest(prices, panel, delisting_exit=True, **KW_TILT)
    assert list(p_on["date"]) == list(p_off["date"])
    assert not np.allclose(p_on["gross"].to_numpy(), p_off["gross"].to_numpy(), rtol=0, atol=1e-15)
    ic_off = pead_rank_ic(prices, panel, **KW_IC)
    ic_on = pead_rank_ic(prices, panel, delisting_exit=True, **KW_IC)
    assert ic_on["ic_mean"] != ic_off["ic_mean"]
