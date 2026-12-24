"""PEAD backtest. Pure DataFrame in -> DataFrame out (no DB)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from swing_it.strategies.pead import pead_backtest, pead_rank_ic, staggered_backtest


def _synthetic(n_days=400, n_codes=60, drift=0.002, seed=0):
    """Panel where higher earnings-YoY codes drift up -> PEAD should be net+.

    Each code gets a fixed YoY rank; its daily return has a deterministic drift
    proportional to (rank - 0.5) plus noise, so a long-high/short-low book earns.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days).strftime("%Y-%m-%d").tolist()
    codes = [f"{i:06d}" for i in range(n_codes)]
    yoy_rank = {c: (i / (n_codes - 1)) for i, c in enumerate(codes)}  # 0..1
    prows, erows = [], []
    for c in codes:
        mu = drift * (yoy_rank[c] - 0.5)
        rets = mu + rng.normal(0, 0.01, n_days)
        price = 1000 * np.cumprod(1 + rets)
        for d, p in zip(dates, price):
            prows.append({"code": c, "date": d, "close": p, "trade_value": 100000})
        erows.append({"code": c, "avail_date": "20191201", "yoy": yoy_rank[c]})
    return pd.DataFrame(prows), pd.DataFrame(erows), dates


def test_pead_is_net_positive_when_earnings_predict_drift():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    periods, summary = pead_backtest(
        prices, panel, horizon=20, adv_floor=0, cost_one_way=0.0, start_index=40,
    )
    assert summary["n"] > 3
    assert summary["mean_net"] > 0          # long-high/short-low earns the drift
    assert summary["sharpe"] > 0
    assert 0.0 <= summary["hit_rate"] <= 1.0


def test_cost_reduces_net_below_gross():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    periods, _ = pead_backtest(prices, panel, horizon=20, adv_floor=0,
                               cost_one_way=0.0023, start_index=40)
    # net = gross - turnover*cost, so net <= gross whenever any turnover occurs.
    assert (periods["net"] <= periods["gross"] + 1e-12).all()
    assert (periods["turnover"] >= 0).all()


def test_rank_ic_confirms_positive_predictive_signal():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    res = pead_rank_ic(prices, panel, horizon=20, adv_floor=0, start_index=40, n_regimes=4)
    assert res["n_days"] > 20
    assert res["ic_mean"] > 0            # YoY rank predicts forward return
    assert res["frac_positive"] > 0.5    # positive on most days
    assert len(res["regimes"]) == 4
    assert all(r["ic_mean"] > 0 for r in res["regimes"])  # persistent across regimes


def test_fresh_days_gate_limits_universe():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    # Earnings became available before the window -> age grows large; a tight
    # fresh_days gate should drop everything and yield no tradeable periods.
    panel = earnings_yoy_panel(earnings, dates)
    _, summary = pead_backtest(prices, panel, horizon=20, adv_floor=0,
                               start_index=40, fresh_days=5)
    assert summary["n"] == 0  # all filings older than 5 days -> nothing eligible


def test_backtest_accepts_precomputed_signal_panel():
    from swing_it.features.fundamentals import blend_rank, earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    # Blend YoY with itself -> identical ranking -> same result as the raw path.
    blended = blend_rank([panel, panel], [0.5, 0.5], value_cols=["yoy", "yoy"])
    _, s_sig = pead_backtest(prices, panel, signal_panel=blended, horizon=20,
                             adv_floor=0, cost_one_way=0.0, start_index=40)
    _, s_raw = pead_backtest(prices, panel, horizon=20, adv_floor=0,
                             cost_one_way=0.0, start_index=40)
    assert s_sig["n"] == s_raw["n"]
    assert abs(s_sig["mean_net"] - s_raw["mean_net"]) < 1e-9  # blend of yoy⊕yoy == yoy


def test_long_only_reports_excess_and_charges_no_borrow():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    periods, summary = pead_backtest(prices, panel, horizon=20, adv_floor=0,
                                     cost_one_way=0.0, start_index=40,
                                     long_only=True, borrow_cost_annual=0.05)
    assert summary["n"] > 3
    assert summary["mean_net"] > 0  # long high-earnings tilt beats the universe
    # long-only has no short book, so borrow must not bite: net == gross at 0 cost.
    assert (abs(periods["net"] - periods["gross"]) < 1e-12).all()


def test_staggered_backtest_runs_and_reports_payoff():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    periods, summary = staggered_backtest(prices, panel, horizon=60, step=20,
                                          top_n=5, adv_floor=0, start_index=40)
    assert summary["n"] > 3
    assert "payoff_ratio" in summary
    assert summary["mean_net"] > 0  # captures the drift as positive excess
    # staggered turnover is 1/n_tranches (60/20 = 3 tranches -> ~0.33)
    assert abs(periods["turnover"].iloc[0] - 1.0 / 3) < 1e-9


def test_recommend_holdings_returns_top_mid_large_names():
    from swing_it.features.fundamentals import earnings_yoy_panel
    from swing_it.strategies.pead import recommend_holdings
    prices, earnings, dates = _synthetic(n_codes=60)
    panel = earnings_yoy_panel(earnings, dates)
    shares = pd.DataFrame([
        {"code": c, "date": dates[0], "shares_outstanding": (int(c) + 1) * 1000}
        for c in prices["code"].unique()
    ])
    book = recommend_holdings(prices, panel, shares, top_n=5, adv_floor=0,
                              cap_rank=(10, 40))
    assert len(book) == 5
    assert list(book.columns) == ["code", "yoy", "cap_rank", "adv"]
    assert book["yoy"].is_monotonic_decreasing  # best signal first
    assert ((book["cap_rank"] > 10) & (book["cap_rank"] <= 40)).all()  # mid-large tier only


def test_recommend_holdings_ignores_shares_after_asof():
    """과거 asof 의 시총 띠는 그날까지의 주식수로 정한다 — 그 뒤 스냅숏이 들어오면 안 된다(감사 M8)."""
    from swing_it.features.fundamentals import earnings_yoy_panel
    from swing_it.strategies.pead import recommend_holdings
    prices, earnings, dates = _synthetic(n_codes=60)
    panel = earnings_yoy_panel(earnings, dates)
    codes = sorted(prices["code"].unique())
    early = pd.DataFrame({"code": codes, "date": dates[0],
                          "shares_outstanding": [(i + 1) * 1000 for i in range(len(codes))]})
    # asof 뒤(dates[300])에 가장 작은 10종목의 주식수가 크게 는다. 쓰면 이 10종목이 시총 1~10위로 올라가 띠가 통째로 밀린다.
    late = pd.DataFrame({"code": codes[:10], "date": dates[300], "shares_outstanding": [10**9] * 10})
    kw = dict(top_n=5, adv_floor=0, cap_rank=(10, 40), asof=dates[200])
    book = recommend_holdings(prices, panel, pd.concat([early, late], ignore_index=True), **kw)
    assert len(book) == 5
    assert book.equals(recommend_holdings(prices, panel, early, **kw))  # asof 뒤 행은 없는 것과 같다
    # 예전 동작(전체 이력의 마지막 값)을 흉내 내면 책이 달라진다 — 이 시험이 차이를 잡을 수 있다는 확인.
    leaked = early.copy()
    leaked.loc[leaked["code"].isin(codes[:10]), "shares_outstanding"] = 10**9
    assert set(book["code"]) != set(recommend_holdings(prices, panel, leaked, **kw)["code"])


def test_recommend_holdings_keeps_a_name_with_one_missing_day():
    """거래대금이 하루 비어도 백테스트 ADV 는 나머지로 평균낸다 — 책에서 빠지고 시총 순위가 밀리면 안 된다."""
    from swing_it.features.fundamentals import earnings_yoy_panel
    from swing_it.strategies.pead import recommend_holdings
    prices, earnings, dates = _synthetic(n_codes=60)
    panel = earnings_yoy_panel(earnings, dates)
    shares = pd.DataFrame({"code": sorted(prices["code"].unique()), "date": dates[0],
                           "shares_outstanding": [(i + 1) * 1000 for i in range(60)]})
    kw = dict(top_n=5, adv_floor=0, cap_rank=(10, 40), asof=dates[200])
    book = recommend_holdings(prices, panel, shares, **kw)
    top = book["code"].iloc[0]
    gap = prices[~((prices["code"] == top) & (prices["date"] == dates[195]))]
    got = recommend_holdings(gap, panel, shares, **kw)
    assert got["code"].tolist() == book["code"].tolist()
    assert got["cap_rank"].tolist() == book["cap_rank"].tolist()


def test_recommend_holdings_drops_names_below_the_adv_floor():
    from swing_it.features.fundamentals import earnings_yoy_panel
    from swing_it.strategies.pead import recommend_holdings
    prices, earnings, dates = _synthetic(n_codes=60)
    panel = earnings_yoy_panel(earnings, dates)
    shares = pd.DataFrame({"code": sorted(prices["code"].unique()), "date": dates[0],
                           "shares_outstanding": [(i + 1) * 1000 for i in range(60)]})
    kw = dict(top_n=5, adv_floor=50000, cap_rank=(10, 40), asof=dates[200])
    top = recommend_holdings(prices, panel, shares, **kw)["code"].iloc[0]
    thin = prices.assign(trade_value=prices["trade_value"].where(prices["code"] != top, 100))
    assert top not in set(recommend_holdings(thin, panel, shares, **kw)["code"])


def test_staggered_cap_tier_restricts_universe():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic(n_codes=60)
    panel = earnings_yoy_panel(earnings, dates)
    # Give each code a distinct, constant market cap (code index scales it).
    cap = pd.DataFrame([
        {"code": c, "date": d, "market_cap": (int(c) + 1) * 1e9}
        for c in prices["code"].unique() for d in dates
    ])
    # Restrict to the 21st-40th largest by cap -> book is drawn only from that tier.
    _, summary = staggered_backtest(prices, panel, horizon=60, step=20, top_n=5,
                                    adv_floor=0, start_index=40,
                                    cap_panel=cap, cap_rank=(20, 40), min_names=5)
    assert summary["n"] > 3  # still trades within the restricted tier


def test_top_n_concentrates_and_reports_payoff_ratio():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    _, summary = pead_backtest(prices, panel, horizon=20, adv_floor=0,
                               cost_one_way=0.0, start_index=40,
                               long_only=True, top_n=5)
    assert summary["n"] > 3
    assert "payoff_ratio" in summary and "avg_win" in summary and "avg_loss" in summary
    # concentrated top-5 still captures the drift as positive expectancy
    assert summary["mean_net"] > 0


def test_borrow_cost_reduces_long_short_net():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic()
    panel = earnings_yoy_panel(earnings, dates)
    _, s0 = pead_backtest(prices, panel, horizon=20, adv_floor=0, cost_one_way=0.0,
                          start_index=40, borrow_cost_annual=0.0)
    _, s1 = pead_backtest(prices, panel, horizon=20, adv_floor=0, cost_one_way=0.0,
                          start_index=40, borrow_cost_annual=0.03)
    assert s1["mean_net"] < s0["mean_net"]  # borrow drag on the short book


def test_liquidity_floor_excludes_illiquid_names():
    from swing_it.features.fundamentals import earnings_yoy_panel
    prices, earnings, dates = _synthetic(n_codes=40)
    # Make half the names illiquid (trade_value below the floor).
    prices.loc[prices["code"] >= "000020", "trade_value"] = 10.0
    panel = earnings_yoy_panel(earnings, dates)
    _, summary = pead_backtest(prices, panel, horizon=20, adv_floor=1000,
                               start_index=40, min_names=5)
    assert summary["n"] > 0  # still trades the liquid half
