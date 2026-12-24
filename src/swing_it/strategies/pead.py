"""Post-earnings-announcement drift (PEAD) — the project's one validated alpha.

Rank stocks cross-sectionally by year-over-year net-income growth (lookahead-safe
via :func:`swing_it.features.fundamentals.earnings_yoy_panel`) and hold a
rank-weighted, dollar-neutral long/short book, rebalanced every ``horizon`` days.

Validated behaviour (DART earnings, ~812 liquid KR names, 2018–2026): net Sharpe
~0.8–1.0 after realistic cost at 30–60-day horizons, full-sample t≈2.2, positive
in every regime bucket, robust across horizons. Two properties are essential and
baked in here:

1. **Point-in-time liquidity floor** (``adv_floor``): trade only names whose
   *trailing* average daily value clears a floor at the rebalance date. Without
   it the small-cap tail injects noise and the signal goes net-negative; with it
   it is strongly net-positive.
2. **Actual-turnover cost**: the earnings signal only changes ~quarterly, so the
   book barely turns over. Costs are charged on *measured* turnover
   (``sum|w_t - w_{t-1}|``), not a full round-trip every rebalance — charging the
   latter (a ~6× over-charge on a slow signal) is what made earlier tests look
   unprofitable.

Pure DataFrame in → DataFrame out (no DB), so the backtest is unit-testable.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd

from ..engine.metrics import summarize_periods
from ..engine.panels import panel_pivot, price_arrays, resolve_signal
from ..engine.sim_crosssectional import rank_ic, rank_tilt_backtest, staggered_tranche_backtest

# Backward-compat re-exports (the metric/panel logic now lives in the engine).
# `research/experiments/pead_refinement.py` and the engine parity tests still import these
# private names; keep them as thin aliases so nothing re-derives the accounting.
_panel = panel_pivot
_resolve_signal = resolve_signal
_summarize = summarize_periods

#: ``sw-pead --staggered`` 출력 표시. 그 경로의 엔진은 비용을 떼지 않는다(net == gross) — 감사 부록 A4.
STAGGERED_COST_LABEL = "비용 미차감(무비용)"


def _lag_columns(a: np.ndarray, lag: int) -> np.ndarray:
    """Shift a ``code × date`` panel ``lag`` date columns later (column t holds t−lag; the first ``lag`` are NaN)."""
    out = np.full(a.shape, np.nan)
    n = a.shape[1]
    if lag < n:
        out[:, lag:] = a[:, :n - lag]
    return out


def _accepts_kw(fn: Callable[..., Any], name: str) -> bool:
    """``fn`` 이 키워드 인자 ``name`` 을 받는지(이름으로 있거나 ``**kwargs`` 가 있으면 참)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def core_supports_delisting_exit() -> bool:
    """설치된 krx-quant-core 의 ``rank_tilt_backtest``·``rank_ic`` 가 ``delisting_exit`` 를 받는지.

    0.10.0 부터 있다. 핀이 그보다 낮으면 거짓이고, 그때 ``pead_backtest``·``pead_rank_ic`` 의
    ``delisting_exit=True`` 는 :class:`TypeError` 다(PEAD 재검증 A2 는 VOID 로 남는다).

    Returns:
        두 함수가 모두 ``delisting_exit`` 를 받으면 ``True``.
    """
    return all(_accepts_kw(fn, "delisting_exit") for fn in (rank_tilt_backtest, rank_ic))


def _delisting_kw(delisting_exit: bool) -> dict[str, Any]:
    """core 에 넘길 ``delisting_exit`` 키워드. 켤 때만 넘긴다.

    끈 경우(기본)는 인자를 아예 넘기지 않는다 — 기본 호출이 예전과 바이트 같은 호출이고, ``delisting_exit`` 가 없는
    core(0.7.0 핀)에서도 돈다.

    Raises:
        TypeError: 켰는데 설치된 core 가 그 인자를 받지 않는다.
    """
    if not delisting_exit:
        return {}
    if not core_supports_delisting_exit():
        raise TypeError("delisting_exit=True 는 krx-quant-core>=0.10.0 의 rank_tilt_backtest·rank_ic 가 필요하다 "
                        "(설치된 core 에 그 인자가 없다)")
    return {"delisting_exit": True}


def pead_backtest(
    prices: pd.DataFrame,
    earnings_panel: pd.DataFrame,
    *,
    signal_panel: pd.DataFrame | None = None,
    horizon: int = 40,
    adv_floor: float = 5000.0,
    adv_window: int = 20,
    # 기본값은 발표 수치에 묶여 있어 그대로 둔다. 일자별 거래세를 반영한 왕복 비용은
    # krx_quant_core.costs.round_trip_cost(on, market) 참고.
    cost_one_way: float = 0.0023,
    min_names: int = 30,
    start_index: int = 130,
    fresh_days: int = 0,
    long_only: bool = False,
    borrow_cost_annual: float = 0.0,
    top_n: int = 0,
    delisting_exit: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Backtest the rank-weighted dollar-neutral PEAD book, net of measured cost.

    Args:
        prices: Long rows with ``code``, ``date``, ``close``, ``trade_value``
            (``trade_value`` in the same units as ``adv_floor`` — 백만원 in this
            project). Close may be signed (Kiwoom); it is abs'd.
        earnings_panel: Output of
            :func:`swing_it.features.fundamentals.earnings_yoy_panel` — long rows
            with ``code``, ``date``, ``yoy``.
        signal_panel: Optional precomputed long ``code``/``date``/``signal`` panel
            (e.g. a PEAD+value blend) used instead of ``earnings_panel``'s ``yoy``.
            Freshness (``fresh_days``) has no age data on this path.
        horizon: Rebalance/holding period in trading days (30–60 is the validated
            sweet spot; drift is a multi-week effect).
        adv_floor: Minimum trailing ``adv_window``-day average ``trade_value`` a
            name must clear at the rebalance date (point-in-time liquidity, no
            look-ahead). ``0`` disables the floor.
        adv_window: Trailing window (days) for the ADV liquidity measure.
        cost_one_way: One-way transaction cost as a fraction (0.0023 = 0.23%).
        min_names: Skip a rebalance with fewer than this many eligible names.
        start_index: First date index to trade from (warm-up for ADV/earnings).
        fresh_days: If > 0, only trade names whose latest filing is at most this
            many calendar days old at the rebalance date — isolates the true
            post-announcement drift window instead of the standing-value tilt.
            ``0`` uses the standing YoY all quarter.
        long_only: If True, hold a fully-invested long-only rank tilt and report
            ``gross`` as EXCESS over the eligible universe mean — the form that is
            implementable when shorting is barred (KR short-sale bans, hard-to-
            borrow names). Validation: long-only excess is weak (Sharpe ~0.2);
            the alpha needs the short leg, so a shortable universe is preferred.
        borrow_cost_annual: Annual stock-borrow cost charged on the short book
            (dollar-neutral has ~0.5 short gross) — set e.g. 0.02 for KR large
            caps to make the L/S net honest. Ignored when ``long_only``.
        top_n: If > 0 (with ``long_only``), hold only the ``top_n`` highest-signal
            names equal-weighted — a concentrated book of fewer, bigger bets. At
            the position level this is a low win-rate (~45%), high payoff-ratio
            (~1.5–1.8) convex strategy: most bets lose small, a few earnings-drift
            winners run far (fat right tail). ``0`` uses the full rank-tilt book.
        delisting_exit: 보유 중 상장폐지된 종목을 어떻게 셀지(PEAD 재검증 A2,
            ``research/logs/survivorship_bias/REVERIFY_PREREG.md`` §3). 기본 ``False`` 는 발표 수치 경로다 —
            core 에 인자를 넘기지 않으므로 예전 호출과 같고, 청산일 종가가 없는 종목은 리밸런스일 뒤 정보로
            북·벤치에서 빠진다(생존 편향). ``True`` 면 적격은 ``isfinite(sig[t]) ∧ isfinite(C[t+1]) ∧
            adv[t] ≥ adv_floor`` 이고, 청산일 종가가 없으면 t+1 뒤 마지막 관측 종가로 청산한다.
            krx-quant-core 0.10.0 이상이 필요하다(:func:`core_supports_delisting_exit`).

    Returns:
        ``(periods, summary)``. ``periods`` has one row per rebalance with
        ``date``, ``gross``, ``turnover``, ``net``. ``summary`` holds ``n``,
        ``sharpe`` (annualized, net), ``t_stat`` (full-sample net), ``mean_net``,
        ``hit_rate``, ``cum_net`` and ``avg_turnover``.

    Raises:
        TypeError: ``delisting_exit=True`` 인데 설치된 krx-quant-core 가 그 인자를 받지 않는다.
    """
    dex = _delisting_kw(delisting_exit)
    pa = price_arrays(prices)
    C, V, codes, dates = pa.C, pa.V, pa.codes, pa.dates
    yoy, age = resolve_signal(earnings_panel, signal_panel, codes, dates)
    return cast("tuple[pd.DataFrame, dict]", rank_tilt_backtest(
        C, V, yoy, dates, horizon=horizon, adv_floor=adv_floor, adv_window=adv_window,
        cost_one_way=cost_one_way, min_names=min_names, start_index=start_index,
        fresh_days=fresh_days, long_only=long_only, borrow_cost_annual=borrow_cost_annual,
        top_n=top_n, age=age, **dex))


def staggered_backtest(
    prices: pd.DataFrame,
    earnings_panel: pd.DataFrame,
    *,
    signal_panel: pd.DataFrame | None = None,
    horizon: int = 60,
    step: int = 20,
    top_n: int = 40,
    adv_floor: float = 20000.0,
    adv_window: int = 20,
    start_index: int = 130,
    min_names: int = 20,
    cap_panel: pd.DataFrame | None = None,
    cap_rank: tuple[int, int] | None = None,
    delisting_exit: bool = False,
    entry_lag: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Long-only excess with **staggered entry** — the recommended real-money form.

    Set ``cap_panel`` (long code/date/market_cap) + ``cap_rank=(20, 60)`` to trade
    only the market-cap tier where the PEAD alpha actually lives (large-but-not-mega,
    ~21st–60th by cap). PEAD is structurally absent in the top-20 mega-caps
    (efficient/over-covered), so this is the honest recommended universe and the
    correct benchmark is the same tier equal-weight (not cap-weighted KOSPI).

    Instead of putting all capital in on one rebalance date (timing luck), enter
    ``horizon // step`` equal tranches offset by ``step`` days, each an equal-weight
    top-``top_n`` book held ``horizon`` days. Each ``step``-day period the portfolio
    return is the average of the active tranches' excess-over-universe returns.
    Empirically this roughly doubles the IR (~0.5 → ~1.0) versus a single
    non-overlapping schedule while preserving the asymmetric payoff (>1.25).

    Args:
        prices: Long ``code``/``date``/``close``/``trade_value`` (as in
            :func:`pead_backtest`).
        earnings_panel: Output of ``earnings_yoy_panel`` (``code``/``date``/``yoy``).
        signal_panel: Optional precomputed long ``code``/``date``/``signal`` panel
            used instead of the YoY signal.
        horizon: Holding period of each tranche in trading days.
        step: Days between tranche entries; ``horizon // step`` tranches are live.
        top_n: Equal-weight names per tranche (highest signal).
        adv_floor: Trailing-ADV liquidity floor (백만원). ``0`` disables it.
        adv_window: Trailing window (days) for the ADV measure.
        start_index: First date index to trade from (warm-up).
        min_names: Skip a tranche entry with fewer than this many eligible names.
        cap_panel: Optional long ``code``/``date``/``market_cap`` frame (see
            :func:`market_cap_panel`) enabling the ``cap_rank`` tier filter.
        cap_rank: ``(lo, hi)`` market-cap rank window, e.g. ``(20, 60)``; used only
            with ``cap_panel``.
        delisting_exit: Engine's delisting-exit path; ``False`` keeps the pinned
            published-figure behaviour (GUARDRAILS §8).
        entry_lag: Trading days between the information a tranche is chosen on and
            its entry close. ``0`` (default) is the published-figure path: the
            engine picks the book from the day-t signal and enters at the day-t
            close, so a filing that became available on day t (even after the
            close) is bought at that same close. ``1`` shifts the signal, the
            trade-value panel (hence the ADV floor) and ``cap_panel`` one trading
            day later, so the book entered at the day-t close is chosen on
            information through day t−1 (the ADV window then also excludes the
            decision day, as the engine does). Prices are not shifted. PEAD
            re-verification A1 (``research/logs/survivorship_bias/REVERIFY_PREREG.md``).

    Returns:
        ``(periods, summary)`` with the same schema as :func:`pead_backtest`
        (``summary`` includes ``payoff_ratio``); ``turnover``/``best``/``worst``
        are on the ``step``-period excess series. **No transaction cost is
        deducted on this path** (``net == gross``); ``turnover`` is the constant
        ``1/n_tranches`` the engine reports, not a measured value.

    Raises:
        ValueError: ``entry_lag`` is negative.
    """
    if entry_lag < 0:
        raise ValueError(f"entry_lag must be >= 0, got {entry_lag}")
    pa = price_arrays(prices)
    C, V, codes, dates = pa.C, pa.V, pa.codes, pa.dates
    sig_m, _ = resolve_signal(earnings_panel, signal_panel, codes, dates)
    capm = (
        cap_panel.pivot_table(index="code", columns="date", values="market_cap", aggfunc="first")
        .reindex(index=codes, columns=dates).to_numpy(float)
        if cap_panel is not None else None
    )
    if entry_lag:
        sig_m = _lag_columns(sig_m, entry_lag)
        V = _lag_columns(V, entry_lag)
        if capm is not None:
            capm = _lag_columns(capm, entry_lag)
    return cast("tuple[pd.DataFrame, dict]", staggered_tranche_backtest(
        C, V, sig_m, dates, horizon=horizon, step=step, top_n=top_n, adv_floor=adv_floor,
        adv_window=adv_window, start_index=start_index, min_names=min_names,
        cap_array=capm, cap_rank=cap_rank, delisting_exit=delisting_exit))


def pead_rank_ic(
    prices: pd.DataFrame,
    earnings_panel: pd.DataFrame,
    *,
    signal_panel: pd.DataFrame | None = None,
    horizon: int = 40,
    adv_floor: float = 5000.0,
    adv_window: int = 20,
    start_index: int = 130,
    fresh_days: int = 0,
    n_regimes: int = 4,
    delisting_exit: bool = False,
) -> dict:
    """High-power confirmation: daily cross-sectional rank-IC of YoY vs forward return.

    Complements :func:`pead_backtest` (the tradeable, lower-power non-overlapping
    Sharpe/t) with the classic factor test: every trading day, Spearman-correlate
    the signal against the ``horizon``-day forward return across the eligible
    universe, then take the mean IC with a Newey-West t (lag = ``horizon``) that
    corrects for the overlap. Also splits the IC series into ``n_regimes`` equal
    time buckets to check the sign is persistent, not a single-regime artifact.

    Args:
        prices, earnings_panel, horizon, adv_floor, adv_window, start_index,
        fresh_days: As in :func:`pead_backtest`.
        signal_panel: Optional precomputed long ``code``/``date``/``signal`` panel
            used instead of the YoY signal (as in :func:`pead_backtest`).
        n_regimes: Number of equal chronological buckets for the persistence check.
        delisting_exit: :func:`pead_backtest` 의 같은 이름 인자와 같다(PEAD 재검증 A2,
            ``REVERIFY_PREREG.md`` §3). 기본 ``False`` 는 core 에 인자를 넘기지 않는 발표 수치 경로로, 선행수익
            기간 안에 폐지된 종목을 그날 IC 에서 뺀다. ``True`` 면 t+1 진입가가 있는 종목을 마지막 관측 종가로
            청산한 수익으로 남긴다. krx-quant-core 0.10.0 이상이 필요하다.

    Returns:
        ``{"ic_mean", "ic_nw_t", "n_days", "frac_positive", "regimes"}`` where
        ``regimes`` is a list of ``{"start", "end", "ic_mean", "nw_t"}`` dicts.

    Raises:
        TypeError: ``delisting_exit=True`` 인데 설치된 krx-quant-core 가 그 인자를 받지 않는다.
    """
    dex = _delisting_kw(delisting_exit)
    pa = price_arrays(prices)
    C, V, codes, dates = pa.C, pa.V, pa.codes, pa.dates
    yoy, age = resolve_signal(earnings_panel, signal_panel, codes, dates)
    return cast("dict", rank_ic(
        C, V, yoy, dates, horizon=horizon, adv_floor=adv_floor, adv_window=adv_window,
        start_index=start_index, fresh_days=fresh_days, n_regimes=n_regimes, age=age, **dex))


def market_cap_panel(prices: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Long ``code``/``date``/``market_cap`` = |close| × shares-outstanding (as-of).

    Shares are sparse snapshots; a backward as-of join carries the latest known
    count forward (shares change slowly, so this is a fair market-cap proxy).

    Args:
        prices: Long ``code``/``date``/``close`` (close may be signed; it is abs'd).
            For a correct cap this should be the *raw* (unadjusted) close — see
            :func:`main` (정정 G21-1).
        shares: Long ``code``/``date``/shares frame; the shares count is taken from
            its **last** column, whatever its name.

    Returns:
        Long ``code``/``date``/``market_cap`` frame (``date`` as ``YYYY-MM-DD``
        strings). Non-positive close or shares give ``NaN`` market cap.
    """
    p = prices[["code", "date", "close"]].copy()
    p["date"] = pd.to_datetime(p["date"])
    p["close"] = p["close"].abs()
    s = shares.rename(columns={shares.columns[-1]: "shares"})[["code", "date", "shares"]].copy()
    s["date"] = pd.to_datetime(s["date"])
    p = p.sort_values("date")
    s = s.sort_values("date")
    mc = pd.merge_asof(p, s, on="date", by="code", direction="backward")
    # 종가·주식수 0 이하는 결측이다(0 은 "미보고") — 0 시총은 E/P 분모에서 inf 가 된다.
    mc["market_cap"] = (mc["close"] * mc["shares"]).where((mc["close"] > 0) & (mc["shares"] > 0))
    mc["date"] = mc["date"].dt.strftime("%Y-%m-%d")
    return mc[["code", "date", "market_cap"]]


def recommend_holdings(
    prices: pd.DataFrame,
    earnings_panel: pd.DataFrame,
    shares: pd.DataFrame,
    *,
    top_n: int = 10,
    adv_floor: float = 20000.0,
    adv_window: int = 20,
    cap_rank: tuple[int, int] = (20, 100),
    asof: str | None = None,
) -> pd.DataFrame:
    """Current recommended book: top-``top_n`` mid-large names by latest YoY.

    Turns the backtest into an operable tool — computes, as of ``asof`` (default:
    the latest price date), the eligible mid-large tier (``cap_rank`` by market
    cap among names clearing ``adv_floor`` trailing ADV) and returns the ``top_n``
    with the highest lookahead-safe earnings-YoY signal.

    Args:
        prices: Long ``code``/``date``/``close``/``trade_value``.
        earnings_panel: Output of ``earnings_yoy_panel`` (``code``/``date``/``yoy``).
        shares: ``code``/``date``/shares-outstanding (for the cap tier; the count is the
            last column). Only snapshots dated on or before ``asof`` are used — the
            same backward as-of join as :func:`market_cap_panel`.
        top_n, adv_floor, adv_window, cap_rank: As in the backtest.
        asof: Date (``YYYY-MM-DD``) to build the book for; default = latest.

    Returns:
        DataFrame (``code``, ``yoy``, ``cap_rank``, ``adv``) of the recommended
        equal-weight book, best signal first.

    Raises:
        ValueError: ``asof`` is given but is not a price date in ``prices``.
    """
    pa = price_arrays(prices)
    C, V, codes, dates = pa.C, pa.V, pa.codes, pa.dates
    t = dates.index(asof) if asof else len(dates) - 1
    # 백테스트(core _trailing_adv)처럼 결측 하루는 빼고 평균낸다 — 하루 빠졌다고 종목이 책과 시총 순위에서 사라지면 안 된다.
    adv = pd.DataFrame(V[:, max(0, t - adv_window):t]).mean(axis=1).to_numpy()
    price_t = C[:, t]
    # 주식수는 asof 그날까지의 스냅숏만 쓴다(market_cap_panel 의 backward as-of). 예전엔 전체 이력의 마지막 값을 써서
    # 과거 asof 에 미래 주식수가 들어갔다(감사 M8).
    day = pd.Timestamp(dates[t]).strftime("%Y-%m-%d")
    cap_t = market_cap_panel(pd.DataFrame({"code": codes, "date": day, "close": price_t}), shares)
    cap = cap_t.set_index("code")["market_cap"].reindex(codes)
    yoy = (
        earnings_panel.pivot_table(index="code", columns="date", values="yoy", aggfunc="first")
        .reindex(index=codes, columns=dates).to_numpy(float)[:, t]
    )
    df = pd.DataFrame({"code": codes, "yoy": yoy, "cap": cap.to_numpy(), "adv": adv}).dropna()
    df = df[df["adv"] >= adv_floor]
    df["cap_rank"] = df["cap"].rank(ascending=False)
    df = df[(df["cap_rank"] > cap_rank[0]) & (df["cap_rank"] <= cap_rank[1])]
    df = df.sort_values("yoy", ascending=False).head(top_n)
    return df[["code", "yoy", "cap_rank", "adv"]].reset_index(drop=True)


def main() -> int:
    """CLI (``sw-pead``): run the validated tradeable PEAD⊕value backtest.

    Loads prices + shares from the DB and DART earnings from a CSV (columns:
    code, period, avail_date, netinc, prior, yoy), builds the combined signal and
    reports the concentrated long-only large-cap book — the asymmetric, monetizable
    form (low win-rate, high payoff-ratio).

    Prices are read through ``read_prices`` capped at ``--end`` (default: the last
    regular-session-only day before the aftermarket contamination); the value blend
    takes its raw close from ``supply_demand`` (정정 G21-1). Results are printed to
    stdout — that is the command's output.

    Two convention switches default to the published-figure path and exist for the
    pre-registered re-verification (``research/logs/survivorship_bias/REVERIFY_PREREG.md``):
    ``--entry-lag 1`` (staggered only, A1) and ``--earnings-asof`` (A3: first usable
    day from :func:`swing_it.features.earnings_asof.asof_known_dates`, which also
    reads the periodic-filing dates from the DB).

    Returns:
        Process exit code ``0``.

    Raises:
        SystemExit: Invalid command-line arguments (from :mod:`argparse`), or the
            DB has no prices for the CSV's codes.
        swing_it.pipeline.checks.CheckError: ``--end`` falls in the aftermarket
            contaminated range (raised by ``read_prices``).
    """
    import argparse
    import pandas as _pd
    from ..storage import (
        connect, read_periodic_filings, read_prices, read_shares_outstanding, read_supply_demand, db_default,
    )
    from ..features.earnings_asof import asof_known_dates
    from ..features.fundamentals import combined_signal, earnings_yoy_panel
    from ..price_adjust import AFTERMARKET_FROM

    # 정규장 값만 있는 마지막 날. 이 뒤의 종가·거래대금에는 애프터마켓 체결이 섞였다(read_prices 가 거부한다).
    last_clean_day = (_pd.Timestamp(AFTERMARKET_FROM) - _pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    ap = argparse.ArgumentParser(description="PEAD⊕가치 저회전 알파 백테스트 (실적 드리프트 + 가치)")
    ap.add_argument("--db", default=db_default())
    ap.add_argument("--end", default=last_clean_day,
                    help=f"가격 상한(포함, 기본 {last_clean_day}). {AFTERMARKET_FROM} 이후는 애프터마켓 오염 구간이라 거부된다")
    ap.add_argument("--earnings-csv", required=True, help="DART 실적 CSV: code,period,avail_date,netinc,prior,yoy")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--adv-floor", type=float, default=20000, help="유동성 하한(백만원, 200억=공매도가능 대형주)")
    ap.add_argument("--value-weight", type=float, default=0.25)
    ap.add_argument("--top-n", type=int, default=5, help="집중 보유 종목수 (0=분산 랭크틸트)")
    ap.add_argument("--market-neutral", action="store_true", help="롱숏(기본은 롱온리)")
    ap.add_argument("--staggered", action="store_true",
                    help="스태거드 진입(권장 실전형태): 3트랜치 엇갈림으로 IR 개선")
    ap.add_argument("--step", type=int, default=20, help="스태거드 트랜치 간격(일)")
    ap.add_argument("--no-value", action="store_true",
                    help="가치(E/P) 결합 없이 순수 PEAD만 — 주식수/시총 데이터 불요, 롱온리 실전 권장")
    ap.add_argument("--entry-lag", type=int, default=0,
                    help="스태거드 진입 지연(거래일). 0=발표 수치 규약(신호일 종가 진입), "
                         "1=전일까지 정보로 고르고 당일 종가 진입(PEAD 재검증 A1)")
    ap.add_argument("--earnings-asof", action="store_true",
                    help="실적을 쓸 수 있는 첫날을 max(avail_date, 정기보고서 첫 접수일)의 다음 거래일로 "
                         "(features/earnings_asof, PEAD 재검증 A3). 기본은 CSV avail_date 그대로(발표 수치 규약)")
    args = ap.parse_args()
    if args.entry_lag < 0:
        ap.error("--entry-lag 은 0 이상이어야 한다")
    if args.entry_lag and not (args.staggered and not args.market_neutral):
        ap.error("--entry-lag 은 스태거드 롱온리 경로(--staggered, --market-neutral 없이)에만 있다 — "
                 "다른 경로는 이미 다음 날 종가에 진입한다")

    ea = _pd.read_csv(args.earnings_csv, dtype={"code": str, "avail_date": str, "period": str})
    con = connect(args.db)
    codes = sorted(ea["code"].unique())
    # 분할조정 필수: 미조정 daily_bars로는 분할이 가짜 −68% 손실로 잡혀 검증된 알파가
    # 재현되지 않는다(Sharpe 0.42). daily_bars_adjusted는 weekly_price_adjust DAG가
    # 재생성한다 — 비어 있으면 그 DAG가 아직 안 돈 것.
    # 정문(read_prices)으로 전체를 읽고 CSV 종목으로 좁힌다. 좁히는 걸 SQL 에서 하면
    # 로딩 시점 생존편향 검사가 통째로 우회된다 — 검사는 DB 가 폐지 종목을 갖고 있는지를
    # 보는 것이라 WHERE 뒤에서는 의미가 없다.
    # ⚠️ 최종 유니버스는 이 CSV 가 정한다. CSV 가 생존자만 담고 있으면 여전히 생존편향이
    # 들어간다 — 그건 이 함수가 막을 수 없고, CSV 를 만든 쪽의 책임이다.
    # end= 로 애프터마켓 오염 구간(2026-09-14~)을 잘라낸다 — 고가·저가·종가·거래대금이 정규장 값이 아니다.
    prices = read_prices(con, cols=("code", "date", "close", "trade_value"), end=args.end)
    prices = prices[prices["code"].isin(codes)]
    if prices.empty:
        # DSN 에는 비밀번호가 있을 수 있어 접속 문자열은 찍지 않는다.
        con.close()
        raise SystemExit("CSV 종목의 가격이 DB 에 없다. 로컬 SQLite 는 비어 있다 — KR_QUANT_DB(또는 --db)로 "
                         "quant-airflow 가 채운 TimescaleDB 를 지정한다. .env 는 자동으로 읽지 않는다: "
                         "set -a; . ./.env; set +a")
    # 주식수는 storage 정문으로 읽는다 — 예전 `= ANY(%s)` 직접 SELECT 는 Postgres 전용이라 sqlite 에서 죽었다(감사 L4).
    shares = None if args.no_value else read_shares_outstanding(con, codes)
    # 시총 = 원 종가 × 그 시점 주식수(정정 G21-1). 수정주가 종가(daily_bars_adjusted)에 그 시점 주식수를 곱하면
    # 분할 이전 시총이 분할 비율만큼 작아져 E/P 순위가 틀어진다. daily_bars 도 원 종가가 아니다(키움 수정주가 —
    # price_adjust 모듈 docstring). 원 종가는 supply_demand.close(확정치, 네이버 폐지 백필 포함)를 정문으로 읽는다.
    raw_close = None
    if not args.no_value:
        raw_close = read_supply_demand(con, cols=("code", "date", "close"), end=args.end)
        raw_close = raw_close[raw_close["code"].isin(codes)].copy()
        raw_close["date"] = raw_close["date"].astype(str)
    # 정기보고서 첫 접수일(--earnings-asof). 연결을 닫기 전에 읽는다.
    periodic = read_periodic_filings(con, args.end) if args.earnings_asof else None
    con.close()
    prices["date"] = prices["date"].astype(str)
    dates = sorted(prices["date"].unique())
    # 기본은 CSV avail_date 단일 축(발표 수치 규약). --earnings-asof 면 쓸 수 있는 첫날을 as-of 규칙으로 다시 잡는다.
    avail_col: str = "avail_date"
    tie_col: str | None = None
    if periodic is not None:
        ea, _ = asof_known_dates(ea, periodic, dates)
        avail_col, tie_col = "known_date", "period"
    yoy = earnings_yoy_panel(ea.dropna(subset=["yoy"]), dates, avail_col=avail_col, tie_col=tie_col)
    # Pure PEAD (--no-value) needs only earnings + prices; the value blend adds a
    # market-cap (shares) dependency for marginal benefit on the long-only form.
    # 위에서 만든 YoY 패널을 넘긴다 — combined_signal 이 같은 입력으로 같은 패널을 한 번 더 만들던 자리다.
    sig = None if args.no_value else combined_signal(
        ea, market_cap_panel(raw_close, shares), dates, value_weight=args.value_weight,
        avail_col=avail_col, tie_col=tie_col, yoy=yoy)
    cost_note: str | None = None
    if args.staggered and not args.market_neutral:
        _, s = staggered_backtest(
            prices, yoy, signal_panel=sig, horizon=args.horizon, step=args.step,
            top_n=args.top_n or 40, adv_floor=args.adv_floor, entry_lag=args.entry_lag)
        form = f"스태거드 롱온리 top{args.top_n or 40} (step={args.step}) · {STAGGERED_COST_LABEL}"
        cost_note = (f"  ※ {STAGGERED_COST_LABEL}: 스태거드 경로는 거래비용을 떼지 않은 수익이다(net = gross). "
                     "회전율은 실측이 아니라 엔진이 보고하는 상수 1/트랜치 수다.")
    else:
        _, s = pead_backtest(
            prices, yoy, signal_panel=sig, horizon=args.horizon, adv_floor=args.adv_floor,
            cost_one_way=0.0018, long_only=not args.market_neutral, top_n=args.top_n,
            borrow_cost_annual=0.02 if args.market_neutral else 0.0)
        form = "롱숏(중립)" if args.market_neutral else (f"롱온리 집중 top{args.top_n}" if args.top_n else "롱온리 분산")
    strat = "순수 PEAD" if args.no_value else "PEAD⊕가치"
    print(f"{strat} | {form} | H={args.horizon} | 유동성>={args.adv_floor:.0f}백만 | ~{args.end} | 리밸런스 {s['n']}회")
    print(f"  누적수익 {s['cum_net']*100:+.0f}%  연Sharpe/IR {s['sharpe']:+.2f}  t {s['t_stat']:+.2f}")
    print(f"  기대값/기간 {s['mean_net']*100:+.2f}%  승률 {s['hit_rate']*100:.0f}%  "
          f"손익비 {s['payoff_ratio']:.2f} (평균이익 {s['avg_win']*100:+.1f}% / 평균손실 {s['avg_loss']*100:+.1f}%)")
    print(f"  최고기간 {s['best']*100:+.0f}%  최악기간 {s['worst']*100:+.0f}%  회전율 {s['avg_turnover']:.2f}")
    if cost_note:
        print(cost_note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
