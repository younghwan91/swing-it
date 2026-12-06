"""성능 변경(이슈 #27, M11~M15)이 결과를 바꾸지 않는다는 것을 고정한다.

레포 규칙: ``perf(...)`` 변경은 결과가 비트/바이트 동일해야 한다. 그래서 바꾼 함수마다 **옛 구현을 그대로**
(2a41543 의 본문을 복사, 이름만 ``_old_*``) 이 파일에 두고, 같은 합성 입력에서 새 구현과 정확 일치
(``check_exact=True`` / 튜플·덤프 동일)를 확인한다. 합성 입력은 경계를 일부러 담는다 — 정정공시·늦은 수집·
같은 날 두 분기(동률)·단일 행 종목·NaN·중복 날짜·중복 인덱스·빈 입력.

옛 구현은 고치지 않는다. 새 구현이 옛 구현과 갈라지면 이 파일이 아니라 새 구현을 고친다.

둘째 차례(M11 의 ``merge_asof(by=...)`` 벡터화, L15)는 파일 끝 절에 있다. 그 옛 구현은 df2beef 본문이다.
M11 벡터화는 위의 ``_old_asof_yoy``·``_old_earnings_yoy_panel``(종목별 루프)과 맞댄다.
``scripts/bench_hot_paths.py`` 가 이 파일의 ``_old_*`` 를 가져다 큰 합성 입력에서 시간·피크 메모리를 잰다.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from swing_it import storage
from swing_it.engine.panels import yoy_panels
from swing_it.features import fundamentals
from swing_it.features.fundamentals import (
    _asof_yoy,
    blend_rank,
    combined_signal,
    earnings_yield_panel,
    earnings_yoy_panel,
)
from swing_it.features.volatility import VOL_WINDOW, realized_vol_panel
from swing_it.news.judge import append_jsonl
from swing_it.news.pairs import CALENDAR_CODE, prices_by_day
from swing_it.price_adjust import adjust_prices, read_inputs_by_year, read_shares, rebuild_adjusted_table
from swing_it.storage import ADJUSTED_BAR_COLUMNS, DAILY_BAR_COLUMNS, _is_pg, _upsert, upsert_daily_bars_adjusted
from swing_it.strategies.hedge import universe_market_return


# ===========================================================================
# 옛 구현 — 2a41543 그대로(이름만 _old_*)
# ===========================================================================

# --- M11: src/swing_it/features/fundamentals.py ---------------------------

def _old_asof_yoy(ea: pd.DataFrame, dates: pd.Series, value_col: str) -> pd.DataFrame:
    """code 별 backward as-of 조인 — (code, date, yoy, age_days) 롱 프레임.

    Args:
        ea: ``code``·``_avail``(datetime)·``value_col`` 열을 가진, ``_avail`` 순으로 정렬된 실적 행.
        dates: 패널 날짜(datetime, 정렬).
        value_col: as-of 로 붙일 값 열.

    Returns:
        ``code``·``date``·``yoy``·``age_days`` 롱 프레임. ``ea`` 가 비면 열만 있는 빈 프레임.
    """
    frames: list[pd.DataFrame] = []
    right_template = pd.DataFrame({"date": dates})
    for code, g in ea.groupby("code", sort=False):
        merged = pd.merge_asof(
            right_template, g.rename(columns={value_col: "yoy"})[["_avail", "yoy"]],
            left_on="date", right_on="_avail", direction="backward",
        )
        merged["code"] = code
        merged["age_days"] = (merged["date"] - merged["_avail"]).dt.days
        frames.append(merged[["code", "date", "yoy", "age_days"]])
    if not frames:
        return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
    return pd.concat(frames, ignore_index=True)


def _old_earnings_yoy_panel(
    earnings: pd.DataFrame,
    trading_dates: list[str],
    *,
    avail_col: str = "avail_date",
    value_col: str = "yoy",
    knowledge_col: str | None = None,
    key_cols: tuple[str, ...] = ("code", "period"),
    tie_col: str | None = None,
) -> pd.DataFrame:
    """Build a lookahead-safe (code × date) panel of the latest available YoY.

    For each ``code`` and each trading date, selects the most recent earnings
    row whose ``avail_col`` is on or before that date (a backward as-of join),
    so a figure is never used before it was public.

    Args:
        earnings: One row per (code, filing) with columns ``code``, ``avail_col``
            (date the filing became public), and ``value_col`` (the signal, e.g.
            net-income YoY growth). ``avail_col`` may be ``YYYYMMDD`` or
            ``YYYY-MM-DD`` — both are normalized to datetime.
        trading_dates: Sorted trading dates (``YYYY-MM-DD``) to build the panel
            over — typically ``sorted(daily_bars["date"].unique())``.
        avail_col: Availability-date column name.
        value_col: Signal column name to forward-fill from each filing.
        knowledge_col: 정정공시 버전 컬럼(보통 ``knowledge_date``). 주면 **이중
            시간축(bitemporal)** 으로 판단한다 — 어느 분기가 공시됐나(``avail_col``)와
            그 분기의 어느 버전을 그때 알고 있었나(``knowledge_col``)는 서로 독립인
            축이라, 하나의 스칼라 as-of 로는 표현되지 않는다.

            생략하면 기존 동작 그대로다(입력에 버전이 하나뿐이라고 가정). 발표 수치와
            ``tests/test_parity_pead.py`` 가 그 경로에 고정돼 있다.
        key_cols: 버전을 묶는 키. ``knowledge_col`` 을 줄 때만 쓰인다.
        tie_col: 같은 종목의 두 행이 같은 날 알려졌을 때 이 열이 큰 행을 쓴다(보통 ``period``). 생략하면 기존 동작 —
            동률의 승자가 불안정 정렬에 달려 입력 길이·순서에 따라 바뀐다(ML 예측 정정 ML-2). 패리티에 묶인 PEAD 경로를
            바꾸지 않으려고 기본값을 그대로 뒀다.

    Returns:
        Long DataFrame with columns ``code``, ``date`` (from ``trading_dates``),
        ``yoy`` (latest available value, ``NaN`` before a code's first filing),
        and ``age_days`` (calendar days since that filing became available — the
        PEAD "freshness", used to isolate the post-announcement drift window).

    Note:
        **왜 ``max(avail, knowledge)`` 로 정렬하면 안 되는가.** 그러면 "2024Q4를 이미
        아는 상태에서 2020Q1이 정정된" 경우 정정본의 valid_from 이 더 커서, 옛 분기를
        최신 신호로 집는다. 그래서 버전이 바뀌는 시점으로 타임라인을 쪼개고, 각 구간
        안에서는 그때 알던 스냅샷으로 기존 as-of 조인을 돌린다. 정정이 없으면 구간이
        하나뿐이라 기존 경로와 완전히 동일하다.
    """
    dates = pd.to_datetime(pd.Series(sorted(trading_dates), name="date"))

    cols = ["code", avail_col, value_col]
    if knowledge_col is not None:
        cols += [c for c in (*key_cols, knowledge_col) if c not in cols]
    if tie_col is not None and tie_col not in cols:
        cols.append(tie_col)

    def by_avail(frame: pd.DataFrame) -> pd.DataFrame:
        """``_avail`` 순 정렬. ``tie_col`` 이 있으면 같은 날은 그 열 오름차순(안정 정렬)."""
        if tie_col is None:
            return frame.sort_values("_avail")
        return frame.sort_values(["_avail", tie_col], kind="stable")

    ea = earnings[cols].copy()
    ea["_avail"] = pd.to_datetime(ea[avail_col].astype(str).str.replace("-", ""), format="%Y%m%d")
    ea = by_avail(ea.dropna(subset=["_avail", value_col]))

    if knowledge_col is None:
        out = _old_asof_yoy(ea, dates, value_col)
        if not out.empty:
            out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        return out

    ea["_know"] = pd.to_datetime(
        ea[knowledge_col].astype(str).str.replace("-", ""), format="%Y%m%d")
    ea = ea.dropna(subset=["_know"])
    # 이 행을 실제로 쓸 수 있게 된 날. 늦게 수집된 공시(_know > _avail)도 여기서 걸린다.
    ea["_valid_from"] = ea[["_avail", "_know"]].max(axis=1)

    keys = list(key_cols)
    n_versions = ea.groupby(keys, sort=False)["_know"].transform("size")
    # "평범한" 행 = 버전이 하나뿐이고 공시일에 알게 된 것. 이런 행만 있으면 knowledge
    # 제약이 avail 제약에 포함되므로 구간을 쪼갤 이유가 없다.
    plain = (n_versions == 1) & (ea["_know"] <= ea["_avail"])
    events = sorted(ea.loc[~plain, "_valid_from"].unique())

    if not events:
        out = _old_asof_yoy(ea, dates, value_col)
        if not out.empty:
            out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        return out

    bounds = [dates.min()] + [e for e in events if dates.min() < e <= dates.max()]
    frames = []
    for i, lo in enumerate(bounds):
        hi = bounds[i + 1] if i + 1 < len(bounds) else None
        seg = dates[(dates >= lo) & ((dates < hi) if hi is not None else True)]
        if seg.empty:
            continue
        # 구간 안에서 버전 선택이 필요한 건 **버전이 여럿이거나 늦게 수집된 키**뿐이다.
        # 평범한 행은 _know == _avail 이라 버전 제약이 분기 제약과 같으므로, 구간 시작
        # 시점으로 거르면 구간 *안에서* 공시되는 최신 분기까지 잘려나간다 — 정정 하나가
        # 무관한 과거 날짜의 값을 바꿔버린다(실측으로 잡음). 그래서 평범한 행은 전부
        # 넘기고 날짜별 게이팅은 아래 merge_asof 에 맡긴다.
        versioned = ea[~plain]
        versioned = versioned[versioned["_know"] <= seg.iloc[0]]
        if not versioned.empty:
            versioned = versioned.sort_values("_know").drop_duplicates(subset=keys, keep="last")
        known = pd.concat([ea[plain], versioned], ignore_index=True)
        seg = seg.reset_index(drop=True)
        if known.empty:
            # 아직 아무 공시도 모르는 구간. 행을 빼면 안 된다 — 기본 경로는 첫 공시
            # 이전 날짜에도 yoy=NaN 행을 남기고, 하류 패널이 그 자리를 기대한다.
            frames.append(pd.DataFrame({
                "code": np.repeat(ea["code"].unique(), len(seg)),
                "date": np.tile(seg.to_numpy(), ea["code"].nunique()),
                "yoy": np.nan, "age_days": np.nan,
            }))
            continue
        frames.append(_old_asof_yoy(by_avail(known), seg, value_col))

    if not frames:
        return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


# --- M13: src/swing_it/features/fundamentals.py combined_signal ------------

def _old_combined_signal(
    earnings: pd.DataFrame,
    market_cap: pd.DataFrame,
    trading_dates: list[str],
    *,
    value_weight: float = 0.25,
) -> pd.DataFrame:
    """The validated tradeable signal: PEAD (YoY growth) ⊕ value (E/P), blended.

    Convenience wrapper over :func:`earnings_yoy_panel`, :func:`earnings_yield_panel`
    and :func:`blend_rank` encoding the validated recipe. Feed the result to
    :func:`swing_it.strategies.pead.pead_backtest` as ``signal_panel``. The
    validated **tradeable** configuration is a long-only, large-cap book
    (``adv_floor≈20000`` 백만원, ``long_only=True``, ``horizon=40``): IR ≈ 1.0,
    4/4 regime buckets positive, no shorting required.

    Args:
        earnings: DART rows with ``code``, ``avail_date``, ``yoy``, ``netinc``,
            and ``period`` (annual rows identified by ``period`` ending "Q4").
        market_cap: Long ``code``/``date``/``market_cap`` panel (price × shares).
        trading_dates: Trading dates to build the YoY panel over.
        value_weight: Weight on the E/P value leg (growth leg gets the rest).
            0.25 is the validated default — enough to lift regime persistence
            without diluting the growth signal's net Sharpe.

    Returns:
        Long ``code``/``date``/``signal`` DataFrame ready for ``pead_backtest``.
    """
    yoy = earnings_yoy_panel(earnings.dropna(subset=["yoy"]), trading_dates)
    annual = earnings[earnings["period"].astype(str).str.endswith("Q4")]
    ep = earnings_yield_panel(annual, market_cap)
    return blend_rank([yoy, ep], [1.0 - value_weight, value_weight], value_cols=["yoy", "ep"])


# --- M14: src/swing_it/features/volatility.py ------------------------------

def _old_realized_vol_panel(
    prices: pd.DataFrame,
    *,
    window: int = VOL_WINDOW,
    close_col: str = "close",
) -> pd.DataFrame:
    """Lookahead-safe (code, date) panel of trailing daily-return volatility.

    For each code, computes daily simple returns from the (abs) close and the
    trailing ``window``-session standard deviation (``ddof=1``), attached to the
    *last* day of each window so no future information leaks.

    Args:
        prices: Long rows with ``code``, ``date`` and ``close_col``. Close may be
            signed (Kiwoom marks the day's direction with the sign); it is abs'd.
        window: Trailing window in trading days (min-periods = ``window``, so a
            code's first ``window`` sessions yield ``NaN``).
        close_col: Close-price column name.

    Returns:
        Long ``code``/``date``/``vol`` DataFrame — ``vol`` is the trailing daily
        return std (``NaN`` during warm-up). One row per input (code, date).
    """
    df = prices[["code", "date", close_col]].copy()
    df["code"] = df["code"].astype(str)
    df["date"] = df["date"].astype(str)
    df[close_col] = df[close_col].abs()
    df = df.sort_values(["code", "date"])
    ret = df.groupby("code")[close_col].pct_change()
    df["vol"] = ret.groupby(df["code"]).transform(
        lambda s: s.rolling(window, min_periods=window).std(ddof=1)
    )
    return df.dropna(subset=["vol"])[["code", "date", "vol"]].reset_index(drop=True)


# --- M14: src/swing_it/strategies/hedge.py ---------------------------------

def _old_universe_market_return(
    prices: pd.DataFrame,
    *,
    adv_floor: float = 0.0,
    adv_window: int = 20,
    close_col: str = "close",
) -> pd.Series:
    """Equal-weight daily return of the liquid universe — the market proxy.

    With no ETF bars available, the "market" the long book is hedged against (and
    whose −1× the inverse ETF tracks) is proxied by the cross-sectional mean daily
    return across names clearing a trailing-ADV floor at each date.

    Args:
        prices: Long ``code``/``date``/``close`` (+ ``trade_value`` if ``adv_floor>0``).
        adv_floor: Trailing-ADV floor (백만원); ``0`` = whole cross-section.
        adv_window: Trailing window for the ADV filter.
        close_col: Close column (abs'd — close may be signed).

    Returns:
        Date-indexed Series of the equal-weight market daily return.
    """
    df = prices[["code", "date", close_col]].copy()
    df["code"] = df["code"].astype(str)
    df["date"] = df["date"].astype(str)
    df[close_col] = df[close_col].abs()
    df = df.sort_values(["code", "date"])
    df["ret"] = df.groupby("code")[close_col].pct_change()

    if adv_floor > 0 and "trade_value" in prices.columns:
        tv = prices[["code", "date", "trade_value"]].copy()
        tv["code"] = tv["code"].astype(str)
        tv["date"] = tv["date"].astype(str)
        tv["trade_value"] = tv["trade_value"].abs()
        tv = tv.sort_values(["code", "date"])
        tv["adv"] = tv.groupby("code")["trade_value"].transform(
            lambda s: s.rolling(adv_window, min_periods=adv_window).mean())
        df = df.merge(tv[["code", "date", "adv"]], on=["code", "date"], how="left")
        df = df[df["adv"] >= adv_floor]

    return df.dropna(subset=["ret"]).groupby("date")["ret"].mean().sort_index()


# --- M12: src/swing_it/storage.py · src/swing_it/price_adjust.py ------------

def _old_upsert(
    con: Any,
    table: str,
    cols: list[str],
    records: list[tuple],
    *,
    pk_cols: tuple[str, ...] = ("code", "date"),
) -> int:
    """Upsert ``records`` into ``table`` — ``execute_values`` on Postgres, ``INSERT OR REPLACE`` on sqlite.

    Args:
        con: Open connection (sqlite3 or psycopg2). Committed on success.
        table: Target table name (module constant, not user input).
        cols: Column names, in the order of each record tuple.
        records: Row tuples to write.
        pk_cols: Conflict key for the Postgres ``ON CONFLICT`` clause.

    Returns:
        Number of records written (0 when ``records`` is empty).

    Raises:
        Exception: Any Postgres driver error is re-raised after ``con.rollback()``.
    """
    if not records:
        return 0
    if _is_pg(con):
        # psycopg2 의 executemany 는 행마다 INSERT 문을 한 번씩 왕복시킨다 —
        # rebuild_adjusted_table() 처럼 570만 행을 upsert 하면 몇 시간이 걸린다
        # (실측: 40분 넘게 돌고도 진행 중). execute_values 는 한 문장에 여러 VALUES
        # 튜플을 실어 보내 같은 일을 수십 배 빠르게 끝낸다. 수집기 쪽
        # (quant-airflow/collectors/storage.py)은 이미 이 방식이다.
        import psycopg2.extras

        update_cols = [c for c in cols if c not in pk_cols]
        set_clause = ",".join(f"{c}=EXCLUDED.{c}" for c in update_cols)
        sql = (
            f"INSERT INTO {table}({','.join(cols)}) VALUES %s "
            f"ON CONFLICT ({','.join(pk_cols)}) DO UPDATE SET {set_clause}"
        )
        template = "(" + ",".join(["%s"] * len(cols)) + ")"
        try:
            with con.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur, sql, records, template=template, page_size=1000)
        except Exception:
            con.rollback()
            raise
    else:
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT OR REPLACE INTO {table}({','.join(cols)}) VALUES({placeholders})"
        con.executemany(sql, records)
    con.commit()
    return len(records)


def _old_upsert_daily_bars_adjusted(con: Any, records: list[tuple]) -> int:
    """Insert/replace daily_bars_adjusted rows (tuples ordered by ADJUSTED_BAR_COLUMNS).

    Args:
        con: Open connection (sqlite3 or psycopg2).
        records: Row tuples ordered by :data:`ADJUSTED_BAR_COLUMNS`.

    Returns:
        Number of rows written.
    """
    return _old_upsert(con, "daily_bars_adjusted", ADJUSTED_BAR_COLUMNS, records)


def _old_rebuild_adjusted_table(con: Any, *, adjust_volume: bool = False) -> int:
    """Recompute back-adjusted OHLC for ALL of ``daily_bars`` and upsert into
    ``daily_bars_adjusted``.

    Back-adjustment must see a code's *entire* history to place each factor
    correctly (a seam detected today changes the adjustment applied to every
    earlier date for that code) — so this always recomputes from scratch over
    the full table rather than incrementally, and re-upserts every row
    (existing (code,date) rows are overwritten via the natural-key upsert).

    Args:
        con: Open connection (sqlite3 or psycopg2).
        adjust_volume: Also divide volume by the adjustment factor.

    Returns:
        Number of rows upserted.
    """
    # (원본의 `from .storage import ...` 는 이 모듈 머리의 import 로 대신한다)

    # source 도 함께 읽어 그대로 전파한다 — 백테스트가 읽는 건 조정가 테이블이라,
    # "이 행의 trade_value 는 close*volume 근사치(폐지 종목 백필)"라는 사실이 여기
    # 없으면 ADV 문턱을 다루는 코드가 그걸 알 방법이 없다.
    df = read_inputs_by_year(con)
    adjusted = adjust_prices(df, adjust_volume=adjust_volume, shares=read_shares(con))
    records = list(adjusted[ADJUSTED_BAR_COLUMNS].itertuples(index=False, name=None))
    return _old_upsert_daily_bars_adjusted(con, records)


# ===========================================================================
# 합성 입력
# ===========================================================================

KN = "knowledge_date"
DATES = pd.bdate_range("2020-01-01", "2020-03-31").strftime("%Y-%m-%d").tolist()


def _earnings(*recs: tuple) -> pd.DataFrame:
    return pd.DataFrame(list(recs), columns=["code", "period", "avail_date", KN, "yoy"])


# 정정(같은 키 버전 여럿)·늦은 수집(_know > _avail)·평범한 행이 섞이고, 같은 날 두 분기(동률),
# 단일 행 종목, NaN 값 정정본, 패널 앞·뒤 바깥의 정정, 같은 날 알려진 두 버전을 담는다.
_MIXED = _earnings(
    ("A", "2019Q3", "20191115", "20191115", 0.10),      # 평범
    ("A", "2019Q4", "2020-02-14", "2020-02-14", 0.20),  # 평범, 대시 표기
    ("B", "2019Q3", "20191115", "20191115", -0.05),     # 최초 보고
    ("B", "2019Q3", "20191115", "20200120", 0.15),      # 패널 안 정정
    ("B", "2019Q4", "20200214", "20200214", 0.30),
    ("B", "2019Q4", "20200214", "20200305", np.nan),    # 값 없는 정정본(dropna 로 빠진다)
    ("C", "2019Q4", "20200110", "20200203", 0.40),      # 단일 버전, 늦게 수집
    ("D", "2019Q2", "20190815", "20190815", 1.00),      # 단일 행, 패널 전에 공시
    ("E", "2019Q2", "20200120", "20200120", 0.50),      # 같은 날 두 분기(동률)
    ("E", "2019Q3", "20200120", "20200120", 0.70),
    ("F", "2019Q4", "20200214", "20200214", 0.20),
    ("F", "2019Q4", "20200214", "20200501", 0.90),      # 패널 뒤 정정
    ("G", "2019Q3", "20191115", "20191115", 0.10),
    ("G", "2019Q3", "20191115", "20191201", 0.20),      # 패널 앞 정정
    ("H", "2019Q4", "20200120", "20200120", 0.30),      # 같은 날 알려진 두 버전
    ("H", "2019Q4", "20200120", "20200120", 0.35),
)

# 모든 행이 버전 행이고 첫 정정이 패널 시작 뒤라, 첫 구간은 아는 공시가 없다(known.empty 분기).
_ALL_VERSIONED = _earnings(
    ("P", "2019Q4", "20200110", "20200115", 0.40),
    ("Q", "2019Q4", "20200110", "20200110", 0.10),
    ("Q", "2019Q4", "20200110", "20200220", 0.60),
)


# ===========================================================================
# M11 — earnings_yoy_panel: 부분집합을 루프 밖에서 한 번 만든다
# ===========================================================================

@pytest.mark.parametrize("tie_col", [None, "period"])
@pytest.mark.parametrize("knowledge_col", [None, KN])
@pytest.mark.parametrize("earnings", [_MIXED, _ALL_VERSIONED, _earnings()], ids=["mixed", "all_versioned", "empty"])
def test_m11_earnings_yoy_panel_matches_old(earnings: pd.DataFrame, knowledge_col: str | None,
                                            tie_col: str | None) -> None:
    kw: dict[str, Any] = {"knowledge_col": knowledge_col, "tie_col": tie_col}
    new = earnings_yoy_panel(earnings, DATES, **kw)
    old = _old_earnings_yoy_panel(earnings, DATES, **kw)
    pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_m11_single_trading_date_matches_old() -> None:
    new = earnings_yoy_panel(_MIXED, ["2020-02-03"], knowledge_col=KN)
    old = _old_earnings_yoy_panel(_MIXED, ["2020-02-03"], knowledge_col=KN)
    pd.testing.assert_frame_equal(new, old, check_exact=True)


# ===========================================================================
# M13 — combined_signal(yoy=...) 가 같은 패널을 다시 만들지 않는다
# ===========================================================================

def _combined_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    earnings = pd.DataFrame({
        "code": ["A", "A", "B", "B", "C", "C", "D"],
        "period": ["2021Q4", "2022Q3", "2021Q4", "2022Q3", "2021Q4", "2022Q3", "2022Q3"],
        "avail_date": ["20220331", "20221114", "20220331", "20221114", "20220331", "20221114", "20221114"],
        "yoy": [0.5, 0.8, -0.2, np.nan, 0.1, 0.1, 0.3],
        "netinc": [100.0, 120.0, 50.0, 55.0, -10.0, 5.0, 7.0],
    })
    dates = pd.bdate_range("2022-11-10", periods=6).strftime("%Y-%m-%d").tolist()
    mc = pd.DataFrame({
        "code": [c for c in "ABCD" for _ in dates],
        "date": dates * 4,
        "market_cap": [1000.0, 1100.0, 0.0, 900.0, 950.0, 1000.0] * 4,
    })
    return earnings, mc, dates


@pytest.mark.parametrize("value_weight", [0.0, 0.25])
def test_m13_combined_signal_with_and_without_yoy_matches_old(value_weight: float) -> None:
    earnings, mc, dates = _combined_inputs()
    old = _old_combined_signal(earnings, mc, dates, value_weight=value_weight)
    # sw-pead main 이 넘기는 패널과 같은 식.
    yoy = earnings_yoy_panel(earnings.dropna(subset=["yoy"]), dates)
    yoy_before = yoy.copy()
    passed = combined_signal(earnings, mc, dates, value_weight=value_weight, yoy=yoy)
    built = combined_signal(earnings, mc, dates, value_weight=value_weight)
    pd.testing.assert_frame_equal(passed, old, check_exact=True)
    pd.testing.assert_frame_equal(built, old, check_exact=True)
    # main 은 같은 패널을 백테스트에도 넘긴다 — combined_signal 이 그걸 바꾸면 안 된다.
    pd.testing.assert_frame_equal(yoy, yoy_before, check_exact=True)


# ===========================================================================
# M14 — groupby().rolling() 이 종목별 람다 transform 과 비트까지 같다
# ===========================================================================

def _price_panel(index: str = "shuffled") -> pd.DataFrame:
    rng = np.random.default_rng(27)
    rows = []
    for code, n in (("000660", 40), ("005930", 25), ("035720", 1), ("123456", 9)):
        dates = pd.bdate_range("2021-01-01", periods=n).strftime("%Y-%m-%d").tolist()
        close = 1000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, n))
        tv = rng.uniform(500.0, 5000.0, n)
        for i, d in enumerate(dates):
            sign = -1.0 if i % 3 == 0 else 1.0  # 키움 부호 표시
            rows.append({"code": code, "date": d, "close": sign * close[i], "trade_value": tv[i]})
    df = pd.DataFrame(rows)
    df.loc[5, "close"] = np.nan                       # 결측 종가
    df.loc[17, "trade_value"] = np.nan                # 결측 거래대금
    dup = df.iloc[[10]].copy()
    dup["close"] = dup["close"] * 1.01                # 중복 (code, date)
    df = pd.concat([df, dup])
    df = df.sample(frac=1.0, random_state=7)          # 입력 순서 섞기
    if index == "shuffled":
        df.index = np.random.default_rng(3).permutation(len(df)) + 100
    elif index == "duplicated":
        df.index = np.zeros(len(df), dtype=int)
    return df


@pytest.mark.parametrize("index", ["shuffled", "duplicated"])
@pytest.mark.parametrize("window", [1, 3, 20, 60])
def test_m14_realized_vol_panel_matches_old(index: str, window: int) -> None:
    prices = _price_panel(index)
    new = realized_vol_panel(prices, window=window)
    old = _old_realized_vol_panel(prices, window=window)
    pd.testing.assert_frame_equal(new, old, check_exact=True)


def test_m14_realized_vol_panel_nan_code_and_empty_match_old() -> None:
    prices = _price_panel("shuffled")
    prices.loc[prices.index[:3], "code"] = None       # 종목 결측(그룹에서 빠진다)
    pd.testing.assert_frame_equal(realized_vol_panel(prices, window=3),
                                  _old_realized_vol_panel(prices, window=3), check_exact=True)
    empty = prices.iloc[:0]
    pd.testing.assert_frame_equal(realized_vol_panel(empty, window=3),
                                  _old_realized_vol_panel(empty, window=3), check_exact=True)


@pytest.mark.parametrize("index", ["shuffled", "duplicated"])
@pytest.mark.parametrize("adv_window", [1, 3, 20])
@pytest.mark.parametrize("adv_floor", [0.0, 1500.0])
def test_m14_universe_market_return_matches_old(index: str, adv_window: int, adv_floor: float) -> None:
    prices = _price_panel(index)
    new = universe_market_return(prices, adv_floor=adv_floor, adv_window=adv_window)
    old = _old_universe_market_return(prices, adv_floor=adv_floor, adv_window=adv_window)
    pd.testing.assert_series_equal(new, old, check_exact=True)


def test_m14_universe_market_return_nan_code_matches_old() -> None:
    prices = _price_panel("shuffled")
    prices.loc[prices.index[:3], "code"] = None
    pd.testing.assert_series_equal(universe_market_return(prices, adv_floor=1500.0, adv_window=3),
                                   _old_universe_market_return(prices, adv_floor=1500.0, adv_window=3),
                                   check_exact=True)


# ===========================================================================
# M12 — 재구축이 튜플 리스트 대신 itertuples 를 흘려 보내도 DB 가 같다
# ===========================================================================

_BARS = [
    # 4:1 분할 종목
    ("005930", "2021-01-04", 80, 82, 78, 80, 1000, 80000, "kiwoom"),
    ("005930", "2021-01-05", 90, 92, 88, 90, 1000, 90000, "kiwoom"),
    ("005930", "2021-01-06", 100, 102, 98, 100, 1000, 100000, "kiwoom"),
    ("005930", "2021-01-07", 25, 26, 24, 25, 4000, 100000, "kiwoom"),
    ("005930", "2021-01-08", 26, 27, 25, 26, 4000, 104000, "kiwoom"),
    ("005930", "2021-01-11", 27, 28, 26, 27, 4000, 108000, "kiwoom"),
    ("005930", "2021-01-12", 28, 29, 27, 28, 4000, 112000, "kiwoom"),
    # 폐지 백필 원천 + 결측 거래량
    ("900001", "2021-01-04", 50.5, 55, 45, 50.5, 20, 2, "naver"),
    ("900001", "2021-01-05", 51.25, 55, 45, 51.25, None, 2, "naver"),
    # 단일 행 종목
    ("777777", "2021-01-06", 10, 10, 10, 10, 1, 1, "kiwoom"),
]


def _bars_db() -> Any:
    con = storage.connect(":memory:")
    cols = [*DAILY_BAR_COLUMNS, "source"]
    ph = ",".join(["?"] * len(cols))
    con.executemany(f"INSERT INTO daily_bars({','.join(cols)}) VALUES({ph})", _BARS)  # noqa: S608 — 모듈 상수
    con.commit()
    return con


def _adjusted(con: Any) -> pd.DataFrame:
    df = storage.read_prices(con, cols=tuple(ADJUSTED_BAR_COLUMNS), require_delisted=False)
    return df.sort_values(["code", "date"]).reset_index(drop=True)


@pytest.mark.parametrize("adjust_volume", [False, True])
def test_m12_rebuild_streams_identical_rows(adjust_volume: bool) -> None:
    con_old, con_new = _bars_db(), _bars_db()
    n_old = _old_rebuild_adjusted_table(con_old, adjust_volume=adjust_volume)
    n_new = rebuild_adjusted_table(con_new, adjust_volume=adjust_volume)
    assert n_new == n_old == len(_BARS)
    pd.testing.assert_frame_equal(_adjusted(con_new), _adjusted(con_old), check_exact=True)
    # 행 순서(rowid)까지 — DB 전체 SQL 덤프가 바이트 단위로 같다.
    assert list(con_new.iterdump()) == list(con_old.iterdump())
    con_old.close()
    con_new.close()


def test_m12_upsert_counts_lists_iterators_and_empty_like_old() -> None:
    rows = [r[:8] + ("kiwoom",) for r in _BARS[:3]]
    con_old, con_new = storage.connect(":memory:"), storage.connect(":memory:")
    assert _old_upsert_daily_bars_adjusted(con_old, []) == 0
    assert upsert_daily_bars_adjusted(con_new, []) == 0
    assert upsert_daily_bars_adjusted(con_new, iter([]), n=0) == 0
    assert _old_upsert_daily_bars_adjusted(con_old, rows) == 3
    assert upsert_daily_bars_adjusted(con_new, iter(rows), n=3) == 3
    assert list(con_new.iterdump()) == list(con_old.iterdump())
    # n 없이 반복자를 넘기면 리스트로 만들어 센다(옛 호출과 같은 반환값).
    assert _upsert(con_new, "daily_bars_adjusted", ADJUSTED_BAR_COLUMNS, (r for r in rows)) == 3
    assert list(con_new.iterdump()) == list(con_old.iterdump())
    con_old.close()
    con_new.close()


# ===========================================================================
# M15 — 폐지 종목 검사의 코드 집합: 전 행 astype(str) 대신 중복 제거 뒤 변환
# ===========================================================================

@pytest.mark.parametrize("codes", [
    pd.Series(["005930", "000660", "005930", "900001"] * 3),
    pd.Series(["005930", None, np.nan, "900001"], dtype=object),
    pd.Series(["005930", None, "900001"], dtype="string"),
    pd.Series(["005930", "900001", "005930"], dtype="category"),
    pd.Series([5930, 900001, 5930]),
    pd.Series([], dtype=object),
], ids=["str", "object_with_nulls", "string_dtype", "category", "int", "empty"])
@pytest.mark.parametrize("expected", [{"900001"}, {"5930"}, {"111111"}, set()])
def test_m15_code_set_intersection_matches_old(codes: pd.Series, expected: set[str]) -> None:
    df = pd.DataFrame({"code": codes})
    old_a = expected & set(df["code"].astype(str))                 # storage 761·840 의 옛 식
    old_b = expected & set(df["code"].astype(str).unique())        # storage 942 의 옛 식
    new = expected & set(df["code"].drop_duplicates().astype(str))
    assert new == old_a == old_b
    assert bool(new) == bool(old_a)


# ===========================================================================
# M11 — merge_asof(by=...) 한 번이 종목별 merge_asof 루프와 값·dtype·순서까지 같다
# ===========================================================================

def _no_fallback(*args: Any, **kwargs: Any) -> pd.DataFrame:
    raise AssertionError("벡터화 경로를 타야 할 입력이 종목별 루프로 빠졌다")


_PANEL_DATES = pd.to_datetime(pd.Series(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], name="date"))
_PANEL_DATES_DUP = pd.concat([_PANEL_DATES, _PANEL_DATES.iloc[[1, 1, 3]]]).sort_values().reset_index(drop=True)

# A: 같은 날(01-03) 두 행 — 나중 행이 이긴다, 01-06 갱신. C: 패널 전 공시(전부 맞음). D: 첫 날 당일 공시(정확 일치).
# B: 패널 뒤 공시(전부 NaN — int 값이면 float 로 올림). None: 종목 결측(루프의 groupby 가 버린다).
_ASOF_CODES = ["A", "C", "A", "A", None, "B", "D"]
_ASOF_AVAILS = ["2020-01-03", "2019-12-31", "2020-01-03", "2020-01-06", "2020-01-02", "2020-01-10", "2020-01-02"]
_ASOF_VALUES = {
    "float_nan": [0.1, 0.2, np.nan, 0.4, 9.9, 0.5, 0.6],
    "int": [1, 2, 3, 4, 9, 5, 6],
    "bool": [True, False, False, True, True, True, False],
}


def _ea(codes: list, avails: list[str], values: Any, code_dtype: Any = None) -> pd.DataFrame:
    """``_asof_yoy`` 입력 — ``_avail`` 안정 정렬(동률은 입력 순서), 인덱스는 일부러 뒤섞인 정수."""
    ea = pd.DataFrame({
        "code": pd.Series(codes, dtype=code_dtype),
        "_avail": pd.to_datetime(pd.Series(avails)),
        "v": values,
    })
    ea.index = np.arange(len(ea))[::-1] * 7 + 3
    return ea.sort_values("_avail", kind="stable")


@pytest.mark.parametrize("dates", [_PANEL_DATES, _PANEL_DATES_DUP], ids=["dates", "dup_dates"])
@pytest.mark.parametrize("values", list(_ASOF_VALUES.values()), ids=list(_ASOF_VALUES))
@pytest.mark.parametrize("code_dtype", [None, object, "string"], ids=["default", "object", "string"])
def test_m11_asof_yoy_vectorized_matches_per_code_loop(monkeypatch: pytest.MonkeyPatch, code_dtype: Any,
                                                       values: list, dates: pd.Series) -> None:
    ea = _ea(_ASOF_CODES, _ASOF_AVAILS, values, code_dtype)
    old = _old_asof_yoy(ea, dates, "v")
    monkeypatch.setattr(fundamentals, "_asof_yoy_per_code", _no_fallback)
    new = _asof_yoy(ea, dates, "v")
    pd.testing.assert_frame_equal(new, old, check_exact=True, check_dtype=True)


def test_m11_asof_yoy_all_matched_int_keeps_int_dtype_like_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    ea = _ea(["C", "D", "C"], ["2019-12-31", "2020-01-02", "2020-01-02"], [1, 2, 3])
    old = _old_asof_yoy(ea, _PANEL_DATES, "v")
    monkeypatch.setattr(fundamentals, "_asof_yoy_per_code", _no_fallback)
    new = _asof_yoy(ea, _PANEL_DATES, "v")
    assert old["yoy"].dtype == np.int64 and old["age_days"].dtype == np.int64  # 맞지 않는 칸이 없으면 올림도 없다
    pd.testing.assert_frame_equal(new, old, check_exact=True, check_dtype=True)


@pytest.mark.parametrize("case", ["int_codes", "category_codes", "empty_dates", "no_codes", "empty"])
def test_m11_asof_yoy_fallback_and_empty_match_old(case: str) -> None:
    dates = _PANEL_DATES
    if case == "int_codes":
        ea = _ea([1, 2, 1], ["2020-01-02", "2020-01-03", "2020-01-06"], [0.1, 0.2, 0.3])
    elif case == "category_codes":
        ea = _ea(["A", "B", "A"], ["2020-01-02", "2020-01-03", "2020-01-06"], [0.1, 0.2, 0.3], "category")
    elif case == "empty_dates":
        ea = _ea(["A", "B"], ["2020-01-02", "2020-01-03"], [0.1, 0.2])
        dates = _PANEL_DATES.iloc[:0]
    elif case == "no_codes":
        ea = _ea([None, None], ["2020-01-02", "2020-01-03"], [0.1, 0.2], object)
    else:
        ea = _ea([], [], [])
    pd.testing.assert_frame_equal(_asof_yoy(ea, dates, "v"), _old_asof_yoy(ea, dates, "v"),
                                  check_exact=True, check_dtype=True)


def _m11_inputs() -> dict[str, pd.DataFrame]:
    shuffled = _MIXED.sample(frac=1.0, random_state=11)
    return {
        "mixed": _MIXED,
        "unsorted": shuffled,
        "object_codes": _MIXED.astype({"code": object}),
        "string_codes": _MIXED.astype({"code": "string"}),
        "null_code": pd.concat([_MIXED, _earnings((None, "2019Q4", "20200110", "20200110", 0.9))],
                               ignore_index=True),
        "single_row": _earnings(("Z", "2019Q4", "20200110", "20200110", 0.25)),
        "int_partial": _earnings(("A", "2019Q3", "20191115", "20191115", 1), ("A", "2019Q4", "20200214", "20200214", 2),
                                 ("B", "2019Q4", "20200110", "20200110", 3), ("B", "2019Q4", "20200110", "20200120", 4)),
        "int_full": _earnings(("A", "2019Q3", "20191115", "20191115", 1), ("B", "2019Q3", "20191201", "20191201", 2)),
        "all_versioned": _ALL_VERSIONED,
        "empty": _earnings(),
    }


_M11_INPUTS = _m11_inputs()


@pytest.mark.parametrize("trading", [DATES, DATES[::-1] + DATES[10:13]], ids=["dates", "reversed_dup"])
@pytest.mark.parametrize("tie_col", [None, "period"])
@pytest.mark.parametrize("knowledge_col", [None, KN])
@pytest.mark.parametrize("name", list(_M11_INPUTS))
def test_m11_vectorized_earnings_yoy_panel_matches_old_loop(name: str, knowledge_col: str | None,
                                                            tie_col: str | None, trading: list[str]) -> None:
    earnings = _M11_INPUTS[name]
    kw: dict[str, Any] = {"knowledge_col": knowledge_col, "tie_col": tie_col}
    new = earnings_yoy_panel(earnings, trading, **kw)
    old = _old_earnings_yoy_panel(earnings, trading, **kw)
    pd.testing.assert_frame_equal(new, old, check_exact=True, check_dtype=True)


@pytest.mark.parametrize("knowledge_col", [None, KN])
def test_m11_real_shaped_inputs_take_the_vectorized_path(monkeypatch: pytest.MonkeyPatch,
                                                         knowledge_col: str | None) -> None:
    """문자열 종목 코드(운영 입력의 모양)가 조용히 루프로 빠지면 벡터화가 죽은 채로 초록이 된다 — 그걸 막는다."""
    monkeypatch.setattr(fundamentals, "_asof_yoy_per_code", _no_fallback)
    for earnings in (_MIXED, _MIXED.astype({"code": object})):
        earnings_yoy_panel(earnings, DATES, knowledge_col=knowledge_col, tie_col="period")


# ===========================================================================
# 둘째 차례 옛 구현 — df2beef 그대로(이름만 _old_*)
# ===========================================================================

# --- L15: src/swing_it/engine/panels.py yoy_panels -------------------------

def _old_yoy_panels(
    earnings_panel: pd.DataFrame, codes: Any, dates: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Pivot the long earnings panel to code×date ``yoy`` and ``age_days`` arrays.

    Args:
        earnings_panel: Long ``code``/``date``/``yoy`` (+ optional ``age_days``).
        codes: Row axis (stock codes) of the output arrays.
        dates: Column axis (dates) of the output arrays.

    Returns:
        ``(yoy, age)`` float arrays of shape ``(len(codes), len(dates))``; missing
        cells are ``NaN``, and ``age`` is all ``NaN`` without an ``age_days`` column.
    """
    yoy = (
        earnings_panel.pivot_table(index="code", columns="date", values="yoy", aggfunc="first")
        .reindex(index=codes, columns=dates).to_numpy(float)
    )
    if "age_days" in earnings_panel.columns:
        age = (
            earnings_panel.pivot_table(index="code", columns="date", values="age_days", aggfunc="first")
            .reindex(index=codes, columns=dates).to_numpy(float)
        )
    else:
        age = np.full_like(yoy, np.nan)
    return yoy, age


# --- L15: src/swing_it/news/judge.py BatchJudge._append (self 만 뺐다) --------

def _old_append(path: Path, row: dict) -> None:
    """JSONL 파일에 한 행을 덧붙인다(디렉터리가 없으면 만든다).

    Args:
        path: JSONL 파일.
        row: 덧붙일 행.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- L15: src/swing_it/news/pairs.py load_prices_by_day 의 read_prices 뒤 ----

def _old_prices_by_day(pr: pd.DataFrame, lo: dt.date, hi: dt.date
                       ) -> tuple[list[dt.date], dict[dt.date, dict[str, float]]]:
    """옛 ``load_prices_by_day`` 에서 ``read_prices`` 줄만 뺀 본문(``pr`` 을 고친다 — 사본을 넘긴다)."""
    pr["date"] = pd.to_datetime(pr["date"]).dt.date
    trading = sorted(set(pr.loc[pr["code"] == CALENDAR_CODE, "date"]))
    win = pr[(pr["date"] >= lo) & (pr["date"] <= hi) & pr["trade_value"].notna()]
    values: dict[dt.date, dict[str, float]] = {}
    for d, g in win.groupby("date"):
        values[d] = dict(zip(g["code"], g["trade_value"].astype(float), strict=True))
    return trading, values


# ===========================================================================
# L15 — yoy_panels 한 번 피벗, append_jsonl 한 번 열기, prices_by_day 고유 날짜만 변환
# ===========================================================================

def _outcome(fn: Any, *args: Any) -> Any:
    """결과 또는 예외 종류 — 옛 구현이 예외를 내는 입력이면 새 구현도 같은 종류를 내야 한다."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 — 예외 종류를 비교한다
        return type(exc)


def _panel_inputs() -> dict[str, pd.DataFrame]:
    base = earnings_yoy_panel(_MIXED, DATES, knowledge_col=KN)
    dup = pd.DataFrame({
        "code": ["A", "A", "A", "B", "B", "C"],
        "date": ["2020-01-02", "2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"],
        "yoy": [np.nan, 0.5, 0.7, 0.1, np.nan, np.nan],
        "age_days": [3.0, np.nan, 5.0, np.nan, 2.0, np.nan],
    })
    return {
        "panel": base,
        "dup_first_skips_nan": dup,
        "int_age": dup.assign(age_days=[3, 4, 5, 1, 2, 6]),
        "yoy_all_nan": base.assign(yoy=np.nan),
        "age_all_nan": base.assign(age_days=np.nan),
        "both_all_nan": dup.assign(yoy=np.nan, age_days=np.nan),
        "no_age": base.drop(columns="age_days"),
        "empty": base.iloc[:0],
    }


@pytest.mark.parametrize("name", list(_panel_inputs()))
def test_l15_yoy_panels_single_pivot_matches_two_pivots(name: str) -> None:
    frame = _panel_inputs()[name]
    codes = ["H", "A", "B", "C", "D", "E", "F", "G", "ZZZ"]
    dates = [*DATES, "2020-04-01"]
    new, old = _outcome(yoy_panels, frame, codes, dates), _outcome(_old_yoy_panels, frame, codes, dates)
    if isinstance(old, type):
        assert new is old
        return
    for n, o in zip(new, old, strict=True):
        assert n.dtype == o.dtype and n.shape == o.shape
        np.testing.assert_array_equal(n, o)


_JSONL_ROWS = [
    {"key": "a", "input_hash": "h1", "v2": {"reason": "기관 순매수 이어짐", "score": 0.5}},
    {"key": "b", "reason": "schema", "detail": None, "batch_id": "msgbatch_1"},
    {"key": "c", "detail": "줄\n바꿈·\"따옴표\"", "n": 3},
]


def test_l15_append_jsonl_bytes_match_per_row_open(tmp_path: Path) -> None:
    old_p, new_p = tmp_path / "old" / "sub" / "cache.jsonl", tmp_path / "new" / "sub" / "cache.jsonl"
    for p in (old_p, new_p):  # 이미 있는 내용 뒤에 붙는다
        p.parent.mkdir(parents=True)
        p.write_text('{"key": "pre"}\n', encoding="utf-8")
    for r in _JSONL_ROWS:
        _old_append(old_p, r)
    append_jsonl(new_p, _JSONL_ROWS)
    assert new_p.read_bytes() == old_p.read_bytes()
    # 디렉터리가 없을 때도 같다.
    old_q, new_q = tmp_path / "o2" / "x" / "e.jsonl", tmp_path / "n2" / "x" / "e.jsonl"
    for r in _JSONL_ROWS:
        _old_append(old_q, r)
    append_jsonl(new_q, _JSONL_ROWS)
    assert new_q.read_bytes() == old_q.read_bytes()


def test_l15_append_jsonl_empty_and_midway_failure_match_old(tmp_path: Path) -> None:
    missing = tmp_path / "never" / "x.jsonl"
    append_jsonl(missing, [])
    assert not missing.parent.exists()  # 옛 루프도 행이 없으면 디렉터리를 만들지 않았다
    bad = [{"key": "ok"}, {"key": object()}, {"key": "after"}]
    old_p, new_p = tmp_path / "o" / "e.jsonl", tmp_path / "n" / "e.jsonl"
    with pytest.raises(TypeError):
        for r in bad:
            _old_append(old_p, r)
    with pytest.raises(TypeError):
        append_jsonl(new_p, bad)
    assert new_p.read_bytes() == old_p.read_bytes() == b'{"key": "ok"}\n'


def _prices_rows() -> pd.DataFrame:
    other = "000660"
    rows = [
        (CALENDAR_CODE, "2023-12-28", 90.0), (CALENDAR_CODE, "2024-01-02", 100.0),
        (CALENDAR_CODE, "2024-01-03", 110.0), (CALENDAR_CODE, "2024-01-04", np.nan),
        (CALENDAR_CODE, "2024-01-05", 120.0),
        (other, "2024-01-03", 5.5), (other, "2024-01-04", 6.5), (other, "2024-01-05", np.nan),
        (other, "2024-01-08", 7.0),
        ("900001", "2024-01-03", 1.25), ("900001", None, 3.0), (None, "2024-01-04", 2.0),
    ]
    df = pd.DataFrame(rows, columns=["code", "date", "trade_value"])
    return df.sample(frac=1.0, random_state=5)


def _prices_inputs() -> dict[str, pd.DataFrame]:
    df = _prices_rows()
    dup_index = df.copy()
    dup_index.index = np.zeros(len(df), dtype=int)
    date_objects = df.assign(date=pd.to_datetime(df["date"]).dt.date)  # Postgres 는 date 객체로 준다
    return {"str_dates": df, "dup_index": dup_index, "date_objects": date_objects, "empty": df.iloc[:0]}


@pytest.mark.parametrize("window", [
    (dt.date(2024, 1, 3), dt.date(2024, 1, 5)),
    (dt.date(2023, 12, 1), dt.date(2024, 1, 31)),
    (dt.date(2025, 1, 1), dt.date(2025, 1, 31)),
    (dt.date(2024, 1, 5), dt.date(2024, 1, 3)),
], ids=["inner", "all", "none", "inverted"])
@pytest.mark.parametrize("name", list(_prices_inputs()))
def test_l15_prices_by_day_matches_per_row_date_objects(name: str, window: tuple[dt.date, dt.date]) -> None:
    pr = _prices_inputs()[name]
    lo, hi = window
    t_new, v_new = prices_by_day(pr.copy(), lo, hi)
    t_old, v_old = _old_prices_by_day(pr.copy(), lo, hi)
    assert t_new == t_old
    assert all(type(d) is dt.date for d in t_new)
    assert list(v_new) == list(v_old)
    assert all(type(d) is dt.date for d in v_new)
    assert [list(v.items()) for v in v_new.values()] == [list(v.items()) for v in v_old.values()]
