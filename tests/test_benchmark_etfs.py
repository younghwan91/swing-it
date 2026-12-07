"""벤치마크 ETF 행과 위치 기반 격자(#45) — ``read_prices(exclude_benchmarks=)``·``leading_thin_dates``.

가격 표에는 지수 ETF 세 종목이 같이 들어 있고, 그중 둘이 일반 종목보다 나흘 먼저 시작한다. 날짜열을 합집합으로 만들면
``START_INDEX`` 같은 위치 격자가 그만큼 밀린다(2026-12-07 두 재실행). 기본값은 지금 동작을 그대로 두고, 스위치와 리포터가
실제로 그 날짜를 잡는지 합성 표로 못박는다.
"""

from __future__ import annotations

import pandas as pd
import pytest

from swing_it.storage import BENCHMARK_ETFS, connect, leading_thin_dates, read_prices

STOCKS = [f"{100000 + i:06d}" for i in range(10)]
ETF_ONLY = ["2016-09-05", "2016-09-06", "2016-09-07", "2016-09-08"]
FULL = ["2016-09-09", "2016-09-12", "2016-09-13", "2016-09-14"]


def _rows() -> list[tuple]:
    """ETF 둘은 8일 모두, 일반 종목 10개는 뒤 4일만 있는 가격 행."""
    rows = []
    for d in ETF_ONLY + FULL:
        for c in ("069500", "229200"):
            rows.append((c, d, 100.0, 101.0, 99.0, 100.0, 10, 50_000))
    for d in FULL:
        for c in STOCKS:
            rows.append((c, d, 10.0, 11.0, 9.0, 10.0, 5, 1_000))
    return rows


@pytest.fixture
def con():
    c = connect(":memory:")
    c.executemany(
        "INSERT INTO daily_bars_adjusted (code, date, open, high, low, close, volume, trade_value) "
        "VALUES (?,?,?,?,?,?,?,?)", _rows())
    yield c
    c.close()


def test_benchmark_codes_are_the_three_index_etfs():
    """quant-airflow `daily_bars_raw` DAG 의 ETF_CODES 와 같은 세 종목이다."""
    assert set(BENCHMARK_ETFS) == {"278530", "069500", "229200"}


def test_default_keeps_benchmark_rows(con):
    """기본값은 옛 동작 — ETF 행이 그대로 온다(숫자를 조용히 바꾸지 않는다)."""
    df = read_prices(con)
    assert set(df["code"]) >= {"069500", "229200"}
    assert len(df) == len(_rows())


def test_exclude_benchmarks_drops_only_etf_rows(con):
    df = read_prices(con, exclude_benchmarks=True)
    assert not set(df["code"]) & set(BENCHMARK_ETFS)
    assert set(df["code"]) == set(STOCKS)
    assert len(df) == len(STOCKS) * len(FULL)
    assert list(df.index) == list(range(len(df)))


def test_exclude_benchmarks_with_end_keeps_order(con):
    df = read_prices(con, end="2016-09-13", exclude_benchmarks=True)
    assert sorted(df["date"].unique()) == FULL[:3]
    assert list(df[["code", "date"]].itertuples(index=False)) == sorted(df[["code", "date"]].itertuples(index=False))


def test_exclude_benchmarks_needs_code_column(con):
    with pytest.raises(ValueError, match="code"):
        read_prices(con, cols=("date", "close"), exclude_benchmarks=True, require_delisted=False)


def test_leading_thin_dates_flags_etf_only_days(con):
    """위반 주입: ETF 만 있는 앞 나흘을 정확히 잡는다."""
    assert leading_thin_dates(read_prices(con)) == ETF_ONLY


def test_leading_thin_dates_clean_after_exclusion(con):
    assert leading_thin_dates(read_prices(con, exclude_benchmarks=True)) == []


def test_leading_thin_dates_ignores_thin_days_after_the_start():
    """앞이 아니라 가운데 얇은 날(휴장 직전 등)은 격자를 밀지 않으니 보고하지 않는다."""
    df = pd.DataFrame(
        [(c, d) for d in ("d1", "d2", "d4") for c in STOCKS] + [(STOCKS[0], "d3")], columns=["code", "date"])
    assert leading_thin_dates(df) == []


def test_leading_thin_dates_validates_input():
    with pytest.raises(ValueError):
        leading_thin_dates(pd.DataFrame({"date": ["d1"]}))
    with pytest.raises(ValueError):
        leading_thin_dates(pd.DataFrame({"code": ["a"], "date": ["d1"]}), frac=0.0)
    assert leading_thin_dates(pd.DataFrame({"code": [], "date": []})) == []
