"""Storage layer (read side): connect() dispatch, market_cap_asof. No network.

Write-side tests (upsert idempotency, to_int/to_float, ON CONFLICT SQL) moved
to quant-airflow/tests/test_storage.py along with the upsert_* functions
themselves — see quant-airflow/collectors/storage.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from swing_it.storage import connect, market_cap_asof


def test_connect_dispatches_postgres_dsn_to_psycopg2():
    """A postgresql:// path opens Postgres instead of sqlite — no real connection made."""
    fake_module = MagicMock()
    with patch.dict("sys.modules", {"psycopg2": fake_module}):
        connect("postgresql://user:pw@localhost:5432/swing_it")
    fake_module.connect.assert_called_once_with("postgresql://user:pw@localhost:5432/swing_it")


def _insert_bar(con, code, date, close):
    con.execute(
        "INSERT INTO daily_bars(code, date, open, high, low, close, volume, trade_value) "
        "VALUES (?, ?, ?, ?, ?, ?, 0, 0)",
        (code, date, close, close, close, close),
    )
    con.commit()


def _insert_shares(con, code, date, shares):
    con.execute(
        "INSERT INTO shares_outstanding_history(code, date, shares_outstanding) VALUES (?, ?, ?)",
        (code, date, shares),
    )
    con.commit()


def test_market_cap_asof_normal_case(tmp_path):
    con = connect(tmp_path / "t.db")
    _insert_bar(con, "005930", "2026-02-01", 70000)
    _insert_shares(con, "005930", "2026-02-01", 1000000)

    assert market_cap_asof(con, "005930", "2026-02-01") == 70000 * 1000000
    con.close()


def test_market_cap_asof_avoids_lookahead_bias(tmp_path):
    con = connect(tmp_path / "t.db")
    _insert_shares(con, "005930", "2026-01-01", 1000000)
    _insert_shares(con, "005930", "2026-03-01", 2000000)  # simulates a later stock split
    _insert_bar(con, "005930", "2026-02-01", 70000)

    # 2026-02-01 is between the two share counts — must use the earlier
    # (on-or-before) 1,000,000 figure, never the later 2,000,000 one.
    assert market_cap_asof(con, "005930", "2026-02-01") == 70000 * 1000000
    con.close()


def test_market_cap_asof_returns_none_without_shares_data(tmp_path):
    con = connect(tmp_path / "t.db")
    _insert_bar(con, "005930", "2026-02-01", 70000)

    assert market_cap_asof(con, "005930", "2026-02-01") is None
    con.close()


def test_market_cap_asof_treats_zero_shares_as_missing(tmp_path):
    """0 주식수는 결측이다 — close*0 = 0 이 정상 시총으로 나가면 안 된다.

    조회가 `date <= 조회일 ORDER BY date DESC LIMIT 1` 이라, 0 행이 한 번 들어오면
    그 종목의 최신 점이 되어 이후 모든 조회를 이긴다. None 만 보는 가드로는 못 막는다.
    """
    con = connect(tmp_path / "t.db")
    _insert_shares(con, "005930", "2026-01-01", 1000000)
    _insert_shares(con, "005930", "2026-01-15", 0)      # 파싱 실패가 0 으로 적재된 행
    _insert_bar(con, "005930", "2026-02-01", 70000)

    assert market_cap_asof(con, "005930", "2026-02-01") is None
    con.close()


def test_market_cap_asof_bulk_matches_per_row_on_zero_shares(tmp_path):
    """벌크도 같은 semantics — 더 오래된 유효 행으로 조용히 대체하지 않는다."""
    import pandas as pd

    from swing_it.storage import market_cap_asof_bulk

    con = connect(tmp_path / "t.db")
    _insert_shares(con, "005930", "2026-01-01", 1000000)
    _insert_shares(con, "005930", "2026-01-15", 0)
    _insert_shares(con, "000660", "2026-01-01", 500000)
    _insert_bar(con, "005930", "2026-02-01", 70000)
    _insert_bar(con, "000660", "2026-02-01", 20000)

    df = pd.DataFrame({"code": ["005930", "000660"], "date": ["2026-02-01", "2026-02-01"]})
    out = market_cap_asof_bulk(con, df)

    assert pd.isna(out.iloc[0])                       # 0 행이 이긴 종목 → 결측
    assert out.iloc[1] == 20000 * 500000              # 정상 종목은 그대로
    assert pd.isna(out.iloc[0]) == (market_cap_asof(con, "005930", "2026-02-01") is None)
    con.close()


def _supply_schema(con):
    # connect() 가 이미 실 스키마(17컬럼)를 만든다 — 없을 때만 최소 형태로 보강한다.
    con.execute(
        "CREATE TABLE IF NOT EXISTS supply_demand("
        "code TEXT, date TEXT, individual REAL, foreign_ REAL, institution REAL, source TEXT)")
    con.commit()


def _insert_supply(con, code, date, individual, foreign_, institution, source):
    con.execute(
        "INSERT INTO supply_demand(code, date, individual, foreign_, institution, source) "
        "VALUES (?,?,?,?,?,?)",
        (code, date, individual, foreign_, institution, source))
    con.commit()


def test_read_supply_demand_blocks_silent_individual_survivorship(tmp_path):
    """개인 수급 + 폐지 커버리지는 현 데이터로 양립 불가 — 조용히 넘기지 않는다."""
    from swing_it.storage import read_supply_demand

    con = connect(tmp_path / "t.db")
    _supply_schema(con)
    with pytest.raises(AssertionError, match="individual"):
        read_supply_demand(con, cols=("code", "date", "individual"))
    con.close()


def test_read_supply_demand_allows_individual_when_declared(tmp_path):
    from swing_it.storage import read_supply_demand

    con = connect(tmp_path / "t.db")
    _supply_schema(con)
    _insert_supply(con, "005930", "2026-08-26", 10.0, 5.0, -15.0, "kiwoom")
    df = read_supply_demand(con, cols=("code", "date", "individual"),
                            allow_individual_survivorship=True)
    assert len(df) == 1
    con.close()


def test_read_supply_demand_catches_missing_delisted(tmp_path):
    """폐지 종목 수급이 구간에 있는데 결과에 없으면 터진다."""
    from swing_it.storage import _assert_supply_has_delisted

    con = connect(tmp_path / "t.db")
    _supply_schema(con)
    _insert_supply(con, "900010", "2026-01-05", None, 3.0, 4.0, "naver")   # 폐지분
    _insert_supply(con, "005930", "2026-01-05", 1.0, 2.0, 3.0, "kiwoom")

    import pandas as pd
    survivors_only = pd.DataFrame({"code": ["005930"], "date": ["2026-01-05"]})
    with pytest.raises(AssertionError, match="폐지 종목 수급"):
        _assert_supply_has_delisted(con, survivors_only, start=None, end=None)
    con.close()


def test_read_supply_demand_window_scopes_the_delisted_expectation(tmp_path):
    """'오늘 하루' 시점 조회는 그 구간에 폐지분이 없으므로 헛되이 터지지 않는다."""
    from swing_it.storage import read_supply_demand

    con = connect(tmp_path / "t.db")
    _supply_schema(con)
    _insert_supply(con, "900010", "2026-01-05", None, 3.0, 4.0, "naver")   # 오래전 폐지
    _insert_supply(con, "005930", "2026-08-26", None, 2.0, 3.0, "kiwoom")

    df = read_supply_demand(con, cols=("code", "date", "institution"),
                            start="2026-08-26", end="2026-08-26")
    assert list(df["code"]) == ["005930"]
    con.close()


def test_read_supply_demand_default_cols_pass_the_delisted_guards(tmp_path):
    """#26 L2: 기본 열에 키움 전용 ``individual`` 이 있어 ``read_supply_demand(con)`` 이 늘 터졌다."""
    from swing_it.storage import read_supply_demand

    con = connect(tmp_path / "t.db")
    _supply_schema(con)
    _insert_supply(con, "900010", "2026-01-05", None, 3.0, 4.0, "naver")   # 폐지분(individual NULL)
    _insert_supply(con, "005930", "2026-01-05", 1.0, 2.0, 3.0, "kiwoom")
    df = read_supply_demand(con)
    assert list(df.columns) == ["code", "date", "foreign_", "institution"]
    assert set(df["code"]) == {"900010", "005930"}
    con.close()



def test_market_cap_asof_bulk_date_filter_matches_per_row(tmp_path):
    """요청 날짜만 읽는 bulk 가 정의(행별 market_cap_asof)와 행마다 같은가 — 여러 날짜·0주·결측."""
    import numpy as np
    import pandas as pd

    from swing_it.storage import market_cap_asof_bulk

    con = connect(tmp_path / "t.db")
    rng = np.random.default_rng(0)
    days = [d.date().isoformat() for d in pd.bdate_range("2026-01-01", periods=60)]
    codes = [f"{i:06d}" for i in range(12)]
    for c in codes:
        for d in days:
            if rng.random() < 0.85:
                _insert_bar(con, c, d, int(rng.integers(1000, 90000)))
        for d in sorted(rng.choice(days, 4, replace=False)):
            _insert_shares(con, c, d, int(rng.choice([0, 5_000_000, 12_345_678])))
    ask = pd.DataFrame({"code": rng.choice(codes + ["999999"], 300),
                        "date": rng.choice(days + ["2025-12-31", "2027-01-04"], 300)})
    def per_row(frame):
        vals = [market_cap_asof(con, c, d) for c, d in zip(frame["code"], frame["date"])]
        return np.array([np.nan if v is None else float(v) for v in vals])

    got = market_cap_asof_bulk(con, ask)
    assert list(got.index) == list(ask.index)
    np.testing.assert_array_equal(got.to_numpy(), per_row(ask))
    assert got.notna().sum() > 50  # 표본이 실제로 값을 담는다(0주·결측·범위 밖 날짜 제외 97행)
    month_end = ask.assign(date=days[-1])  # sector_flow 처럼 한 날짜
    np.testing.assert_array_equal(market_cap_asof_bulk(con, month_end).to_numpy(), per_row(month_end))
    with pytest.raises(ValueError):  # 예전처럼 날짜가 아닌 값은 예외
        market_cap_asof_bulk(con, ask.assign(date="not-a-date"))
    holiday = ask.assign(date="2026-01-03")  # 범위 안이지만 어떤 종목도 바가 없는 날(토요일)
    assert market_cap_asof_bulk(con, holiday).isna().all()
    ts = ask.assign(date=pd.to_datetime(ask["date"]))  # datetime64 입력도 같은 값
    np.testing.assert_array_equal(market_cap_asof_bulk(con, ts).to_numpy(), per_row(ask))
    with pytest.raises(TypeError):
        market_cap_asof_bulk(con, ts.assign(date=ts["date"].dt.tz_localize("Asia/Seoul")))
    missing = ask.copy()
    missing.loc[missing.index[:3], "date"] = None  # 결측 날짜: 예전처럼 merge 에서 예외(종류는 pandas 가 정함)
    with pytest.raises((ValueError, TypeError)):
        market_cap_asof_bulk(con, missing)


def _trend_db(tmp_path, delisted=("000002",)):
    from swing_it.storage import connect

    con = connect(tmp_path / "trend.db")
    con.executemany("INSERT INTO naver_investor_trend (code, date, foreign_net, institution_net, foreign_hold_ratio) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [("000001", "2021-01-04", 10, 20, 1.5), ("000002", "2021-01-04", -5, 3, 2.5),
                     ("000002", "2021-06-01", 7, 7, 2.6)])
    con.executemany("INSERT INTO naver_research_reports (research_id, code, broker, write_date, goal_price) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [(1, "000001", "A", "2021-01-04", 100), (2, "000002", "A", "2021-01-05", 200)])
    con.executemany("INSERT INTO delisted_stocks (code, last_trade_date) VALUES (?, ?)",
                    [(c, "2021-07-01") for c in delisted])
    con.commit()
    return con


def test_read_investor_trend_reads_window_and_keeps_delisted(tmp_path):
    from swing_it.storage import read_investor_trend

    con = _trend_db(tmp_path)
    df = read_investor_trend(con, start="2021-01-01", end="2021-03-31")
    assert sorted(df["code"]) == ["000001", "000002"]
    assert list(df.columns) == ["code", "date", "foreign_net", "institution_net", "foreign_hold_ratio"]
    assert df["date"].max() <= "2021-03-31"


def test_read_investor_trend_catches_result_without_delisted(tmp_path):
    from swing_it.storage import _assert_table_has_delisted

    con = _trend_db(tmp_path)
    survivors = pd.DataFrame({"code": ["000001"]})
    with pytest.raises(AssertionError, match="폐지"):
        _assert_table_has_delisted(con, survivors, table="naver_investor_trend", date_col="date", start=None, end=None)


def test_read_investor_trend_window_scopes_delisted_expectation(tmp_path):
    from swing_it.storage import _assert_table_has_delisted

    con = _trend_db(tmp_path)
    survivors = pd.DataFrame({"code": ["000001"]})
    # 그 구간에 폐지 종목 행이 없으면 요구하지 않는다
    _assert_table_has_delisted(con, survivors, table="naver_investor_trend", date_col="date",
                               start="2020-01-01", end="2020-12-31")


def test_read_research_reports_catches_result_without_delisted(tmp_path):
    from swing_it.storage import _assert_table_has_delisted, read_research_reports

    con = _trend_db(tmp_path)
    df = read_research_reports(con, end="2021-12-31")
    assert sorted(df["code"]) == ["000001", "000002"]
    with pytest.raises(AssertionError, match="폐지"):
        _assert_table_has_delisted(con, pd.DataFrame({"code": ["000001"]}), table="naver_research_reports",
                                   date_col="write_date", start=None, end=None)
