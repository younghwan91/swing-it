"""storage 오류·환경 경로 — .env 옵트인, 기본 DB, sqlite 실패, 인자 검증, market_cap_asof 결측·원 종가·as-of. 로컬 sqlite 만."""

from __future__ import annotations

import os
import sqlite3

import pandas as pd
import pytest

from swing_it.storage import (
    _is_pg,
    connect,
    db_default,
    default_db_path,
    load_env_db,
    market_cap_asof,
    market_cap_asof_bulk,
    read_earnings,
    read_shares_outstanding,
)


@pytest.fixture
def no_env(monkeypatch, tmp_path):
    """KR_QUANT_DB 를 비우고(끝나면 원래대로 되돌린다) 빈 작업 디렉터리로 옮긴다."""
    monkeypatch.setenv("KR_QUANT_DB", "")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_load_env_db_prefers_the_environment(no_env, monkeypatch):
    monkeypatch.setenv("KR_QUANT_DB", "postgresql://env/db")
    (no_env / ".env").write_text("KR_QUANT_DB=postgresql://file/db\n", encoding="utf-8")
    assert load_env_db() == "postgresql://env/db"


def test_load_env_db_without_env_or_file_is_empty(no_env):
    assert load_env_db() == ""


def test_load_env_db_reads_and_exports_a_quoted_value(no_env):
    (no_env / ".env").write_text('OTHER=1\nKR_QUANT_DB = "postgresql://file/db"\n', encoding="utf-8")
    assert load_env_db() == "postgresql://file/db"
    assert os.environ["KR_QUANT_DB"] == "postgresql://file/db"


def test_load_env_db_needs_the_exact_name(no_env):
    """접두가 같은 다른 변수(관리자 DSN 등)를 집으면 엉뚱한 DB 에 붙는다(감사 L7)."""
    (no_env / ".env").write_text("KR_QUANT_DB_ADMIN=postgresql://admin/db\nexport KR_QUANT_DB=postgresql://file/db\n",
                                 encoding="utf-8")
    assert load_env_db() == "postgresql://file/db"


def test_load_env_db_skips_an_empty_assignment(no_env):
    (no_env / ".env").write_text("KR_QUANT_DB=\n", encoding="utf-8")
    assert load_env_db() == ""
    assert os.environ["KR_QUANT_DB"] == ""


def test_db_default_falls_back_to_local_sqlite_and_never_reads_dotenv(no_env):
    (no_env / ".env").write_text("KR_QUANT_DB=postgresql://file/db\n", encoding="utf-8")
    assert db_default() == str(default_db_path())


def test_db_default_uses_the_environment(no_env, monkeypatch):
    monkeypatch.setenv("KR_QUANT_DB", "postgresql://env/db")
    assert db_default() == "postgresql://env/db"


def test_default_db_path_is_repo_data_file():
    p = default_db_path()
    assert p.name == "swing_it.db" and p.parent.name == "data"


def test_connect_creates_missing_dirs_and_is_reopenable(tmp_path):
    path = tmp_path / "a" / "b" / "x.db"
    con = connect(path)
    assert path.exists() and con.row_factory is sqlite3.Row
    assert not _is_pg(con)
    con.close()
    con = connect(str(path))  # 두 번째 init_db 도 죽지 않는다(IF NOT EXISTS·빠진 열 없음)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"earnings", "shares_outstanding_history", "delisted_stocks"} <= tables
    con.close()


def test_connect_to_a_directory_raises_sqlite_error(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        connect(tmp_path)


def test_is_pg_is_true_for_any_non_sqlite_connection():
    assert _is_pg(object())


def test_read_earnings_refuses_all_versions_with_asof(tmp_path):
    con = connect(tmp_path / "e.db")
    with pytest.raises(ValueError, match="all_versions"):
        read_earnings(con, all_versions=True, asof="2026-01-01")
    con.close()


def test_market_cap_asof_missing_bar_or_null_close_is_none(tmp_path):
    con = connect(tmp_path / "m.db")
    con.execute("INSERT INTO shares_outstanding_history(code, date, shares_outstanding) VALUES ('A', '2026-01-01', 100)")
    con.execute("INSERT INTO supply_demand(code, date, close) VALUES ('A', '2026-01-05', NULL)")
    con.commit()
    assert market_cap_asof(con, "A", "2026-01-02") is None  # 그날 원 종가 없음
    assert market_cap_asof(con, "A", "2026-01-05") is None  # 종가 NULL
    con.close()


def test_market_cap_asof_bulk_empty_and_non_iso_dates(tmp_path):
    con = connect(tmp_path / "b.db")
    empty = pd.DataFrame({"code": pd.Series([], dtype=str), "date": pd.Series([], dtype=str)}, index=pd.Index([], dtype=int))
    got = market_cap_asof_bulk(con, empty)
    assert len(got) == 0 and got.dtype == float
    # 날짜로 읽히지만 'YYYY-MM-DD' 정확 일치가 불가능한 형식 → 조회 없이 전부 NaN, 인덱스 유지
    odd = pd.DataFrame({"code": ["A", "B"], "date": ["20260105", "20260106"]}, index=[7, 9])
    got = market_cap_asof_bulk(con, odd)
    assert list(got.index) == [7, 9] and got.isna().all()
    con.close()


# --- 시총 = 원 종가 × 그날 알던 주식수 (#20) -------------------------------------------------------------------


def _kd_db():
    """Postgres 모양의 최소 표 — ``knowledge_date`` 열이 있고 같은 기준일에 여러 판을 둘 수 있다(로컬 SCHEMA 에는 그 열이 없다)."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE supply_demand (code TEXT, date TEXT, close INTEGER, source TEXT)")
    con.execute("CREATE TABLE shares_outstanding_history "
                "(code TEXT, date TEXT, shares_outstanding INTEGER, knowledge_date TEXT)")
    return con


def test_market_cap_uses_raw_close_not_adjusted_daily_bars(tmp_path):
    """분할 종목: daily_bars 는 키움 수정주가라 분할 전 종가가 1/10 이다. 시총은 원 종가(supply_demand)로 낸다."""
    con = connect(tmp_path / "split.db")
    # 2026-03-02 에 1주 → 10주 분할. 주식수는 분할 전 100만, 뒤 1,000만.
    con.executemany("INSERT INTO shares_outstanding_history(code, date, shares_outstanding) VALUES (?, ?, ?)",
                    [("S", "2026-01-01", 1_000_000), ("S", "2026-03-02", 10_000_000)])
    con.executemany("INSERT INTO daily_bars(code, date, close) VALUES (?, ?, ?)",
                    [("S", "2026-02-02", 5_000), ("S", "2026-03-03", 5_100)])  # 수정주가: 분할 전 값이 1/10
    con.executemany("INSERT INTO supply_demand(code, date, close) VALUES (?, ?, ?)",
                    [("S", "2026-02-02", -50_000), ("S", "2026-03-03", 5_100)])  # 원 종가. 키움은 등락 부호를 붙인다
    con.commit()
    assert market_cap_asof(con, "S", "2026-02-02") == 50_000 * 1_000_000  # daily_bars 였으면 1/10
    assert market_cap_asof(con, "S", "2026-03-03") == 5_100 * 10_000_000
    ask = pd.DataFrame({"code": ["S", "S"], "date": ["2026-02-02", "2026-03-03"]})
    assert market_cap_asof_bulk(con, ask).tolist() == [50_000 * 1_000_000, 5_100 * 10_000_000]
    con.close()


def test_market_cap_ignores_shares_known_after_the_date():
    """같은 기준일의 정정판·늦게 접수된 DART 행은 알게 된 날(knowledge_date) 전에는 쓰지 않는다. 단건과 벌크가 같다."""
    con = _kd_db()
    con.executemany("INSERT INTO supply_demand(code, date, close) VALUES (?, ?, ?)",
                    [("K", d, 1_000) for d in ("2025-12-15", "2026-02-02", "2026-03-03", "2026-04-02")])
    con.executemany("INSERT INTO shares_outstanding_history VALUES (?, ?, ?, ?)", [
        ("K", "2025-12-01", 50, None),           # 키움 스냅숏 — knowledge_date 없음 = 기준일에 안다
        ("K", "2026-01-01", 100, "2026-01-05"),  # 같은 기준일의 첫 판
        ("K", "2026-01-01", 150, None),          # 같은 기준일의 NULL 판 — 알려진 판이 있으면 뒤로 밀린다
        ("K", "2026-01-01", 200, "2026-03-01"),  # 같은 기준일의 정정판 — 3월에야 안다
        ("K", "2026-02-01", 300, "2026-04-01"),  # 기준일은 더 최근이지만 4월에야 접수된 DART
    ])
    con.commit()
    # 옛 정의(date 만 본다)는 2026-02-02 에 300 을 골랐다 — 4월에 알게 될 값이다.
    expect = {"2025-12-15": 50_000, "2026-02-02": 100_000, "2026-03-03": 200_000, "2026-04-02": 300_000}
    for day, cap in expect.items():
        assert market_cap_asof(con, "K", day) == cap, day
    ask = pd.DataFrame({"code": ["K"] * len(expect), "date": list(expect)})
    assert market_cap_asof_bulk(con, ask).tolist() == list(expect.values())
    con.close()


def test_market_cap_bulk_equals_single_with_knowledge_dates():
    """여러 종목·날짜·0주·결측에서 벌크가 단건 정의와 행마다 같다(knowledge_date 가 있는 표)."""
    import numpy as np

    con = _kd_db()
    rng = np.random.default_rng(1)
    days = [d.date().isoformat() for d in pd.bdate_range("2026-01-01", periods=40)]
    codes = [f"{i:06d}" for i in range(8)]
    for c in codes:
        con.executemany("INSERT INTO supply_demand(code, date, close) VALUES (?, ?, ?)",
                        [(c, d, int(rng.choice([-1, 1]) * rng.integers(1_000, 90_000))) for d in days if rng.random() < 0.85])
        for d in sorted(rng.choice(days, 5, replace=False)):
            lag = int(rng.choice([-1, 0, 3, 30]))  # -1 = NULL(기준일에 안다), 30 = 창 끝 뒤에야 안다
            kd = None if lag < 0 else (pd.Timestamp(str(d)) + pd.Timedelta(days=lag)).date().isoformat()
            con.execute("INSERT INTO shares_outstanding_history VALUES (?, ?, ?, ?)",
                        (c, d, int(rng.choice([0, 5_000_000, 12_345_678])), kd))
    con.commit()
    ask = pd.DataFrame({"code": rng.choice(codes + ["999999"], 200), "date": rng.choice(days + ["2025-12-31"], 200)})
    single = np.array([np.nan if v is None else float(v)
                       for v in (market_cap_asof(con, c, d) for c, d in zip(ask["code"], ask["date"]))])
    np.testing.assert_array_equal(market_cap_asof_bulk(con, ask).to_numpy(), single)
    assert np.isfinite(single).sum() > 30  # 표본이 실제로 값을 담는다
    con.close()


def test_market_cap_rejects_aftermarket_dates(tmp_path):
    """2026-09-14~ 원 종가는 애프터마켓 통합가다 — read_prices 의 check_price_end 와 같은 날짜에서 거부한다."""
    from swing_it.pipeline.checks import CheckError

    con = connect(tmp_path / "am.db")
    with pytest.raises(CheckError):
        market_cap_asof(con, "A", "2026-09-14")
    with pytest.raises(CheckError):
        market_cap_asof_bulk(con, pd.DataFrame({"code": ["A", "A"], "date": ["2026-09-11", "2026-09-14"]}))
    assert market_cap_asof(con, "A", "2026-09-11") is None  # 그 전날은 받는다(행이 없어 결측)
    con.close()


def test_read_shares_outstanding_works_on_sqlite(tmp_path):
    """주식수 정문은 IN (…) 자리표시자라 sqlite 에서도 돈다(예전 sw-pead 의 = ANY(%s) 는 Postgres 전용 — 감사 L4)."""
    con = connect(tmp_path / "sh.db")  # 로컬 스키마 — knowledge_date 열이 없다
    con.executemany("INSERT INTO shares_outstanding_history(code, date, shares_outstanding) VALUES (?, ?, ?)",
                    [("A", "2026-01-01", 10), ("A", "2026-02-01", 0), ("B", "2026-01-01", 20), ("C", "2026-01-01", 30)])
    con.commit()
    got = read_shares_outstanding(con, ["A", "B"])
    assert list(got.columns) == ["code", "date", "shares_outstanding"]  # 주식수가 마지막 열(market_cap_panel 이 그렇게 읽는다)
    rows = sorted((c, d, int(s)) for c, d, s in zip(got["code"], got["date"], got["shares_outstanding"]))
    assert rows == [("A", "2026-01-01", 10), ("A", "2026-02-01", 0), ("B", "2026-01-01", 20)]  # 0 행도 준다, C 는 안 준다
    kd = read_shares_outstanding(con, ["A"], knowledge_date=True)
    assert list(kd.columns) == ["code", "date", "knowledge_date", "shares_outstanding"]
    assert kd["knowledge_date"].isna().all()  # 열이 없는 표는 전부 "기준일에 안다"
    assert read_shares_outstanding(con, []).empty
    con.close()

    raw = _kd_db()
    raw.executemany("INSERT INTO shares_outstanding_history VALUES (?, ?, ?, ?)",
                    [("A", "2026-01-01", 10, "2026-01-05"), ("A", "2026-02-01", 20, None)])
    kd = read_shares_outstanding(raw, ["A"], knowledge_date=True).sort_values("date")
    assert kd["knowledge_date"].iloc[0] == "2026-01-05" and pd.isna(kd["knowledge_date"].iloc[1])
    raw.close()
