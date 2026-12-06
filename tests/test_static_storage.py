"""storage 오류·환경 경로 — .env 옵트인, 기본 DB, sqlite 실패, 인자 검증, market_cap_asof 결측. 로컬 sqlite 만."""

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
    con.execute("INSERT INTO daily_bars(code, date, close) VALUES ('A', '2026-01-05', NULL)")
    con.commit()
    assert market_cap_asof(con, "A", "2026-01-02") is None  # 그날 봉 없음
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
