"""``read_earnings`` — 정정공시 버전 중 as-of 한 건만 고르는지.

``earnings``는 PK에 ``knowledge_date``가 들어가 정정본이 새 행으로 쌓인다. 읽는 쪽이
그냥 ``SELECT * FROM earnings``를 하면 (code, period)당 행이 여럿이 되어 하류 패널이
조용히 중복된다 — 터지지 않고 수치만 틀리는 종류라 테스트로 못박는다.
"""

from __future__ import annotations

import pytest

from swing_it.storage import connect, read_earnings

FIRST = ("000020", "2026Q1", "2026-05-15", "2026-05-15", 100.0, 90.0, 1.0, 1.0, 1.0, 1.0)
RESTATED = ("000020", "2026Q1", "2026-05-15", "2026-08-13", 111.0, 90.0, 1.0, 1.0, 1.0, 1.0)
OTHER = ("000030", "2026Q1", "2026-05-16", "2026-05-16", 200.0, 180.0, 1.0, 1.0, 1.0, 1.0)


@pytest.fixture
def con():
    c = connect(":memory:")   # row_factory + init_db(SCHEMA) 까지 해준다
    c.executemany("INSERT INTO earnings VALUES (?,?,?,?,?,?,?,?,?,?)", [FIRST, RESTATED, OTHER])
    yield c
    c.close()


def test_restatement_is_a_new_row_not_an_overwrite(con):
    """스키마 전제: 같은 (code, period)에 버전 2개가 공존한다."""
    n = con.execute(
        "SELECT count(*) FROM earnings WHERE code='000020' AND period='2026Q1'"
    ).fetchone()[0]
    assert n == 2


def test_read_earnings_returns_one_row_per_key(con):
    df = read_earnings(con)
    assert len(df) == 2
    assert not df.duplicated(["code", "period"]).any()


def test_asof_before_restatement_returns_original_figure(con):
    """백테스트가 2026-06-01을 돌 때 8월 정정본을 보면 룩어헤드다."""
    df = read_earnings(con, asof="2026-06-01")
    assert float(df.loc[df["code"] == "000020", "netinc"].iloc[0]) == 100.0
    assert not df.duplicated(["code", "period"]).any()


def test_asof_after_restatement_returns_restated_figure(con):
    df = read_earnings(con, asof="2026-08-13")
    assert float(df.loc[df["code"] == "000020", "netinc"].iloc[0]) == 111.0


def test_asof_none_is_latest_known(con):
    df = read_earnings(con)
    assert float(df.loc[df["code"] == "000020", "netinc"].iloc[0]) == 111.0


def test_asof_before_any_filing_is_empty(con):
    assert read_earnings(con, asof="2019-01-01").empty


def test_unversioned_key_is_unaffected_by_asof(con):
    """정정 이력이 없는 종목은 어느 as-of에서도 같은 값이어야 한다."""
    for asof in (None, "2026-06-01", "2026-08-13"):
        df = read_earnings(con, asof=asof)
        assert float(df.loc[df["code"] == "000030", "netinc"].iloc[0]) == 200.0


def test_init_db_upgrades_a_pre_migration_sqlite_file(tmp_path):
    """마이그레이션 이전에 만들어진 로컬 sqlite 파일도 열려야 한다.

    ``CREATE TABLE IF NOT EXISTS`` 는 기존 테이블을 고치지 않으므로 컬럼이 없는 채로
    남는데, 새 인덱스(idx_earnings_asof)가 knowledge_date 를 참조해 init_db 가 통째로
    죽었다 — Postgres 없이 쓰는 경로가 막힌다(실측).
    """
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE earnings (code TEXT, period TEXT, avail_date TEXT, netinc REAL,
                               PRIMARY KEY (code, period));
        CREATE TABLE daily_bars (code TEXT, date TEXT, close INTEGER,
                                 PRIMARY KEY (code, date));
    """)
    old.commit()
    old.close()

    con = connect(path)          # init_db 가 여기서 죽으면 안 된다
    for table, col in (("earnings", "knowledge_date"), ("daily_bars", "source")):
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        assert col in cols, f"{table}.{col} 가 채워져야 한다"
    con.close()


def test_all_versions_until_drops_rows_after_ceiling_in_sql(con):
    """``until`` 은 avail·knowledge 둘 다 상한 이하인 행만 읽는다(정정본 08-13 은 빠진다)."""
    df = read_earnings(con, all_versions=True, until="2026-05-15",
                       cols=("code", "period", "knowledge_date"))
    assert list(zip(df["code"], df["knowledge_date"])) == [("000020", "2026-05-15")]
    full = read_earnings(con, all_versions=True)
    assert len(full) == 3


def test_until_requires_all_versions(con):
    with pytest.raises(ValueError):
        read_earnings(con, until="2026-05-15")


def test_sqlite_keeps_migrated_rows_with_null_knowledge_date(tmp_path):
    """#26 L1: 마이그레이션이 붙인 knowledge_date 는 옛 행에서 NULL 이다. Postgres 의 DISTINCT ON 은
    그 행을 남기는데 sqlite 의 ``= MAX(...)`` 는 ``NULL = NULL`` 이 참이 아니라 키를 통째로 버렸다."""
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE earnings (code TEXT, period TEXT, avail_date TEXT, netinc REAL, "
                "PRIMARY KEY (code, period))")
    old.execute("INSERT INTO earnings VALUES ('000020', '2025Q4', '2026-03-31', 7.0)")
    old.commit()
    old.close()

    con = connect(path)                       # knowledge_date 열이 NULL 로 붙는다
    cols = ("code", "period", "netinc")
    df = read_earnings(con, cols=cols)
    assert list(df["netinc"]) == [7.0]
    # asof 상한은 두 백엔드 모두 NULL 버전을 뺀다(NULL <= x 는 참이 아니다).
    assert read_earnings(con, asof="2026-06-01", cols=cols).empty
    con.close()


def test_sqlite_ranks_null_knowledge_date_like_postgres_distinct_on(monkeypatch):
    """#26 L1: sqlite 분기는 Postgres 의 ``ORDER BY ... knowledge_date DESC``(NULLS FIRST 기본) 를 흉내 낸다.

    두 백엔드의 실제 스키마(PK 에 knowledge_date)에서는 NULL 과 날짜 버전이 섞일 수 없지만, 섞여도 같은 행을
    고르도록 고정한다. Postgres 쪽 정렬을 바꾸면(NULLS LAST 등) 이 시험이 sqlite 분기도 고치라고 알린다.
    """
    import sqlite3

    import pandas as pd

    c = sqlite3.connect(":memory:")           # 일부러 PK·NOT NULL 없는 표
    c.execute("CREATE TABLE earnings (code TEXT, period TEXT, avail_date TEXT, knowledge_date TEXT, netinc REAL)")
    c.executemany("INSERT INTO earnings VALUES (?,?,?,?,?)", [
        ("A", "2025Q4", "2026-03-31", None, 1.0),
        ("A", "2025Q4", "2026-03-31", "2026-03-31", 2.0),
        ("A", "2025Q4", "2026-03-31", "2026-05-01", 3.0),
    ])
    cols = ("code", "period", "netinc")
    assert list(read_earnings(c, cols=cols)["netinc"]) == [1.0]               # NULLS FIRST
    assert list(read_earnings(c, asof="2026-04-01", cols=cols)["netinc"]) == [2.0]
    assert list(read_earnings(c, asof="2026-06-01", cols=cols)["netinc"]) == [3.0]
    c.close()

    seen = []

    def capture(sql, con, params=None):
        seen.append(sql)
        return pd.DataFrame()

    monkeypatch.setattr(pd, "read_sql_query", capture)
    read_earnings(object(), cols=cols)       # sqlite3.Connection 이 아니면 Postgres 분기
    assert "ORDER BY code, period, knowledge_date DESC" in seen[0]
    assert "NULLS" not in seen[0]            # Postgres 기본 = DESC NULLS FIRST
