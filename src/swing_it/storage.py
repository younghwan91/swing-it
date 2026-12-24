"""Storage layer (read side) — sqlite or Postgres/TimescaleDB.

Collectors (and their write-side upsert helpers) now live in
quant-airflow/collectors/storage.py — an intentionally independent copy,
not a shared package. This module keeps only what strategies/features read:
``connect()``/``default_db_path()`` (also used for the local sqlite dev
fallback) and ``market_cap_asof()``/``market_cap_asof_bulk()``.
``connect()`` dispatches on the connection string: a
``postgresql://``/``postgres://`` DSN opens Postgres (psycopg2, imported
lazily so sqlite-only use never needs it installed) in a read-only session
unless the caller passes ``readonly=False``; anything else opens a local
sqlite file exactly as before.
"""

from __future__ import annotations

import os
import contextlib
import re
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from swing_it.settings import ENV_KR_QUANT_DB, PG_CONNECT_TIMEOUT_S, load_settings

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import numpy as np
    import pandas as pd

_PG_PREFIXES = ("postgresql://", "postgres://")
#: 날짜 열을 문자열로 바꾼 모양 — market_cap_asof[_bulk] 의 (code, date) 정확 일치 키.
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def load_env_db() -> str:
    """**명시적 opt-in** — CWD 의 ``.env`` 에서 KR_QUANT_DB 를 읽어 환경에 실어준다.

    러너마다 복붙돼 있던 .env 파서의 유일한 본체다. 부르는 쪽이 명시적으로 부를 때만
    동작한다 — :func:`db_default` 는 이걸 부르지 않는다. 그래야 KR_QUANT_DB 를
    export 하지 않은 셸이 여전히 로컬 sqlite 폴백을 **보장**받는다(공유 운영 DB 로
    조용히 붙어버리면 안 된다).

    값을 ``os.environ`` 에 되실어 이후 ``db_default()`` 와 하위 프로세스가 본다.
    설정된 게 없으면 ``""``.

    Returns:
        KR_QUANT_DB 값(환경 변수 우선, 없으면 CWD ``.env``). 둘 다 없으면 ``""``.
    """
    v = load_settings().kr_quant_db
    if v:
        return v
    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.removeprefix("export ").partition("=")
            if sep and name.strip() == ENV_KR_QUANT_DB:  # 접두 일치면 KR_QUANT_DB_ADMIN= 같은 줄이 DSN 이 된다
                v = value.strip().strip('"').strip("'")
                if v:
                    os.environ[ENV_KR_QUANT_DB] = v
                    return v
    return ""


def db_default() -> str:
    """CLI ``--db`` flag default: ``KR_QUANT_DB`` env var if set, else local sqlite.

    Lets an analysis-only checkout point at the shared TimescaleDB once (via
    ``.env``/``export KR_QUANT_DB=postgresql://...``) instead of passing
    ``--db`` on every command. ``.env`` 을 스스로 읽지는 않는다 — :func:`load_env_db`
    를 명시적으로 부른 호출자만 그 경로를 탄다.

    Returns:
        ``KR_QUANT_DB`` DSN, or the local sqlite path from :func:`default_db_path` as a string.
    """
    return load_settings().kr_quant_db or str(default_db_path())

# ka10059 (투자자기관별종목별) net-buy fields → DB columns.
# Order matters: it defines the column order for ``supply_demand`` inserts.
INVESTOR_COLUMNS: dict[str, str] = {
    "individual": "ind_invsr",   # 개인
    "foreign_": "frgnr_invsr",   # 외국인
    "institution": "orgn",       # 기관계
    "fnnc_invt": "fnnc_invt",    # 금융투자
    "insrnc": "insrnc",          # 보험
    "invtrt": "invtrt",          # 투신
    "bank": "bank",              # 은행
    "penfnd_etc": "penfnd_etc",  # 연기금 등
    "samo_fund": "samo_fund",    # 사모펀드
    "natn": "natn",              # 국가
    "etc_corp": "etc_corp",      # 기타법인
}

_INVESTOR_COL_DDL = ",\n            ".join(f"{c} INTEGER" for c in INVESTOR_COLUMNS)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS stocks (
    code   TEXT PRIMARY KEY,
    name   TEXT,
    market TEXT,
    sector TEXT,
    kind   TEXT
);
CREATE TABLE IF NOT EXISTS supply_demand (
    code         TEXT NOT NULL,
    date         TEXT NOT NULL,
    close        INTEGER,
    flu_rt       REAL,
    acc_trde_qty INTEGER,
    {_INVESTOR_COL_DDL},
    -- kiwoom = 11개 분류 전체. naver = 폐지 종목 부분 백필(기관·외국인 순매매만,
    -- 나머지는 NULL — 0 은 '순매매 없음'이고 NULL 은 '모름'이라 구분해야 한다).
    -- 외국인 정의도 다르다: 네이버 값은 4개 분류 합이 0이 되도록 맞춘 수치다.
    source       TEXT NOT NULL DEFAULT 'kiwoom',
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_sd_date ON supply_demand(date);
-- source: 'kiwoom' = 상장 종목(ka10081, trade_value 는 보고된 거래대금),
--         'naver'  = 상장폐지 종목 백필(siseJson, trade_value 는 close*volume/1e6
--                    근사 — 실측 오차 중앙값 0.7%, p95 3.6%).
-- 폐지 종목이 이 테이블에 들어오는 이유는 생존편향 때문이다: 수집 소스가 현재 상장
-- 종목만 돌려주므로, 그냥 두면 백테스트가 살아남은 회사만 보고 성적을 잰다.
CREATE TABLE IF NOT EXISTS daily_bars (
    code        TEXT NOT NULL,
    date        TEXT NOT NULL,
    open        INTEGER,
    high        INTEGER,
    low         INTEGER,
    close       INTEGER,
    volume      INTEGER,
    trade_value INTEGER,
    source      TEXT NOT NULL DEFAULT 'kiwoom',
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_db_date ON daily_bars(date);
CREATE TABLE IF NOT EXISTS short_selling (
    code            TEXT NOT NULL,
    date            TEXT NOT NULL,
    close           INTEGER,
    volume          INTEGER,
    short_qty       INTEGER,   -- 당일 공매도 수량 (shrts_qty)
    short_balance   INTEGER,   -- 공매도 잔고 수량 (ovr_shrts_qty)
    short_ratio     REAL,      -- 공매도 비중 % (trde_wght)
    short_avg_price INTEGER,   -- 공매도 평균가 (shrts_avg_pric)
    short_value     INTEGER,   -- 공매도 거래대금 (shrts_trde_prica)
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_ss_date ON short_selling(date);
CREATE TABLE IF NOT EXISTS credit_balance (
    code        TEXT NOT NULL,
    date        TEXT NOT NULL,
    close       INTEGER,
    new_qty     INTEGER,   -- 신규 신용매수 (new)
    repay_qty   INTEGER,   -- 상환 (rpya)
    balance_qty INTEGER,   -- 신용잔고 수량 (remn)
    balance_amt INTEGER,   -- 신용잔고 금액 (amt)
    balance_rt  REAL,      -- 신용잔고율 % (remn_rt)
    credit_rt   REAL,      -- 신용비율 % (shr_rt)
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_cb_date ON credit_balance(date);
CREATE TABLE IF NOT EXISTS sector_index (
    code        TEXT NOT NULL,  -- 업종코드 (001=KOSPI 종합, 101=KOSDAQ 종합 등)
    name        TEXT,
    date        TEXT NOT NULL,
    open        INTEGER,
    high        INTEGER,
    low         INTEGER,
    close       INTEGER,
    volume      INTEGER,
    trade_value INTEGER,
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_si_date ON sector_index(date);
CREATE TABLE IF NOT EXISTS shares_outstanding_history (
    code               TEXT NOT NULL,
    date               TEXT NOT NULL,
    shares_outstanding INTEGER,  -- sqlite INTEGER is dynamically 64-bit already;
    PRIMARY KEY (code, date)     -- Postgres side (init_timescale.sql) must use BIGINT, not INTEGER(32bit) — 삼성전자(58억주) overflows it
);
CREATE INDEX IF NOT EXISTS idx_sh_date ON shares_outstanding_history(date);
-- 정정공시는 기존 행을 덮어쓰지 않고 새 버전으로 쌓인다(PK에 knowledge_date 포함).
-- 그래서 (code, period)당 행이 여럿일 수 있다 — 읽는 쪽은 반드시 as-of로 한 버전만
-- 골라야 하며, 그냥 SELECT 하면 패널이 조용히 중복된다. swing_it.storage.read_earnings()
-- 를 쓸 것.
CREATE TABLE IF NOT EXISTS earnings (
    code            TEXT NOT NULL,
    period          TEXT NOT NULL,   -- e.g. '2020Q1'
    avail_date      TEXT,            -- lookahead-safe availability date (period-end + filing lag)
    knowledge_date  TEXT NOT NULL,   -- 이 값을 알게 된 날(수집일) — 정정공시는 새 행
    netinc          REAL,
    netinc_prior    REAL,
    revenue         REAL,
    revenue_prior   REAL,
    op_income       REAL,
    op_income_prior REAL,
    PRIMARY KEY (code, period, knowledge_date)
);
CREATE INDEX IF NOT EXISTS idx_earnings_avail_date ON earnings(avail_date);
CREATE INDEX IF NOT EXISTS idx_earnings_asof ON earnings(code, period, knowledge_date DESC);
CREATE TABLE IF NOT EXISTS consensus (
    code         TEXT NOT NULL,
    date         TEXT NOT NULL,   -- 스냅샷 수집일 (오늘)
    target_mean  REAL,            -- 목표주가 평균
    recomm_mean  REAL,            -- 투자의견 평균 (1~5, 5=강력매수)
    base_date    TEXT,            -- 컨센서스 기준일(네이버 createDate)
    fwd_eps      REAL,            -- 향후 컨센서스 EPS
    prev_eps     REAL,            -- 직전 확정 EPS
    est_year     TEXT,            -- fwd_eps가 가리키는 연도(예: '202612')
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_consensus_date ON consensus(date);
CREATE TABLE IF NOT EXISTS daily_bars_adjusted (
    code        TEXT NOT NULL,
    date        TEXT NOT NULL,
    open        REAL,   -- price_adjust.adjust_prices()의 back-adjust 배수 적용 후이므로
    high        REAL,   -- daily_bars(원자료, INTEGER)와 달리 REAL — 분할비율이 실수라 정수로
    low         REAL,   -- 안 떨어짐(예: 1주→4주 분할이면 종가가 1/4배가 됨)
    close       REAL,
    volume      INTEGER,      -- 기본은 미조정 원본 거래량 그대로(adjust_volume=False)
    trade_value INTEGER,      -- 거래대금은 가격조정과 무관(가격×수량이 아니라 원 보고값)
    source      TEXT NOT NULL DEFAULT 'kiwoom',  -- daily_bars.source 전파(근사 거래대금 식별)
    PRIMARY KEY (code, date)
);
CREATE INDEX IF NOT EXISTS idx_dba_date ON daily_bars_adjusted(date);
-- 네이버 투자자 동향(m.stock API). 상장·폐지 종목이 **같은 정의**다 — supply_demand 처럼
-- 상장=키움·폐지=네이버로 원천이 갈리지 않는다. 순매수는 수량(주), 보유율은 %.
CREATE TABLE IF NOT EXISTS naver_investor_trend (
    code               TEXT NOT NULL,
    date               TEXT NOT NULL,
    close              INTEGER,
    volume             INTEGER,
    foreign_hold_ratio REAL,
    foreign_net        INTEGER,
    institution_net    INTEGER,
    individual_net     INTEGER,
    source             TEXT,
    PRIMARY KEY (code, date)
);
-- 네이버 증권사 리포트. write_date 에 시각이 없다 — 다음 거래일부터 쓴다. prev_goal_price 는 비어 있다(2026-11 실측).
CREATE TABLE IF NOT EXISTS naver_research_reports (
    research_id     INTEGER PRIMARY KEY,
    code            TEXT,
    broker          TEXT,
    write_date      TEXT,
    goal_price      INTEGER,
    prev_goal_price INTEGER,
    opinion         TEXT,
    source          TEXT
);
CREATE TABLE IF NOT EXISTS delisted_stocks (
    code            TEXT NOT NULL,
    name            TEXT,
    market          TEXT,
    last_trade_date TEXT,   -- daily_bars 기준 마지막 거래일(상장폐지일 근사), 이력 없으면 NULL
    PRIMARY KEY (code)
);
"""


def default_db_path() -> Path:
    """Default DB location: ``<repo>/data/swing_it.db`` (gitignored).

    Returns:
        Absolute path of the local sqlite file (it may not exist yet).
    """
    return Path(__file__).resolve().parents[2] / "data" / "swing_it.db"


def connect(db_path: str | Path | None = None, *, readonly: bool = True) -> Any:
    """Open a connection with row access.

    ``db_path`` starting with ``postgresql://``/``postgres://`` opens Postgres
    (e.g. TimescaleDB) via psycopg2. Anything else is treated as a sqlite file
    path (default: ``<repo>/data/swing_it.db``, dirs created as needed).

    The Postgres session is **read-only by default** — the DB is the shared
    production ``kr_quant``. Writers say so explicitly with ``readonly=False``
    (``price_adjust --rebuild-db``, ``news.judgments_db.connect_db``). The
    connection attempt gives up after
    :data:`swing_it.settings.PG_CONNECT_TIMEOUT_S` seconds.

    Args:
        db_path: Postgres DSN, sqlite file path, or ``None`` for :func:`default_db_path`.
        readonly: Postgres only — ``set_session(readonly=...)``. The sqlite path
            ignores it: a local dev file that :func:`init_db` must be able to write.

    Returns:
        A psycopg2 connection for a DSN; otherwise a ``sqlite3.Connection`` with
        ``sqlite3.Row`` rows and the schema applied by :func:`init_db`.

    Raises:
        ImportError: A Postgres DSN was given but psycopg2 is not installed.
    """
    if isinstance(db_path, str) and db_path.startswith(_PG_PREFIXES):
        try:
            import psycopg2  # noqa: PLC0415 — optional dep, only needed for this path
        except ImportError as e:
            raise ImportError("Postgres 접속에는 psycopg2 가 필요하다 — `uv run --extra pg …` 로 돌리거나 "
                              "`uv pip install -e '.[pg]'` 로 깐다") from e

        con = psycopg2.connect(db_path, connect_timeout=PG_CONNECT_TIMEOUT_S)
        con.set_session(readonly=readonly)
        # Schema (tables, hypertables, compression policy) is provisioned by
        # quant-airflow/sql/init_timescale.sql, not here — init_db() only
        # applies to the sqlite path.
        return con

    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    init_db(con)
    return con


# 기존 sqlite 파일에 나중에 추가된 컬럼 — {테이블: [(컬럼, DDL 조각)]}.
# ``CREATE TABLE IF NOT EXISTS`` 는 이미 있는 테이블을 고치지 않으므로, 마이그레이션
# 이전에 만들어진 로컬 DB 는 컬럼이 없는 채로 남는다. 그 상태에서 새 인덱스
# (idx_earnings_asof 는 knowledge_date 를 참조)를 만들면 init_db 가 통째로 죽는다 —
# Postgres 없이 쓰는 경로가 막힌다(실측). Postgres 쪽은 sql/migrations/ 가 담당한다.
_SQLITE_ADDED_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "earnings": [("knowledge_date", "TEXT")],
    "daily_bars": [("source", "TEXT NOT NULL DEFAULT 'kiwoom'")],
    "daily_bars_adjusted": [("source", "TEXT NOT NULL DEFAULT 'kiwoom'")],
    "supply_demand": [("source", "TEXT NOT NULL DEFAULT 'kiwoom'")],
}


def _add_missing_columns(con: sqlite3.Connection) -> None:
    """기존 파일에 빠진 컬럼을 채운다. 새 파일에는 no-op.

    Args:
        con: 로컬 sqlite 연결. :data:`_SQLITE_ADDED_COLUMNS` 의 컬럼을 ``ALTER TABLE`` 로 붙이고 커밋한다.
    """
    for table, cols in _SQLITE_ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}  # noqa: S608 — 모듈 상수
        if not have:
            continue                      # 테이블 자체가 없다 = 새 DB, SCHEMA 가 만든다
        for name, ddl in cols:
            if name not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")  # noqa: S608 — 모듈 상수
    con.commit()


def init_db(con: sqlite3.Connection) -> None:
    """Apply the sqlite schema: add late columns to old files, then run :data:`SCHEMA`.

    Postgres schema is provisioned by quant-airflow, so this is sqlite-only.

    Args:
        con: Local sqlite connection. Committed on return.
    """
    _add_missing_columns(con)
    con.executescript(SCHEMA)
    con.commit()


def _is_pg(con: Any) -> bool:
    """Whether ``con`` is a Postgres connection (anything that is not ``sqlite3.Connection``).

    Args:
        con: Open DB connection.

    Returns:
        ``True`` for psycopg2 (``%s`` placeholders), ``False`` for sqlite (``?``).
    """
    return not isinstance(con, sqlite3.Connection)


# swing_it.price_adjust.rebuild_adjusted_table() writes daily_bars_adjusted —
# the one write path kept here (not moved to quant-airflow) because
# price_adjust.py's split-detection logic is imported in-process by the backtest
# strategies, so the module as a whole stays in swing-it;
# weekly_price_adjust.py's DAG task still invokes it via
# `python -m swing_it.price_adjust --rebuild-db` (PYTHONPATH-based, no pip
# install needed) rather than through quant-airflow/collectors.
DAILY_BAR_COLUMNS: list[str] = [
    "code", "date", "open", "high", "low", "close", "volume", "trade_value",
]


def _upsert(
    con: Any,
    table: str,
    cols: list[str],
    records: Iterable[tuple],
    *,
    pk_cols: tuple[str, ...] = ("code", "date"),
    n: int | None = None,
) -> int:
    """Upsert ``records`` into ``table`` — ``execute_values`` on Postgres, ``INSERT OR REPLACE`` on sqlite.

    Args:
        con: Open connection (sqlite3 or psycopg2). Committed on success.
        table: Target table name (module constant, not user input).
        cols: Column names, in the order of each record tuple.
        records: Row tuples to write. A list, or — with ``n`` — any iterable, so a
            570만 행 재구축이 튜플 리스트(1.5~2GB)를 통째로 만들지 않고 흘려 보낼 수 있다.
        pk_cols: Conflict key for the Postgres ``ON CONFLICT`` clause.
        n: Number of rows ``records`` yields. ``None`` = materialize ``records`` as a
            list and count it (the old behaviour).

    Returns:
        Number of records written (0 when ``records`` is empty).

    Raises:
        Exception: Any driver error is re-raised after ``con.rollback()``.
    """
    if n is None:
        rows = records if isinstance(records, list) else list(records)
        records, n = rows, len(rows)
    if n == 0:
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

        def write() -> None:
            with con.cursor() as cur:
                psycopg2.extras.execute_values(cur, sql, records, template=template, page_size=1000)
    else:
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT OR REPLACE INTO {table}({','.join(cols)}) VALUES({placeholders})"

        def write() -> None:
            con.executemany(sql, records)
    try:
        write()
    except Exception:
        # 되돌리지 않으면 앞부분 행이 열린 트랜잭션에 남아 부른 쪽의 다음 commit 에 실린다.
        # 연결이 끊긴 뒤의 rollback 은 그 자체로 실패한다 — 원래 오류를 가리지 않게 삼킨다.
        with contextlib.suppress(Exception):
            con.rollback()
        raise
    con.commit()
    return n


# 조정가 테이블은 원본의 source 를 그대로 실어 나른다 — 백테스트가 읽는 건 이쪽이라,
# "이 행의 trade_value 는 근사치"라는 사실이 여기 없으면 소비되는 자리에서 알 수 없다.
ADJUSTED_BAR_COLUMNS: list[str] = [*DAILY_BAR_COLUMNS, "source"]


def upsert_daily_bars_adjusted(con: Any, records: Iterable[tuple], *, n: int | None = None) -> int:
    """Insert/replace daily_bars_adjusted rows (tuples ordered by ADJUSTED_BAR_COLUMNS).

    Args:
        con: Open connection (sqlite3 or psycopg2).
        records: Row tuples ordered by :data:`ADJUSTED_BAR_COLUMNS` — a list, or any
            iterable when ``n`` is given (see :func:`_upsert`).
        n: Number of rows ``records`` yields; ``None`` = count a materialized list.

    Returns:
        Number of rows written.
    """
    return _upsert(con, "daily_bars_adjusted", ADJUSTED_BAR_COLUMNS, records, n=n)


_EARNINGS_READ_COLS = (
    "code", "period", "avail_date", "netinc", "netinc_prior",
    "revenue", "revenue_prior", "op_income", "op_income_prior",
)


def read_earnings(con: Any, *, asof: str | None = None, cols: "tuple[str, ...] | None" = None,
                  all_versions: bool = False, until: str | None = None) -> pd.DataFrame:
    """Earnings as a long frame with **one row per (code, period)** — as-of ``asof``.

    ``earnings`` is versioned: a DART restatement lands as a new row keyed by
    ``knowledge_date`` rather than overwriting the original. A plain
    ``SELECT * FROM earnings`` therefore returns several rows per (code, period)
    once restatements exist, which silently duplicates every downstream panel.
    This picks the newest version whose ``knowledge_date <= asof``.

    Args:
        con: Open connection (sqlite3 or psycopg2).
        asof: Ceiling on ``knowledge_date`` — a single instant. ``None`` means
            latest-known. ``YYYY-MM-DD`` 로 넘긴다 — sqlite 는 문자열로 비교하므로 ``20200601`` 은
            틀린 결과를 내고 빈 문자열은 ``None`` 처럼 최신으로 읽힌다(Postgres 는 날짜로 비교한다).
        cols: Columns to return (default :data:`_EARNINGS_READ_COLS`).
        all_versions: 접지 말고 모든 버전을 그대로 준다. 기본 ``cols`` 에는 ``knowledge_date`` 가 **없다** —
            버전을 고르려면 ``cols`` 에 넣어 요청한다(:data:`swing_it.features.earnings_asof.YOY_COLS`).

            **백테스트는 이쪽을 써야 한다.** 스칼라 ``asof`` 는 "한 시점 기준"만
            표현할 수 있는데, 백테스트가 필요한 건 "각 바 t 시점 기준"이다. 버전
            선택은 날짜별로 달라져야 하므로 읽는 단계가 아니라
            :func:`swing_it.features.fundamentals.earnings_yoy_panel` 의
            ``knowledge_col`` 로 넘겨 as-of 조인에 함께 태운다.
        until: ``all_versions`` 전용 — ``avail_date``·``knowledge_date`` 가 둘 다 이 날 이하인 행만
            **DB 에서** 읽는다. 봉인 창 뒤 행을 메모리에 올리지 않으려는 것이다(PEAD 최적화 정정 PO-2).

            ``asof`` 없이 접어서 쓰면(기본값) 최신 정정본이 과거 날짜 셀에 들어가
            조용한 룩어헤드가 된다 — 터지지 않고 성과만 좋아지는 종류다.

    Returns:
        A pandas DataFrame with ``cols`` — one row per (code, period), or every
        version when ``all_versions``.

    Raises:
        ValueError: ``until`` without ``all_versions``, or ``all_versions`` together with ``asof``.
    """
    import pandas as pd

    sel = ", ".join(cols or _EARNINGS_READ_COLS)
    if until is not None and not all_versions:
        raise ValueError("until 은 all_versions=True 전용이다 — 접는 모드의 상한은 asof 다")
    if all_versions:
        if asof is not None:
            raise ValueError("all_versions 와 asof 는 함께 쓸 수 없다 — "
                             "버전 선택을 날짜별로 하려고 전부 넘기는 것이다")
        if until is None:
            return pd.read_sql_query(f"SELECT {sel} FROM earnings", con)  # noqa: S608 — 모듈 상수
        ph = "%s" if _is_pg(con) else "?"
        return pd.read_sql_query(  # noqa: S608 — 모듈 상수
            f"SELECT {sel} FROM earnings WHERE avail_date <= {ph} AND knowledge_date <= {ph}",
            con, params=(until, until))
    if _is_pg(con):
        where = "WHERE knowledge_date <= %s " if asof else ""
        sql = (  # noqa: S608 — column names come from a module constant, not user input
            f"SELECT DISTINCT ON (code, period) {sel} FROM earnings {where}"
            "ORDER BY code, period, knowledge_date DESC"
        )
        params: tuple = (asof,) if asof else ()
    else:
        # sqlite has no DISTINCT ON — emulate it: per key keep the one row the Postgres
        # ORDER BY would put first. Postgres sorts ``DESC`` with NULLS FIRST, sqlite with
        # NULLS LAST, so the NULL rank is spelled out. A ``= MAX(...)`` match used to drop
        # keys whose only version had a NULL knowledge_date (old files migrated by
        # :data:`_SQLITE_ADDED_COLUMNS` backfill NULL) — Postgres keeps them. With ``asof``
        # both backends drop NULL versions (``NULL <= x`` is not true).
        cap = "AND x.knowledge_date <= ? " if asof else ""
        sql = (  # noqa: S608 — same
            f"SELECT {sel} FROM earnings e WHERE e.rowid = ("
            "SELECT x.rowid FROM earnings x "
            f"WHERE x.code = e.code AND x.period = e.period {cap}"
            "ORDER BY x.knowledge_date IS NULL DESC, x.knowledge_date DESC LIMIT 1)"
        )
        params = (asof,) if asof else ()
    return pd.read_sql_query(sql, con, params=params or None)


def read_periodic_filings(con: Any, until: str) -> pd.DataFrame:
    """(code, period)별 정기보고서 첫 접수일 — 긴 형식 code·period·per. ``until`` 이하만 읽는다.

    실적을 쓸 수 있는 첫날을 정하는 재료다(:mod:`swing_it.features.earnings_asof`).

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).
        until: 접수일(``rcept_dt``) 상한(포함).

    Returns:
        ``code``·``period``·``per``(그 분기 ``kind='periodic'`` 공시의 최초 ``rcept_dt``) 열의 DataFrame.
    """
    import pandas as pd

    ph = "%s" if _is_pg(con) else "?"
    cur = con.cursor()
    cur.execute(  # noqa: S608 — 자리표시자만 다르다
        f"SELECT code, period, min(rcept_dt) FROM earnings_disclosures WHERE kind = 'periodic' AND rcept_dt <= {ph} "
        "GROUP BY code, period", (until,))
    return pd.DataFrame([tuple(r) for r in cur.fetchall()], columns=["code", "period", "per"])


PRICE_TABLE = "daily_bars_adjusted"   # 분할조정. 백테스트는 원자료(daily_bars) 금지.
_PRICE_READ_COLS = ("code", "date", "open", "high", "low", "close", "volume", "trade_value")

# 가격 표에 같이 들어 있는 벤치마크 지수 ETF(KODEX 200TR·KODEX 200·KODEX 코스닥150). quant-airflow 가 2026-10-12
# (3b0154f) 부터 `daily_bars` 에 넣는다. 069500·229200 은 2016-09-05 부터라 일반 종목(2016-09-09~)보다 나흘 앞서고,
# `stocks`·`supply_demand` 에는 없다. 날짜열을 합집합으로 만드는 러너는 이 나흘만큼 위치 기반 격자가 밀리고(#45),
# 거래대금 하한 유니버스에는 지수 ETF 가 섞인다. 빼려면 `read_prices(exclude_benchmarks=True)`.
BENCHMARK_ETFS: tuple[str, ...] = ("278530", "069500", "229200")


def read_prices(con: Any, *, cols: "tuple[str, ...] | None" = None,
                table: str = PRICE_TABLE, require_delisted: bool = True, end: "str | None" = None,
                exclude_benchmarks: bool = False) -> pd.DataFrame:
    """백테스트용 가격 패널 — **상장폐지 종목 포함**을 로딩 시점에 검사한다.

    생존편향은 "가장 큰 숨은 인플레이터"인데(GUARDRAILS §3), 검증 스택은 넘겨받은
    트레이드만 믿으므로 유니버스가 이미 생존자만 담고 있으면 **어떤 게이트도 그걸
    못 잡는다**(§4 공백 2). 잡을 수 있는 유일한 지점이 데이터를 읽는 이 자리다.

    Args:
        con: 열린 연결.
        cols: 반환 컬럼(기본 :data:`_PRICE_READ_COLS`).
        table: 가격 테이블. 기본 분할조정 테이블 — 백테스트가 원자료를 읽으면
            액면분할이 수익률로 둔갑한다.
        require_delisted: DB 에 폐지 종목 시세가 있는데 이 조회 결과엔 없으면
            ``AssertionError``. 유니버스를 좁히는 WHERE 를 붙였거나 폐지 백필이
            안 돌았다는 뜻이다. 폐지 시세가 DB 에 아예 없으면(신규 DB 등) 통과시킨다 —
            없는 걸 요구할 수는 없고, 그 경우는 백필 자체가 선행 과제다. ``code`` 를 안 뽑으면
            볼 수 없으니 거부한다. 폐지 백필이 없는 표(``daily_bars_raw``)도 명시해야 읽힌다.
        end: 상한(포함). 2026-09-14 이상이면 :class:`~swing_it.pipeline.checks.CheckError` — 이 뒤의
            고가·저가·종가·거래량은 애프터마켓이 섞였고 이 함수는 정규장 값을 만들지 못한다.
            ``"20260913"`` 처럼 날짜로 읽히는 다른 형식은 검사한 날짜를 ``YYYY-MM-DD`` 로 바꿔 묶는다.

            **기본값 정책.** ``None`` 은 옛 호출 그대로 표 전체다(오염 구간 포함). 옛 러너는 사전등록 창이 그 전에
            끝나고, 결과를 바꾸지 않으려고 놔뒀다. 파이프라인을 선언한 새 러너는 린트 (k) 가 ``end=`` 를 요구한다.
        exclude_benchmarks: 참이면 :data:`BENCHMARK_ETFS` 행을 뺀다. ``code`` 를 뽑아야 한다.

            **기본값 정책.** ``False`` 는 지금까지의 동작이다(ETF 포함). 2026-10-12 전의 판정은 ETF 없는 표로 냈고,
            그 뒤의 실행은 ETF 가 섞인 표로 냈다. 어느 쪽이든 숫자를 조용히 바꾸지 않으려고 기본값을 두고, 새 사전등록에서
            켠다(#45). 날짜열 앞쪽에 종목이 얇은 날이 남았는지는 :func:`leading_thin_dates` 로 본다.

    ``volume`` 은 수정주가 표에서도 **조정되지 않는다**. 분할 앞뒤로 이어지지 않으니 ADV 는 ``trade_value`` 만 쓴다.

    Returns:
        pandas DataFrame. ``end`` 를 주면 (code, date) 순서다. ``None`` 이면 표 전체라 정렬을 걸지 않는다(순서 보장 없음).

    Raises:
        CheckError: ``end`` 가 애프터마켓 오염 시작일(2026-09-14) 이상일 때(:func:`~swing_it.pipeline.checks.check_price_end`).
        AssertionError: ``require_delisted`` 인데 결과에 폐지 종목이 없거나, ``code`` 를 뽑지 않았거나,
            폐지 백필이 없는 표를 읽을 때(:func:`_assert_universe_has_delisted`).
        ValueError: ``exclude_benchmarks`` 인데 ``cols`` 에 ``code`` 가 없을 때.
    """
    import pandas as pd

    from swing_it.pipeline.checks import check_price_end  # noqa: PLC0415 — 가격 조정 마운트가 이 모듈을 안 끌어오게 부를 때 import

    if exclude_benchmarks and "code" not in (cols or _PRICE_READ_COLS):
        raise ValueError("exclude_benchmarks 는 code 열이 있어야 거를 수 있다 — cols 에 code 를 넣어라")
    sel = ", ".join(cols or _PRICE_READ_COLS)
    tail, params = "", None
    if end is not None:
        # 검사한 날짜를 YYYY-MM-DD 로 묶는다. SQLite 의 date 는 문자열이라 원문 "20260913" 을 그대로 묶으면
        # '2026-12-31' <= '20260913' 이 참이 되어 오염 구간 전체가 돌아온다(#19). PG 는 이미 이 형식이면 그대로다.
        end = check_price_end(end).strftime("%Y-%m-%d")
        tail, params = f" WHERE date <= {'%s' if _is_pg(con) else '?'} ORDER BY code, date", (end,)
    df = pd.read_sql_query(f"SELECT {sel} FROM {table}{tail}", con, params=params)  # noqa: S608 — 컬럼·테이블은 모듈 상수
    if exclude_benchmarks:
        df = df[~df["code"].astype(str).isin(BENCHMARK_ETFS)].reset_index(drop=True)
    if require_delisted:
        _assert_universe_has_delisted(con, df, table=table, end=end)
    return df


def leading_thin_dates(prices: pd.DataFrame, *, frac: float = 0.5) -> list:
    """날짜열 맨 앞에서 종목 수가 얇은 날들 — 위치 기반 격자를 밀어내는 날짜(#45).

    날짜열을 모든 종목 날짜의 합집합으로 만들고 ``START_INDEX`` 같은 위치로 격자를 잡으면, 맨 앞에 종목이 몇 개뿐인
    날이 끼는 순간 격자 전체가 그만큼 밀린다. 2026-12-07 두 재실행(#20 정정 IFA-2, #21 정정 RV-1)이 벤치마크 ETF 만
    있는 2016-09-05~08 나흘 때문에 4거래일 밀렸다. 이 함수는 판정하지 않고 그런 날을 돌려준다(리포터).

    Args:
        prices: ``code``·``date`` 열이 있는 롱 형식 가격(:func:`read_prices` 결과).
        frac: 날짜별 종목 수가 전체 중앙값의 이 비율보다 작으면 얇다고 본다.

    Returns:
        정렬한 날짜열 맨 앞부터 이어지는 얇은 날짜의 목록(``prices["date"]`` 의 값 그대로). 첫 날이 얇지 않으면 빈 목록.

    Raises:
        ValueError: ``code``·``date`` 열이 없거나 ``frac`` 이 (0, 1] 밖일 때.
    """
    if not {"code", "date"} <= set(prices.columns):
        raise ValueError("leading_thin_dates 는 code·date 열이 필요하다")
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac 은 (0, 1] 이어야 한다: {frac!r}")
    counts = prices.groupby("date")["code"].nunique().sort_index()
    if counts.empty:
        return []
    floor = frac * float(counts.median())
    out: list = []
    for day, n in counts.items():
        if n >= floor:
            break
        out.append(day)
    return out


def read_seam_sources(con: Any, codes: Sequence[str] | np.ndarray, dates: pd.DatetimeIndex,
                      end: str) -> tuple[list[np.ndarray], pd.DataFrame]:
    """이음매 가드 재료 — ``([daily_bars_raw 종가, supply_demand 종가(절댓값)], corporate_actions 사건)``. 모두 [dates[0], end], 패널 좌표(code × date).

    원주가는 대조에만 쓴다. 폐지 백필이 없는 표라 유니버스로 쓰지 않는다(:func:`read_prices` 의 가드).

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).
        codes: 패널 종목 축(행 순서).
        dates: 패널 날짜 축(열 순서). 조회 시작일은 ``dates[0]`` 이다.
        end: 조회 상한(포함, ``YYYY-MM-DD``).

    Returns:
        ``(arrays, events)`` — ``arrays`` 는 ``[daily_bars_raw 종가, supply_demand |종가|]`` 두 개의
        ``(len(codes), len(dates))`` float 배열(없는 칸은 NaN), ``events`` 는 ``code``·``date`` 열의
        corporate_actions DataFrame.

    Raises:
        AssertionError: DB 가 ``end`` 뒤 날짜의 행을 돌려줬을 때.
    """
    import numpy as np
    import pandas as pd

    ph = "%s" if _is_pg(con) else "?"
    lo = str(dates[0].date())
    cidx = pd.Index([str(c) for c in codes])
    didx = pd.DatetimeIndex(dates)
    cur = con.cursor()
    out = []
    for sql in (f"SELECT code, date, close FROM daily_bars_raw WHERE date BETWEEN {ph} AND {ph} AND close > 0",  # noqa: S608 — 자리표시자만 다르다
                f"SELECT code, date, abs(close) FROM supply_demand WHERE date BETWEEN {ph} AND {ph} "  # noqa: S608
                "AND close IS NOT NULL AND close <> 0"):
        cur.execute(sql, (lo, end))
        df = pd.DataFrame([tuple(r) for r in cur.fetchall()], columns=["code", "date", "close"])
        day = pd.to_datetime(df["date"])
        if len(df) and day.max() > pd.Timestamp(end):
            raise AssertionError(f"이음매 재료에 end({end}) 뒤 날짜가 있다")
        a = np.full((len(codes), len(dates)), np.nan)
        i = cidx.get_indexer(df["code"].astype(str))
        t = didx.get_indexer(day)
        ok = (i >= 0) & (t >= 0)
        a[i[ok], t[ok]] = df["close"].to_numpy(float)[ok]
        out.append(a)
    cur.execute(f"SELECT code, date FROM corporate_actions WHERE date BETWEEN {ph} AND {ph}", (lo, end))  # noqa: S608
    ev = pd.DataFrame([tuple(r) for r in cur.fetchall()], columns=["code", "date"])
    if len(ev) and pd.to_datetime(ev["date"]).max() > pd.Timestamp(end):
        raise AssertionError(f"사건에 end({end}) 뒤 날짜가 있다")
    return out, ev


SUPPLY_TABLE = "supply_demand"
#: 기본 열은 네이버 폐지 백필에도 있는 것만 — ``individual`` 을 넣으면 기본 호출 ``read_supply_demand(con)`` 이
#: 키움 전용 열 가드에 늘 걸린다(#26 L2).
_SUPPLY_READ_COLS = ("code", "date", "foreign_", "institution")
#: 기관 세부 8종. 키움 소스에만 있고 네이버 폐지 백필에는 없다.
INSTITUTION_DETAIL_COLS = ("fnnc_invt", "insrnc", "invtrt", "bank",
                           "penfnd_etc", "samo_fund", "natn")


#: 네이버 폐지 백필이 채우는 컬럼. 나머지는 전부 NULL 이다.
NAVER_SUPPLY_COLS = ("code", "date", "close", "flu_rt", "acc_trde_qty",
                     "foreign_", "institution", "source")
#: 키움 소스에만 있는 컬럼 — 이걸 쓰면 유니버스가 현재 상장분으로 좁아진다.
KIWOOM_ONLY_SUPPLY_COLS = ("individual", "etc_corp") + INSTITUTION_DETAIL_COLS


def read_supply_demand(con: Any, *, cols: "tuple[str, ...] | None" = None,
                       start: "str | None" = None, end: "str | None" = None,
                       sources: "tuple[str, ...] | None" = None,
                       require_delisted: bool = True,
                       allow_individual_survivorship: bool = False) -> pd.DataFrame:
    """수급 패널 정문 — 가격의 :func:`read_prices` 에 대응하는 자리.

    이 테이블에는 오랫동안 정문이 없었다. 그래서 소비자들이 ``supply_demand JOIN
    stocks`` 로 읽었는데 ``stocks`` 는 **현재 상장** 마스터라 WHERE 절이 없어도 폐지
    종목이 구조적으로 빠졌고, 검증 스택은 넘겨받은 표본만 보므로 모든 게이트가 초록인
    채로 성적만 부풀었다(GUARDRAILS §4 공백 2). 그 코드는 2026-08-16 에 삭제됐고,
    이 함수가 그 자리를 대신한다.

    **소스별로 컬럼이 반쪽이다.** 키움(현재 상장)은 11개 분류를 다 주지만, 네이버
    폐지 백필은 **외국인·기관 순매매량만** 준다 — ``individual`` 이 NULL 이다. 따라서
    ``individual`` 을 쓰면서 폐지 종목을 함께 담는 것은 **현재 데이터로 불가능**하고,
    ``individual IS NOT NULL`` 로 거르는 순간 조용히 생존편향이 들어온다. 그 선택을
    호출자가 **명시**하게 만드는 것이 이 함수의 존재 이유다.

    Args:
        con: 열린 연결.
        cols: 반환 컬럼(기본 :data:`_SUPPLY_READ_COLS`). 기관 세부는
            :data:`INSTITUTION_DETAIL_COLS` 를 붙여 요청한다.
        start: 조회 시작일(``YYYY-MM-DD``, 포함). ``None`` 이면 처음부터.
        end: 조회 종료일(포함). ``None`` 이면 끝까지.
        sources: ``source`` 열 값으로 거른다(예 ``('kiwoom',)``). ``None`` 이면 전부.
        require_delisted: 조회 **구간 안에** 수급이 존재하는 폐지 종목이 결과에도
            담겼는지 검사한다. 구간을 좁히면 기대치도 그 구간으로 좁혀지므로,
            "오늘 하루" 같은 시점 조회에서 헛되이 터지지 않는다.
        allow_individual_survivorship: ``individual`` 을 요청하면서 폐지 종목 커버리지를
            포기한다고 **명시**할 때 ``True``. 명시 없이 둘을 함께 요구하면
            ``AssertionError`` 로 막는다 — 조용한 생존편향보다 시끄러운 실패가 낫다.

    Returns:
        pandas DataFrame.

    Raises:
        AssertionError: 키움 전용 컬럼을 ``require_delisted`` 와 함께 요구했는데 ``allow_individual_survivorship``
            가 없을 때, 또는 구간 안에 수급이 있는 폐지 종목이 결과에 하나도 없을 때.
    """
    import pandas as pd

    use = tuple(cols or _SUPPLY_READ_COLS)
    kiwoom_only = tuple(c for c in use if c in KIWOOM_ONLY_SUPPLY_COLS)
    if kiwoom_only and require_delisted and not allow_individual_survivorship:
        raise AssertionError(
            f"{', '.join(kiwoom_only)} 는 키움 소스에만 있고 네이버 폐지 백필에는 "
            "NULL 이라, 폐지 종목을 함께 담을 수 없다. 더 고약한 건 **지표마다 "
            "유니버스가 달라진다**는 점이다 — institution 으로 집계하면 폐지분이 들어오고 "
            "individual 로 집계하면 같은 종목이 NULL 로 빠져서, 두 막대를 나란히 그리면 "
            "분모가 다른 걸 비교하게 된다. 개인·기관세부가 꼭 필요하면 "
            "sources=('kiwoom',) 로 유니버스를 명시적으로 좁히고 "
            "allow_individual_survivorship=True 로 생존편향을 감수한다고 적어라."
        )

    ph = "%s" if _is_pg(con) else "?"
    where, params = _date_where(con, "date", start, end)
    if sources is not None:
        where.append(f"source IN ({', '.join([ph] * len(sources))})")
        params.extend(sources)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    sel = ", ".join(use)
    df = pd.read_sql_query(  # noqa: S608 — 컬럼은 모듈 상수, 날짜는 파라미터 바인딩
        f"SELECT {sel} FROM {SUPPLY_TABLE}{clause}", con, params=tuple(params) or None)
    if require_delisted:
        _assert_supply_has_delisted(con, df, start=start, end=end)
    return df


def _assert_supply_has_delisted(con: Any, df: pd.DataFrame, *, start: str | None, end: str | None) -> None:
    """조회 구간에 수급이 있는 폐지 종목이 결과에도 담겼는지 확인.

    Args:
        con: 열린 연결.
        df: 조회 결과. 폐지 종목이 있는 구간에서 ``code`` 열이 없으면 오류다.
        start: 조회 시작일(포함) 또는 ``None``.
        end: 조회 종료일(포함) 또는 ``None``.

    Raises:
        AssertionError: 구간에 네이버 폐지 수급이 있는데 ``df`` 에 그 종목이 하나도 없을 때.
    """
    ph = "%s" if _is_pg(con) else "?"
    where, params = _date_where(con, "date", start, end)
    sql = (f"SELECT DISTINCT code FROM {SUPPLY_TABLE} "  # noqa: S608 — 모듈 상수
           f"WHERE {' AND '.join([f'source = {ph}', *where])}")
    expected = _fetch_codes(con, sql, ["naver", *params])
    if not expected:
        return  # 그 구간에 폐지 종목 수급이 아예 없다 — 요구할 수 없다.
    if "code" not in getattr(df, "columns", []):
        raise AssertionError(f"{SUPPLY_TABLE}: code 를 뽑지 않아 폐지 종목이 담겼는지 볼 수 없다 — cols 에 code 를 넣거나 "
                             "require_delisted=False 로 명시하라.")
    if not (expected & set(df["code"].drop_duplicates().astype(str))):
        raise AssertionError(
            f"{SUPPLY_TABLE} 조회 구간에 폐지 종목 수급 {len(expected)}개가 있는데 "
            f"결과엔 하나도 없다 — stocks(현재 상장 마스터) 조인이나 "
            f"individual IS NOT NULL 필터가 걸렸을 수 있다. 의도한 것이면 "
            f"require_delisted=False 로 명시하라."
        )


INVESTOR_TREND_TABLE = "naver_investor_trend"
_INVESTOR_TREND_COLS = ("code", "date", "foreign_net", "institution_net", "foreign_hold_ratio")
RESEARCH_TABLE = "naver_research_reports"
_RESEARCH_COLS = ("research_id", "code", "broker", "write_date", "goal_price")


def _fetch_codes(con: Any, sql: str, params: Iterable[Any]) -> set:
    """첫 열의 값 집합 — 드라이버 차이(psycopg2 커서·sqlite 연결)를 한곳에서 받는다.

    Args:
        con: 열린 연결.
        sql: 첫 열이 종목 코드인 SELECT 문(드라이버에 맞는 자리표시자).
        params: 바인딩 값.

    Returns:
        첫 열 값의 집합.
    """
    if _is_pg(con):
        with con.cursor() as cur:
            cur.execute(sql, tuple(params))
            return {r[0] for r in cur.fetchall()}
    return {r[0] for r in con.execute(sql, tuple(params)).fetchall()}


def _iso_day(day: str) -> str:
    """``YYYYMMDD`` 를 ``YYYY-MM-DD`` 로. SQLite 의 날짜는 문자열이라 원문 그대로면 상한 뒤의 행이 돌아온다(#19 와 같은 꼴)."""
    s = str(day)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 and s.isdigit() else day


def _date_where(con: Any, col: str, start: str | None, end: str | None) -> tuple[list[str], list]:
    """``col`` 의 날짜 구간 WHERE 조각과 바인딩 값을 만든다.

    Args:
        con: 열린 연결(자리표시자 ``%s``/``?`` 를 고른다).
        col: 날짜 열 이름(모듈 상수).
        start: 하한(포함) 또는 ``None``.
        end: 상한(포함) 또는 ``None``.

    Returns:
        ``(조건 목록, 바인딩 값 목록)`` — 둘 다 ``None`` 이면 빈 목록 둘.
    """
    ph = "%s" if _is_pg(con) else "?"
    where, params = [], []
    if start is not None:
        where.append(f"{col} >= {ph}")
        params.append(_iso_day(start))
    if end is not None:
        where.append(f"{col} <= {ph}")
        params.append(_iso_day(end))
    return where, params


def _assert_table_has_delisted(con: Any, df: pd.DataFrame, *, table: str, date_col: str,
                               start: str | None, end: str | None) -> None:
    """조회 구간에 이 표에 행이 있는 폐지 종목(``delisted_stocks``)이 결과에도 담겼는지 확인.

    :func:`_assert_supply_has_delisted` 와 같은 꼴 — 구간을 좁히면 기대치도 그 구간으로 좁혀진다.

    Args:
        con: 열린 연결.
        df: 조회 결과. 폐지 종목이 있는 구간에서 ``code`` 열이 없으면 오류다.
        table: 검사할 표(모듈 상수).
        date_col: 그 표의 날짜 열.
        start: 조회 시작일(포함) 또는 ``None``.
        end: 조회 종료일(포함) 또는 ``None``.

    Raises:
        AssertionError: 구간에 폐지 종목 행이 있는데 ``df`` 에 하나도 없을 때.
    """
    where, params = _date_where(con, date_col, start, end)
    where.append("code IN (SELECT code FROM delisted_stocks)")
    sql = f"SELECT DISTINCT code FROM {table} WHERE {' AND '.join(where)}"  # noqa: S608 — 모듈 상수
    expected = _fetch_codes(con, sql, params)
    if not expected:
        return
    if "code" not in getattr(df, "columns", []):
        raise AssertionError(f"{table}: code 를 뽑지 않아 폐지 종목이 담겼는지 볼 수 없다 — cols 에 code 를 넣거나 "
                             "require_delisted=False 로 명시하라.")
    if not (expected & set(df["code"].drop_duplicates().astype(str))):
        raise AssertionError(
            f"{table} 조회 구간에 폐지 종목 {len(expected)}개가 있는데 결과엔 하나도 없다 — "
            "유니버스를 좁히는 조건이 걸렸다(생존편향). 의도한 것이면 require_delisted=False 로 명시하라.")


def read_investor_trend(con: Any, *, cols: "tuple[str, ...] | None" = None,
                        start: "str | None" = None, end: "str | None" = None,
                        require_delisted: bool = True) -> pd.DataFrame:
    """네이버 투자자 동향 정문(``naver_investor_trend``) — 외국인·기관 순매수(주)·외국인 보유율(%).

    ``supply_demand`` 는 상장=키움(11분류)·폐지=네이버(외국인·기관만)로 원천이 갈려 정의 차이가 폐지 여부와
    상관된다. 이 표는 상장·폐지 종목이 같은 원천·정의다(ML 예측 사전등록 §3 MINOR a). 폐지 종목 포함을 검사한다.

    Args:
        con: 열린 연결.
        cols: 반환 컬럼(기본 :data:`_INVESTOR_TREND_COLS`).
        start: 조회 시작일(포함) 또는 ``None``.
        end: 조회 종료일(포함) 또는 ``None``.
        require_delisted: 구간 안에 행이 있는 폐지 종목이 결과에도 담겼는지 검사한다.

    Returns:
        pandas DataFrame.

    Raises:
        AssertionError: ``require_delisted`` 인데 결과에 폐지 종목이 하나도 없을 때.
    """
    import pandas as pd

    use = tuple(cols or _INVESTOR_TREND_COLS)
    where, params = _date_where(con, "date", start, end)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    df = pd.read_sql_query(  # noqa: S608 — 컬럼은 모듈 상수, 날짜는 파라미터 바인딩
        f"SELECT {', '.join(use)} FROM {INVESTOR_TREND_TABLE}{clause}", con, params=tuple(params) or None)
    if require_delisted:
        _assert_table_has_delisted(con, df, table=INVESTOR_TREND_TABLE, date_col="date", start=start, end=end)
    return df


def read_research_reports(con: Any, *, cols: "tuple[str, ...] | None" = None,
                          start: "str | None" = None, end: "str | None" = None,
                          require_delisted: bool = True) -> pd.DataFrame:
    """네이버 증권사 리포트 정문(``naver_research_reports``). ``write_date`` 구간으로 자른다. 폐지 종목 포함을 검사한다.

    Args:
        con: 열린 연결.
        cols: 반환 컬럼(기본 :data:`_RESEARCH_COLS`).
        start: ``write_date`` 하한(포함) 또는 ``None``.
        end: ``write_date`` 상한(포함) 또는 ``None``.
        require_delisted: 구간 안에 리포트가 있는 폐지 종목이 결과에도 담겼는지 검사한다.

    Returns:
        pandas DataFrame.

    Raises:
        AssertionError: ``require_delisted`` 인데 결과에 폐지 종목이 하나도 없을 때.
    """
    import pandas as pd

    use = tuple(cols or _RESEARCH_COLS)
    where, params = _date_where(con, "write_date", start, end)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    df = pd.read_sql_query(  # noqa: S608 — 컬럼은 모듈 상수, 날짜는 파라미터 바인딩
        f"SELECT {', '.join(use)} FROM {RESEARCH_TABLE}{clause}", con, params=tuple(params) or None)
    if require_delisted:
        _assert_table_has_delisted(con, df, table=RESEARCH_TABLE, date_col="write_date", start=start, end=end)
    return df


def _assert_universe_has_delisted(con: Any, df: pd.DataFrame, *, table: str, end: "str | None" = None) -> None:
    """조회 결과가 폐지 종목을 담고 있는지 확인(``end`` 까지의 구간에 폐지 시세가 있는 경우에 한해).

    Args:
        con: 열린 연결.
        df: 가격 조회 결과.
        table: 읽은 가격 테이블.
        end: 조회 상한(포함) 또는 ``None``(표 전체).

    Raises:
        AssertionError: 폐지 백필이 없는 표를 읽는데 :data:`PRICE_TABLE` 에는 있을 때, ``code`` 를 뽑지 않았을 때,
            또는 구간에 폐지 시세가 있는데 결과에 하나도 없을 때.
    """
    def _codes(tbl: str) -> set:
        """``end`` 까지 ``tbl`` 에 네이버(폐지 백필) 시세가 있는 종목 코드 집합."""
        where, params = _date_where(con, "date", None, end)
        ph = "%s" if _is_pg(con) else "?"
        sql = f"SELECT DISTINCT code FROM {tbl} WHERE {' AND '.join([f'source = {ph}', *where])}"  # noqa: S608 — 모듈 상수
        return _fetch_codes(con, sql, ["naver", *params])

    delisted = _codes(table)
    if not delisted:
        if table != PRICE_TABLE and _codes(PRICE_TABLE):
            raise AssertionError(
                f"{table} 에는 폐지 백필이 없는데 {PRICE_TABLE} 에는 있다 — 이 표를 읽으면 생존편향이 들어간다. "
                f"의도한 것이면 read_prices(require_delisted=False) 로 명시하라."
            )
        return                      # 그 구간에 폐지 시세 자체가 없음 — 백필이 선행 과제
    if "code" not in df.columns:
        raise AssertionError(
            f"code 를 뽑지 않아 폐지 종목 포함을 볼 수 없다({table}). cols 에 code 를 넣거나 "
            f"read_prices(require_delisted=False) 로 명시하라."
        )
    if not (delisted & set(df["code"].drop_duplicates().astype(str))):
        raise AssertionError(
            f"{table} 에 상장폐지 종목 {len(delisted)}개가 있는데 로딩된 유니버스에 하나도 없다 — "
            f"생존편향이 들어간다. 유니버스를 좁히는 WHERE 를 걷어내거나, "
            f"의도한 것이면 read_prices(require_delisted=False) 로 명시하라."
        )


#: 백필 완료 후 허용 잔여. 상류가 영구 결측 종목에 ``backfill_markers`` 를 찍어주므로
#: 완료 상태의 기대값은 0 이다. 마커가 없는 구버전 DB 를 위해 여유만 둔다.
SHARES_RESIDUAL_OK = 10


def shares_backfill_pending(con: Any) -> int:
    """과거 상장주식수가 아직 없는 **상장** 종목 수. 완료되면 60 근처로 수렴한다.

    시총을 분모로 쓰는 연구는 이 값을 먼저 봐야 한다. 백필이 도는 중이면 유니버스가
    **시대별로 다르게** 좁혀지고, 그 상태의 판정은 신호가 아니라 처리 진행률을 잰다.
    실제로 그렇게 한 번 무효가 났다 — 분모가 5종목만 풀리던 구간에서 배터리가
    +1.057R·승률 73% 를 냈고, 유니버스를 고른 건 신호가 아니라 데이터 존재 여부였다.

    커버리지 숫자가 아니라 **그 데이터로 값이 나오는 종목**을 센다(§4-2 의 교훈 —
    커버리지는 초록인데 한 행도 안 쓰였던 사고).

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).

    Returns:
        미처리 종목 수. :data:`SHARES_RESIDUAL_OK` 이하면 정상 종료로 본다.
    """
    cur = con.cursor()
    # 상류(quant-airflow)가 "재조회해도 안 나오는" 종목에 backfill_markers 를 찍는다.
    # 그걸 빼야 **"아직 안 한 일" 과 "영구히 못 할 일" 이 구분된다** — 안 빼면 완료
    # 상태에서도 잔여가 남아 게이트가 영원히 중단된다(실측 106건).
    has_marker = False
    try:
        cur.execute("SELECT to_regclass('backfill_markers')")
        has_marker = cur.fetchone()[0] is not None
    except Exception:  # noqa: BLE001 — 구버전 DB·sqlite 는 마커 테이블이 없다
        con.rollback() if hasattr(con, "rollback") else None
    marker = ("AND NOT EXISTS (SELECT 1 FROM backfill_markers k WHERE k.code = b.code)"
              if has_marker else "")
    cur.execute(f"""
        SELECT count(*) FROM (
          SELECT b.code FROM daily_bars b
          WHERE b.source <> 'naver'
            AND b.date BETWEEN '2016-01-01' AND '2025-12-31'
          GROUP BY b.code
          HAVING NOT EXISTS (
            SELECT 1 FROM shares_outstanding_history s
            WHERE s.code = b.code AND s.date < '2026-01-01')
          {marker}
        ) t""")  # noqa: S608 — 리터럴 상수만, 사용자 입력 없음
    return int(cur.fetchone()[0])


SHARES_TABLE = "shares_outstanding_history"


def _shares_have_knowledge_date(con: Any) -> bool:
    """``shares_outstanding_history`` 에 ``knowledge_date`` 열이 있는가.

    Postgres 표에는 있다(quant-airflow ``005_shares_source_knowledge.sql``). 로컬 sqlite 스키마(:data:`SCHEMA`)에는
    없다 — 그때는 모든 행을 "기준일에 알았다"로 본다. :func:`swing_it.price_adjust.read_shares` 와 같은 확인이다.

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).

    Returns:
        열이 있으면 ``True``.
    """
    cur = con.cursor()
    if _is_pg(con):
        cur.execute("SELECT 1 FROM information_schema.columns "
                    "WHERE table_name = %s AND column_name = 'knowledge_date'", (SHARES_TABLE,))
        return cur.fetchone() is not None
    cur.execute(f"PRAGMA table_info({SHARES_TABLE})")  # noqa: S608 — 모듈 상수
    return any(r[1] == "knowledge_date" for r in cur.fetchall())


def read_shares_outstanding(con: Any, codes: Sequence[str], *, knowledge_date: bool = False) -> pd.DataFrame:
    """상장주식수 이력 정문 — ``codes`` 종목의 ``shares_outstanding_history`` 행 전부. as-of 는 부르는 쪽이 고른다.

    예전 ``sw-pead`` 는 이 표를 ``code = ANY(%s)`` 로 직접 읽었다. Postgres 전용 문법이라 기본 sqlite 에서 가치 경로가
    죽었다(감사 L4). 여기서는 ``IN (…)`` 자리표시자라 두 백엔드에서 같다. 주식수 0·음수 행도 그대로 준다 — 0 행을
    걸러 내면 그보다 오래된 행이 조용히 대신 쓰여 :func:`market_cap_asof` 의 결측 규칙과 어긋난다.

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).
        codes: 읽을 종목 코드. 비면 빈 프레임을 준다.
        knowledge_date: ``knowledge_date`` 열도 준다. 표에 그 열이 없으면(로컬 sqlite) 값이 전부 ``None`` 이다.

    Returns:
        ``code``·``date``(문자열)·[``knowledge_date``(문자열 또는 ``None``)]·``shares_outstanding`` DataFrame.
        주식수가 **마지막 열**이다 — :func:`swing_it.strategies.pead.market_cap_panel` 은 마지막 열을 주식수로 읽는다.
    """
    import pandas as pd

    cols = ["code", "date", "shares_outstanding"]
    if knowledge_date:
        cols.insert(2, "knowledge_date")
    wanted = [str(c) for c in codes]
    if not wanted:
        return pd.DataFrame({c: pd.Series([], dtype=object) for c in cols})
    has_kd = knowledge_date and _shares_have_knowledge_date(con)
    sel = ", ".join(cols) if has_kd else "code, date, shares_outstanding"
    ph = "%s" if _is_pg(con) else "?"
    df = pd.read_sql_query(  # noqa: S608 — 열·표는 모듈 상수, 코드는 자리표시자
        f"SELECT {sel} FROM {SHARES_TABLE} WHERE code IN ({', '.join([ph] * len(wanted))})", con, params=wanted)
    df["date"] = df["date"].astype(str)
    if knowledge_date:
        if not has_kd:
            df["knowledge_date"] = None
        # Postgres 는 date 객체, sqlite 는 문자열로 준다 — 문자열 하나로 맞춘다. NULL 은 None 으로 둔다.
        df["knowledge_date"] = [None if v is None or pd.isna(v) else str(v) for v in df["knowledge_date"]]
    return df[cols]


def _read_raw_close(con: Any, codes: Sequence[str], days: Sequence[str]) -> pd.DataFrame:
    """시총용 원 종가 — ``|supply_demand.close|`` 의 ``codes × days`` 정확 일치 행.

    ``daily_bars`` 는 원 종가가 아니다. 내려받은 덩어리마다 기준이 다른 키움 수정주가라(``price_adjust`` 모듈 docstring)
    분할·병합 종목의 과거 시총이 배수만큼 틀린다. 원 종가는 ``supply_demand.close``(확정치, 네이버 폐지 백필 포함)다.
    키움은 등락 부호를 붙여 주므로 절댓값을 쓴다. 0·NULL 은 "미보고"라 뺀다.

    Args:
        con: 열린 연결(sqlite3 또는 psycopg2).
        codes: 종목 코드(비어 있으면 안 된다).
        days: ``YYYY-MM-DD`` 날짜(비어 있으면 안 된다).

    Returns:
        ``code``·``date``(문자열)·``close``(float) DataFrame. ``(code, date)`` 마다 많아야 한 행(표의 기본키).
    """
    import pandas as pd

    ph = "%s" if _is_pg(con) else "?"
    df = pd.read_sql_query(  # noqa: S608 — 표는 모듈 상수, 값은 자리표시자
        f"SELECT code, date, abs(close) AS close FROM {SUPPLY_TABLE} "
        f"WHERE code IN ({', '.join([ph] * len(codes))}) AND date IN ({', '.join([ph] * len(days))}) "
        "AND close IS NOT NULL AND close <> 0",
        con, params=[*codes, *days])
    df["date"] = df["date"].astype(str)
    df["close"] = df["close"].astype(float)
    return df


def _pick_shares_asof(shares: pd.DataFrame, days: Sequence[str]) -> pd.DataFrame:
    """날마다 종목별로 그날 알 수 있던 최신 주식수 한 행 — :func:`market_cap_asof` 의 SQL 과 같은 규칙.

    ``date <= 그날`` 이고 ``knowledge_date`` 가 비었거나 ``<= 그날`` 인 행 중 ``date`` 최신, 같은 날이면
    ``knowledge_date`` 최신(NULL 은 맨 뒤). 고른 행의 주식수가 0 이하여도 더 오래된 행으로 바꾸지 않는다.

    Args:
        shares: :func:`read_shares_outstanding` (``knowledge_date=True``) 결과.
        days: ``YYYY-MM-DD`` 날짜.

    Returns:
        ``code``·``date``(= 요청 날짜 문자열)·``shares_outstanding`` DataFrame. ``(code, date)`` 마다 한 행.
    """
    import pandas as pd

    s = shares.assign(_d=pd.to_datetime(shares["date"]), _k=pd.to_datetime(shares["knowledge_date"]))
    # 오름차순의 마지막 행 = date 최신, 같은 날이면 knowledge_date 최신. NaT(NULL)는 앞에 둬서 알려진 버전이 이긴다.
    s = s.sort_values(["code", "_d", "_k"], na_position="first", kind="stable")
    parts: list[Any] = []
    for day in days:
        w = pd.Timestamp(day)
        ok = (s["_d"] <= w) & (s["_k"].isna() | (s["_k"] <= w))
        last = s.loc[ok].drop_duplicates("code", keep="last")
        parts.append(pd.DataFrame({"code": last["code"].to_numpy(), "date": day,
                                   "shares_outstanding": last["shares_outstanding"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def market_cap_asof(con: Any, code: str, date: str) -> float | None:
    """Market cap for ``code`` on exactly ``date``: raw close × shares outstanding known on that date.

    레포 규약 "시총 = 원 종가 × 그 시점 주식수"(정정 G21-1)를 따른다.

    - **종가**는 ``|supply_demand.close|`` 의 그날 값이다(정확 일치, 추측 없음). ``daily_bars`` 는 키움 수정주가라
      원 종가가 아니다 — 예전 판은 그걸 써서 분할 종목의 과거 시총이 분할 배수만큼 틀렸다(감사 M1).
    - **주식수**는 ``date <= 그날`` 이고 ``knowledge_date`` 가 비었거나 ``<= 그날`` 인 행 중 ``date`` 최신,
      같은 날이면 ``knowledge_date`` 최신(NULL 은 뒤)이다. 그날 뒤에 알게 된 정정·늦은 DART 행은 쓰지 않는다.
      ``knowledge_date`` 열이 없는 표(로컬 sqlite)는 ``date`` 만 본다.
    - 종가·주식수가 0 이하이면 결측이다(0 은 "미보고"). 고른 주식수 행이 0 이어도 더 오래된 행으로 바꾸지 않는다.
    - 2026-09-14(``AFTERMARKET_FROM``) 이후 날짜는 거부한다 — 그 뒤 원 종가는 애프터마켓 통합가라 정규장 시총이 아니다.

    Args:
        con: Open connection (sqlite3 or psycopg2).
        code: Stock code.
        date: Exact trading date, ``YYYY-MM-DD``. 다른 모양이면 어떤 행과도 정확 일치하지 않으므로 ``None``.

    Returns:
        ``close * shares_outstanding``, or ``None`` when either is missing or non-positive.

    Raises:
        swing_it.pipeline.checks.CheckError: ``date`` 가 애프터마켓 오염 시작일(2026-09-14) 이상일 때.
    """
    from swing_it.pipeline.checks import check_price_end  # noqa: PLC0415 — 가격 조정 마운트가 이 모듈을 안 끌어오게 부를 때 import

    day = str(date)
    if not _ISO_DAY.fullmatch(day):
        return None  # 'YYYY-MM-DD' 정확 일치가 불가능하다 — market_cap_asof_bulk 가 이런 날짜를 건너뛰는 것과 같다.
    check_price_end(day)
    closes = _read_raw_close(con, [code], [day])
    if closes.empty:
        return None
    close = float(closes["close"].iloc[0])

    ph = "%s" if _is_pg(con) else "?"
    has_kd = _shares_have_knowledge_date(con)
    known = f" AND (knowledge_date IS NULL OR knowledge_date <= {ph})" if has_kd else ""
    # 같은 기준일 안에서 NULL 을 뒤로: (knowledge_date IS NULL) 은 거짓이 먼저다. NULLS LAST 는 옛 sqlite 에 없다.
    order = "date DESC, (knowledge_date IS NULL), knowledge_date DESC" if has_kd else "date DESC"
    cur = con.cursor()
    cur.execute(  # noqa: S608 — 표는 모듈 상수, 값은 자리표시자
        f"SELECT shares_outstanding FROM {SHARES_TABLE} WHERE code = {ph} AND date <= {ph}{known} "
        f"ORDER BY {order} LIMIT 1",
        (code, day, day) if has_kd else (code, day),
    )
    shares_row = cur.fetchone()
    if shares_row is None:
        return None
    shares = shares_row[0]

    # 0 주식수는 "진짜 0"이 아니라 결측이다 — 상장돼 있으면 0 일 수 없다. 가드가 None 만
    # 보면 close*0 = 0 이 정상 시총으로 나가고, 이걸 분모로 쓰는 소비자에서 inf 가 난다.
    # 0 행이 한 번 들어오면 그 종목의 최신 점이 되어 이후 조회를 이긴다 — 더 오래된 행으로 바꾸지 않는다.
    # 상류(quant-airflow collectors)가 2026-08-27 에 막았지만 이 테이블에는 kiwoom·dart·krx + 수동 백필이 함께 쓴다.
    if shares is None or shares <= 0 or close <= 0:
        return None
    return close * shares


def market_cap_asof_bulk(con: Any, df: pd.DataFrame) -> pd.Series:
    """Vectorized :func:`market_cap_asof` for many ``(code, date)`` rows at once.

    Same semantics as the per-row function — raw close ``|supply_demand.close|`` on the exact date, shares
    outstanding known on that date (``knowledge_date`` as-of, newest ``date`` then newest ``knowledge_date``),
    non-positive close or shares as missing, dates from 2026-09-14 rejected. ``tests/test_static_storage.py``
    pins row-for-row equality with the per-row function.

    The caller's frame may carry its own close column; it is ignored — this reads the raw close itself.

    This issues a fixed handful of queries (closes, shares, one schema probe) instead of several per row —
    ``market_cap_asof`` called in a per-row Python loop over a
    multi-year dataset means millions of round trips to Postgres. Closes are read only for the requested
    ``(code, date)`` cells: reading the whole price history on every call once cost 166 s in one report run.

    Args:
        con: Open connection (sqlite3 or psycopg2).
        df: Must have ``code`` and ``date`` columns.

    Returns:
        A ``pandas.Series`` aligned with ``df.index``: ``market_cap`` per
        row, ``NaN`` where close or shares-outstanding is unavailable
        (mirrors ``market_cap_asof`` returning ``None``).

    Raises:
        TypeError: The ``date`` column is tz-aware.
        ValueError: A ``date`` value does not parse as a date, or is missing.
        swing_it.pipeline.checks.CheckError: A ``YYYY-MM-DD`` date is on or after 2026-09-14 (``AFTERMARKET_FROM``).
    """
    import pandas as pd  # noqa: PLC0415 — pandas is a strategy-layer dep, not storage's

    from swing_it.pipeline.checks import check_price_end  # noqa: PLC0415 — 가격 조정 마운트가 이 모듈을 안 끌어오게 부를 때 import

    if df.empty:
        return pd.Series([], dtype=float, index=df.index)

    if isinstance(df["date"].dtype, pd.DatetimeTZDtype):
        # 주식수 날짜는 tz-naive 다 — 조용한 NaN 대신 멈춘다.
        raise TypeError("market_cap_asof_bulk: tz-aware date column is not supported")
    date_strs = df["date"].astype(str)
    # 날짜가 아닌 문자열은 바로 예외. 결측 날짜도 멈춘다(예전엔 merge_asof 가 null 키로 멈췄다).
    if pd.to_datetime(date_strs).isna().any():
        raise ValueError("market_cap_asof_bulk: date column has missing values")
    nan = pd.Series([float("nan")] * len(df), index=df.index)
    # 종가는 (code, 'YYYY-MM-DD') **정확 일치**로만 붙는다. 형식이 다른 문자열은 어떤 행과도 일치하지 않으므로 묻지 않는다.
    wanted = sorted({s for s in date_strs.unique() if isinstance(s, str) and _ISO_DAY.fullmatch(s)})
    if not wanted:
        return nan
    check_price_end(wanted[-1])

    codes = [str(c) for c in df["code"].unique()]
    closes = _read_raw_close(con, codes, wanted)
    shares = read_shares_outstanding(con, codes, knowledge_date=True)
    if closes.empty or shares.empty:
        return nan
    picked = _pick_shares_asof(shares, wanted)

    key = pd.DataFrame({"code": df["code"].astype(str).to_numpy(), "date": date_strs.to_numpy()})
    # how="left" 는 왼쪽 순서를 지키고, 오른쪽 키가 (code, date) 마다 하나라 행 수도 그대로다.
    out = key.merge(closes, on=["code", "date"], how="left").merge(picked, on=["code", "date"], how="left")
    close = out["close"].astype(float)
    sh = out["shares_outstanding"].astype(float)
    # per-row 와 같은 규칙: 종가·주식수 0 이하는 결측(더 오래된 유효 행으로 대체하지 않는다).
    cap = (close * sh).where((close > 0) & (sh > 0))
    return pd.Series(cap.to_numpy(float), index=df.index)
