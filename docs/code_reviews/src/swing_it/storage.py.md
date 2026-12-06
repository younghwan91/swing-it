# `src/swing_it/storage.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 924줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

swing-it 이 DB 에서 데이터를 읽는 **정문(single gate)** 이다. 모듈 docstring(`storage.py:1-12`)은 이렇게 적는다. 수집기와
쓰기 쪽 upsert 는 quant-airflow `collectors/storage.py` 로 옮겼다(공유 패키지가 아니라 의도적으로 독립된 사본이다).
이 모듈에는 전략·피처가 읽는 쪽만 남았다. `connect()` 는 연결 문자열을 보고 갈린다. `postgresql://`·`postgres://` 면
psycopg2(지연 import)로 TimescaleDB `kr_quant` 에 붙고, 그 밖의 값은 로컬 sqlite 파일을 연다.

실제 책임은 다섯 가지다.

1. **연결·환경**: `load_env_db`·`db_default`·`connect`·`default_db_path`. sqlite 폴백용 스키마(`SCHEMA`)와 구버전 파일
   마이그레이션(`_add_missing_columns`)을 포함한다. Postgres 스키마는 quant-airflow `sql/init_timescale.sql` 소관이다(`storage.py:261-263`).
2. **가격 정문** `read_prices`: 기본 표는 분할조정본 `daily_bars_adjusted` 다(`storage.py:457`). 로딩 시점에 상장폐지 종목이
   포함됐는지 검사하고(생존편향 가드, GUARDRAILS §3·§4 공백 2 인용 `storage.py:465-467`), `end` 가 2026-09-14 이상이면
   거부한다(애프터마켓 오염, `storage.py:479-483`).
3. **실적·수급·투자자동향·리포트 정문**: `read_earnings`(정정공시 버전 as-of 선택), `read_periodic_filings`,
   `read_supply_demand`(키움/네이버 소스 반쪽 컬럼 문제를 호출자가 명시하게 강제), `read_investor_trend`, `read_research_reports`.
   각각 폐지 종목 포함을 검사한다.
4. **보조 조회**: `read_seam_sources`(위험모델 이음매 가드 재료), `shares_backfill_pending`(상장주식수 백필 진행률),
   `market_cap_asof`·`market_cap_asof_bulk`(시가총액).
5. **유일한 쓰기 경로** `upsert_daily_bars_adjusted` → `_upsert`. `price_adjust.rebuild_adjusted_table()` 이 쓴다.
   주석(`storage.py:308-314`)이 이 경로가 swing-it 에 남은 이유를 적는다. 분할 탐지 로직을 백테스트가 in-process 로 import 하므로
   모듈째 swing-it 에 두었고, quant-airflow DAG 가 `python -m swing_it.price_adjust --rebuild-db` 로 부른다.

레포 규칙(`CLAUDE.md` "가격·실적은 정문으로 읽는다. 직접 SELECT 는 린트 (d)(g) 위반")과 가드레일 린트
(`scripts/check_guardrails.py:241-253`의 `_PRICE_READ_EXEMPT`, `:780` 의 `read_prices` `end=` 요구)가 이 모듈을 정문으로 고정한다.

**운영 결합.** `price_adjust.rebuild_adjusted_table`·`read_inputs`·`read_shares` 가 이 모듈의 `_is_pg`·`connect`·`db_default`·
`ADJUSTED_BAR_COLUMNS`·`upsert_daily_bars_adjusted` 를 import 한다(`price_adjust.py:480,501,555,584,602`). quant-airflow 가
`~/git/swing-it` 을 `/opt/swing-it:ro` 로 라이브 마운트해 `*_price_adjust` 를 돌리므로, 이 파일의 모듈 머리 import 가
numpy·pandas·표준 라이브러리 밖으로 늘면 운영 조정 작업이 죽는다. 그래서 pandas 까지 함수 안에서 지연 import 하고
(`storage.py:408,447,489,509,587,694,712,860`), `read_prices` 는 `swing_it.pipeline.checks` 를 호출 시점에만 import 한다(`storage.py:491` 주석).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `load_env_db` | 함수 | `() → str` | 파일 읽기 오류만 | 27 |
| `db_default` | 함수 | `() → str` | 없음 | 52 |
| `INVESTOR_COLUMNS` | 상수 `dict[str,str]` | 투자자 11분류 DB 컬럼 → 키움 ka10059 필드 | — | 64 |
| `SCHEMA` | 상수 `str` | sqlite DDL(표 13개 + 인덱스) | — | 80 |
| `default_db_path` | 함수 | `() → Path` (`<repo>/data/swing_it.db`) | 없음 | 245 |
| `connect` | 함수 | `(db_path: str \| Path \| None = None) → psycopg2 connection \| sqlite3.Connection` | `ImportError`(psycopg2 없음), 드라이버 연결 오류 | 250 |
| `init_db` | 함수 | `(con: sqlite3.Connection) → None` | sqlite 오류 | 298 |
| `DAILY_BAR_COLUMNS` | 상수 `list[str]` | code·date·open·high·low·close·volume·trade_value | — | 315 |
| `ADJUSTED_BAR_COLUMNS` | 상수 `list[str]` | `DAILY_BAR_COLUMNS + ["source"]` | — | 362 |
| `upsert_daily_bars_adjusted` | 함수 | `(con: Any, records: list[tuple]) → int` | DB 오류(PG 는 rollback 후 재발생) | 365 |
| `read_earnings` | 함수 | `(con, *, asof: str\|None=None, cols: tuple[str,...]\|None=None, all_versions: bool=False, until: str\|None=None) → DataFrame` | `ValueError`(until 단독, all_versions+asof) | 376 |
| `read_periodic_filings` | 함수 | `(con, until: str) → DataFrame[code, period, per]` | DB 오류 | 442 |
| `PRICE_TABLE` | 상수 | `"daily_bars_adjusted"` | — | 457 |
| `read_prices` | 함수 | `(con, *, cols=None, table: str=PRICE_TABLE, require_delisted: bool=True, end: str\|None=None) → DataFrame` | `CheckError`(end ≥ 2026-09-14·날짜 아님), `AssertionError`(생존편향 가드) | 461 |
| `read_seam_sources` | 함수 | `(con, codes, dates: DatetimeIndex-like, end: str) → ([ndarray(code×date) ×2], DataFrame[code,date])` | `AssertionError`(end 뒤 날짜) | 504 |
| `SUPPLY_TABLE` | 상수 | `"supply_demand"` | — | 539 |
| `INSTITUTION_DETAIL_COLS` | 상수 tuple | 기관 세부 7컬럼 | — | 542 |
| `NAVER_SUPPLY_COLS` | 상수 tuple | 네이버 폐지 백필이 채우는 컬럼 | — | 547 |
| `KIWOOM_ONLY_SUPPLY_COLS` | 상수 tuple | `("individual","etc_corp") + INSTITUTION_DETAIL_COLS` | — | 550 |
| `read_supply_demand` | 함수 | `(con, *, cols=None, start=None, end=None, sources: tuple[str,...]\|None=None, require_delisted=True, allow_individual_survivorship=False) → DataFrame` | `AssertionError`(키움 전용 컬럼 + 폐지 요구, 폐지 누락) | 553 |
| `INVESTOR_TREND_TABLE` | 상수 | `"naver_investor_trend"` | — | 642 |
| `RESEARCH_TABLE` | 상수 | `"naver_research_reports"` | — | 644 |
| `read_investor_trend` | 함수 | `(con, *, cols=None, start=None, end=None, require_delisted=True) → DataFrame` | `AssertionError` | 686 |
| `read_research_reports` | 함수 | `(con, *, cols=None, start=None, end=None, require_delisted=True) → DataFrame` | `AssertionError` | 706 |
| `SHARES_RESIDUAL_OK` | 상수 int | `10` | — | 753 |
| `shares_backfill_pending` | 함수 | `(con) → int` | DB 오류 | 756 |
| `market_cap_asof` | 함수 | `(con, code: str, date: str) → int \| float \| None` | DB 오류 | 795 |
| `market_cap_asof_bulk` | 함수 | `(con, df: DataFrame[code, date]) → Series[float]` (df.index 정렬) | `TypeError`(tz-aware), `ValueError`/파싱 오류(날짜 아님·결측) | 836 |

비공개 헬퍼:

- `_PG_PREFIXES` (`:22`) — Postgres DSN 접두.
- `_ISO_DAY` (`:24`) — `YYYY-MM-DD` 정규식, `market_cap_asof_bulk` 의 쿼리 날짜 거르기.
- `_INVESTOR_COL_DDL` (`:78`) — `INVESTOR_COLUMNS` 로 만든 `INTEGER` 컬럼 DDL 조각.
- `_SQLITE_ADDED_COLUMNS` (`:279`) — 구버전 sqlite 파일에 나중에 추가된 컬럼 목록.
- `_add_missing_columns(con)` (`:286`) — `PRAGMA table_info` 로 빠진 컬럼을 `ALTER TABLE ADD COLUMN`.
- `_is_pg(con)` (`:304`) — `sqlite3.Connection` 이 아니면 PG 로 본다.
- `_upsert(con, table, cols, records, *, pk_cols)` (`:320`) — PG `execute_values … ON CONFLICT DO UPDATE` / sqlite `INSERT OR REPLACE`.
- `_EARNINGS_READ_COLS` (`:370`), `_PRICE_READ_COLS` (`:458`), `_SUPPLY_READ_COLS` (`:540`), `_INVESTOR_TREND_COLS` (`:643`), `_RESEARCH_COLS` (`:645`) — 기본 컬럼.
- `_assert_supply_has_delisted(con, df, *, start, end)` (`:622`) — 수급 폐지 포함 검사(`source='naver'` 기준).
- `_fetch_codes(con, sql, params)` (`:648`) — 첫 열 값 집합, 드라이버 차이 흡수.
- `_date_where(con, col, start, end)` (`:657`) — 날짜 범위 WHERE 조각과 파라미터.
- `_assert_table_has_delisted(con, df, *, table, date_col, start, end)` (`:669`) — `delisted_stocks` 기준 폐지 포함 검사.
- `_assert_universe_has_delisted(con, df, *, table, end)` (`:722`) — 가격 표 폐지 포함 검사(`source='naver'` 기준).

## 3. 데이터 흐름

### 입력

| 표 | 읽는 함수 | 컬럼·단위·주의 |
|---|---|---|
| `daily_bars_adjusted` | `read_prices`(기본) | open·high·low·close REAL(백조정 배수 적용, `storage.py:200-203`), `volume` 은 **미조정 원 거래량**(`:204`, `:485`), `trade_value` 는 **백만원**(SCHEMA 주석 `:103-104` 의 `close*volume/1e6`), `source` = `'kiwoom'`·`'naver'`(폐지 백필). 2026-09-14~ 고가·저가·종가·거래량은 애프터마켓 혼입. |
| `daily_bars` | `market_cap_asof(_bulk)`, `shares_backfill_pending` | `close` INTEGER. `price_adjust.py:5` 에 따르면 원 일봉이 아니라 **키움 수정주가**(다운로드 시점 기준)를 이어 붙인 것이다. |
| `daily_bars_raw` | `read_seam_sources` | 원 종가(`close > 0` 만). 폐지 백필이 없다(`source='kiwoom_raw'`, `tests/test_read_prices_guard.py:145`). |
| `supply_demand` | `read_supply_demand`, `read_seam_sources`(`abs(close)`), 가드 | 주체 컬럼(`individual`·`foreign_`·`institution`·`etc_corp`·세부)은 **순매매 수량(주)**, INTEGER. `flu_rt` 는 등락률 ×100. 키움 행은 11분류, 네이버 폐지 백필은 외국인·기관만 있고 나머지는 **NULL**(0 ≠ NULL, `:95-97`). |
| `earnings` | `read_earnings` | (code, period, knowledge_date) PK, 정정공시는 새 행(`:166-169`). `avail_date` 는 제출 마감일 고정값이라 18% 가 실제보다 이르다(레포 CLAUDE.md). |
| `earnings_disclosures` | `read_periodic_filings` | `kind='periodic'` 의 `min(rcept_dt)`. |
| `corporate_actions` | `read_seam_sources` | (code, date) 사건. |
| `naver_investor_trend` | `read_investor_trend` | 순매수 수량(주), 보유율(%). 상장·폐지 같은 정의(`:210-211`). |
| `naver_research_reports` | `read_research_reports` | `write_date` 에 시각 없음 — 다음 거래일부터 쓸 것(`:224`). 이 함수는 시점 이동을 하지 않는다. |
| `shares_outstanding_history` | `market_cap_asof(_bulk)`, `shares_backfill_pending` | `date`·`shares_outstanding`. Postgres 쪽에는 `knowledge_date` 컬럼도 있다(`price_adjust.py:561-562`, `research/experiments/ml_forecast_data.py:72`). sqlite `SCHEMA` 에는 없다(`:159-164`). |
| `delisted_stocks` | `_assert_table_has_delisted` | 폐지 종목 마스터. |
| `backfill_markers` | `shares_backfill_pending` | 있으면 "영구 결측" 종목 제외. |
| `.env`(CWD) | `load_env_db` | `KR_QUANT_DB` 한 줄만 파싱. |

호출자가 넘기는 것: `read_seam_sources` 의 `dates` 는 `.date()` 를 가진 Timestamp 원소(`:513`), `market_cap_asof_bulk` 의 `df` 는
`code`·`date` 컬럼(문자열 `YYYY-MM-DD` 또는 tz-naive datetime64).

### 처리

1. **연결**: `connect` (`:250-271`) — 문자열이 PG 접두면 `psycopg2.connect(db_path)` 를 그대로 돌려준다. 세션 설정(읽기 전용,
   `statement_timeout`)을 하지 않는다. sqlite 면 부모 디렉터리를 만들고 `row_factory=sqlite3.Row`, `init_db` 로
   `_add_missing_columns` → `executescript(SCHEMA)` 를 실행한다(`:298-301`).
2. **가격**: `read_prices` (`:461-501`) — `end` 가 있으면 `check_price_end(end)`(`pipeline/checks.py:44-50`, `AFTERMARKET_FROM`
   = `"2026-09-14"` 이상이면 `CheckError`) 후 `WHERE date <= end ORDER BY code, date`. `end=None` 이면 정렬 없이 표 전체(`:487`).
   이어서 `_assert_universe_has_delisted` (`:722-748`) 가 `source='naver'` 이고 `date <= end` 인 코드 집합을 DB 에서 다시 읽어 결과와
   교집합이 있는지 본다. 기본 표가 아닌데 폐지 행이 없고 기본 표에는 있으면 거부한다(`:731-736`).
3. **실적**: `read_earnings` (`:376-439`)
   - `all_versions=True`: 버전을 접지 않는다. `until` 이 있으면 `avail_date <= until AND knowledge_date <= until` 로 DB 에서 자른다(`:420-422`).
   - 접는 모드 PG: `SELECT DISTINCT ON (code, period) … ORDER BY code, period, knowledge_date DESC`, `asof` 가 있으면 `knowledge_date <= asof`(`:423-429`).
   - 접는 모드 sqlite: 상관 서브쿼리 `knowledge_date = MAX(knowledge_date)`(`:431-438`). `asof` 이하 버전이 없으면 MAX 가 NULL → 그 키 행이 빠진다.
4. **정기보고서 접수일**: `read_periodic_filings` (`:442-454`) — `rcept_dt <= until` 인 (code, period) 별 `min(rcept_dt)` 를 `per` 로.
5. **수급**: `read_supply_demand` (`:553-619`) — 요청 컬럼에 키움 전용 컬럼이 있고 `require_delisted` 이며 명시 허용이 없으면
   즉시 `AssertionError`(`:589-600`). 날짜·소스 WHERE 를 바인딩해 읽고, `_assert_supply_has_delisted` 가 같은 구간의 네이버 소스 코드와 교집합을 본다(`:622-639`).
6. **투자자동향·리포트**: `_date_where` 로 구간을 자르고 `_assert_table_has_delisted` 가 `delisted_stocks` 에 든 코드의 같은 구간 행과 교집합을 본다(`:669-683`).
7. **이음매 재료**: `read_seam_sources` (`:504-536`) — `[dates[0], end]` 구간의 `daily_bars_raw.close`(>0)와 `abs(supply_demand.close)`(≠0)를
   `(len(codes), len(dates))` NaN 행렬에 꽂는다(`get_indexer` 로 패널 좌표 밖은 버림). `corporate_actions` 사건을 같은 구간으로 읽는다. 결과에 `end` 뒤 날짜가 있으면 `AssertionError`.
8. **백필 진행률**: `shares_backfill_pending` (`:756-792`) — 2016~2025 에 비네이버 일봉이 있는데 2026-01-01 전 주식수 행이 하나도 없는 종목 수. `backfill_markers` 가 있으면 제외.
9. **시가총액**: `market_cap_asof` (`:795-833`) — `daily_bars.close` 정확 일치 × `shares_outstanding_history` 의 `date <= 조회일` 최신 행. 0 이하 주식수·NULL 은 `None`.
   `market_cap_asof_bulk` (`:836-924`) — 요청 (code, 날짜) 종가만 `IN` 으로 읽고, 주식수는 코드 전체 이력을 읽어 `merge_asof(direction="backward", by="code")`.
10. **쓰기**: `upsert_daily_bars_adjusted` → `_upsert` (`:320-357`) — PG 는 `execute_values(page_size=1000)` + `ON CONFLICT (code, date) DO UPDATE`, 실패 시 rollback 후 재발생. 끝에 한 번 commit.

### 출력

- 모든 `read_*` 는 pandas DataFrame(컬럼 = 요청 `cols`, dtype 은 드라이버가 정함 — PG `date` 는 `datetime.date`/object, sqlite 는 문자열).
  날짜 문자열화는 호출자 몫이다(예 `research/experiments/inst_flow_accel_gate.py:54`).
- `read_prices` 는 `end` 를 줄 때만 (code, date) 정렬을 보장한다.
- `read_seam_sources` 는 float ndarray 두 개(행 = `codes` 순서, 열 = `dates` 순서, 없는 칸 NaN)와 사건 DataFrame.
- `market_cap_asof_bulk` 는 원 단위 시총 Series(입력 index 정렬, 결측 NaN). `market_cap_asof` 는 int(또는 None).
- 부수효과: `connect`(sqlite)는 파일·디렉터리를 만들고 DDL·`ALTER TABLE` 을 실행한다. `load_env_db` 는 `os.environ["KR_QUANT_DB"]` 를 설정한다.
  `upsert_daily_bars_adjusted` 는 `daily_bars_adjusted` 에 쓴다(이 모듈의 유일한 DB 쓰기). 네트워크는 DB 연결뿐이다.

### 흐름도

```
 .env ──load_env_db──► os.environ[KR_QUANT_DB] ──db_default──► DSN / sqlite path
                                                              │
                                                           connect()
                                          ┌───────────────────┴──────────────────┐
                                 psycopg2 (세션 설정 없음)                 sqlite3 + init_db(SCHEMA, ALTER)
                                          │                                      │
   daily_bars_adjusted ─► read_prices ─ end? ─► check_price_end(<2026-09-14) ─► WHERE date<=end ORDER BY
                                    └─► _assert_universe_has_delisted(source='naver') ─► DataFrame
   earnings ─► read_earnings ─ all_versions? ─┬─ yes ─► (until: avail_date,knowledge_date<=until) ─► 전 버전
                                             └─ no ─► DISTINCT ON / MAX(knowledge_date<=asof) ─► (code,period) 1행
   earnings_disclosures ─► read_periodic_filings ─► min(rcept_dt) per (code,period)
   supply_demand ─► read_supply_demand ─ 키움전용 컬럼 검사 ─► WHERE date/source ─► _assert_supply_has_delisted
   naver_* ─► read_investor_trend / read_research_reports ─► _assert_table_has_delisted(delisted_stocks)
   daily_bars_raw + supply_demand + corporate_actions ─► read_seam_sources ─► code×date 행렬 2개 + 사건
   daily_bars.close × shares_outstanding_history(date<=d) ─► market_cap_asof(_bulk)
   price_adjust.rebuild_adjusted_table ─► upsert_daily_bars_adjusted ─► _upsert ─► daily_bars_adjusted (쓰기)
```

## 4. 의존 관계

이 파일이 import 하는 것:

- 표준 라이브러리: `os`, `re`, `sqlite3`, `pathlib.Path`, `typing.Any` (모듈 머리, `:16-20`).
- 지연 import: `psycopg2`(`:258`), `psycopg2.extras`(`:336`), `pandas`(각 read 함수), `numpy`(`:509`),
  `swing_it.pipeline.checks.check_price_end`(`:491`). `pipeline/checks.py:16` 은 다시 `swing_it.price_adjust.AFTERMARKET_FROM` 을 import 한다
  — 즉 `read_prices` 의 오염 경계는 `price_adjust.py:107` 상수가 정한다.

이 파일을 쓰는 곳(grep `swing_it.storage`·`from swing_it import storage` 기준, src·scripts·research·examples·tests 에서 43개 파일, 89줄):

- `src/swing_it/price_adjust.py:480,501,555,584,602` — `_is_pg`, `ADJUSTED_BAR_COLUMNS`, `upsert_daily_bars_adjusted`, `connect`, `db_default`(운영 조정 경로).
- `src/swing_it/features/earnings_asof.py:103-104` — `read_earnings(all_versions=True, until=end)`, `read_periodic_filings`.
- `src/swing_it/book/riskmodel.py:33` — `read_seam_sources`.
- `src/swing_it/news/pairs.py:314` — `read_prices(con, cols=("code","date","trade_value"))`(end 없음), `:398` `connect`·`db_default`·`load_env_db`.
- `src/swing_it/news/judgments_db.py:281` — `connect`, `load_env_db`(판정 원장 쓰기용 연결).
- `src/swing_it/strategies/pead.py:305` — `read_prices`(end 없음).
- `scripts/compare_price_adjust.py:60-61` — `read_prices(table="daily_bars_adjusted"/"daily_bars_adj_v2", require_delisted=False)`.
- `research/signals/catalyst_flow.py:66` — `read_supply_demand(cols=(code,date,foreign_,institution), start=…)`.
- `research/experiments/inst_flow_accel_gate.py:53,56,98,139` — `read_prices`, `read_supply_demand`, `market_cap_asof_bulk`, `shares_backfill_pending`.
- `research/experiments/ml_forecast_data.py:176,178` — `read_investor_trend`, `read_research_reports`.
- `research/experiments/regime_switch.py:56` — `read_earnings` 접는 모드, `asof` 없음.

함수별 호출 줄 수(storage.py 자신·import 줄 제외): `read_prices` 33, `load_env_db` 27, `connect(` 31, `db_default` 19, `read_earnings` 13,
`read_supply_demand` 6, `read_seam_sources`·`read_periodic_filings`·`read_investor_trend`·`read_research_reports` 각 3,
`market_cap_asof_bulk`·`shares_backfill_pending` 각 2, `upsert_daily_bars_adjusted` 1.

## 5. 함수별 심층 리뷰

### `load_env_db` (`:27-49`)

- 하는 일: `KR_QUANT_DB` 가 환경에 있으면 그대로, 없으면 CWD `.env` 에서 `KR_QUANT_DB` 로 **시작하는** 첫 줄의 `=` 오른쪽을 따옴표만 벗겨 환경에 싣는다.
- 전제: 명시적 opt-in. `db_default` 는 이걸 부르지 않아서, export 하지 않은 셸은 로컬 sqlite 폴백이 보장된다(`:30-33`).
- 경계값: `export KR_QUANT_DB=…` 형식 줄은 `startswith("KR_QUANT_DB")` 가 거짓이라 무시된다. `KR_QUANT_DB_RO=…` 같은 다른 이름도
  접두가 같아 먼저 나오면 그 값을 읽는다(`:44`). 값 뒤 인라인 주석(`# …`)은 벗기지 않는다. CWD 기준이라 다른 디렉터리에서 실행하면 빈 문자열.
- 발견: 접두 일치(#S3). 레포 CLAUDE.md 가 권하는 로더는 `set -a; . ~/git/quant-airflow/.env; set +a` 이고 이 함수는 CWD `.env` 만 본다 — 문서상 두 경로가 공존한다(Info).

### `db_default` (`:52-60`)

- `KR_QUANT_DB` 또는 `default_db_path()` 문자열. 부수효과 없음. 빈 문자열 환경변수는 거짓이라 sqlite 로 떨어진다.

### `INVESTOR_COLUMNS`·`SCHEMA` (`:64-242`)

- `INVESTOR_COLUMNS` 순서가 `supply_demand` 의 컬럼 순서를 정한다(`:63`). 이 sqlite 스키마는 로컬 개발·테스트용이며 PG 와 동일하다는 보장은 없다.
  실제로 PG `shares_outstanding_history` 에는 `knowledge_date` 가 있으나(`price_adjust.py:561-566` 이 존재 여부를 런타임에 확인) 여기 DDL(`:159-164`)에는 없다.
  그래서 sqlite 테스트는 주식수 정정 이력 경로를 재현하지 못한다.
- `daily_bars_raw`·`corporate_actions`·`earnings_disclosures`·`backfill_markers`·`daily_bars_adj_v2` 는 SCHEMA 에 없다. sqlite 에서 `read_seam_sources`·
  `read_periodic_filings` 를 부르면 "no such table" 로 죽는다(`tests/test_book_units.py:204` 는 테스트가 표를 직접 만든다).
- 단위 주석: `trade_value` 근사 = `close*volume/1e6`(백만원, `:103-104`), `daily_bars_adjusted.volume` 미조정(`:204`), 주체 컬럼 INTEGER(수량).

### `default_db_path` (`:245-247`)

- `Path(__file__).resolve().parents[2] / "data" / "swing_it.db"`. 설치형 배포(site-packages)에서는 레포 밖 경로가 되지만 이 레포는 PYTHONPATH/editable 로 쓴다.

### `connect` (`:250-271`)

- PG: `isinstance(db_path, str) and startswith(_PG_PREFIXES)` 일 때만 PG. `Path` 객체로 DSN 을 넘기거나 `postgresql+psycopg2://` 같은 SQLAlchemy 형식은
  sqlite 경로로 해석되어 `Path(...).parent.mkdir(parents=True)` 가 `postgresql+psycopg2:` 디렉터리를 만들고 빈 sqlite 를 연다 — 조용한 폴백(#S5).
- **읽기 전용을 강제하지 않는다.** 레포 CLAUDE.md 는 "DB(TimescaleDB `kr_quant`, 읽기 전용) … 연결은 `con.set_session(readonly=True)`" 를 요구하지만,
  `connect()` 는 쓰기 가능한 세션을 돌려준다(`:260-264`). 실제로 `set_session(readonly=True)` 를 거는 곳은 `scripts/compare_price_adjust.py:40` 과
  research 러너 13곳(`research/experiments/smallcap_s1.py:25` 등)뿐이다. 읽기만 하는 src 의 `news/pairs.py:398` 와
  `connect` 를 그대로 쓰는 research 러너(`pead_refinement.py`, `prop_feasibility.py`, `regime_switch.py`, `inst_flow_accel_gate.py` 등)는 쓰기 가능 세션으로 읽는다(#S2).
  같은 함수를 정당한 쓰기 경로도 쓴다 — 운영 `price_adjust.rebuild_adjusted_table` 과 판정 원장 `news/judgments_db.py:281`(`INSERT … ON CONFLICT`, `:147,160`).
  그래서 기본값을 읽기 전용으로 바꾸려면 쓰기용 진입점을 분리해야 한다.
- sqlite: 매 연결마다 DDL·ALTER 를 실행하므로 sqlite 연결은 "읽기 전용"이 될 수 없다(`:270`). `":memory:"` 도 동작한다(`tests/test_price_adjust.py:70`).

### `_add_missing_columns`·`init_db` (`:286-301`)

- 기존 표에만 빠진 컬럼을 `ALTER TABLE … ADD COLUMN` 한다. 표가 없으면(`PRAGMA` 결과 공집합) 건너뛰고 `SCHEMA` 가 만든다.
- 순서 전제: `_add_missing_columns` 를 `SCHEMA` 보다 먼저 돌려야 `idx_earnings_asof`(knowledge_date 참조) 생성이 죽지 않는다(`:274-278`). 맞게 되어 있다.
- 경계값: `earnings.knowledge_date` 를 `TEXT`(NULL 허용)로 추가한다. PK 에는 들어가지 못하고(기존 PK 그대로), 기존 행의 knowledge_date 는 NULL 이다.
  그 상태에서 `read_earnings` sqlite 경로는 `MAX(knowledge_date)` 가 NULL → `=` 비교가 거짓이라 **모든 기존 행이 사라진다**(`:434-436`). 마이그레이션된 구버전 로컬 DB 한정이다(#S9, Low).
- 테스트 없음.

### `_is_pg` (`:304-305`)

- `sqlite3.Connection` 이 아니면 전부 PG 로 본다. 다른 DB-API 연결(예: 테스트의 MagicMock)도 PG 로 분류된다.

### `_upsert` (`:320-357`)

- PG: `INSERT … VALUES %s ON CONFLICT (pk) DO UPDATE SET c=EXCLUDED.c`, `execute_values(page_size=1000)`. 예외 시 rollback·재발생, 성공 시 `con.commit()` 한 번.
  여러 페이지가 한 트랜잭션이라 독자는 이전 판 또는 새 판 전체를 본다.
- sqlite: `INSERT OR REPLACE` + `executemany`, 예외 시 rollback 하지 않는다(연결이 미커밋 상태로 남는다).
- 경계값: `records` 비면 0. `update_cols` 가 비면(`cols == pk_cols`) `SET` 절이 비어 SQL 문법 오류 — 현재 호출자(ADJUSTED_BAR_COLUMNS)로는 도달 불가.
  `table`·`cols` 는 f-string 보간이라 모듈 상수로만 불러야 한다.
- 행 삭제 경로가 없다. 원본 `daily_bars` 에서 사라진 (code, date) 는 `daily_bars_adjusted` 에 남는다 — `price_adjust.py.md` #P2 참조.

### `upsert_daily_bars_adjusted` (`:365-367`)

- `ADJUSTED_BAR_COLUMNS` 순서 튜플을 기대한다. 호출자는 `price_adjust.rebuild_adjusted_table`(`price_adjust.py:591-592`) 하나다.

### `read_earnings` (`:376-439`)

- 접는 모드의 의미: "`asof` 시점에 알려진 최신 정정본". `asof=None` 이면 **오늘 기준 최신 정정본** — docstring 이 직접 "조용한 룩어헤드"라고 경고한다(`:403-404`).
  백테스트는 `all_versions=True` 로 받아 `features.fundamentals.earnings_yoy_panel(knowledge_col=…)` 에서 날짜별로 고르라고 적는다(`:395-399`).
- 경계값:
  - `asof=""` 는 두 드라이버 모두 거짓값이라 최신으로 읽힌다(`:424,432`). docstring(`:389-390`)은 sqlite 만 그렇다고 쓰지만 PG 분기도 `if asof` 다(Info).
  - sqlite 는 문자열 비교라 `20200601` 형식이면 틀린 결과(`:389`).
  - `until` 모드는 `avail_date IS NULL` 행을 버린다(`:421`, NULL 비교).
  - `cols` 에 `knowledge_date` 가 없으면 all_versions 결과로 버전을 구분할 수 없다(`:392-393` 이 경고).
- 발견: 위험한 기본값. 기본 호출 `read_earnings(con)` 이 최신 정정본을 과거에 붙이는 룩어헤드 모드인데 예외 없이 돈다. 실제로
  `research/experiments/regime_switch.py:56-57` 이 `asof`·`all_versions` 없이 부르고 `knowledge_date` 를 요청만 한다(그 뒤 쓰임은 이 리뷰 범위 밖 — 확인 필요)(#S7).
- `avail_date` 18% 미래정보 문제(레포 CLAUDE.md)는 이 함수가 아니라 `features/earnings_asof.py` 가 `read_periodic_filings` 로 보정한다. 이 함수는 `avail_date` 원값을 그대로 낸다.

### `read_periodic_filings` (`:442-454`)

- `cur.fetchall()` 을 DataFrame 으로. PG `rcept_dt` 가 DATE 면 `per` 는 `datetime.date`, sqlite 면 문자열 — 드라이버별 dtype 이 다르다. `until` 이하 행만 읽는다(봉인 창 보호).

### `read_prices` (`:461-501`)

- 불변식: `end` 를 주면 2026-09-13 이하만, (code, date) 정렬. `end=None` 이면 오염 구간 포함 전체, 정렬 없음(`:482-487`).
- 생존편향 가드는 "폐지 코드와 **교집합이 하나라도** 있으면 통과"다(`:743`). 폐지 종목 대부분을 떨어뜨린 필터(예: 표본 일부만 남긴 조건)는 잡지 못한다 — 존재 검사이지 커버리지 검사가 아니다(#S8).
  다만 이 함수에는 호출자가 WHERE 를 붙일 수단(`start`·코드 필터)이 없어 실제로 생기는 좁힘은 `table` 선택뿐이고, 그건 `:731-736` 이 막는다.
- `start` 가 없다. 모든 호출이 표 첫날부터 읽는다(약 570만 행, `:332`) — 메모리·시간 비용(Info).
- `table` 은 f-string 보간이다(`:498`). 정문 가드가 `source` 컬럼을 요구하므로 `source` 없는 표를 넘기면 가드 SQL 이 DB 오류로 죽는다.
- 기본값 정책 `end=None` 이 오염 구간을 포함한다는 점은 docstring 과 린트 (k)(`scripts/check_guardrails.py:780`)로 관리된다. 린트는 파이프라인을 선언한 러너에만
  `end=` 를 요구하므로, `src/swing_it/news/pairs.py:314`·`src/swing_it/strategies/pead.py:305` 처럼 src 안의 호출은 오염 구간 `trade_value` 까지 읽는다(#S6).
  `trade_value` 가 애프터마켓 혼입 대상인지는 레포 CLAUDE.md 가 "고가·저가·종가·거래량"만 들어 명시하지 않는다 — 확인 필요.

### `read_seam_sources` (`:504-536`)

- `dates[0].date()` — `dates` 가 DatetimeIndex/Timestamp 열이어야 한다. 문자열 리스트면 `AttributeError`.
- 같은 (code, date) 가 중복이면 마지막 값이 남는다(PK 로 불가능에 가깝다).
- `supply_demand.close` 에 `abs()` 를 건다(`:519`). 이는 이 표의 종가가 부호를 가질 수 있다는 전제다. 그런데 같은 표를 원주가로 쓰는
  `price_adjust.read_inputs` 는 `s.close` 를 부호 그대로 쓴다(`price_adjust.py:515,522`) — 두 정문의 가정이 어긋난다(#S10, 확인 필요; 실제 DB 에 음수 종가가 있는지 DB 조회로 확인해야 한다).
- `end` 를 `check_price_end` 로 검사하지 않는다. `daily_bars_raw` 종가는 애프터마켓 뒤 19:00 스냅숏 문제가 있다(`price_adjust.py:67-69`). 대조용 재료이므로 영향은 이음매 판정 정확도에 한정된다(Info).
- `end` 뒤 날짜 검사(`:524-525,534-535`)는 SQL `BETWEEN` 이 이미 보장하므로 방어용이다.

### `read_supply_demand` (`:553-619`)

- 핵심 계약: 키움 전용 컬럼(`individual`·`etc_corp`·기관 세부)을 요청하면서 폐지 포함을 요구하면 시끄럽게 실패한다(`:591-600`).
- **기본 `cols` 로 부르면 항상 실패한다.** `_SUPPLY_READ_COLS` 에 `individual` 이 들어 있어(`:540`) `read_supply_demand(con)` 은 무조건 `AssertionError` 다(#S11, Low).
  의도된 "명시 강제"일 수 있으나 기본값이 쓸 수 없는 상태다.
- `sources=('kiwoom',)` 로 좁히면 폐지 행이 빠지므로 `require_delisted=False` 도 함께 줘야 한다. 오류 메시지(`:597-599`)는 `allow_individual_survivorship=True` 만 언급해 둘째 검사(`_assert_supply_has_delisted`)에서 다시 막힌다(Info).
- `require_delisted=False` 면 키움 전용 컬럼 검사도 건너뛴다(`:591`) — 명시 opt-out 이므로 설계대로다.
- 단위: 반환 주체 컬럼은 **수량(주)** 이다. 금액이 필요하면 호출자가 × 종가(근사)를 해야 한다. 이 함수는 단위 변환을 하지 않는다. NULL(네이버 미제공) 은 NaN 으로 오며 0 과 구별된다.
- `close` 를 요청할 수 있지만 `NAVER_SUPPLY_COLS`·`KIWOOM_ONLY_SUPPLY_COLS` 어디에도 없어 검사 대상이 아니다. `supply_demand.close` 는 `daily_bars.close` 와 다른 계열이다(`:840-844`).
- `INSTITUTION_DETAIL_COLS` 주석은 "기관 세부 8종"(`:541`)이지만 튜플은 7개다(`:542-543`) (#S12, Info).

### `_assert_supply_has_delisted` (`:622-639`)

- 기대 집합 = 같은 구간 `source='naver'` 코드. 비면 통과. `code` 를 안 뽑으면 통과(`:631-632`) — `_assert_universe_has_delisted` 는 같은 상황에서 거부한다(`:738-742`). 정문 간 비대칭(#S13, Low).

### `_fetch_codes`·`_date_where` (`:648-666`)

- 단순 헬퍼. `_date_where` 는 바인딩만 쓴다.

### `_assert_table_has_delisted` (`:669-683`)

- `delisted_stocks` 서브쿼리로 기대 집합을 정한다. `code` 미선택이면 통과(위와 같은 비대칭).

### `read_investor_trend`·`read_research_reports` (`:686-719`)

- 시점 이동을 하지 않는다. `naver_research_reports.write_date` 는 시각이 없어 "다음 거래일부터"(`:224`) 써야 하는데 그 책임은 호출자에게 있다(`research/experiments/ml_forecast_data.py:178` 확인 필요).

### `_assert_universe_has_delisted` (`:722-748`)

- `end` 까지 폐지 시세가 있는지 본다(`start` 없음 — `read_prices` 에 start 가 없으므로 일치).
- 기본 표 아닌 표에서 폐지 행이 없을 때 기본 표 확인(`:731-736`) — `daily_bars_raw` 를 몰래 유니버스로 쓰는 경로를 막는다(테스트 `tests/test_read_prices_guard.py:144-153`).

### `shares_backfill_pending` (`:756-792`)

- 2016-01-01~2025-12-31 하드코딩 창. 2026 년 상장 종목은 세지 않는다.
- `to_regclass` 는 PG 전용이라 sqlite 에서 예외 → `con.rollback()` 후 마커 없이 진행(`:774-778`).
- docstring 은 "완료되면 60 근처로 수렴"(`:757`)이라 쓰고 `SHARES_RESIDUAL_OK` 주석은 "완료 상태의 기대값은 0"(`:751-752`), 문턱은 10 이다 — 서로 다른 숫자(#S14, Low).
- 테스트 없음.

### `market_cap_asof` (`:795-833`)

- **가격 계열 불일치(확인 필요, High).** 종가를 `daily_bars.close` 에서 읽는다(`:807-809`). `price_adjust.py:5-7` 에 따르면 `daily_bars` 는 원 일봉이 아니라
  **키움 수정주가**(내려받은 시점까지의 기업행동을 반영해 과거를 고친 값)를 덩어리로 이어 붙인 것이다. 레포 CLAUDE.md(정정 G21-1)는 "시총 = **원 종가** × 그 시점 주식수"를 요구한다.
  분할·병합 이전 날짜에서 수정주가 × 그때 주식수는 시총을 분할비만큼 틀리게 만든다. `market_cap_asof_bulk` docstring 이 든 예(`:843-844`, 118000 2026-03-25 `daily_bars.close=2410` vs `supply_demand.close=241`)가
  정확히 10배 차이로, 수정주가와 원 종가의 차이로 읽힌다(#S1).
- **주식수 as-of 가 `knowledge_date` 가 아니라 기준일 `date` 다(확인 필요, High).** `WHERE date<=? ORDER BY date DESC LIMIT 1`(`:817-819`). 레포 CLAUDE.md 는
  "상장주식수 `shares_outstanding_history` 는 knowledge_date 기준 as-of 로 쓴다"고 적고, `price_adjust.py:53-55` 는 기준일 스냅숏이 점프 날보다 늦게 공시(knowledge_date)되는 경우가 있다고 적는다.
  그러면 `date <= d` 인 행이라도 d 시점에는 몰랐던 값(뒤에 백필·정정된 값)을 쓴다 — 시점 데이터에서 미래 정보다. 같은 `date` 에 정정 이력이 여럿(`price_adjust.py:553-554`)이면
  `LIMIT 1` 이 어느 판을 고를지 정해지지 않는다(#S1 에 포함). docstring 의 "avoid lookahead bias"(`:799-801`)는 기준일 기준으로만 참이다.
- 애프터마켓: 2026-09-14 이후 `daily_bars.close` 는 통합가라 그 날짜 시총은 오염된 종가를 쓴다. 날짜 가드가 없다(#S4).
- 0 이하 주식수를 결측으로 본다(`:831`) — 설계대로. 0 행이 최신이면 그 이후 모든 조회가 None(`:826-830` 이 경고, 상류에서 막음).

### `market_cap_asof_bulk` (`:836-924`)

- per-row 와 같은 의미를 목표로 한다. 쿼리 두 번: 요청 날짜 종가만 `IN`, 주식수는 코드 전체 이력(날짜 제한 없음, backward as-of 라 미래 행은 안 쓰인다).
- 날짜 처리: tz-aware 거부(`:872-874`), `pd.to_datetime(date_strs)` 로 파싱 실패를 앞당긴다(`:878`), `_ISO_DAY` 에 맞는 문자열만 쿼리(`:879`).
  datetime64 입력은 `astype(str)` 로 `YYYY-MM-DD` 가 된다(테스트 `tests/test_storage.py:213-214` 이 per-row 와 같음을 확인).
- `merge_asof` 는 `shares.sort_values(["date","code"])`(`:903`) 기본 정렬(비안정)이라, 같은 (code, date) 주식수 행이 여럿(PG 정정 이력)이면 어느 행이 마지막인지 정해지지 않는다.
  per-row 의 `LIMIT 1` 도 정해지지 않으므로 두 함수가 갈릴 수 있다(#S1 의 일부, sqlite 테스트는 PK (code,date) 라 재현 불가).
- `by="code"` 는 dtype 이 같아야 한다. 호출자 `df.code` 가 int 면 DB 문자열과 맞지 않아 전부 NaN 또는 MergeError(Info).
- 빈 `df` → 빈 float Series. `bars`·`shares` 가 비면 전부 NaN.
- #S1·#S4 는 per-row 와 동일하게 적용된다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| S1 | High (확인 필요) | `src/swing_it/storage.py:807-833`, `:883-918` | `market_cap_asof(_bulk)` 가 (a) 원 종가가 아니라 키움 수정주가인 `daily_bars.close` 를 쓰고(`price_adjust.py:5`), (b) 주식수를 `knowledge_date` 가 아니라 기준일 `date` 로 as-of 하며, (c) 같은 기준일 정정 이력 중 하나를 비결정적으로 고른다. 레포 규칙(정정 G21-1: 원 종가 × knowledge_date as-of 주식수)과 다르다. 호출자 `research/experiments/inst_flow_accel_gate.py:98`. | 원 종가(`daily_bars_raw`/`supply_demand.close` 확정치)와 `knowledge_date < d` 조건(또는 다음 거래일부터)으로 바꾸고, 같은 기준일은 `knowledge_date` 최신으로 결정적으로 고른다. PG 스키마로 회귀 테스트(정정 2판·분할 전후). |
| S2 | Medium | `src/swing_it/storage.py:257-264` | `connect()` 가 PG 세션을 읽기 전용으로 두지 않는다. 레포 규칙은 `set_session(readonly=True)`. src(`news/pairs.py:398`)와 다수 research 러너가 쓰기 가능 세션으로 읽는다. | `connect(..., readonly=True)` 기본값 + 쓰기 경로(`price_adjust.main --rebuild-db`, `news/judgments_db.connect_db`)만 `readonly=False` 로 명시. 가드레일 린트에 규칙 추가. |
| S3 | Low | `src/swing_it/storage.py:44` | `.env` 파서가 `startswith("KR_QUANT_DB")` — `KR_QUANT_DB_*` 다른 키를 먼저 만나면 그 값을 쓰고, `export KR_QUANT_DB=` 줄은 무시한다. | `re.match(r"(export\s+)?KR_QUANT_DB\s*=", line)` 로 정확 일치. |
| S4 | Medium | `src/swing_it/storage.py:807-809`, `:883-888` | 시총 종가에 2026-09-14~ 애프터마켓 혼입 `daily_bars.close` 를 날짜 가드 없이 쓴다. | `check_price_end` 와 같은 경계 검사 또는 정규장 종가 원천 사용. |
| S5 | Low | `src/swing_it/storage.py:257,266-268` | PG 판별이 `str` + 두 접두만 본다. `Path` DSN·`postgresql+psycopg2://` 는 sqlite 로 떨어져 엉뚱한 디렉터리·빈 DB 를 만든다. | `://` 를 포함하는데 PG 접두가 아니면 `ValueError`. |
| S6 | Medium | `src/swing_it/storage.py:482-487`; 호출 `src/swing_it/news/pairs.py:314`, `src/swing_it/strategies/pead.py:305` | `read_prices(end=None)` 기본이 오염 구간 포함 전체를 읽는다. 린트 (k) 는 파이프라인 선언 러너만 `end=` 를 요구해 src 호출이 빠져 있다. | src 호출자에 `end=` 를 넣거나, `end=None` 을 명시 키워드(`allow_contaminated=True`)로 바꾼다. |
| S7 | Low | `src/swing_it/storage.py:376-377,423-439`; 호출 `research/experiments/regime_switch.py:56` | `read_earnings(con)` 기본값이 최신 정정본을 과거에 붙이는 룩어헤드 모드인데 경고·예외가 없다. | 백테스트 호출 경로에서 `asof` 또는 `all_versions` 중 하나를 필수로. |
| S8 | Low | `src/swing_it/storage.py:633,680,743` | 생존편향 가드가 "폐지 코드와 교집합 ≥1" 존재 검사다. 폐지 종목 대부분을 떨군 결과도 통과한다. | 기대 집합 대비 포함 비율 문턱(예 ≥95%)으로 강화. |
| S9 | Low | `src/swing_it/storage.py:280,431-438` | 구버전 sqlite 에 `knowledge_date` 를 NULL 로 추가하면 `read_earnings` sqlite 경로가 `= MAX(NULL)` 로 기존 행을 전부 버린다. | 마이그레이션 때 `knowledge_date = COALESCE(knowledge_date, avail_date)` 백필 또는 NULL 처리. |
| S10 | Low (확인 필요) | `src/swing_it/storage.py:519` vs `src/swing_it/price_adjust.py:522` | `read_seam_sources` 는 `abs(supply_demand.close)` 를 쓰고 `price_adjust.read_inputs` 는 부호 그대로 쓴다. 음수 종가가 있으면 조정 쪽에서 그날 원주가가 없는 것으로 처리된다. | DB 에서 `supply_demand.close < 0` 행 수를 확인하고 두 정문의 가정을 맞춘다. |
| S11 | Low | `src/swing_it/storage.py:540,589-600` | `read_supply_demand(con)` 기본 컬럼에 `individual` 이 있어 기본 호출이 항상 `AssertionError`. | 기본 컬럼을 `("code","date","foreign_","institution")` 로. |
| S12 | Info | `src/swing_it/storage.py:541-543` | 주석 "기관 세부 8종", 튜플은 7개. | 주석 정정. |
| S13 | Low | `src/swing_it/storage.py:631-632,678` vs `:738-742` | 수급·동향·리포트 가드는 `code` 미선택이면 통과, 가격 가드는 거부한다. | 가격 가드와 같이 거부로 통일. |
| S14 | Low | `src/swing_it/storage.py:751-753,757` | 백필 잔여 기대값이 docstring "60 근처", 상수 주석 "0", 문턱 10 으로 셋이 다르다. | 현재 운영 값 기준으로 하나로 맞춘다. |

## 7. 테스트 커버리지

- `tests/test_storage.py` (277줄): `connect` PG 분기(psycopg2 목, `:18-23`), `market_cap_asof` 정상·기준일 룩어헤드·주식수 없음·0주(`:43-84`),
  `market_cap_asof_bulk` 0주 의미 일치(`:87-106`)와 무작위 날짜·형식·tz·결측에서 per-row 일치(`:180-232`), `read_supply_demand` 키움 전용 컬럼 차단·명시 허용·폐지 누락·구간 한정(`:125-178`),
  `read_investor_trend`·`read_research_reports`·`_assert_table_has_delisted`(`:240-277`).
- `tests/test_read_prices_guard.py` (153줄): 폐지 포함·누락·폐지 없음 DB·opt-out·기본 표·`end` 상한과 정렬·애프터마켓 거부·직전 허용·잘못된 end·end 없음 전체·가드 구간·code 미선택·`daily_bars_raw` 거부.
- `tests/test_earnings_asof.py`: `read_earnings` 키당 1행·asof·all_versions+until·ValueError(`:35-107`). sqlite 경로만 — PG `DISTINCT ON` 분기는 미검증.
- `tests/test_book_units.py:211`: `read_periodic_filings`.
- `tests/test_price_adjust.py:69-135`: `upsert_daily_bars_adjusted` sqlite 경로(rebuild 경유).
- `tests/test_check_guardrails.py`: 정문 사용 강제 린트(정문 자체의 동작은 아님).

덮지 않는 경로: `load_env_db`, `db_default`, `_add_missing_columns` 마이그레이션, `_upsert` PG(`execute_values`·rollback), `read_seam_sources`,
`shares_backfill_pending`, `read_earnings` PG 분기, 주식수 `knowledge_date` 가 있는 PG 스키마에서의 시총(S1), 애프터마켓 날짜 시총(S4), 읽기 전용 세션.
모든 테스트가 sqlite `SCHEMA` 위에서 돌기 때문에 PG 전용 컬럼(`shares_outstanding_history.knowledge_date`)과 PG 전용 표(`daily_bars_raw`, `corporate_actions`)가 얽힌 동작은 구조적으로 검증되지 않는다.
