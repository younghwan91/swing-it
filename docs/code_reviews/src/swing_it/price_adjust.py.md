# `src/swing_it/price_adjust.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 627줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`daily_bars` 를 백조정해 `daily_bars_adjusted` 를 만든다. 백테스트 정문 `storage.read_prices` 의 기본 표(`storage.py:457`)가 이 표이므로,
레포의 모든 가격 기반 연구가 이 모듈의 판정을 거친 가격을 읽는다.

모듈 docstring(`price_adjust.py:1-80`)이 문제와 해법을 길게 적는다. 요지는 이렇다.

- `daily_bars` 는 원 일봉이 아니라 **키움 수정주가**(upd_stkpc_tp=1)다. 여러 번 나눠 받은 덩어리를 이어 붙여서, 덩어리 경계에
  "앞 덩어리를 받은 뒤 일어난 기업행동의 누적계수"만큼 계단(**이음매**)이 생긴다(`:5-9`). 이음매는 2019-02-27·2021-07-29·2024-01-08·2016-12-28 등 특정 날짜에 몰린다.
- 옛 판은 "±30% 초과 + 3일 유지"만 봤다. 그래서 30% 안쪽 이음매를 놓쳤고(174칸 중 106칸), 변동이 큰 구간의 이음매를 떨어뜨렸으며, 반올림된 −30% 하한가를 분할로 오판했다(`:11-16`).
- 새 판은 **원주가 대조**를 한다. 같은 날 `daily_bars` 수익률 `r_db` 와 원주가 수익률 `r_raw`(`supply_demand.close` 우선, 없으면 `daily_bars_raw.close`)의
  비 `q = r_db / r_raw` 가 1 이 아니면 계단이다. 계단이 기업행동(그대로 둔다)인지 이음매(그날 앞 이력 전체에 q 를 곱해 그날 수익률을 r_raw 로 만든다)인지는
  **심판** `m = 1 + flu_rt/1e4`(키움 등락률, 기준가 대비)에 가까운 쪽으로 가른다(`:18-32`).
- 예외 규칙: 미반영 기업행동(`unreflected`), 이음매와 큰 기업행동이 겹친 날(`both_off`), 코넥스 이전상장(`transfer_listing`), 심판 없는 날의 제한폭·클러스터 판정
  (`seam_cluster`), 상장주식수 심판(`shares_consolidation`), 2026-09-14~ 애프터마켓 보정(`PAIR_*`, `AM_SMALL`, gap 가능 범위), 원주가 없는 날의 옛 규칙(`legacy_split`)(`:34-69`).
- 알려진 한계를 명시한다: 배당락까지 반영한 키움 계단을 이음매로 되돌리는 연말 12칸(`:41-42`), 2016-12-28 클러스터 가정 오류(`:45-47`), 정지 중 감자+출자전환(`:130`).

### 운영 결합 (중요)

이 모듈은 연구 코드이면서 **운영 데이터 파이프라인의 한 단계**다.

- quant-airflow 의 `daily_price_adjust`·`weekly_price_adjust`·`daily_finalize` DAG 가 swing-it 작업 트리를 PYTHONPATH 로 직접 실행한다(`:76-77`).
  레포 CLAUDE.md: "`~/git/swing-it` 은 운영 체크아웃이다(quant-airflow 가 `/opt/swing-it:ro` 로 라이브 마운트해 `*_price_adjust` 가 돈다)." 실행 형태는
  `python -m swing_it.price_adjust --rebuild-db`(`storage.py:312-314`, `price_adjust.py:79`).
- 따라서 `~/git/swing-it` 의 main 이 갱신되는 순간 다음 DAG 런부터 새 판정이 운영 표 전체에 적용된다. 별도 배포·버전 고정 단계가 없다.
  `rebuild_adjusted_table` 은 전 이력을 처음부터 다시 계산해 덮어쓰므로(`:578-582`), 판정 규칙 변경은 **과거 모든 날짜의 조정가를 소급해 바꾼다**.
  `daily_bars_adjusted` 를 읽은 기존 연구 결과는 DB 에서 그대로 재현되지 않을 수 있다(버전 없는 표).
- import 제약: "numpy·pandas 밖을 import 하지 않는다(2026-09-14 16:55 런이 `krx_quant_core` import 로 죽었다)"(`:76-77`). `LIMIT` 을 `krx_quant_core.market.limits.LIMIT_RATE`
  에서 가져오지 않고 복제한 이유다(`:89`). 이 제약은 운영 경로가 함께 끌어오는 `swing_it/__init__.py` 와 `swing_it/storage.py`(지연 import 하는 `.storage`)에도 사실상 적용된다.
  `tests/test_price_adjust.py:359-371` 은 이 파일의 절대 import 만 검사하고, `tests/test_pipeline_checks.py:219-222` 는 `pipeline`·`book` 의존이 없음을 검사한다.
- 역방향 결합: `src/swing_it/pipeline/checks.py:16` 이 이 모듈의 `AFTERMARKET_FROM` 을 import 해 `read_prices(end=…)` 거부 경계로 쓴다(`checks.py:44-50`).
  이 상수를 바꾸면 조정 판정과 백테스트 정문의 오염 경계가 함께 움직인다.
- 쓰기: 이 모듈이 레포에서 운영 DB 에 쓰는 유일한 경로다(`storage.upsert_daily_bars_adjusted`). 운영 DAG 는 쓰기 가능 연결이 필요하므로 `storage.connect` 를 읽기 전용 기본으로 바꿀 때 이 경로를 예외로 둬야 한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `LIMIT` | 상수 float | `0.30` 일일 가격제한 | — | 90 |
| `DOWN`, `UP` | 상수 float | `0.70`, `1/0.70≈1.4286` 옛 규칙 문턱 | — | 91-92 |
| `PERSIST_DAYS`, `PERSIST_TOL` | 상수 | `3`, `0.25` 옛 규칙 유지 검사 | — | 93-94 |
| `BAND_LO`, `BAND_HI`, `BAND_EPS` | 상수 | `0.70`, `1.30`, `0.002` 가능 수익률 범위 | — | 98 |
| `STEP_TOL`, `ROUND_K` | 상수 | `0.005`, `0.6` 계단 문턱·반올림 여유 | — | 99-100 |
| `EVENT_TOL` | 상수 | `0.02` 기준가 재설정 판정(애프터마켓 전) | — | 101 |
| `AFTERMARKET_FROM` | 상수 str | `"2026-09-14"` | — | 107 |
| `GAP_EPS` | 상수 | `0.005` | — | 108 |
| `CLUSTER_MIN` | 상수 int | `10` 같은 날 이음매 종목 수 | — | 109 |
| `REF_TOL` | 상수 | `0.02` (로그) | — | 110 |
| `PAIR_WINDOW`, `PAIR_TOL`, `AM_SMALL` | 상수 | `20`, `0.003`, `0.10` | — | 115-117 |
| `UP_NOREF` | 상수 | `2.0` 심판 없는 병합 문턱 | — | 121 |
| `SHARES_MIN`, `SHARES_FLAT_TOL` | 상수 | `2.0`, `0.005` | — | 131-132 |
| `FLAG_KINDS` | 상수 tuple | `("noref_jump",)` | — | 133 |
| `BOTH_OFF_MIN` | 상수 | `ln 2` | — | 134 |
| `THIN_DAYS`, `THIN_RATIO` | 상수 | `20`, `0.01` | — | 135 |
| `adjust_prices` | 함수 | `(df: DataFrame, *, cols=("open","high","low","close"), adjust_volume: bool=False, shares: DataFrame\|None=None) → DataFrame` | 입력 컬럼 누락 시 `KeyError`(`code`·`date`) | 429 |
| `diagnose` | 함수 | `(df: DataFrame, *, shares: DataFrame\|None=None, flagged: bool=False) → DataFrame[code,date,ratio,kind]` | 같음 | 457 |
| `INPUT_COLS` | 상수 str | `"d.code,d.date,d.open,d.high,d.low,d.close,d.volume,d.trade_value,d.source"` | — | 490 |
| `read_inputs` | 함수 | `(con, *, cols: str=INPUT_COLS, date_from: str\|None=None, date_to: str\|None=None) → DataFrame` | DB 오류 | 493 |
| `read_inputs_by_year` | 함수 | `(con, *, cols: str=INPUT_COLS) → DataFrame` | DB 오류 | 539 |
| `read_shares` | 함수 | `(con) → DataFrame[code,date,shares_outstanding] \| None` | DB 오류 | 552 |
| `rebuild_adjusted_table` | 함수 | `(con, *, adjust_volume: bool=False) → int`(upsert 행 수) | DB 오류 | 574 |
| `main` | 함수(CLI) | `() → int` | argparse 종료, DB 오류 | 595 |

비공개 헬퍼:

- `_legacy_events(close, allowed)` (`:138`) — 옛 ±30% + 3일 유지 규칙. `allowed[t]` 인 날만 후보.
- `_in_band(r, eps)` (`:165`) — `[0.70−eps, 1.30+eps]` 포함 여부.
- `_step_tol(db, pdb)` (`:169`) — `STEP_TOL + ROUND_K·(1/|db| + 1/|pdb|)` 계단 문턱(정수 반올림 폭 반영).
- `_thin_before(volume)` (`:174`) — 앞 20행 평균 거래량이 그날의 1% 미만인가.
- `_classify(close, raw, ref, aftermarket, volume, shares)` (`:188`) — 한 종목의 날별 배수·라벨·애매 q.
- `_pairs(idx, lq, n)` (`:333`) — 애프터마켓 뒤 계단 짝(q ↔ 1/q, 20거래일 안).
- `_segments(codes)` (`:347`) — 정렬된 코드 배열의 (시작, 끝) 구간.
- `_shares_asof(codes, dates, shares)` (`:352`) — 행마다 기준일 as-of 상장주식수.
- `_plan(df, shares)` (`:375`) — 작업표 생성: 정렬 → 종목별 `_classify` → 클러스터 판정.
- `_back_factors(work)` (`:418`) — 뒤 날짜 배수의 누적곱.
- `_has_table(con, name)` (`:479`) — 표 존재 확인(PG `to_regclass`, sqlite `sqlite_master`).

## 3. 데이터 흐름

### 입력

- **`daily_bars`**(`read_inputs`, `:529-532`): `code`, `date`, OHLC(INTEGER, 키움 수정주가 — 정수 반올림), `volume`, `trade_value`(백만원), `source`
  (`'kiwoom'`/`'naver'` 폐지 백필). 2026-09-14~ 고가·저가·종가·거래량은 애프터마켓 통합값.
- **`supply_demand`**(LEFT JOIN `s`, `:524`): `s.close` → 원 종가 1순위, `s.flu_rt`(등락률 ×100, **키움 소스 행만** — `CASE WHEN s.source LIKE 'kiwoom%'`, `:531`).
  네이버 백필 행의 `flu_rt` 는 NULL 로 바뀐다.
- **`daily_bars_raw`**(LEFT JOIN `r`, PG 에만 — `:516-523`): `r.close` 는 `s.close` 가 NULL 일 때만, 그리고 그 표의 **전역 마지막 날짜가 아닐 때만** 쓴다(19:00 스냅숏 회피, `:521-522`).
- **`shares_outstanding_history`**(`read_shares`, `:552-571`): `shares_outstanding > 0` 행, `ORDER BY code, date[, knowledge_date]`. `date` 는 문자열로 바뀐다.
- `adjust_prices` 직접 호출자의 DataFrame 계약: long 형식, `code`·`date` 필수(문자열로 바뀌어 정렬된다 — ISO `YYYY-MM-DD` 여야 사전순 = 시간순),
  `close` 필수(없으면 전부 NaN → 배수 1), 선택 `raw_close`·`flu_rt`·`volume`. 정렬을 가정하지 않는다(`:436`). (code, date) 중복이 없어야 한다(검사 없음).

### 처리

1. **읽기**: `read_inputs_by_year` (`:539-549`) — `min(date)`·`max(date)` 연도 범위를 해마다 `read_inputs(date_from=YYYY-01-01, date_to=YYYY-12-31)` 로 읽어 concat.
   날짜 조건을 세 표 모두에 건다(`:506-527`, 한 문장 60s 초과 대응). psycopg2 는 인자가 있을 때만 `%` 를 해석하므로 `LIKE 'kiwoom%%'` 를 조건부로 쓴다(`:528`).
2. **작업표**: `_plan` (`:375-415`)
   - `code`·`date` 를 문자열로, 가격·거래량을 float 로(`col`, `:381-384`). `ref = 1 + flu_rt/1e4`(`:391`).
   - (code, date) 안정 정렬(`:394`). `am[t] = date[t] >= AFTERMARKET_FROM`, `am_prev` 는 한 칸 민 배열(전일 기준, `:396-397`).
   - `_shares_asof` 로 행별 주식수(`:399`, 기준일 `date` ≤ 그날의 마지막 행, 같은 기준일이면 마지막 = 가장 늦은 knowledge_date).
   - 종목 구간마다 `_classify` (`:403-404`).
   - 심판 없는 제한폭 안 계단(`amb_q` 유한)이 같은 날짜에 `CLUSTER_MIN`(10) 종목 이상이면 그 칸들의 배수를 q 로, 라벨 `seam_cluster`(`:406-412`).
3. **분류**: `_classify` (`:188-330`) — 아래 5장에서 단계별로 설명한다. 출력 `factor[t]` 는 "날 t **앞** 이력에 곱할 배수"다.
4. **누적**: `_back_factors` (`:418-426`) — 종목마다 `out[i] = ∏_{j>i} factor[j]`(뒤에서부터 누적곱). 마지막 행은 1.
5. **적용**: `adjust_prices` (`:429-454`) — 가격 컬럼을 float 로 캐스팅, `_row` 로 원래 행 순서에 누적 배수를 되돌려 놓고 `price × fac`. `adjust_volume=True` 면 `volume / fac`.
6. **쓰기**: `rebuild_adjusted_table` (`:574-592`) — `read_inputs_by_year` → `adjust_prices(shares=read_shares(con))` → `ADJUSTED_BAR_COLUMNS` 순서 튜플 → `storage.upsert_daily_bars_adjusted`
   (PG `ON CONFLICT (code,date) DO UPDATE`, 한 트랜잭션, 끝에 commit).

### 출력

- `adjust_prices`: 입력과 같은 행·순서·index 의 사본. `cols` 중 있는 것은 float(조정), `volume` 은 기본 그대로(정수 dtype 유지, NaN 이 있었으면 float).
  `trade_value` 는 손대지 않는다(원 보고값, `storage.py:205`). 단위는 입력과 같다(원).
- `diagnose`: 배수 ≠ 1 인 날(또는 `flagged` 면 `noref_jump`)의 `code`, `date`, `ratio`(3자리 반올림), `kind`.
- `rebuild_adjusted_table`: `daily_bars_adjusted` 전 행 upsert, 반환값은 행 수. **삭제는 하지 않는다.**
- `main`: 진단 모드는 stdout 요약만, `--rebuild-db` 는 표 쓰기 후 행 수 출력.

### 흐름도

```
 quant-airflow DAG (daily/weekly_price_adjust, daily_finalize)
   └─ PYTHONPATH=/opt/swing-it(:ro, = ~/git/swing-it main) python -m swing_it.price_adjust --rebuild-db --db <DSN?>
        └─ main ─► storage.connect(쓰기 가능) ─► rebuild_adjusted_table
              read_inputs_by_year ── 해마다 ─► read_inputs
                  daily_bars d ⟕ daily_bars_raw r ⟕ supply_demand s
                  raw_close = COALESCE(s.close, r.close[마지막날 제외]) ; flu_rt = s.flu_rt[kiwoom 행만]
              read_shares ─► (code,date,shares>0) ordered by knowledge_date
                         │
              adjust_prices ─► _plan: 정렬 → _shares_asof → 종목별 _classify ─► (factor,kind,amb_q)
                                     └─ 같은 날 amb ≥ CLUSTER_MIN ─► seam_cluster
                              ─► _back_factors(뒤쪽 누적곱) ─► OHLC × fac
              upsert_daily_bars_adjusted ─► daily_bars_adjusted (ON CONFLICT UPDATE, 삭제 없음)
                         │
   storage.read_prices(end < AFTERMARKET_FROM) ◄── pipeline.checks.check_price_end ◄── price_adjust.AFTERMARKET_FROM
```

## 4. 의존 관계

이 파일이 import 하는 것:

- 모듈 머리: `__future__.annotations`, `typing.Any`, `numpy`, `pandas`(`:82-87`).
- 함수 안 지연 import: `.storage._is_pg`(`:480,501,555`), `.storage.ADJUSTED_BAR_COLUMNS`·`upsert_daily_bars_adjusted`(`:584`), `swing_it.storage.connect`·`db_default`(`:602`), `argparse`(`:596`).

이 파일을 쓰는 곳(grep `price_adjust`):

- 운영: quant-airflow DAG(레포 밖, `price_adjust.py:76`·레포 CLAUDE.md 근거 — 이 리뷰는 레포 밖 파일을 읽지 않았다).
- `src/swing_it/pipeline/checks.py:16,47-48` — `AFTERMARKET_FROM`.
- `scripts/compare_price_adjust.py:30,56,69,86-87,179,277-278` — `read_inputs`, `read_shares`, `adjust_prices`, `_plan`(비공개), `AFTERMARKET_FROM`, `FLAG_KINDS`.
- `tests/test_price_adjust.py:5-6,109,138` — `adjust_prices`, `diagnose`, `rebuild_adjusted_table`, 모듈 전체(`pa`).
- `tests/test_pipeline_checks.py:219-222` — import 범위 검사.
- 가드레일 린트 면제: `scripts/check_guardrails.py:247`(규칙 (g) 직접 SELECT 면제 — 조정가 표를 만드는 쪽).
- 문서 참조: `docs/guide.md:72`, `docs/alpha-research.md:264,338`, `docs/superpowers/specs/2026-11-02-pipeline-gate.md:52`, `research/logs/MULTI_ALPHA.md:67`.
- 간접 소비자: `daily_bars_adjusted` 를 읽는 모든 `storage.read_prices` 호출(33줄, `storage.py.md` 4장).

## 5. 함수별 심층 리뷰

### `_legacy_events` (`:138-162`)

- 원주가가 없는 날(또는 3b 의 `up_noref`)만 후보다(`allowed`). 비율이 `DOWN − _step_tol` 미만이거나 `UP` 초과이면 후보(`:145-148`; 반올림된 하한가 0.69996 대응).
- 유지 검사: 다음 3행 중앙값이 새 레벨 ±25% 안, 앞 3행 중앙값이 옛 레벨 ±25% 안(`:154-159`). 배수 = 그날 비율(`:161`) — 앞 이력에 곱하면 그날 수익률이 1 이 된다.
- 경계값: `n <= 4` 면 빈 목록. **마지막 `PERSIST_DAYS`(3) 행의 후보는 건너뛴다**(`:150`). 매일 재계산하므로 원주가 없는 종목의 새 분할은 3거래일 뒤에야 조정되고,
  그 사이 `daily_bars_adjusted` 에는 분할 계단이 수익률로 남는다(#P7, Info). NaN 은 `isfinite` 로 걸러진다.

### `_in_band`·`_step_tol` (`:165-171`)

- `_step_tol` 은 정수 반올림으로 생기는 |q−1| 오차 상한 `0.5/db_t + 0.5/db_{t−1}` 에 `ROUND_K=0.6` 여유를 준 값이다(`:100`). 가격 0 이면 inf → 계단 판정 불가(대신 `ok_db` 가 0 을 거른다).

### `_thin_before` (`:174-185`)

- 누적합으로 앞 `THIN_DAYS` 행(그날 제외) 평균을 구해 `avg < 0.01 × volume[t]` 이면 참. 첫 행은 `cnt=0` 이라 거짓. NaN 거래량은 0 으로 센다(`:178`).
- 목적은 코넥스 → 코스닥·코스피 이전상장 첫날을 미반영 기업행동에서 빼는 것이다(`:282-284`).
- **거래정지와 구별하지 않는다(확인 필요).** 3c 판정(`:301-302`)은 정지일이 거래량 0 인 행으로 존재한다고 가정한다. 그렇다면 20거래일 이상 정지 뒤 재개 첫날은 앞 평균이 0 이라
  항상 `thin` 이 되고, 그날 수정주가가 아직 반영 못 한 기업행동(정지 중 감자 등, `unrefl` 조건)이 있어도 `transfer_listing` 으로 분류돼 **조정되지 않는다**(`:285-287`).
  현재 카나리아(`056730` 등)는 계단(q≠1) 경로라 영향이 없다. 영향 범위는 DB 에서 `transfer_listing` 라벨 중 직전 20행 거래량 합이 0 인 칸을 세어 확인해야 한다(#P3).

### `_classify` (`:188-330`)

입력은 한 종목의 시간순 배열이다. 모든 중간 배열은 길이 `n−1`(날 t = 인덱스 k+1)이다.

0. 준비(`:205-231`): `r_db = c1/c0`, `r_raw = w1/w0`, `q = r_db/r_raw`, `tol = _step_tol`. `has_raw` 는 네 가격 모두 양수·유한, `has_ref` 는 그 위에 `m` 유한·양수.
   `step = has_raw & |q−1| > tol`. 애프터마켓 뒤(`am`, 전일이 2026-09-14 이후)에는 제한폭을 `1.3/0.7` 배 넓힌다(`widen`, `:213`).
   `gap = r_raw/m` 은 "기준가 / 전일 원 종가", 허용 범위는 애프터마켓 전 `1±EVENT_TOL`, 뒤에는 전일 `m` 으로 본 `[0.7/m_prev, 1.3/m_prev] ± GAP_EPS`(`:216-218`).
1. **계단 + 심판**(`:240-255`): `s_ref = step & has_ref & m_in`. 애프터마켓 전에는 `d_raw < d_db`(원주가 쪽이 심판에 가깝다)면 이음매.
   애프터마켓 뒤에는 짝(`_pairs`) → gap 가능 범위(`seam_ok`, `ev_ok`) → 가까운 쪽 순, 단 |log q| < `AM_SMALL`(0.10) 이면 이음매로 안 본다(`:249-250`).
   이음매면 `f1 = q`(그날 수익률을 r_raw 로), 아니면 라벨 `event`, 애프터마켓의 작은 미짝 계단은 `ambiguous_am`(배수 1).
2. **1b both_off**(`:260-266`): 애프터마켓 전, 두 후보 모두 심판과 로그 0.02 넘게 어긋나고, 둘 다 ×2 넘게 뛰었고, 선택된 수익률이 제한폭 밖이면 `f1 = r_db/m`(그날 수익률 = m).
3. **2 심판 없음/m 제한폭 밖**(`:268-275`): 원주가가 제한폭 밖·수정주가 안 → `event`; 원주가 안·수정주가 밖 → 이음매(`f1=q`); 둘 다 안 → `amb_q = q`(클러스터 판정 대기); 둘 다 밖 → `ambiguous`.
4. **3 계단 없는 큰 원주가 점프**(`:279-292`): 애프터마켓 전엔 원주가 비가 제한폭 밖, 뒤엔 모든 날을 후보로 두고 gap 이 범위 밖이고 m 이 제한폭 안이면 미반영 기업행동 → `f1 = r_db/m`.
   단 `_thin_before` 가 참이면 `transfer_listing`(배수 1). 나머지는 `genuine_jump`(라벨만).
5. **3b/3c 심판 없는 ×2 초과 동반 점프**(`:296-318`): `up_noref = flat_jump & ~has_ref & r_raw > 2`. 주식수가 있으면 3c: 전일이 거래되지 않았고(`j < k`),
   정지 구간 `raw[j:k+1]`·`close[j:k+1]` 가 0.5% 안에서 평평하고, `shares[j]/shares[k+1] > 2` 이고, 주식수 비로 나눈 수익률이 더 덜 극단이면
   `f1 = r_db/res`(`res = r_raw/s_ratio`), 라벨 `shares_consolidation`.
6. **4 옛 규칙**(`:323-327`): 원주가 없는 날과 남은 `up_noref` 에 `_legacy_events`. 그래도 배수 1 인 `up_noref` 는 `noref_jump`(진단 전용).

불변식·전제:
- `factor` 는 유한·양수다. 모든 대입 지점이 `has_raw`(양수 가격) 또는 `has_ref`(양수 m) 마스크 위에서만 일어난다.
- 날 t 의 배수는 t 이전 이력에만 곱해지므로 t 이후 가격은 그대로다(표준 back-adjust). 마지막 날 가격은 항상 원 `daily_bars` 값이다.
- 단계 순서상 뒤 단계가 앞 배수를 덮을 수 있다: `both_off` 가 `seam` 을 덮고(`:265`), 옛 규칙은 `allowed` 날만 덮는다(그 날은 1~3 단계에서 배수 1).

경계값:
- `n < 2` → 전부 1. 중간 NaN 종가 행은 그 앞뒤 두 수익률을 모두 무효로 만들어, NaN 행을 사이에 둔 계단은 어느 경로에서도 잡히지 않는다(Info).
- 2026-09-14 첫날: `am` 은 **전일** 기준이라 09-14 행 자신은 애프터마켓 전 규칙, 09-15 행부터 애프터마켓 규칙이다(`:192`, `:396-397`). 09-14 종가가 이미 통합가이므로
  09-15 의 r_raw 는 통합가 대 통합가다. 설계와 일치한다.

### `_pairs` (`:333-344`)

- 시간순 계단 위치 쌍 (i, j), `j − i ≤ 20`, `|log q_i + log q_j| < 0.003` 이면 앞을 이음매, 뒤를 기업행동으로 표시. 짝을 찾으면 i 의 탐색을 멈춘다.
- **같은 위치가 두 역할을 동시에 가질 수 있다(확인 필요).** `j` 쪽은 `not event[j]` 만 검사하고, `i` 가 이미 앞 짝의 `event` 인지·`j` 가 이미 `seam` 인지는 보지 않는다(`:341`).
  q, 1/q, q 가 20거래일 안에 연달아 나오면 가운데 위치가 `event` 이면서 `seam` 이 되고, `am_pick` 은 `pair_seam` 을 먼저 보므로(`:249`) 이음매로 처리된다.
  재기록 창 이음매 ↔ 권리락 짝이 연달아 생기는 실제 빈도는 DB 로 확인해야 한다(#P6, Low).
- 인덱스 기준이 행(거래일) 위치라 "20거래일"은 그 종목의 행 수 기준이다.

### `_segments` (`:347-349`)

- 정렬된 코드 배열의 연속 구간. 빈 배열이면 `[(0, 0)]` 를 돌려준다 — 호출자(`_plan`)는 `out.empty` 를 먼저 거르므로 문제없다.

### `_shares_asof` (`:352-372`)

- 기준일 `date` 기준 as-of(`searchsorted(side="right") − 1`). 같은 기준일은 `drop_duplicates(keep="last")` — `read_shares` 가 knowledge_date 오름차순으로 주므로 가장 늦은 정정본.
- **point-in-time 이 아니다 — 의도다.** docstring(`:53-56`)은 백조정 계열이 원래 소급 보정이므로 늦게 공시된 스냅숏도 쓴다고 명시한다. 조정가 표는 시점 데이터가 아니라는 점이 문서화돼 있다.
  다만 이 성질 때문에 `daily_bars_adjusted` 의 과거 값이 이후 주식수 공시·정정으로도 바뀐다(#P1 의 일부).
- `shares` 의 `date` 를 `astype(str)` 하므로 ISO 문자열 비교가 시간순이어야 한다(`:370` 주석).

### `_plan` (`:375-415`)

- 위 3장 처리 2. `kind` 는 object 배열, `fac` 은 float.
- 클러스터 판정은 **전 종목**의 `amb_q` 를 날짜별로 센다(`:409-410`). `adjust_prices` 에 일부 종목만 넘기면(예: 테스트·비교 스크립트의 부분 입력) 클러스터 수가 달라져 결과가 운영과 달라진다(Info).

### `_back_factors` (`:418-426`)

- `np.cumprod(seg[::-1])[::-1][1:]` 로 `out[i] = ∏ seg[i+1:]`. 배수가 모두 1 인 종목은 건너뛴다.

### `adjust_prices` (`:429-454`)

- 입력을 바꾸지 않는다(`df.copy()`). 가격 컬럼 float 캐스팅은 빈 입력에도 먼저 일어난다(`:441-446`).
- `fac[work["_row"]] = …` 로 원래 위치에 되돌린다 — index 가 RangeIndex 가 아니어도 위치 기반이라 안전하다.
- `raw_close`·`flu_rt` 가 없으면 전 구간이 옛 규칙 경로다(`:60-62`).
- 경계값: (code, date) 중복 행이 있으면 정렬 후 인접 중복의 수익률이 1 이 되어 계단 판정이 왜곡된다. 검사가 없다(Info — DB PK 로는 생기지 않는다).

### `diagnose` (`:457-476`)

- `_plan` 을 다시 돌린다(adjust_prices 와 별도 계산). `seam_cluster` 를 포함한 배수 ≠ 1 칸과, `flagged` 면 `noref_jump` 를 낸다.
  docstring(`:460-461`)의 kind 목록에 `transfer_listing`·`ambiguous`·`event` 등 배수 1 라벨은 나오지 않는다 — 배수 1 이라 선택되지 않기 때문이며 정상이다.

### `_has_table` (`:479-487`)

- PG `to_regclass(name)` 는 search_path 기준이다. 스키마 한정 없이 이름만 본다.

### `read_inputs` (`:493-536`)

- 원 종가 우선순위: `supply_demand.close`(확정치) → `daily_bars_raw.close`(전역 최종일 제외). 근거(`:517-522`): 원주가 표 마지막 날은 19:00 스냅숏이라 확정 봉과 최대 11.1% 다르다.
- 전역 최종일 제외는 `(SELECT max(date) FROM daily_bars_raw)` — 종목별이 아니라 표 전체 최대일이다. 수집이 하루 늦어 표 최대일이 `daily_bars` 보다 앞서면 그 날의 원주가 폴백도 빠진다(보수적, Info).
- `flu_rt` 는 `s.source LIKE 'kiwoom%'` 행만(`:531`). 네이버 백필 `flu_rt` 는 정의가 다르므로 버린다.
- **부호 가정**: `s.close` 를 그대로 쓴다. `storage.read_seam_sources` 는 같은 컬럼에 `abs()` 를 건다(`storage.py:519`). `supply_demand.close` 에 음수(부호 붙은 키움 현재가)가 있으면
  그 행은 `has_raw` 에서 탈락해 옛 규칙 경로로 간다. DB 확인 필요(#P5).
- `date_from`/`date_to` 가 없으면 세 표 전체 조인 한 문장이다. `main()` 진단 모드가 이 경로다(`:611`) — 60초 넘은 적 있는 형태(`:540-541`).

### `read_inputs_by_year` (`:539-549`)

- `daily_bars` 의 min·max 연도 범위를 해마다 읽는다. 빈 표면 단일 `read_inputs`. 반환 순서는 연도순이고 `_plan` 이 다시 정렬하므로 상관없다.

### `read_shares` (`:552-571`)

- PG 는 `information_schema.columns` 에서 `table_name='shares_outstanding_history' AND column_name='knowledge_date'` 로 컬럼 존재를 본다(`:561-563`). `table_schema` 조건이 없어,
  다른 스키마(quant-airflow DB 에 `legacy` 스키마가 있다 — 레포 CLAUDE.md 뉴스 절)에 같은 이름 표가 있으면 오판할 수 있다(#P8, Low, 확인 필요).
- 주석(`:566`)은 "NULL knowledge_date 는 Postgres ASC 에서 마지막"이라 키움 일별 스냅숏이 이긴다고 적는다. sqlite 는 ASC 에서 NULL 이 **처음**이라 반대가 된다.
  sqlite `SCHEMA` 에는 knowledge_date 가 없어(`storage.py:159-164`) 현재는 도달하지 않는다(Info).

### `rebuild_adjusted_table` (`:574-592`)

- 전 이력 재계산 → 전 행 upsert. 메모리에 약 570만 행 DataFrame 두 벌(입력·조정본)과 튜플 리스트를 동시에 든다(`storage.py:332`).
- **삭제 없음(#P2, Medium).** `daily_bars` 에서 행이 사라지거나 (code, date) 가 바뀌면(정정 수집·종목코드 변경·백필 재실행) `daily_bars_adjusted` 의 옛 행이 그대로 남는다.
  `read_prices` 는 조정 표만 읽으므로 원본에 없는 가격이 백테스트에 들어간다. 같은 트랜잭션에서 `daily_bars` 에 없는 키를 지우거나, 새 표에 쓰고 교체하는 방식이 필요하다.
- **소급 변경(#P1, Medium).** 판정 규칙·주식수·원주가가 바뀌면 과거 전 구간 조정가가 조용히 바뀐다. `daily_bars_adjusted` 에 판 식별자(코드 커밋·실행 시각)가 없어
  어떤 연구가 어느 판을 읽었는지 추적할 수 없다.
- `volume` 에 NULL 이 있으면 pandas 에서 float NaN 이 되고, PG `INTEGER` 컬럼에 `'NaN'::float` 로 들어가려다 실패할 수 있다(확인 필요, Info).

### `main` (`:595-623`)

- `--db` 가 없으면 `db_default()`(환경변수 `KR_QUANT_DB` 또는 로컬 sqlite). `.env` 는 읽지 않는다. 운영 DAG 가 `--db` 를 넘기는지 환경변수로 주는지는 레포 밖이라 확인하지 않았다.
- 진단 모드도 쓰기 가능 연결이다(읽기만 한다). `statement_timeout` 도 없다.
- 출력은 print 뿐. 반환 0.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| P1 | Medium | `src/swing_it/price_adjust.py:574-592`, `:76-77` | 운영 DAG 가 레포 main 체크아웃을 라이브 마운트로 실행하고, 매 런 전 이력을 재계산해 덮어쓴다. main 머지 한 번으로 과거 전 구간 조정가가 소급 변경되며, 표에 판 식별자가 없어 기존 연구 결과를 어느 판으로 냈는지 추적할 수 없다. | `daily_bars_adjusted` 에 `adj_version`(커밋 해시) 컬럼 또는 실행 원장을 남기고, 판정 규칙 변경 PR 에 `scripts/compare_price_adjust.py` 출력(변경 칸 수)을 첨부하는 규칙. |
| P2 | Medium | `src/swing_it/price_adjust.py:589-592`; `src/swing_it/storage.py:320-357` | 재계산이 upsert 만 하고 삭제하지 않는다. 원본에서 사라진 (code, date) 의 조정 행이 남아 `read_prices` 로 백테스트에 들어간다. | 같은 트랜잭션에서 `DELETE FROM daily_bars_adjusted a WHERE NOT EXISTS (SELECT 1 FROM daily_bars d WHERE d.code=a.code AND d.date=a.date)` 또는 새 표 작성 후 교체. sqlite 회귀 테스트 추가. |
| P3 | Medium (확인 필요) | `src/swing_it/price_adjust.py:174-185`, `:285-287` | `_thin_before` 가 거래정지(거래량 0 행)와 얇은 거래를 구별하지 않는다. 20거래일 이상 정지 뒤 재개 첫날의 미반영 기업행동이 `transfer_listing` 으로 분류돼 조정되지 않을 수 있다. | 앞 구간에 거래량 0 행 비율이 높으면(정지) thin 에서 제외. DB 에서 `transfer_listing` 중 직전 20행 거래량 합 0 인 칸 수 확인. |
| P4 | Low | `tests/test_price_adjust.py:359-371` | 운영 import 제약 테스트가 이 파일의 절대 import 만 본다. 운영 경로가 함께 로드하는 `swing_it/__init__.py`·`swing_it/storage.py` 의 머리 import 는 검사하지 않는다. | 하위 프로세스 테스트에서 `import swing_it.price_adjust, swing_it.storage` 후 `sys.modules` 에 numpy·pandas·stdlib·swing_it 밖 모듈이 없는지 검사. |
| P5 | Low (확인 필요) | `src/swing_it/price_adjust.py:515,522` vs `src/swing_it/storage.py:519` | 같은 `supply_demand.close` 를 여기서는 부호 그대로, `read_seam_sources` 는 `abs()` 로 읽는다. 음수가 있으면 그날은 원주가 없음(옛 규칙)으로 처리된다. | DB 에서 `supply_demand.close < 0` 행 수 확인 후 두 경로의 가정을 통일. |
| P6 | Low (확인 필요) | `src/swing_it/price_adjust.py:337-343` | `_pairs` 가 이미 `event` 인 위치를 다음 짝의 `seam` 으로 다시 쓸 수 있다(q, 1/q, q 연쇄). `am_pick` 이 `pair_seam` 을 우선해 그 위치를 이음매로 처리한다. | 탐색 시 `event[i]`·`seam[j]` 도 제외. |
| P7 | Info | `src/swing_it/price_adjust.py:150` | 옛 규칙은 종목 마지막 3행의 후보를 보지 않는다. 원주가 없는 종목의 새 분할은 3거래일 동안 조정 표에 수익률 계단으로 남는다(모의매매처럼 최신 날짜를 읽는 소비자에 영향). | 문서화 또는 최신 구간 후보를 `noref_jump` 처럼 플래그로 남긴다. |
| P8 | Low (확인 필요) | `src/swing_it/price_adjust.py:561-563` | `information_schema.columns` 조회에 `table_schema` 조건이 없어 다른 스키마의 같은 이름 표에 반응할 수 있다. | `AND table_schema = current_schema()` 추가. |
| P9 | Info | `src/swing_it/price_adjust.py:409-411` | 클러스터 판정이 입력에 든 전 종목 기준이라 부분 입력(비교 스크립트의 일부 종목, 테스트)에서는 운영과 결과가 다를 수 있다. | docstring 에 "전 종목 입력 전제" 명시. |

## 7. 테스트 커버리지

`tests/test_price_adjust.py`(665줄, 테스트 45개)가 이 모듈을 직접 시험한다.

- 옛 규칙: 4:1 분할 연속화(`:18`), 일시 스파이크 무시(`:30`), 정상 변동 무시(`:38`), `diagnose` 분할일(`:45`), OHLC 동시 배수(`:53`), 원주가 없는 날만 옛 규칙(`:312`).
- 재계산·DB: `rebuild_adjusted_table` sqlite 쓰기(`:69`), `source` 전파(`:102`), sqlite 에서 `supply_demand` 원주가 사용(`:339`), sqlite 에서 주식수 읽기(`:649`).
- 원주가 대조 카나리아: 025620·258830·008830·001380·086900·076610·139050·138360·056730·052670(`:170-237`, `:446-484`, `:528`, `:588`).
- 규칙 단위: 반영된 진짜 분할 유지(`:227`), 미반영 분할 조정(`:237`), 무제한 진짜 폭락 유지(`:250`), 30% 안 이음매 제거(`:259`), 변동 구간 이음매(`:270`),
  심판 있는 작은 기업행동 유지(`:281`), 심판 없는 작은 계단은 클러스터일 때만(`:290`), 소액 반올림 잡음(`:304`), 비정렬 다종목·거래량(`:324`).
- 애프터마켓: 상한가 유지(`:380`), 세션 하락 비재설정(`:389`), 부분 재기록 이음매(`:398`), 짝 있는 작은 이음매(`:487`), 짝 없는 작은 계단 방치(`:501`), 기준가 재설정 유지(`:412`).
- 원 종가 우선순위: 마지막 원주가 스냅숏 미사용(`:422`), `supply_demand` 우선·원주가 표 폴백(`:511`), 벤치마크 ETF 마지막 날 제외(`:555`).
- 이전상장(`:540`), 상장주식수 심판 4종(`:609-641`).
- import 범위(`:359`), `tests/test_pipeline_checks.py:219` (pipeline·book 비의존).

덮지 않는 경로:
- PG 경로 전부(`read_inputs` 의 `daily_bars_raw` 조인 SQL·`%%` 처리는 sqlite 로 흉내 낸 `:511`·`:555` 외에 실제 psycopg2 로 검증되지 않는다, `read_shares` 의 information_schema 분기).
- `rebuild_adjusted_table` 의 삭제 부재(P2), 정지 뒤 재개일 thin 오분류(P3), `_pairs` 연쇄(P6), `main()` CLI.
- `read_inputs_by_year` 의 연도 분할 결과가 단일 `read_inputs` 와 같은지.
- 실제 운영 결과와의 대조는 테스트가 아니라 `scripts/compare_price_adjust.py`(수동, v2 대조)가 맡는다.
