# `scripts/compare_price_adjust.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 303줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`price_adjust` 판정 규칙을 바꿀 때 쓰는 **수동 검증 도구**다. docstring(`compare_price_adjust.py:2-14`):
운영 DB 에 쓰지 않고 메모리에서 `price_adjust.adjust_prices` 를 다시 돌려, 독립 기준 `daily_bars_adj_v2`(quant-airflow `collectors/adjusted_v2.py`,
원주가 × `corporate_actions` 계수 — 이음매가 없다)와 비교한다. 지금 운영 표 `daily_bars_adjusted`(옛 규칙 판)와 새 계산을 같은 칸에서 v2 와 맞춰,
일간 수익률 차이가 1%·5%·20% 를 넘는 칸 수를 전·후로 보여 주고 남은 칸을 CSV 로 낸다.

운영 결합 측면에서 이 스크립트는 `price_adjust.py` 변경의 **배포 전 영향 측정** 역할을 한다. `price_adjust` 는 quant-airflow 가 레포 main 을 라이브 마운트로
실행하므로(`price_adjust.py:76-77`), 규칙 변경이 머지되면 곧바로 운영 표 전 이력이 바뀐다. 이 스크립트의 "배포 영향" 절(`:264-273`)이 그 변경 칸 수를 미리 센다.
다만 CI·테스트에 묶여 있지 않은 수동 절차다.

제약(`:11-14`): 읽기 전용 세션, 모든 문장 `statement_timeout` 60s, 비교 창 기본 2016-09-01~2026-09-11(2026-09-14~ 는 v2 가 정규장 분봉 종가, `daily_bars` 는 애프터마켓 통합 종가라 기준이 다르다),
출력은 `--out`(레포 밖)에만.

가드레일 린트에서 규칙 (k) 파이프라인 선언 면제 목록(grandfather)에 들어 있다(`scripts/check_guardrails.py:374`).

## 2. 공개 API

스크립트이므로 모듈 수준 이름을 모두 적는다.

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `THRESH` | 상수 tuple | `(0.01, 0.05, 0.20)` | — | 33 |
| `load` | 함수 | `(cache: Path\|None) → (inputs, old, v2, ca, rawspan, shares)` DataFrame 6개 | `KeyError`(`KR_QUANT_DB` 없음), DB 오류·타임아웃 | 47 |
| `build` | 함수 | `(inputs, old, v2, ca=None, shares=None) → DataFrame` | — | 84 |
| `agreement` | 함수 | `(df, lo: str, hi: str) → DataFrame` | — | 108 |
| `CANARIES` | 상수 list | `(code, date, want)` 18개 | — | 124 |
| `canaries` | 함수 | `(df) → DataFrame[code,date,…,ok]` | — | 145 |
| `airflow_check` | 함수 | `(df, ca, rawspan, col: str) → DataFrame`(깨진 칸) | merge_asof 정렬 오류 | 165 |
| `factor_agreement` | 함수 | `(df, lo, hi) → DataFrame` | — | 186 |
| `residual_class` | 함수 | `(r: Series) → str` | — | 201 |
| `main` | 함수(CLI) | `() → int` | argparse 종료 | 213 |

비공개 헬퍼:

- `_connect()` (`:36`) — psycopg2 연결, `set_session(readonly=True)`, `SET statement_timeout = '60s'`, commit.
- `_ret(df, col)` (`:80`) — 종목별 전일 대비 비율 `col / shift(1)`.

## 3. 데이터 흐름

### 입력

- 환경변수 `KR_QUANT_DB`(`:39`). 사용 예(`:8-9`)는 `set -a; . ~/git/quant-airflow/.env; set +a`.
- DB(읽기 전용):
  - `price_adjust.read_inputs(cols="d.code,d.date,d.close,d.volume,d.source", date_from, date_to)` — 2016~2026 반년씩 22회(`:53-58`). `raw_close`·`flu_rt` 포함.
  - `read_prices(table="daily_bars_adjusted", cols=(code,date,close), require_delisted=False)` — 운영 표(`:60`). `end` 없음 → 애프터마켓 구간 포함 전체.
  - `read_prices(table="daily_bars_adj_v2", cols=(code,date,close,close_src,factor), require_delisted=False)`(`:61-62`).
  - `corporate_actions` 의 `upd_rt <> 0` 사건 (code, date)(`:64`, 직접 SELECT).
  - `daily_bars_raw` 종목별 `min(date)`, `max(date)`(`:67`, 직접 SELECT).
  - `price_adjust.read_shares(con)`(`:69`).
- 파일: `--cache` 디렉터리의 피클 6개(있으면 DB 대신, `:48-50`), `--scan` CSV(`code,date,raw_prev,raw`, `:217,239-240`).

### 처리

1. `load` (`:47-77`): 캐시가 다 있으면 피클을 읽고 끝. 아니면 위 조회 후 날짜를 문자열로 맞추고, `--cache` 가 있으면 피클로 저장.
2. `build` (`:84-105`): `adjust_prices(inputs, cols=("close",), shares)` 로 새 조정 종가 → `_plan` 을 한 번 더 돌려 `_factor`·`_kind` 를 얻음(비공개 API 사용) →
   `db`(원 daily_bars 종가)·`new`·`old`·`v2` 를 (code, date) 로 left merge → (code, date) 정렬 → 각 열의 일간 비율 `r_*`, 전일 날짜 `pdate`,
   조정 계수 `f_* = 조정가 / raw_close` 와 그 일간 변화 `fs_*`, v2 계수 변화 `fs_v2`.
3. `main` (`:213-299`) 이 다음 절을 출력:
   - `airflow_check`(지금 표·새 계산): quant-airflow `check_adjusted_vs_raw` 흉내 — `daily_bars_raw` 기간 안, 이벤트가 (전일, 그날] 에 없음(`merge_asof` forward 로 이벤트를 다음 거래일 행에 붙여 제외),
     가격제한폭 안(`flu_rt` 있으면 m ∈ [0.7,1.3] 이고 |r_raw/m − 1| ≤ 0.15(애프터마켓 뒤 0.45), 없으면 r_raw ∈ [0.7,1.3]), |r_adj/r_raw − 1| > 20%. 최근 20거래일 칸 수도.
   - `--scan` 칸의 새 계산 통과 수.
   - `canaries`: 18개 칸의 새 수익률이 기대(None=|r−1|<0.3, 수치, 또는 `raw`/`db`/`flu` 참조와 0.5% 이내)를 만족하는지.
   - `agreement`: 창 안에서 v2 대비 일간 수익률 차이 > 1%/5%/20% 칸·종목 수(지금 표·새 계산), 그리고 전 구간.
   - `factor_agreement`: 조정 계수 일간 변화 vs v2 계수 변화(애프터마켓 뒤도 비교 가능, `:99-100`).
   - 나빠진 칸(새 >1%·지금 ≤1%), 배포 영향(지금 표 대비 일간 수익률 변화 칸 수, 가격 수준 1% 넘게 바뀌는 행), 미해결 `noref_jump` 칸, 종류별 조정 지점, v2 대비 >5% 잔여 칸 분류.

### 출력

- stdout 리포트.
- `--out` 디렉터리 CSV: `airflow_check_bad_new.csv`, `scan_still_bad.csv`(scan 있을 때), `worse_than_old.csv`, `residual_gt5pct.csv`, `fixed_cells.csv`, `changed_gt1pct.csv`.
- `--cache` 피클 6개(`inputs.pkl`, `old.pkl`, `v2.pkl`, `ca.pkl`, `rawspan.pkl`, `shares.pkl`).
- DB 쓰기 없음(읽기 전용 세션).

```
KR_QUANT_DB ─► _connect(readonly, timeout 60s)
   ├─ pa.read_inputs × 22(반년) ─► inputs ─┐
   ├─ read_prices(daily_bars_adjusted) ─► old ─┤
   ├─ read_prices(daily_bars_adj_v2) ─► v2 ─┤        (--cache 피클 ↔)
   ├─ corporate_actions ─► ca ─┤
   ├─ daily_bars_raw span ─► rawspan ─┤
   └─ pa.read_shares ─► shares ─┘
                     │
   build: pa.adjust_prices(close) + pa._plan ─► merge(old, v2, plan) ─► r_*, f_*, fs_*
                     │
   airflow_check · canaries · agreement · factor_agreement · 배포 영향 · residual_class
                     │
            stdout + --out/*.csv
```

## 4. 의존 관계

- import: `argparse`, `os`, `sys`, `time`, `pathlib.Path`, `numpy`, `pandas`(`:19-26`). `sys.path` 에 `<repo>/src` 를 넣은 뒤(`:28`)
  `swing_it.price_adjust as pa`(`:30`), `swing_it.storage.read_prices`(`:31`). 지연 import `psycopg2`(`:37`).
- 쓰는 `price_adjust` 이름: `read_inputs`, `read_shares`, `adjust_prices`, `_plan`(비공개), `AFTERMARKET_FROM`, `FLAG_KINDS`.
- 이 파일을 쓰는 곳: 다른 코드에서 import 하지 않는다. `scripts/check_guardrails.py:374`(규칙 (k) grandfather 목록), `tests/test_check_guardrails.py:344`(린트 면제 픽스처로 파일명만 사용).

## 5. 함수별 심층 리뷰

### `_connect` (`:36-44`)

- `set_session(readonly=True)` 를 `SET statement_timeout` 앞에 둔다. 읽기 전용 트랜잭션에서도 `SET` 은 허용되므로 동작한다. 레포 규칙(읽기 전용 세션)을 지키는 몇 안 되는 연결이다.
- autocommit 이 아니라서 `load` 전체가 하나의 긴 읽기 트랜잭션(첫 commit 뒤)이다. 일관된 스냅숏이라는 장점이 있다.

### `load` (`:47-77`)

- **연도 범위 하드코딩**(`:53` `range(2016, 2027)`): 2027-01-01 이후 행은 읽지 않는다. `price_adjust.read_inputs_by_year` 는 `min/max(date)` 로 범위를 정하는데 이 스크립트는 고정이다.
  기준일(2026-12-06) 기준으로 몇 주 뒤부터 입력이 조용히 잘리고, `old`·`v2` 는 전체를 읽으므로 "배포 영향"·전 구간 `agreement` 가 2027 행을 새 계산 없는 칸으로 다룬다(#X1).
  2016 이전 행도 읽지 않지만 `daily_bars` 시작이 2016-09 라(`price_adjust.py:43`, 기본 `--from`) 현재는 영향이 없다.
- 반년씩 나눠 읽어도 `adjust_prices` 가 전체를 다시 정렬하므로 종목 전 이력이 하나로 이어진다 — 운영 재계산과 같은 입력이다.
- **캐시 무효화 없음**(`:48-50`): 파일 6개가 있으면 DB 를 보지 않는다. 키(날짜·DB 상태·코드 판)가 없어 오래된 캐시로 새 규칙을 비교해도 경고가 없다(#X2, Low).
  `inputs` 피클은 `read_inputs` SQL 이 바뀌어도(예 원 종가 우선순위) 옛 결과를 쓴다.
- `pd.read_sql` 직접 조회(`:64,67`)는 규칙 (g) 정규식(`daily_bars_adjusted|daily_bars` 뒤 단어 경계)에 걸리지 않는 표들이다.

### `_ret` (`:80-81`)

- 정렬 전제: 호출 전에 `df` 가 (code, date) 정렬돼 있어야 한다. `build` 가 `:93` 에서 정렬 후 부른다. 종목 첫 행은 NaN.
  중간 결측 날(행 없음)은 건너뛰고 직전 행과 비교한다(일간이 아니라 "직전 관측 대비").

### `build` (`:84-105`)

- `new["close"].to_numpy()` 를 `inputs` 와 위치로 맞춘다(`:89`) — `adjust_prices` 가 입력 순서를 보존하므로 맞다(`price_adjust.py:438,449`).
- `pa._plan` 을 다시 돌린다(`:87`) — `adjust_prices` 안에서 한 번, 여기서 한 번, 같은 계산을 두 번 한다(비용만). 비공개 API 의존이라 `_plan` 의 반환 컬럼이 바뀌면 이 스크립트가 깨진다(Info).
- `ca` 인자는 받지만 쓰지 않는다(`:84`; `main` 도 넘기지 않는다 `:228`)(#X4, Info).
- merge 가 `how="left"` 라 `old`·`v2` 에 (code, date) 중복이 있으면 행이 불어난다. DB PK 로는 생기지 않는다.

### `agreement`·`factor_agreement` (`:108-120`, `:186-198`)

- 분모 `r_v2`·`fs_v2` 가 0 이면 inf → `> t` 참으로 세진다. 가격 0 은 거의 없으나 방어가 없다(Info).
- `"0000"`~`"9999"` 는 문자열 비교로 전 구간을 뜻한다(`:251`).

### `CANARIES`·`canaries` (`:124-162`)

- 18칸. 근거는 주석(조사·quant-airflow PR #23·리뷰 PR #12)과 `price_adjust.py` docstring·주석의 사례와 일치한다(예 052670 기대값 = 원주가 비 / 주식수 비 `:141` ↔ `price_adjust.py:122-123`).
- `tests/test_price_adjust.py` 의 합성 카나리아와 달리 실제 DB 값으로 본다. 다만 테스트가 아니라서 실패해도 종료 코드는 0 이다(`main` 이 `ok` 를 집계하지 않는다, `:247`)(#X3, Low).
- 칸이 입력에 없으면 `ok=False` 로 표시만 한다.

### `airflow_check` (`:165-183`)

- quant-airflow `check_adjusted_vs_raw` 를 흉내 낸다(`:166-167`). 문턱 0.15·0.45·0.7·1.3·0.2 를 하드코딩해 상류 검사와 독립적으로 유지된다 — 상류가 바뀌면 조용히 어긋난다(Info).
- `merge_asof(left=ca, right=w, direction="forward", by="code")` 는 이벤트일 이후 첫 `w` 행에 이벤트를 붙인다. `w` 는 이미 `r_raw_close`·`r_<col>`·rawspan 조건으로 걸러져 있어,
  이벤트 바로 다음 거래일이 걸러졌으면 이벤트가 더 뒤의 무관한 행에 붙어 그 행이 제외된다(Info — 검사 칸이 하나 줄 뿐, 깨진 칸이 늘지는 않는다).
- `w.merge(rawspan)` 이 index 를 새로 만들고(`:169`), `right` 의 `index` 컬럼도 그 새 index 라 `drop` 이 일관된다.

### `residual_class` (`:201-210`)

- 분류 순서: 원주가 없음 → 심판 없음 → 새=원주가 → 새=daily_bars → 기타. `r_new` NaN 이면 비교가 거짓이라 "기타".

### `main` (`:213-299`)

- `--from`/`--to` 기본 2016-09-01~2026-09-11(`:218-219`). `--out` 필수.
- `last = sorted(df.date.unique())[-21:-1]`(`:234`) — "T−1 까지 20거래일" 창. 루프 안에서 두 번 계산한다(비용만).
- 종료 코드는 항상 0. 카나리아 실패·잔여 증가를 판정하지 않으므로 자동 게이트로 쓸 수 없다(#X3).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| X1 | Low | `scripts/compare_price_adjust.py:53` | 입력 연도 범위가 `range(2016, 2027)` 고정이라 2027 이후 행이 새 계산에서 빠진다. `old`·`v2` 는 전체를 읽어 전 구간 비교·배포 영향 수치가 왜곡된다. | `price_adjust.read_inputs_by_year` 처럼 `min/max(date)` 로 범위를 정한다(반년 분할은 유지). |
| X2 | Low | `scripts/compare_price_adjust.py:48-50` | 피클 캐시에 무효화 키가 없다. 오래된 입력으로 새 규칙을 비교해도 알 수 없다. | 캐시 디렉터리에 조회 시각·`max(date)`·`read_inputs` SQL 해시를 적은 메타 파일을 두고 불일치 시 재조회. |
| X3 | Low | `scripts/compare_price_adjust.py:246-247`, `:299` | 카나리아 실패나 `worse` 칸이 있어도 종료 코드 0. 운영에 바로 반영되는 `price_adjust` 변경의 배포 전 점검인데 자동 판정이 없다. | `canaries(df).ok.all()` 이 거짓이면 비0 종료. PR 템플릿·CLAUDE.md 에 실행 의무화. |
| X4 | Info | `scripts/compare_price_adjust.py:84,228` | `build` 의 `ca` 인자를 쓰지 않는다. | 인자 삭제. |
| X5 | Info | `scripts/compare_price_adjust.py:87` | 비공개 `pa._plan` 에 의존하고 같은 계산을 두 번 한다. | `price_adjust` 에 `plan()` 공개 함수 또는 `adjust_prices(return_plan=True)`. |

## 7. 테스트 커버리지

이 스크립트를 직접 시험하는 테스트는 없다. `tests/test_check_guardrails.py:344` 는 린트 면제를 시험하려고 같은 이름의 파일을 임시로 만들 뿐이다.
`CANARIES` 의 각 칸은 `tests/test_price_adjust.py` 에 합성 데이터 카나리아로 대응하는 것이 많지만(`:170-237`, `:446-484`, `:528`, `:588`), 이 스크립트의 DB 조회·병합·`airflow_check` 규칙 자체는 검증되지 않는다.
