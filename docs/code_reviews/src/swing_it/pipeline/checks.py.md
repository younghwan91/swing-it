# `src/swing_it/pipeline/checks.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 170줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파이프라인 단계 사이의 **경계 검사**를 모은 모듈이다. 어느 하네스든 부를 수 있는 독립 함수이고, 어기면 `CheckError` 를 던진다.
모듈 docstring(1–5행)은 범위를 셋으로 정한다.

- 계약 객체로 감싸지 않는다. 실제 러너가 배열과 프레임을 그대로 쓰기 때문이다.
- 합격 여부는 묻지 않는다. 형태와 시점만 본다(GUARDRAILS §8 "리포터, 판정기 아님").
- **알게 된 날(as-of) 규칙은 여기서 보증하지 않는다.** 신호는 `swing_it.features.earnings_asof` 로 만들어야 한다. 이 경계는
  `docs/PIPELINE.md:64` "보증하지 않는 것"에도 적혀 있다.

`gate.py` 와 달리 numpy·pandas 를 쓴다. 그래서 `swing_it.pipeline/__init__.py` 는 이 모듈을 재수출하지 않는다(`__init__.py:4`).
가격 정문 `storage.read_prices(end=…)` 가 이 모듈의 `check_price_end` 를 불러, 애프터마켓 오염 구간(2026-09-14~, 레포 CLAUDE.md
"데이터 함정")을 읽지 못하게 막는다(`src/swing_it/storage.py:491-496`).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `AFTERMARKET_FROM` | 재수출 상수 `str` | `"2026-09-14"`(`src/swing_it/price_adjust.py:107`) | — | 16 |
| `CheckError` | 예외 클래스(`ValueError`) | 단계 입출력 모양 위반 | — | 19–20 |
| `check_price_end` | 함수 | `(end: Any) → pd.Timestamp` | `CheckError`(날짜 아님·결측, `end ≥ 2026-09-14`) | 44–50 |
| `check_universe` | 함수 | `(frame: pd.DataFrame, *, min_per_day: int=1) → None` | `CheckError` | 53–71 |
| `check_panels` | 함수 | `(prices: pd.DataFrame, earnings: pd.DataFrame, end: str, *, knowledge_col: str="knowledge_date") → None` | `CheckError` | 74–86 |
| `check_signal` | 함수 | `(sig: np.ndarray) → None` | `CheckError`. 숫자로 못 바꾸면 numpy `ValueError`·`TypeError` | 89–97 |
| `check_forecast` | 함수 | `(df: pd.DataFrame, horizon: int, calendar: Any) → None` | `CheckError`. `calendar` 에 `len` 이 없으면 `TypeError` | 100–123 |
| `check_weights` | 함수 | `(w: Any, codes: Any=None, *, budget: float=1.0, tol: float=1e-6) → None` | `CheckError` | 126–147 |
| `check_attribution` | 함수 | `(frame: pd.DataFrame, names: Sequence[str], actual: Any, *, atol: float=1e-9, actual_atol: float=1e-9) → None` | `CheckError` | 150–170 |

비공개 헬퍼:

- `_long_frame(frame, cols, name, *, key=("code","date"))` (23–32) — DataFrame 여부, 필수 열, 비어 있지 않음, 키 중복을 본다.
- `_day(values, name)` (35–41) — 고유값만 파싱하는 날짜 변환이다. 결측이나 파싱 실패가 하나라도 있으면 `CheckError`.

## 3. 데이터 흐름

**입력**(모두 호출자가 넘긴다. 이 모듈은 DB·파일을 읽지 않는다)

- `check_universe`: 긴 형식 DataFrame. 열 `code`(문자열, 비지 않음), `date`(날짜로 파싱 가능한 값), `eligible`(numpy `bool` dtype).
  키는 (code, date).
- `check_panels`:
  - `prices` — 열 `code, date, close`. 키 (code, date). `close` 는 양의 유한수. 정문 `read_prices` 의 출력 모양이다. 가격이 없는 날은
    **행이 없어야** 한다(80행 메시지).
  - `earnings` — 열 `code, period, avail_date, <knowledge_col>`. 키 중복은 허용한다(정정 버전이 쌓이는 bitemporal 표). 주의:
    `read_earnings` 의 기본 열에는 `knowledge_date` 가 **없다**(`src/swing_it/storage.py:392`). 이 검사를 통과하려면
    `cols` 로 요청해야 한다.
  - `end` — 가격 상한(포함).
- `check_signal`: code × date 2차원 배열. NaN 은 "그날 신호 없음"이다.
- `check_forecast`: 긴 형식 `code, date, forecast, train_end`. `horizon` 은 양의 정수(학습 행 날짜에서 마지막 라벨일까지의 거래일 수).
  `calendar` 는 거래일 전체이고 단조 증가해야 한다.
- `check_weights`: 1차원 비중. 선택으로 `codes` 를 받는다.
- `check_attribution`: 날짜별 행. 열 `date, <names…>, specific, total`. `actual` 은 같은 순서의 실제 수익 배열이다.

**처리**

1. `_long_frame` (23–32): 타입 → 필수 열 → 빈 프레임 거부 → `duplicated(key)`. 빈 응답을 성공으로 넘기지 않는다는 원칙이다(30행).
2. `_day` (35–41): `values.astype(str)` 를 `pd.factorize(use_na_sentinel=False)` 로 고유값만 뽑는다. 그다음
   `pd.to_datetime(errors="coerce", format="mixed")` 로 파싱하고 원래 위치로 되돌린다. `astype(str)` 때문에 `None`·NaN·NaT 는
   각각 `"None"`·`"nan"`·`"NaT"` 문자열이 된다. 이들은 파싱에서 NaT 가 되어 거부된다. 36행 주석은 결측을 표지값 −1 로 받으면 마지막
   날짜로 둔갑한다고 설명한다. 그 버그를 `use_na_sentinel=False` 와 문자열화로 막았다(`tests/test_pipeline_checks.py:272`).
3. 시점 검사: `check_price_end`(44–50)가 `end < 2026-09-14` 를 강제한다. `check_panels` 는 가격 최대 날짜 ≤ `end`(81),
   실적의 `avail_date`·`knowledge_col` 최대값 ≤ `end`(84–86)를 본다.
4. 거래일 산수: `check_forecast` 는 `calendar.get_indexer` 로 두 날짜를 거래일 위치로 바꾼다(117). 그리고
   `at_date − at_end ≥ horizon` 을 요구한다(122). 평일이 아니라 거래일로 세기 때문에, 휴장일이 낀 겹침을 통과시키지 않는다(103–105).
5. 수치 검사: 유한성, 부호, 합.

**출력**: 모두 `None` 이고 부수효과도 없다. `check_price_end` 만 파싱한 `pd.Timestamp` 를 돌려준다(`read_prices` 는 반환값을 버린다,
`storage.py:496`).

```
호출자 프레임/배열 ──▶ _long_frame(열·비어있음·키 중복)
                      ──▶ _day(날짜 파싱, 결측 거부)
                      ──▶ 시점: end < 2026-09-14, max(date|avail|knowledge) ≤ end, forecast date − train_end ≥ h 거래일
                      ──▶ 수치: close>0·유한, 신호 inf 없음, 비중 ≥0·합≤1, 귀속 합 = total ≈ actual
                      ──▶ 통과(None) / CheckError
```

## 4. 의존 관계

**import**: `numpy`, `pandas`, `typing`, 내부 `swing_it.price_adjust.AFTERMARKET_FROM`(16). `price_adjust` 는 quant-airflow 가
`/opt/swing-it:ro` 로 마운트해 돌리는 운영 모듈이다. 반대 방향 의존이 생기지 않는지는
`tests/test_pipeline_checks.py:219`(`test_price_adjust_does_not_depend_on_the_new_packages`)가 본다.

**이 파일을 쓰는 곳**(grep, 총 10곳):

- `src/swing_it/storage.py:491,496` — `read_prices(end=…)` 안에서 `check_price_end`.
- `research/experiments/pead_optimizer_b_report.py:24,263` — `check_attribution`(`detail=True` 경로).
- `examples/pipeline_rank_book.py:29,72,76,105` — `check_panels`·`check_signal`·`check_weights`.
- 시험: `tests/test_pipeline_checks.py:15`, `tests/test_book_units.py:28`, `tests/test_read_prices_guard.py:95,111`,
  `tests/test_pead_optimizer_b_report.py:14`.

`check_universe`·`check_forecast` 를 부르는 러너는 없다. `docs/PIPELINE.md:15` 도 `check_forecast` 를 부르는 러너가 아직 없다고 적었다.

## 5. 함수별 심층 리뷰

### `CheckError` (19–20)
`ValueError` 의 하위 클래스다. 그래서 `except ValueError` 로도 잡힌다. 반대로 `check_signal`·`check_weights` 안에서 numpy 가 던지는
`ValueError` 는 `CheckError` 가 아니다. `check_weights` 는 이것을 잡아 `CheckError` 로 바꾸지만(128–131), `check_signal` 은 바꾸지
않는다(91).

### `_long_frame` (23–32)
- `key=()` 이면 중복 검사를 건너뛴다(31행 `if key`). 실적에 쓴다(83).
- `frame.duplicated(list(key))` 는 키 열에 NaN 이 있어도 동작한다. NaN 끼리 같은 값으로 취급된다.

### `_day` (35–41)
- `format="mixed"` 라서 `"2024"`(→ 2024-01-01), `"20240102"`, `"2024/01/02"` 같은 다양한 표기를 받아들인다. 형식 엄격성은 없다.
  이것이 `check_price_end` 의 우회 경로가 된다(아래).
- tz-aware 값이 섞이면 결과 dtype 이 tz-aware 가 된다. 그러면 뒤의 naive `Timestamp` 와 비교할 때 `TypeError` 가 날 수 있다(Info).
- 비용: `astype(str)` 는 행 수만큼 돈다. 파싱만 고유값 수로 줄었다.

### `check_price_end` (44–50)
`end` 를 `_day` 로 파싱해 `≥ AFTERMARKET_FROM` 이면 거부한다. `end = "2026-09-13"` 은 허용된다
(`tests/test_read_prices_guard.py:103`).
- **(Low) 형식 우회.** 파싱은 `format="mixed"` 라 `"20260913"` 도 2026-09-13 으로 읽어 통과시킨다. 그런데 `read_prices` 는 파싱한 값이
  아니라 **원래 `end`** 를 SQL 매개변수로 넘긴다(`src/swing_it/storage.py:497`). sqlite 의 `daily_bars.date` 는 `TEXT` 다
  (`storage.py:109`, `:199`). 그래서 `date <= '20260913'` 은 문자열 비교가 된다. `'2026-'` 의 `-`(0x2D)가 `'0'`(0x30)보다 작아서
  **2026-09-14~2026-12-31 행이 모두 포함된다.** 바로 그 오염 구간이다. Postgres(운영 `kr_quant`)는 date 형으로 바꿔 비교하므로 문제가
  없다. 같은 함정은 `read_earnings` docstring(`storage.py:389-390`)에도 경고가 있다. 제안: `check_price_end` 에서 `_ISO_DAY` 같은
  엄격 형식만 받거나, 정규화한 `end_ts.strftime("%Y-%m-%d")` 를 돌려주고 `read_prices` 가 그것을 쓰게 한다.

### `check_universe` (53–71)
- `eligible` dtype 이 정확히 numpy `bool` 이어야 한다. pandas nullable `"boolean"` 은 거부된다. 결측 적격을 허용하지 않으려는 엄격한
  선택이다.
- 코드 결측과 빈 문자열을 거부한다. 6자리 형식 같은 코드 모양은 보지 않는다(Info).
- `per_day` 는 **프레임에 나온 날짜만** 센다(67). 하루가 통째로 빠진 날은 감지하지 못한다(Info). 거래일 달력을 받지 않기 때문이다.
- `min_per_day=0` 이면 날짜별 검사는 사실상 꺼진다. 그래도 전체 적격 0 은 거부한다(65–66, `tests/test_pipeline_checks.py:148`).

### `check_panels` (74–86)
- 검사 순서: 가격 모양(76) → `end` 검사(77) → `close` 유한·양수(78–80) → 가격 날짜 ≤ `end`(81–82) → 실적 모양(83) →
  `avail_date`·`knowledge_col` ≤ `end`(84–86).
- `open`·`high`·`low`·`volume` 은 보지 않는다. 애프터마켓 오염 열(고가·저가·종가·거래량)은 `end` 상한으로만 막는다.
- 실적 행이 `end` 이전에 "알려졌다"는 것은 **패널에 들어와도 된다**는 뜻일 뿐이다. 신호에 쓸 수 있는 첫날은
  max(`avail_date`, 정기보고서 첫 접수일)의 다음 거래일이다. `avail_date` 는 제출 마감일 고정값이라 정기보고서 18% 가 그보다 늦게
  나온다(레포 CLAUDE.md). 이 검사는 그것을 보증하지 않는다. docstring(4행)과 `docs/PIPELINE.md:64` 가 이미 밝혔다.
- 실적이 비어 있으면 `_long_frame` 이 거부한다. 실적을 쓰지 않는 연구는 이 함수를 그대로 쓸 수 없다(Info).

### `check_signal` (89–97)
2차원, inf 없음, 유한값이 적어도 하나 있는지만 본다. 모양(종목 수 × 날짜 수)이 패널과 맞는지는 보지 않는다. 전치된 배열(date × code)도
통과한다(Info).

### `check_forecast` (100–123)
- `horizon` 은 bool 이 아닌 양의 정수여야 한다(108). `2.5` 와 `True` 는 거부된다.
- 달력 조건: 비어 있지 않고, 단조 증가하며, 중복이 없어야 한다(110–112). `len(calendar)` 를 먼저 부르므로 제너레이터는
  `TypeError` 다(`tests/test_pipeline_checks.py:134` 가 이를 기대한다).
- `get_indexer` 는 정확히 같은 값만 찾는다. 시각 성분이나 tz 가 붙은 날짜는 "거래일이 아닌 날"로 거부된다. 안전한 쪽의 실패다.
- 누출 판정은 `at_date ≤ at_end` 면 "학습 구간 안", `at_date − at_end < horizon` 이면 "라벨 겹침"이다. ML 라벨
  y = Σ_{s=t+2}^{t+21} 이면 horizon 21 이다. 그러면 `date = train_end + 21 거래일` 부터 허용된다. 그날 장 마감에 라벨이 끝나므로,
  예측이 그날 종가 이후에 쓰인다는 전제 아래 맞다.
- 키 (code, date) 중복을 거부한다. 같은 (code, date) 에 여러 모델의 예측이 있으면 미리 하나로 골라야 한다.

### `check_weights` (126–147)
- 음수 허용 오차는 `tol=1e-6` 이다(138). −1e-6 까지의 음수는 통과한다. 수치 잡음을 위한 것이다.
- `sum ≤ budget + tol` 이다. 나머지는 현금으로 본다.
- `codes` 가 문자열 하나면 `list("005930")` 이 글자로 쪼개져 길이 검사에서 거부된다. 의도한 실패는 아니지만 안전한 쪽이다.
  `codes` 안의 None·NaN 은 보지 않는다(Info).

### `check_attribution` (150–170)
- 날짜 키 중복을 거부한다(156). 날짜 값이 날짜로 파싱되는지는 보지 않는다(Info. 시험 픽스처는 `"d"` 를 쓴다).
- 칸 합과 `total` 비교(161)는 core 가 `total` 을 그렇게 만들기 때문에 늘 참이다(153 docstring). 뜻이 있는 검사는 `total` 과 실제
  수익의 비교다(168–170). 그래서 `actual_atol` 기본이 1e-9 로 엄격하다. 일 단리 합과 복리 스텝 수익을 맞대는 호출자는 넉넉한 허용치를
  넘겨야 한다. `pead_optimizer_b_report.py:263` 이 그렇게 한다.
- `actual` 은 **위치로** 맞춘다. pandas Series 를 넘겨도 인덱스로 정렬하지 않는다(docstring "같은 순서").

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/pipeline/checks.py:38,46` (+ `src/swing_it/storage.py:496-497`) | `check_price_end` 가 `format="mixed"` 로 `"20260913"` 같은 비ISO 표기를 통과시킨다. 그런데 `read_prices` 는 원래 문자열을 SQL 에 넘긴다. sqlite(TEXT 날짜)에서는 2026-09-14~12-31 오염 행까지 읽힌다. Postgres 는 무관하다 | 엄격한 `YYYY-MM-DD` 만 받거나, 정규화한 값을 SQL 에 넘긴다 |
| 2 | Info | `src/swing_it/pipeline/checks.py:67-68` | 날짜별 적격 수는 프레임에 나온 날만 센다. 통째로 빠진 거래일은 감지하지 못한다 | 필요하면 달력 인자 추가 |
| 3 | Info | `src/swing_it/pipeline/checks.py:83` | 실적 프레임은 `knowledge_date` 열과 비어 있지 않음을 요구한다. `read_earnings` 기본 열에는 `knowledge_date` 가 없다(`storage.py:392`) | docstring 에 호출 계약 명시 |
| 4 | Info | `src/swing_it/pipeline/checks.py:91` | `check_signal` 은 숫자가 아닌 입력에서 `CheckError` 가 아닌 numpy 예외를 던진다(`check_weights` 는 감싼다) | 같은 방식으로 감싼다 |
| 5 | Info | `src/swing_it/pipeline/checks.py:92-97` | 신호 배열의 모양(종목·날짜 수, 방향)은 검사하지 않는다 | 선택 인자 `shape=` |

## 7. 테스트 커버리지

- `tests/test_pipeline_checks.py`:
  - `test_valid_inputs_pass`(53) — 여섯 함수의 정상 경로.
  - `test_violation_is_refused`(62–108, 매개변수 42개) — 각 함수의 거부 경로. 애프터마켓, close NaN·0·음수·inf, 실적의
    `avail_date`·`knowledge_date` 미래·결측·열 누락, forecast 누출·겹침·NaN·horizon·달력, 비중 음수·합·NaN·중복·길이, 귀속 합·실제 수익·길이·NaN.
  - `test_forecast_overlap_counts_trading_days_not_weekdays`(123), `test_a_day_without_eligible_names_can_be_declared`(148),
    `test_day_parses_unique_values_but_a_missing_one_still_fails`(272).
  - `test_aftermarket_window_has_no_way_around`(111) — "handled" 같은 우회 인자가 없는지 본다.
- `tests/test_read_prices_guard.py:84-126` — `read_prices(end=)` 의 상한·정렬, 애프터마켓 거부, 직전일 허용, 쓰레기 `end` 거부.
- `tests/test_book_units.py`, `tests/test_pead_optimizer_b_report.py` — `check_weights`·`check_attribution` 을 간접으로 시험한다.

덮지 않는 경로:
- 비ISO `end`(`"20260913"`)를 sqlite `read_prices` 에 넘기는 경우(발견 1).
- tz-aware 날짜.
- `check_universe` 의 누락 거래일.
- `check_signal` 의 비숫자 입력.
