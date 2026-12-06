# `src/swing_it/features/earnings_asof.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 104줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

실적 신호(분기 순이익 YoY)를 **쓸 수 있는 첫날** 규칙에 맞춰 (code × date) 패널로 만드는 정문이다. 파이프라인 3단계(알파) 함수로
등록돼 있다(`src/swing_it/pipeline/stages.py:64`). 가드레일 린트도 신호를 이 모듈의 `load_yoy_strict` 로 만들라고 요구한다
(`scripts/check_guardrails.py:156`).

존재 이유(독스트링 3~7줄): `earnings.avail_date` 는 제출 마감일 고정값이라 정기보고서의 18% 가 그보다 늦게 접수된다. 값을 쓸 수 있는
첫날은 **max(avail_date, 정기보고서 첫 접수일)의 다음 거래일**이다. `avail_date` 만 보는 경로(`earnings_yoy_panel` 그대로)는 이 규칙을
어기고, 2019~ 종목-일의 3.6% 가 달랐다(7줄). 레포 `CLAUDE.md` "실적 as-of" 항목과 같은 규칙이다.

새 연구 기본값과 단계 B·P4 재현값이 세 군데 다르다(9~14줄). 재현은 `REPRODUCE_B` 를 넘긴다.
- `periodic_required_from`: 새 기본 2018Q4, 옛 값 2019Q1. 옛 값은 end 2019-04~05 에서 절단 동일성이 깨진다(11~12줄).
- `knowledge_next_day`: 새 기본 참(정정본도 알게 된 **다음 거래일**부터), 옛 동작은 당일 사용(13줄).
- `tie_col`: 새 기본 `"period"`(같은 날 알려진 두 분기 중 늦은 분기, 정정 F1-2), 옛 값 `None`(14줄).

알려진 한계(16~17줄): `tie_col` 은 같은 날 알려진 두 분기만 푼다. 옛 분기가 새 분기보다 늦게 알려지는 역전(실측 3건)에서는 옛 분기 값이
최신으로 쓰인다. 새 분기가 안 오면 몇 년 전 값이 살아 있다. 그래서 `max_age_days` 를 둔다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `PERIODIC_REQUIRED_FROM` | 상수 `str` | `"2018Q4"` | — | 31 |
| `REPRODUCE_B` | 상수 `dict` | `{"tie_col": None, "periodic_required_from": "2019Q1", "knowledge_next_day": False}` | — | 33 |
| `YOY_COLS` | 상수 `tuple[str,...]` | `("code","period","avail_date","knowledge_date","netinc","netinc_prior")` | — | 34 |
| `yoy_strict_wide` | 함수 | `(ea: DataFrame, per: DataFrame, codes, dates, end: str, *, tie_col: str\|None="period", periodic_required_from: str=PERIODIC_REQUIRED_FROM, knowledge_next_day: bool=True, max_age_days: int\|None=None) → tuple[np.ndarray, dict]` | `ValueError`(빈 실적, 빈 dates, 비단조·중복 dates), `AssertionError`(end 초과 값) | 37 |
| `load_yoy_strict` | 함수 | `(con: Any, codes, dates, end: str, **kw) → tuple[np.ndarray, dict]` | 위와 같음 + DB 오류 | 101 |

비공개 헬퍼는 없다. `fundamentals._yoy_vec` 를 가져다 쓴다(27줄).

## 3. 데이터 흐름

**입력**
- `ea`: `storage.read_earnings(con, all_versions=True, until=end, cols=YOY_COLS)` 결과(103줄). `earnings` 표의 **모든 버전**이다.
  PK `(code, period, knowledge_date)`, `period` 는 `'2020Q1'` 꼴 문자열, `avail_date`·`knowledge_date` 는 TEXT 날짜, `netinc`·`netinc_prior`
  는 REAL(원 단위로 추정, 비율만 쓰므로 단위 무관). `until` 이 DB 단계에서 `avail_date <= end AND knowledge_date <= end` 로 자른다
  (`storage.py` `read_earnings`).
- `per`: `storage.read_periodic_filings(con, end)` — `earnings_disclosures` 에서 `kind='periodic' AND rcept_dt <= end` 를
  `(code, period)` 별 `min(rcept_dt)` 로 묶은 `code·period·per`.
- `codes`: 패널 행 좌표(문자열로 맞춘다). `dates`: 패널 열 좌표. 단조 증가·중복 없는 **거래일**이어야 한다(61~62줄에서 검사).
  "다음 거래일"을 이 축에서 잰다.
- `end`: 상한. `ea` 의 `avail_date`·`knowledge_date`, `per` 의 `per` 가 이를 넘으면 `AssertionError` 다(68, 73줄).

**처리** (`yoy_strict_wide`, 37~98줄)
1. 입력 검사(56~62줄): 빈 실적이면 `ValueError`("빈 응답을 성공으로 넘기지 않는다"), 빈 `dates`·비단조·중복도 `ValueError`.
2. 날짜 파싱과 상한 단언(63~73줄). `code` 를 문자열로 바꾸고 `per` 를 datetime 으로 바꾼다.
3. 정기보고서 접수일 붙이기(74줄): `(code, period)` 로 left merge 한다.
4. 정기보고서 요구(75~77줄): `period >= periodic_required_from`(문자열 비교, `YYYYQn` 형식이라 시간 순서와 같다)인데 `per` 가 없으면
   행을 버리고 `n_drop` 으로 센다. 그보다 이른 분기는 `per` 가 없어도 남고, 그러면 `avail_date` 로 돌아간다.
5. **알려진 날**(78~82줄): `known = max(avail_date, per)`(행별, NaT 는 건너뛴다). `days.searchsorted(known, side="right")` 로
   **known 보다 엄격히 뒤의 첫 거래일**을 `known_date` 로 잡는다. 패널 끝을 넘거나 `known` 이 NaT 이면 버린다(80~81줄).
6. 정정본 다음 날 사용(83~87줄): `knowledge_next_day` 이면 `knowledge_date` 도 `side="right"` 로 다음 거래일로 옮긴다. 패널 끝 너머는
   버린다. 거짓이면 원래 날짜(당일 사용)를 쓴다.
7. YoY 계산(88줄): `_yoy_vec(netinc, netinc_prior) = (cur − prior)/|prior|`. prior 가 0·결측이면 NaN 이다.
8. as-of 패널(89~90줄): `earnings_yoy_panel(ea.dropna(subset=["yoy"]), 거래일 문자열, avail_col="known_date",
   knowledge_col="knowledge_date", tie_col=tie_col)`. bitemporal 경로로 간다. 날짜마다 `known_date <= date` 인 최신 분기를 고르고, 그 분기의
   버전은 `knowledge_date <= 구간 시작` 인 최신 버전이다(`fundamentals.py` 리뷰 참조).
9. 와이드 변환(91~92줄): `pivot(index="code", columns="date", values="yoy")` 뒤 `codes × dates` 로 reindex 한다. 실적이 없는 종목은 NaN 행이다.
10. 나이 상한(93~95줄): `age_days`(= date − 그 값의 `known_date`, 달력일)가 `max_age_days` 를 넘는 칸은 NaN 이다.
11. 보고(96~98줄): 읽은 행, 정기보고서 없어 버린 행, 실제 쓴 행.

**출력**
- `np.ndarray` float64, 모양 `(len(codes), len(dates))`. 그날 알 수 없는 칸은 NaN 이다. 값은 YoY 비율(1.0 = +100%)이다.
- `dict`: `earnings_rows_read_le_end`·`dropped_2019Q1plus_no_periodic_le_end`(이름과 달리 `periodic_required_from` 이후 분기 수, 53~54줄)·`rows_used`.
- 부수효과: `load_yoy_strict` 의 DB 읽기(읽기 전용 SELECT)뿐이다.

```
earnings(all versions, ≤end) ─┐
earnings_disclosures(periodic, min rcept_dt ≤end) ─┤ merge(code,period)
                               ▼
  period ≥ 2018Q4 & per 없음 → 버림
                               ▼
  known = max(avail_date, per) ──searchsorted(right)──> known_date = 다음 거래일
  knowledge_date ──(knowledge_next_day)──> 다음 거래일
                               ▼
  yoy = (netinc − prior)/|prior|  (prior 0·NaN → NaN → 행 제외)
                               ▼
  fundamentals.earnings_yoy_panel(bitemporal, tie=period)
                               ▼
  pivot code×date → reindex(codes, dates) → [age > max_age_days → NaN]
                               ▼
  ndarray(codes × dates), info
```

## 4. 의존 관계

- import: `numpy`, `pandas`, 내부 `swing_it.features.fundamentals._yoy_vec`·`earnings_yoy_panel`(27줄),
  `swing_it.storage.read_earnings`·`read_periodic_filings`(28줄).
- 이 파일을 쓰는 곳(grep `features.earnings_asof`, 12건. 그중 코드 import 는 아래 6건이고 나머지는 독스트링·문서 참조):
  - `examples/pipeline_rank_book.py:26`·`:75` — `yoy_strict_wide(…, END)` 새 기본값
  - `research/experiments/pead_optimizer_po2.py:101`·`:105` — `load_yoy_strict(…, **REPRODUCE_B)`
  - `research/experiments/pead_optimizer_po4.py:112`·`:117` — `load_yoy_strict(…, **REPRODUCE_B)`
  - `tests/test_book_units.py:26`, `tests/test_pipeline_example_study.py:97`
  - 참조: `src/swing_it/pipeline/stages.py:64`, `src/swing_it/pipeline/checks.py:4`, `src/swing_it/storage.py:393, 445`, `scripts/check_guardrails.py:156`

## 5. 함수별 심층 리뷰

### `yoy_strict_wide` (37~98줄)

**as-of 정확성.** 핵심 규칙 "max(avail, 정기 첫 접수) **다음** 거래일"은 78~82줄에서 `side="right"` 로 정확히 구현돼 있다. 접수일이
거래일이면 그 다음 거래일이고, 휴일이면 휴일 뒤 첫 거래일이다(그 첫 거래일은 known 보다 크므로 `right` 와 `left` 가 같다). 장후
공시 당일 종가로 거래하지 않는다. 테스트 `test_value_is_usable_the_trading_day_after_the_later_of_avail_and_filing`
(`tests/test_book_units.py:86`)이 이 규칙을 고정한다.

**정정본 처리.** `knowledge_next_day=True` 면 정정본도 다음 거래일부터다. 다만 첫 버전의 `knowledge_date` 도 같은 변환을 받는다.
첫 버전의 `knowledge_date` 가 `avail_date` 이하이면(평범한 행) `earnings_yoy_panel` 의 `plain` 판정(`fundamentals.py:145`)은
`_know <= _avail` 을 본다. 여기서 `_avail` 은 이미 다음 거래일로 옮긴 `known_date` 이고 `_know` 도 다음 거래일로 옮겼으므로 대소 관계가
유지된다. 평범한 행이 비평범 행으로 바뀌지 않는다(같은 날이면 같은 다음 거래일).

**경계값**
- `ea` 비었음 → `ValueError`(57줄). `per` 비었음은 허용한다(73줄 `per.empty or …`). 이때 2018Q4 이후 분기는 전부 버려진다.
- `dates` 첫날보다 이전에 알려진 값: `searchsorted` 결과가 0 이라 `known_date = dates[0]` 이다. as-of 로는 맞다(이미 알려진 값을 첫날부터
  쓴다). 그러나 이 클램프 때문에 `age_days` 가 **패널 시작일부터** 세어진다. `max_age_days` 를 주면 패널 앞부분에서 오래된 값이 실제보다
  오래 살아남는다. 패널 시작을 늦추면 같은 날짜 칸의 NaN 여부가 바뀌어 절단 동일성이 `max_age_days` 경로에서 깨진다(발견 #1).
  현재 `max_age_days` 를 쓰는 비테스트 호출자는 없다(grep: `tests/test_book_units.py:165-172` 만).
- `known` NaT(`avail_date`·`per` 모두 없음) → 버림(80줄).
- `knowledge_date` 가 패널 끝 뒤 → 버림(85줄). 그 행이 유일 버전이면 그 분기는 사라지는데, 패널 안에서는 아직 모르는 값이므로 맞다.
- `yoy` NaN(전년 0·결측) 행은 89줄에서 버린다. 그래서 **새 분기의 YoY 가 정의되지 않으면 직전 분기 YoY 가 계속 최신으로 쓰인다**.
  신호의 의미가 "가장 최근 분기의 YoY"에서 "정의 가능한 가장 최근 분기의 YoY"로 바뀐다. 적자 전환 등 prior=0 인 기업에서 생긴다.
  독스트링 16~17줄의 "값이 끊긴 뒤에도 그대로 이어진다"가 이 경우를 포괄하지만 원인을 명시하지는 않는다(발견 #3).
- 정정본이 `yoy` 를 NaN 으로 만드는 경우(정정 netinc_prior=0)에도 그 버전이 버려져 이전 버전 값이 계속 쓰인다. 드물다.

**2018Q3 이전 분기**(독스트링 5줄): 정기보고서 날짜가 없으면 `avail_date` 로 돌아간다. 18% 지연 문제가 그 구간에는 남는다.
2017~2018 데이터로 설계·학습하는 실험(진화 폴드 1 의 TRAIN 2017~2019)은 이 잔여 미래 정보를 안고 간다(발견 #4, 문서화된 한계).

**단언 사용**(68, 73줄): 상한 검사가 `assert` 다. `python -O` 에서는 사라진다. 봉인 구간 보호 장치이므로 `ValueError`/전용 예외가
더 안전하다(발견 #2). 테스트 `test_values_past_end_are_refused`(`tests/test_book_units.py:195-199`)는 예외를 기대한다.

**성능**: `earnings_yoy_panel` 의 bitemporal 경로는 정정 사건마다 전 종목 as-of 를 다시 돈다(`fundamentals.py:156-181`). 정정 건수 × 종목
수에 비례한다. 정확성 문제는 아니다.

**정보 dict 이름**: `dropped_2019Q1plus_no_periodic_le_end` 는 기본값(2018Q4)에서 2018Q4 이상을 센다. 독스트링(53~54줄)이 재현 대조
때문에 이름을 유지했다고 밝힌다.

### `load_yoy_strict` (101~104줄)
정문(`read_earnings(all_versions=True, until=end)`, `read_periodic_filings(con, end)`)으로 읽는다. `end` 뒤 행은 DB 단계에서 걸러
메모리에 올라오지 않는다(독스트링 102줄, `storage.read_earnings` 의 `until`). `**kw` 는 `yoy_strict_wide` 로 그대로 넘긴다.
`read_periodic_filings` 의 `rcept_dt` 는 DB 에서 문자열 또는 date 로 오며 `pd.to_datetime` 이 처리한다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/features/earnings_asof.py:79-82, 93-95` | 패널 첫날 이전에 알려진 값은 `known_date=dates[0]` 으로 클램프된다. `max_age_days` 의 나이가 패널 시작부터 세어져, 앞부분에서 낡은 값이 더 오래 살고 패널 시작에 따라 결과가 바뀐다(절단 동일성 위반). 지금은 테스트 외 호출자가 없다. | 나이는 클램프 전 실제 `known`(또는 그 다음 거래일)으로 잰다. `known_date` 와 별도로 `age_from` 열을 두고 `earnings_yoy_panel` 에 넘긴다. |
| 2 | Low | `src/swing_it/features/earnings_asof.py:68, 73` | 봉인 상한 검사가 `assert` 라 `-O` 실행에서 꺼진다. | `ValueError` 또는 `pipeline.checks.CheckError` 로 바꾼다. 테스트의 기대 예외도 함께 바꾼다. |
| 3 | Info | `src/swing_it/features/earnings_asof.py:88-89` | YoY 가 NaN 인 새 분기(전년 0·결측)는 버려져 직전 분기 YoY 가 최신으로 계속 쓰인다. 신호 정의가 "최근 분기"가 아니라 "정의 가능한 최근 분기"다. | 의도라면 독스트링에 적는다. 아니라면 NaN 분기도 as-of 에 태워 그날부터 NaN 이 되게 한다(재현 경로와 분리). |
| 4 | Info | `src/swing_it/features/earnings_asof.py:5, 75` | `periodic_required_from` 이전 분기(2018Q3 이전)는 `avail_date` 로 돌아가 18% 지연 미래 정보가 남는다(문서화된 한계). 2017~2018 을 TRAIN 에 쓰는 설계에 영향이 있다. | 2017~2018 구간 결과를 보고할 때 이 한계를 함께 적는다. 가능하면 그 기간에도 접수일 원천을 확보한다(quant-airflow 요청). |

## 7. 테스트 커버리지

`tests/test_book_units.py`(86~213줄 구간):
- `test_value_is_usable_the_trading_day_after_the_later_of_avail_and_filing` — 핵심 규칙(max 의 다음 거래일).
- `test_filing_before_avail_still_waits_for_avail` — 정기보고서가 avail 보다 이르면 avail 을 기다린다.
- `test_quarter_without_a_filing_is_dropped_from_2019q1_on_but_falls_back_before` — 정기보고서 없는 분기의 제거·폴백, `info` 카운트.
- `test_restatement_is_used_the_trading_day_after_it_was_known` — 새 기본(다음 날)과 `REPRODUCE_B`(당일) 비교.
- `test_truncation_identity_holds_at_the_2018q4_seam_only_with_the_new_default`, `test_truncation_fuzz_on_the_new_default_is_identical` — 절단 동일성.
- `test_max_age_days_stops_a_value_from_living_for_years` — 나이 상한.
- `test_bad_inputs_say_what_is_wrong` — 빈 실적·빈/비단조 dates 의 `ValueError`.
- `test_two_quarters_known_the_same_day_use_the_later_one_by_default` — `tie_col`.
- `test_values_past_end_are_refused` — 상한 초과 단언.
- `test_loader_reads_through_the_front_door_and_stops_at_end` — `load_yoy_strict` 가 sqlite 정문으로 읽고 end 에서 멈춘다.

`tests/test_pipeline_example_study.py:97-100` — 예제 연구 입력으로 `yoy_strict_wide` 를 돌린다.

덮지 않는 경로:
- 패널 시작 이전에 알려진 값과 `max_age_days` 의 상호작용(발견 #1). `max_age_days` 의 절단 동일성.
- YoY NaN 새 분기가 직전 값을 덮지 못하는 동작(발견 #3).
- 옛 분기가 새 분기보다 늦게 알려지는 역전(독스트링 16줄)의 명시 테스트.
