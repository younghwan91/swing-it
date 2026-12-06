# `src/swing_it/validation/universe_hygiene.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 177줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

생존편향 스멜 테스트다. code×date 유니버스·가격 패널이 상장폐지 종목을 담고 있는지 숫자로 보고한다. 독스트링(1~24줄)이 밝힌 존재 이유:
- 생존편향은 가장 큰 숨은 인플레이터다(GUARDRAILS §3). 검증 스택(워크포워드·취약성)은 넘겨받은 거래만 믿으므로, 유니버스가 처음부터
  살아남은 종목만 담고 있으면 어떤 게이트도 잡지 못한다(GUARDRAILS §4 공백 2).
- 보고하는 것: 패널 끝 전에 사라지는 종목 수(상장폐지 대리지표), 전 구간 생존 비율(너무 높으면 스멜), first/last-seen 분포.
- **정직한 한계**(12~17줄): 스멜 테스트지 보증이 아니다. 진짜 방어는 (1) PIT 유니버스 스냅샷과 (2) 상장폐지 종목의 폐지수익 데이터다.
  "사라진다"는 것은 흔적이 남았다는 뜻일 뿐, 폐지 시점 손익이 거래 표본에 반영됐다는 보증이 아니다.
- **리포터-not-판정기**(19~21줄, GUARDRAILS §8): PASS/FAIL bool 을 내지 않는다. 예외는 명시적 strict 헬퍼 `assert_point_in_time` 하나다.

순수 함수다. DB 가 필요 없다(23줄).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `survivorship_report` | 함수 | `(codes: list, dates: list, presence_matrix_or_close) → dict` | `ValueError`(ndarray 모양 불일치) | 59 |
| `assert_point_in_time` | 함수 | `(codes, dates, presence_matrix_or_close, *, min_disappear_frac: float=0.01, min_span_dates: int=250) → dict` | `AssertionError`(스멜), `ValueError` | 130 |

비공개:
- `_to_presence(codes, dates, panel) → ndarray[bool]` (32줄) — DataFrame 이면 `(codes, dates)` 로 reindex 하고, ndarray 면 모양을 검사한다.
  존재 = 유한 ∧ 양수.

## 3. 데이터 흐름

**입력**
- `codes`(행 라벨), `dates`(열 라벨, 오름차순 가정, 65줄).
- `presence_matrix_or_close`: `(codes × dates)` 존재행렬(bool/0-1) 또는 종가 패널(ndarray 또는 DataFrame). DataFrame 이면 **행 = 종목, 열 = 날짜**
  방향이어야 한다(47줄 `reindex(index=codes, columns=dates)`).

**처리**
1. `_to_presence`(46~56줄): float 로 바꾸고 `isfinite ∧ > 0` 을 존재로 본다. NaN·0·음수는 부재다.
2. `survivorship_report`(85~127줄):
   - `ever = pres.any(axis=1)`: 한 번이라도 존재한 종목.
   - `first_seen = argmax(pres)`, `last_seen = n_dates − 1 − argmax(pres[:, ::-1])`. 부재 종목은 −1 센티넬이다.
   - `at_start = pres[:,0]`, `at_end = pres[:,−1]`.
   - `disappeared = ever ∧ ¬at_end`: 마지막 날 부재(상폐·정지 대리지표).
   - 비율들은 `n_ever` 분모(생존률만 `n_at_start` 분모)다. 분모 0 이면 NaN 이다.
   - first/last-seen 인덱스의 min·median·max 를 낸다(존재 종목만).
3. `assert_point_in_time`(161~177줄): `n_dates < min_span_dates` 면 검사 없이 보고서를 돌려준다. 아니면 `frac_disappear_before_end` 가 비유한이거나
   문턱(1%) 미만일 때 `AssertionError` 를 낸다.

**출력**
- `dict`: `n_codes`, `n_dates`, `n_ever_present`, `n_disappear_before_end`, `frac_disappear_before_end`, `n_full_span`, `frac_full_span`,
  `n_present_at_start`, `survival_rate`, `frac_first_seen_at_start`, `frac_last_seen_at_end`, `first_seen_idx`, `last_seen_idx`.
  판정 필드는 없다(테스트 `test_report_has_no_verdict_field` 가 고정).
- 부수효과 없음.

```
panel (codes × dates; presence or close)
   │ _to_presence: reindex(codes, dates) | shape check → finite ∧ > 0
   ▼
pres (bool N×D)
   ├─ ever, first_seen, last_seen
   ├─ at_start, at_end → full_span, survival_rate
   └─ disappeared = ever ∧ ¬at_end
   ▼
survivorship_report dict ──(assert_point_in_time: D ≥ 250 ∧ frac_disappear < 1% → AssertionError)
```

## 4. 의존 관계

- import: `numpy`, `pandas`.
- 이 파일을 쓰는 곳(grep `validation.universe_hygiene` 1건 + 패키지 표면 이름 grep):
  - `tests/test_universe_hygiene.py:17`
  - `src/swing_it/validation/__init__.py:38-41` — 재수출
  - 연구·스크립트·예제에서 `survivorship_report`·`assert_point_in_time` 을 호출하는 곳은 grep 상 없다. 생존편향 가드의 실사용 지점은 로딩 단계의
    `storage.read_prices(require_delisted=True)`(`_assert_universe_has_delisted`)다.

## 5. 함수별 심층 리뷰

### `_to_presence` (32~56줄)
- **DataFrame 방향(발견 #1)**: `reindex(index=codes, columns=dates)` 는 종목이 행이어야 한다. 이 레포의 와이드 패널은 방향이 섞여 있다. `features.flows`·
  `features.technical`·`research/signals/catalyst_flow.py` 는 날짜×종목이고, `engine.panels` 의 pivot 은 종목×날짜다(`catalyst_flow.py:63` 주석).
  날짜×종목 DataFrame 을 넘기면 reindex 결과가 전부 NaN 이 되어 모든 종목이 부재가 된다. 그러면 `survivorship_report` 는 오류 없이 `n_ever_present=0`
  과 NaN 비율을 돌려준다. `assert_point_in_time` 은 `frac` 가 NaN 이라 `AssertionError` 를 내지만, 메시지는 "생존편향 스멜"이라 원인(방향 오류)을
  가리키지 않는다. 라벨 dtype 이 다를 때(문자열 날짜 대 Timestamp 열)도 같은 일이 생긴다.
- ndarray 는 모양을 검사하지만 방향(전치 여부)은 정사각이 아닌 한 모양 검사로 잡힌다.
- 존재행렬(0/1)과 종가를 같은 규칙으로 처리한다. 음수 종가(키움 부호 표시)는 **부재**로 처리된다. 원시 키움 종가를 넘기면 하락일이 모두 부재가
  된다. 분할조정 표는 양수라 문제없다(확인 필요: 넘기는 패널의 부호 규약).

### `survivorship_report` (59~127줄)
- `dates` 가 오름차순이라는 가정을 검사하지 않는다. 역순이면 first/last 가 뒤바뀐다.
- `n_dates == 0` 이면 `pres[:, 0]` 에서 `IndexError` 다. 빈 패널 방어가 없다.
- **"사라짐"의 의미**: 마지막 날 부재면 사라진 것으로 센다. 마지막 날 거래정지, 또는 마지막 날 데이터가 부분 적재된 경우(DB 06:30 확정 전 등)도
  사라짐으로 센다. 마지막 날이 부분 적재면 대부분 종목이 "사라져" 스멜 테스트를 거짓으로 통과한다(발견 #2).
- 신규 상장은 `first_seen > 0` 이고 마지막까지 있으면 사라짐이 아니다. 테스트 `test_ipo_midpanel_not_counted_as_disappeared` 가 고정한다.
- 중간 공백(정지 후 재개)은 사라짐이 아니다(마지막 날 존재). 맞는 처리다.

### `assert_point_in_time` (130~177줄)
- 문턱 1%(`min_disappear_frac`)는 매우 낮다. 다년 KRX 패널의 실제 상장폐지 비율은 그보다 훨씬 높다. 1% 는 "아무도 안 사라짐" 같은 명백한 생존 필터만
  잡는다(독스트링 140~142줄이 의도로 밝힘). 부분적 생존편향(폐지 백필이 일부만 들어간 경우, `features/universe.py:21-24` 의 듬성듬성한 주식수 같은 것)은
  잡지 못한다.
- `min_span_dates=250` 미만이면 검사를 건너뛴다. 1년 미만 패널은 항상 통과다.
- `AssertionError` 를 명시적으로 `raise` 하므로 `python -O` 에서도 동작한다(`assert` 문이 아니다). 맞는 선택이다.
- 메시지가 폐지수익 정합성은 별도 확인이 필요하다고 적는다. 독스트링의 한계 서술과 일관된다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/validation/universe_hygiene.py:46-47` | DataFrame 을 종목×날짜로 가정하고 reindex 한다. 레포에 흔한 날짜×종목 패널이나 라벨 dtype 불일치(문자열 대 Timestamp)를 넘기면 전부 부재가 되어, 보고서는 NaN 을 조용히 내고 단언은 원인과 다른 메시지로 실패한다. | reindex 뒤 전부 NaN 이면(원본에는 값이 있는데) `ValueError("방향/라벨 불일치")`. 또는 `orient` 인자를 받는다. |
| 2 | Info | `src/swing_it/validation/universe_hygiene.py:103-105` | "사라짐"을 마지막 날 부재로 정의해, 마지막 날이 부분 적재·휴장성 결측이면 대부분 종목이 사라진 것으로 세어져 스멜 테스트를 거짓 통과한다. | 마지막 날 존재 종목 수가 직전 며칠 대비 급감하면 경고한다. 또는 "마지막 k 일 연속 부재"로 정의한다. |
| 3 | Info | `src/swing_it/validation/universe_hygiene.py:98, 135` | `n_dates == 0` 이면 `IndexError`. 문턱 1% 는 명백한 필터만 잡는다(문서화된 의도). 연구 코드에서 호출하는 곳이 없다. | 빈 패널 방어를 추가한다. 실사용 가드는 `storage.read_prices(require_delisted=True)` 라는 점을 독스트링에 적는다. |

## 7. 테스트 커버리지

`tests/test_universe_hygiene.py`(121줄):
- `test_all_survive_flags_survivorship_smell`(27줄): 전원 생존 → `frac_disappear=0`, 생존률 1.
- `test_disappearing_codes_lower_full_span`(39줄).
- `test_close_panel_treats_nan_and_zero_as_absent`(55줄): 종가 DataFrame(종목×날짜)의 NaN·0 → 부재.
- `test_ipo_midpanel_not_counted_as_disappeared`(71줄).
- `test_assert_raises_on_survivorship_filtered_multiyear`(84줄), `test_assert_passes_when_codes_disappear`(94줄), `test_assert_skips_short_span`(105줄).
- `test_report_has_no_verdict_field`(114줄): 판정 필드 없음.

덮지 않는 경로:
- DataFrame 입력의 방향·라벨 불일치(발견 #1). DataFrame 경로는 `test_close_panel_treats_nan_and_zero_as_absent`(55~69줄)가 종목×날짜 방향으로만 검사한다.
- 빈 `dates`, 역순 `dates`.
- 음수 종가.
