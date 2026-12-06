# `src/swing_it/strategies/regime.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 181줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

국면 오프스위치다. docstring(1–18행)은 이 모듈을 "알파가 아니라 위험 오버레이"로 규정한다. 이미 계산된 북의 월 수익을 시장 지수가 자기 장기 이동평균 위/아래에 있는지에 따라 키우거나 끈다. 사용자의 재량 규칙 "지수 역배열 = 비매매"를 기계화한 것이다(5–8행).

핵심 주장은 10–15행이다. 시장 노출 시간을 줄이는 스위치는 무엇이든 낙폭을 줄이므로 always-on 을 이기는 것은 증거가 아니다. 판별기는 `rotation_null` 이다. 같은 상태열을 시간축으로 회전해 듀티사이클·연속 길이·스위치 수는 고정하고 수익과의 정렬만 깬다. 실제 스위치가 회전 널을 못 이기면 효과는 타이밍이 아니라 노출 축소다.

`MA_WINDOW = 200`(25행)은 사전등록된 장기 이평 길이다. 순수 Series 입출력, DB 없음(17행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `MA_WINDOW` | 상수 `int` | `200` | — | 25 |
| `market_index_level` | 함수 | `(daily_market_ret: Series)` → `Series`(누적 수준) | 없음 | 28 |
| `ma_regime_state` | 함수 | `(level: Series, *, window: int=200, mid_window: int\|None=None)` → `Series`(0/0.5/1, 워밍업 NaN) | 없음 | 34 |
| `monthly_state` | 함수 | `(state_daily: Series)` → `Series`(PeriodIndex freq M) | 인덱스가 날짜로 변환 불가면 `pd.to_datetime` 오류 | 64 |
| `apply_switch` | 함수 | `(monthly_ret: Series, state_monthly: Series, *, switch_cost: float=0.0034, lag: int=1)` → `(switched_ret: Series, applied_exposure: Series)` | 없음 | 79 |
| `rotation_null` | 함수 | `(monthly_ret: Series, state_monthly: Series, metric_fn: Callable[[Series], float], *, switch_cost: float=0.0034, lag: int=1)` → `(null_values: list[float], actual_value: float)` | `metric_fn` 의 예외 전파 | 115 |
| `percentile_of` | 함수 | `(value: float, nulls: list[float])` → `float`(0..1, 널 없으면 NaN) | 없음 | 177 |

비공개 헬퍼: `rotation_null` 안의 지역 함수 `_score(exposure)`(164–167행) — 노출열 × 평가창 수익 − 스위치 비용에 `metric_fn` 을 적용한다.

## 3. 데이터 흐름

### 입력

- `daily_market_ret`: 날짜 인덱스의 일간 시장 수익(소수). 저장소 안 유일한 실호출자(`research/experiments/regime_switch.py:141-143`)는 `hedge.universe_market_return(prices, adv_floor=5000)`, 즉 ADV ≥ 50억 종목의 등가중 일간 수익을 넘긴다.
- `monthly_ret`: `PeriodIndex(freq="M")` 의 북 월 수익. 호출자가 리밸런스 기간표를 월로 묶어 만든다(`regime_switch.py:66-69`).
- `state_monthly`: 같은 PeriodIndex 의 노출(0/0.5/1). **지연 전 값**(그 달 말 종가 기준)이어야 한다(139행 docstring).

### 처리

1. `market_index_level`(28–31행): NaN 제거, float, 정렬 뒤 `(1+r).cumprod()`.
2. `ma_regime_state`(34–61행): `rolling(window, min_periods=window).mean()` 으로 이평을 구하고 `level > ma` 를 0/1 로 만든다. 이평이 NaN 인 워밍업 구간은 NaN 으로 남긴다(56행). `mid_window` 가 있으면 두 이진값 평균으로 0/0.5/1 을 낸다(59–61행). 당일 종가 수준과 당일 포함 이평을 비교하므로 t 일 종가에 알 수 있는 값이다.
3. `monthly_state`(64–76행): NaN 제거 뒤 날짜를 월 Period 로 묶어 그 달 마지막 관측값을 취한다.
4. `apply_switch`(79–112행): `state.sort_index().shift(lag)` 를 북 인덱스로 재인덱스한다(105행). 노출과 수익이 모두 있는 달만 남기고(106–107행), 첫 달은 0 에서 출발한다고 보고(110행) `switch_cost × |Δe|` 를 뺀다. 반환 `e·r − cost`.
5. `rotation_null`(115–174행): 4번과 같은 방식으로 지연·재인덱스·교집합을 먼저 하고(154–162행), 그 평가창 노출 벡터를 `np.roll(vals, k)`, k = 1…n−1 로 회전해 각각 점수를 낸다(170–173행).
6. `percentile_of`(177–181행): 널 중 `value` 보다 **엄격히 작은** 비율.

### 출력

- `apply_switch`: `(switched_ret, applied_exposure)`, 둘 다 북 인덱스의 부분집합(노출이 정의된 달)이다.
- `rotation_null`: 널 리스트(길이 n−1)와 실제 점수.
- 부수효과 없음.

### 흐름도

```
일간 시장수익 ──market_index_level──▶ 수준(cumprod)
   ──ma_regime_state(window=200[, mid])──▶ 일간 노출(0/0.5/1, 워밍업 NaN)
   ──monthly_state──▶ 월말 노출 (PeriodIndex M, 지연 전)
월 북수익 ─┐
           ├─apply_switch: e = state.shift(lag).reindex(ret) ; out = e·r − c·|Δe| (첫 달 0→e)
           └─rotation_null: 평가창 e 를 먼저 자른 뒤 np.roll(k) ×(n−1) → metric_fn
                    ──percentile_of(actual, nulls)──▶ 실제 값의 널 내 백분위
```

## 4. 의존 관계

- import: `numpy`, `pandas`. 내부 의존 없음.
- 사용처(grep, 총 7개 공개 이름 기준):
  - `research/experiments/regime_switch.py:34-36` import; `:115-119`(`apply_switch`, `rotation_null`), `:125,129`(`percentile_of`), `:143`(`market_index_level`), `:153-154`(`ma_regime_state`, `monthly_state`), `:225`, `:234`(민감도 창·3단 변형).
  - `tests/test_regime.py:10-12` import 및 각 테스트.

## 5. 함수별 심층 리뷰

### `market_index_level` (28–31행)

`r.dropna().astype(float).sort_index()` 후 누적곱이다. docstring 은 "starts at 1.0"이라 하지만 첫 값은 `1 + r_0` 이다. 1.0 기준점을 앞에 붙이지 않는다. 이평 비교에는 영향이 거의 없지만 문서와 코드가 다르다.

NaN 일을 지우면 그 날이 수준열에서 사라지고, 이평 창은 관측 개수로 센다. 시장 수익이 비는 날이 없다면 문제없다. 빈 Series 를 넣으면 빈 Series 가 나온다.

### `ma_regime_state` (34–61행)

- 비교 `lv > ma` 는 동률을 "아래"(0)로 본다.
- `rolling(..., min_periods=window)` 이라 창 안에 NaN 이 하나라도 있으면 이평이 NaN 이 되고, 그 날 상태도 NaN 이다(56행 `where(ma.notna())`). 입력 수준이 `market_index_level` 출력이면 NaN 이 없다.
- 3단 변형은 두 이평이 모두 정의된 날에만 값을 낸다(61행).
- 같은 날 종가 수준과 같은 날을 포함한 이평의 비교라, 상태는 t 일 종가 뒤에 알 수 있다. 일간 상태를 그대로 그날 수익에 곱하면 룩어헤드지만, 이 모듈은 `monthly_state` + `apply_switch(lag=1)` 로만 쓰도록 설계됐다.

### `monthly_state` (64–76행)

- `state_daily.dropna()` 후 `reset_index` 로 두 열을 만들고 이름을 `date, x` 로 강제한다(73–74행). 인덱스가 MultiIndex 면 열이 셋 이상이 되어 74행에서 길이 불일치 오류가 난다. 실호출은 단일 날짜 인덱스다.
- 날짜가 문자열이면 `pd.to_datetime` 으로 변환해 월 Period 를 만든다(75행).
- `groupby("m").last()` 는 그 달 마지막 **비결측** 관측이다. 월말이 휴장이면 그 달 마지막 거래일 값이다. 69–70행 docstring 대로 지연은 `apply_switch` 몫이다.

### `apply_switch` (79–112행)

- **룩어헤드 방지의 핵심은 105행 `shift(lag)` 이다.** 월말 t 에서 읽은 상태가 t+1 월 수익에 곱해진다. `lag=0` 은 누설 시험용이라고 docstring 이 명시한다(97–98행). `tests/test_regime.py:39-48` 이 같은 달 수익으로 만든 "투시" 상태가 lag=1 에서 무력함을 시험한다.
- `shift` 는 **위치 기준**이다. `state_monthly` 의 PeriodIndex 에 빠진 달이 있으면, 상태가 "다음 달"이 아니라 "다음 행"으로 밀린다. `monthly_state` 출력은 거래일이 있는 모든 달을 포함하므로 실호출에서는 문제가 없다. 임의 입력에는 `shift(lag, freq="M")` 이 안전하다.
- 비용: `prev = e.shift(1).fillna(0.0)`(110행)이라 평가 첫 달에 0→e 진입 비용을 문다. 이후 `|Δe|` 만큼 편도 비용을 문다. 꺼졌다 다시 켜면 두 번 문다(89–91행). 여기서 노출은 북 전체의 비중이다. `switch_cost=0.0034` 는 호출자의 편도 거래 비용(34bp, `regime_switch.py:41-42`)과 같다.
- 노출 0 인 달에도 북의 원래 수익(이미 북 내부 회전 비용이 빠진 순수익)에 0 을 곱하므로, 북 내부 비용은 노출에 비례해 사라진다. 실제로는 꺼진 달에 북 내부 리밸런싱이 일어나지 않으므로 이 처리가 맞다.
- 빈 교집합이면 빈 Series 두 개(108–109행).

### `rotation_null` (115–174행)

- 147–153행 주석이 이전 판본의 결함을 기록한다. 전체 상태를 회전한 뒤 재인덱스하면 회전마다 다른 부분수열이 평가창에 들어와 듀티(0.663 → 0.584~0.703)와 스위치 수(51 → 45~59)가 흔들렸다. 지금은 평가창으로 먼저 자른 뒤 회전한다(154–162행).
- 회전은 같은 원소의 순열이라 듀티사이클은 정확히 보존된다. 스위치 수는 랩 지점에서 ±1 달라질 수 있다. docstring(127–128행)은 "switch count up to the wrap point"라고 정확히 쓰지만, 153행 주석은 "duty·switch 가 정확히 불변"이라고 과장한다. 테스트도 ±1 을 허용한다(`tests/test_regime.py:107`).
- `_score` 는 회전마다 첫 달 진입 비용을 다시 계산한다(165행). 첫 노출이 1 인 회전과 0 인 회전은 비용이 `switch_cost` 만큼 다르다. 이 차이는 스위치 수 ±1 과 같은 크기의 잡음이다.
- `metric_fn` 이 NaN 을 내면 널에 NaN 이 섞인다. `percentile_of` 는 `n < value` 를 비교하므로 NaN 널은 "아래가 아님"으로 세어져 백분위를 낮춘다(보수적).
- 널 개수는 n−1 이다. 평가창이 짧으면(예: 30개월) 백분위 해상도가 1/29 로 거칠다.
- 회전은 시계열 순서를 보존하지만 수익의 자기상관 구조와 상태의 정렬을 함께 깬다. 상태가 매우 긴 연속 구간(예: 듀티 0.9)이면 회전 널끼리도 강하게 상관돼 유효 표본이 n−1 보다 훨씬 작다. 해석 시 주의할 점이지 버그는 아니다.

### `percentile_of` (177–181행)

엄격 부등호라 동률을 "아래가 아님"으로 센다. 회전 널은 원소가 같은 순열이므로 동률 점수가 나올 수 있고, 엄격 부등호는 실제 값의 백분위를 보수적으로 낮춘다. 빈 널이면 NaN.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/strategies/regime.py:105`, `:155` | `shift(lag)` 이 위치 기준이라 `state_monthly` 에 빠진 달이 있으면 상태가 다음 달이 아닌 다음 행으로 밀린다. 실호출(`monthly_state` 출력)에서는 빠진 달이 없어 영향이 없다. | `shift(lag, freq=state.index.freq)` 로 달력 기준 이동을 하거나, 연속 월 인덱스인지 검사한다. |
| 2 | Low | `src/swing_it/strategies/regime.py:29-31` | docstring 은 "starts at 1.0"인데 첫 값은 `1 + r_0` 이다. | docstring 을 고치거나 1.0 기준점을 앞에 붙인다. |
| 3 | Info | `src/swing_it/strategies/regime.py:153` | 주석이 "duty·switch 가 정확히 불변"이라 쓰지만 스위치 수는 랩 지점에서 ±1 변한다(docstring 127–128행과 테스트 `tests/test_regime.py:107` 은 이를 인정한다). | 주석을 "duty 는 정확히, switch 는 ±1"로 맞춘다. |
| 4 | Info | `research/experiments/regime_switch.py:54`, `:141` (호출자) | 유일한 실호출자는 `read_prices` 를 `end=` 없이 읽고, 시장 수익을 `universe_market_return`(당일 거래대금 포함 ADV 필터, `hedge.py.md` #1)으로 만든다. 2026-09-14 이후 종가 오염이 수준열·상태에 들어갈 수 있다. 이 모듈의 결함은 아니다. | 호출자에서 `end=` 를 지정한다. |

## 7. 테스트 커버리지

`tests/test_regime.py`(152줄, 11개):
- `test_index_level_compounds`(20): 누적곱 끝값만 확인한다(첫 값 1.0 주장은 시험하지 않는다).
- `test_binary_state_is_level_vs_ma`(26), `test_three_tier_takes_half_when_between`(33): 워밍업 NaN, 단조 상승 시 1, 3단 값 집합.
- `test_state_is_lagged_so_a_clairvoyant_signal_cannot_help`(39): lag=1 이 같은 달 정보를 막는 룩어헤드 회귀 테스트.
- `test_always_on_reproduces_series_minus_entry_cost`(51), `test_switch_cost_charged_both_ways`(62): 비용 회계.
- `test_rotation_null_preserves_duty_cycle_when_state_outruns_the_book`(73): 상태가 북보다 길 때 평가창 길이·듀티 불변, 스위치 ±1 허용. 이전 판본 결함의 회귀 테스트다.
- `test_percentile_of`(110), `test_monthly_state_takes_month_end`(115).
- `test_max_drawdown_counts_the_opening_loss`(124), `test_cost_edge_dies_distinguishes_empty_from_surviving`(138): 이 모듈이 아니라 엔진 지표·연구 러너를 시험한다.

덮지 않는 경로: 빠진 달이 있는 `state_monthly`(#1), `lag ≥ 2`, `metric_fn` 이 NaN 을 내는 경우, 3단 상태로 `rotation_null` 을 돌리는 경우.
