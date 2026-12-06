# `src/swing_it/strategies/combo.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 113줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

여러 독립 전략(여기서는 PEAD 와 저변동)의 월 순수익을 역변동성 가중(`w ∝ 1/σ`, 단순 위험 패리티)으로 하나의 북으로 합치고, 결합이 단독보다 Sharpe 를 올리고 낙폭을 줄이는지 보고한다(1–5행).

출처는 scalp-it combo note #32 다. scalp-it 의 결과는 Sharpe 1.39(PEAD)/1.08(저변동) → 결합 1.57, MDD −15.7% → −12.3% 였다(7–9행). 결합의 동기였던 강한 역상관(note #31 분기 −0.73)은 단일 평가 엔진에서 재현되지 않았고(월 순상관 ≈ +0.17), 실제 개선 동인은 변동성 34% 인 저변동 다리를 역변동성 가중이 눌러준 것이라는 점을 docstring 이 함께 밝힌다(9–13행). 배포용 결합 북(재현 성적표·적합 비중)은 공개 저장소에 두지 않는다(13–15행).

`PPY = 12`(27행): 월 수익열 전제.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `PPY` | 상수 `int` | `12` | — | 27 |
| `inverse_vol_weights` | 함수 | `(series_map: dict[str, Series])` → `dict[str, float]`(합 1) | 없음(빈 입력이면 빈 dict) | 36 |
| `combine_inverse_vol` | 함수 | `(series_map: dict[str, Series], *, weights: dict[str, float]\|None=None)` → `(combined: Series 이름 "combined", weights: dict)` | `weights` 에 키가 빠지면 `KeyError`; `series_map` 이 비면 `sum` 이 정수 0 을 내 `AttributeError`(64행 `.rename`) | 47 |
| `expanding_inverse_vol` | 함수 | `(series_map: dict[str, Series], *, min_periods: int=24)` → `Series`(워밍업·결측 제거) | 없음 | 67 |
| `series_metrics` | 함수 | `(net: Series, *, ppy: int=12)` → `dict{n, ann_ret, ann_vol, sharpe, mdd}` | 없음 | 97 |

비공개 헬퍼: `_common(series_map)`(30–33행) — 각 Series 를 float 로 바꿔 DataFrame 으로 묶고 `dropna(how="any")` 로 공통 인덱스(내부 조인)만 남긴다.

## 3. 데이터 흐름

### 입력

- `series_map`: `{전략명: 월 순수익 Series}`. 인덱스는 서로 정렬 가능한 같은 타입(예: `PeriodIndex` M)이어야 한다. 수익은 소수.
- `net`(`series_metrics`): 월 순수익 Series.

### 처리

1. `_common` 으로 공통 달만 남긴다(32–33행).
2. `inverse_vol_weights`: 공통 구간 **전체**의 표준편차(ddof=1)로 `1/σ` 를 만들고 정규화한다(38–44행). 모든 σ 가 0 이면 균등 가중.
3. `combine_inverse_vol`: 가중합(61–64행). `weights` 를 주면 그 값을 그대로 쓴다.
4. `expanding_inverse_vol`: 달 i 마다 `vals[:i]`(i 미만, 즉 그 달 이전)의 σ 로 가중치를 정해 i 달 수익에 적용한다(85–93행).
5. `series_metrics`: NaN 제거 뒤 `mean×ppy`, `std(ddof=1)×√ppy`, `ann_sharpe(x, ppy)`(ddof=0), `max_drawdown(x)`(초기 자본 1.0 을 첫 고점으로 둠).

### 출력

- 결합 Series(공통 인덱스), 가중치 dict, 지표 dict. 부수효과 없음.

### 흐름도

```
{A: r_A, B: r_B} ──_common(내부 조인)──▶ df
   ├─ inverse_vol_weights: σ_k = std(df_k 전체) → w_k = (1/σ_k)/Σ(1/σ)      ← 전 구간 σ(사후)
   │     └─ combine_inverse_vol: Σ w_k·df_k
   └─ expanding_inverse_vol: 달 i 마다 σ_k = std(df_k[:i]) → Σ w_k(i)·df_k[i]  ← 이전 달만(사전)
결합열 ──series_metrics──▶ {n, ann_ret, ann_vol, sharpe(ddof0), mdd}
```

## 4. 의존 관계

- import: `numpy`, `pandas`; 내부 `..engine.metrics`(`ann_sharpe`, `max_drawdown`).
- 사용처(grep):
  - `research/experiments/regime_switch.py:29`, `:96`, `:100` — `series_metrics` 만 쓴다(`sharpe_of`, `row`).
  - `tests/test_combo.py:8-12`, `:26`, `:36`, `:43`, `:50`, `:56`, `:64`
  - `src/swing_it/strategies/lowvol.py:14` — docstring 참조.

## 5. 함수별 심층 리뷰

### `_common` (30–33행)

각 Series 를 `astype(float)` 한 뒤 dict 로 DataFrame 을 만든다. 인덱스가 다르면 합집합으로 정렬되고 `dropna(how="any")` 가 교집합만 남긴다. 한 전략의 중간 결측 달은 다른 전략의 같은 달까지 지운다. 인덱스 타입이 서로 다르면(예: 한쪽 `PeriodIndex`, 한쪽 문자열) 교집합이 비어 결과가 빈 프레임이 된다(예외 없음).

### `inverse_vol_weights` (36–44행)

- 공통 구간 **전 기간**의 σ 를 쓴다. 이 가중치로 같은 구간의 결합 성과를 평가하면 미래 변동성 정보가 가중치에 들어간다(사후 가중). docstring 은 `expanding_inverse_vol` 을 "robustness form"이라 부르지만(74행), 기본 경로가 사후 가중이라는 경고는 없다. 발견 #1.
- 39행이 `df[k].std(ddof=1)` 을 두 번 계산한다(성능 영향은 무시할 수준).
- 공통 행이 1개면 σ 가 NaN 이고 `NaN > 0` 이 거짓이라 0 이 된다. 모두 0 이면 균등 가중(41–43행). 공통 행이 0개여도 같은 경로로 균등 가중이 나온다. `series_map` 자체가 비면 `inv` 가 비어 43행의 `1.0/n` 이 평가되지 않고 빈 dict 가 돌아온다.

### `combine_inverse_vol` (47–64행)

- `w = weights or inverse_vol_weights(series_map)`(62행). 빈 dict `{}` 는 거짓이라 조용히 역변동성 가중으로 바뀐다.
- `w[k] for k in df.columns`(63행): `weights` 에 전략 키가 하나라도 없으면 `KeyError`. 여분 키는 무시된다. 합이 1 인지 검사하지 않는다(레버리지 결합도 허용).
- 반환 가중치는 넘긴 dict 그대로다.

### `expanding_inverse_vol` (67–94행)

- 달 i 의 가중치는 `vals[k][:i]`(0…i−1)로만 계산한다(88행). i 달 수익은 가중치 계산에 들어가지 않으므로 룩어헤드가 없다.
- `i < min_periods` 는 건너뛴다(86–87행). 결과 길이는 `len(df) − min_periods`(σ 가 0 인 달이 없을 때). `tests/test_combo.py:54-60` 이 이를 확인한다.
- σ 가 0 이거나 유한하지 않은 전략이 하나라도 있으면 그 달을 건너뛴다(89–90행). 그 달은 결과에서 사라지고 다음 달은 이어서 계산된다. 건너뛴 달을 0 수익이 아니라 "없는 달"로 처리하므로 지표의 달 수가 줄어든다.
- 매 달 전체 이력의 σ 를 다시 계산해 O(n²) 이다. 월 데이터(100~200행)에서는 무시할 수준이다.
- 리밸런싱 비용(가중치 변화에 따른 매매)을 물리지 않는다. 결합 가중치 변화가 작으면 영향도 작다.

### `series_metrics` (97–113행)

- 관측이 6개 미만이면 지표를 NaN 으로 낸다(104–106행).
- `ann_vol` 은 ddof=1, `sharpe` 는 `ann_sharpe` 의 ddof=0 표준편차를 쓴다(`krx_quant_core/stats/metrics.py:41-47`). 그래서 `sharpe ≠ ann_ret/ann_vol` 이고 √(n/(n−1)) 만큼 차이 난다. 무위험 수익률은 빼지 않는다.
- `mdd` 는 초기 자본 1.0 을 첫 고점으로 두는 판본이다(`krx_quant_core/stats/metrics.py:65-70`). 첫 달 손실도 낙폭으로 잡는다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/strategies/combo.py:38-39`, `:62` | 기본 결합(`combine_inverse_vol` 의 `weights=None`)은 공통 구간 전체의 σ 로 가중치를 정한다. 같은 구간의 결합 성과를 이 가중치로 내면 미래 변동성이 가중치에 들어간 사후 결과다. docstring 은 이 점을 경고하지 않는다. scalp-it 결합 Sharpe 1.57 이 어느 경로로 나왔는지는 이 저장소에서 확인할 수 없다(확인 필요). | `combine_inverse_vol` docstring 에 "사후(in-sample) 가중 — 성과 주장에는 `expanding_inverse_vol` 을 쓴다"를 적거나, 기본값을 확장창으로 바꾼다. |
| 2 | Low | `src/swing_it/strategies/combo.py:62-63` | `weights={}` 가 조용히 역변동성 가중으로 바뀌고, 키가 빠지면 `KeyError`, 합 검사가 없다. | `weights is None` 으로 분기하고, 키 집합 일치와 합(또는 의도된 레버리지)을 검사한다. |
| 3 | Low | `src/swing_it/strategies/combo.py:89-90` | 한 전략의 σ 가 0·비유한이면 그 달이 결과에서 사라진다. 사라진 달을 알리지 않는다. | 건너뛴 달 수를 반환하거나 경고한다. |
| 4 | Info | `src/swing_it/strategies/combo.py:110-111` | `ann_vol`(ddof=1)과 `sharpe`(ddof=0)의 표준편차 정의가 달라 `sharpe ≠ ann_ret/ann_vol` 이다. 엔진 정본을 따른 의도적 선택이지만 표에 나란히 찍히면 독자가 불일치로 본다. | docstring 에 한 줄 적는다. |

## 7. 테스트 커버리지

`tests/test_combo.py`(68줄, 6개):
- `test_inverse_vol_weights_favor_the_calmer_series`(24): 조용한 쪽 가중이 큼, 합 1.
- `test_combine_is_weighted_sum_on_common_index`(34), `test_combine_accepts_explicit_weights`(41): 가중합·명시 가중.
- `test_combined_vol_below_the_higher_leg`(48).
- `test_expanding_combo_is_lookahead_safe`(54): 길이 `60 − 24` 와 결측 없음만 확인한다. 달 i 의 가중치가 i 이후 데이터에 무관함(이름이 말하는 룩어헤드 안전성)을 직접 검사하지는 않는다 — 예컨대 i 이후 수익을 바꿔도 i 까지의 결과가 같은지 보는 테스트가 없다.
- `test_series_metrics_reports_sharpe_and_mdd`(62).

덮지 않는 경로: 인덱스가 어긋난 Series 의 내부 조인, `weights` 키 누락·빈 dict(#2), σ=0 달의 건너뛰기(#3), 세 개 이상 전략.
