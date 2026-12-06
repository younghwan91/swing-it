# `src/swing_it/book/metrics.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 118줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 9단계 요약이다. 모듈 docstring(1행): "스텝 순수익, IR, 손익비, 보유 구간 기여. 숫자만 낸다. 승률은 내지 않는다."

- 레포 CLAUDE.md 의 보고 규율(손익비·기대값으로 보고, 승률 금지, 비용 1·2배 열, 판정은 2배, 상위 5 제거)을 요약 사전의 키로 옮긴다. `IR_1x/2x`, `EV_*`, `step_payoff_*`, `interval_payoff_*`, `interval_EV_drop_top5_*` 가 그 예다.
- 비용 배수는 회계 뒤에 적용한다. `simulate` 는 1배 비용(`cost1`)만 기록하고, 여기서 `net = (1 − m·cost1)(1 + gross) − 1` 로 m 배를 낸다(18~23행). 1·2배가 같은 거래열을 쓰는 근거는 `accounting.simulate` docstring(87~88행)에 있다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `ANN_20` | 상수 | `√(252/20)` ≈ 3.55 | — | 14 |
| `LABEL_IC0` | 상수 | `"판단 불가(학습 IC 0)"` | — | 15 |
| `step_returns` | 함수 | `(recs: list[StepRec], mult: float)` → `DataFrame[t, date, net, bench, a]` | — | 18 |
| `oos` | 함수 | `(df: DataFrame, window: tuple[str, str])` → `DataFrame` (양끝 포함, 인덱스 재설정) | 날짜 파싱 실패 시 pandas 예외 | 26 |
| `ir` | 함수 | `(a, ann: float = ANN_20)` → `float` (유한 값만, n<2 또는 sd=0 이면 NaN) | — | 31 |
| `payoff_ratio` | 함수 | `(x)` → `float` = mean(양)/|mean(음)|, 한쪽이 없으면 NaN | — | 39 |
| `holding_intervals` | 함수 | `(recs: list[StepRec], mult: float)` → `ndarray` 구간별 순기여 | — | 45 |
| `mask_ic_zero_folds` | 함수 | `(summary: dict, years, label: str = LABEL_IC0)` → `dict`(제자리 수정 후 반환) | — | 67 |
| `book_summary` | 함수 | `(recs: list[StepRec], window: tuple[str,str], fold_years, *, ann: float = ANN_20)` → `dict` | — | 75 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: `accounting.simulate` 의 `list[StepRec]`. 쓰는 필드: `t`, `date`(결정일 `YYYY-MM-DD` 문자열), `gross`, `cost1`, `bench`, `contrib`, `k`, O 진단(`status`, `lam_hit`, `lam_cause`, `factor_share`, `alarm_top3`, `exante_20`, `est_cost`, `n_dust`), 공통 진단(`turnover`, `n_names`, `n_forced`, `n_delist`, `n_frozen`, `n_untradeable`, `u_excl`, `max_w_frozen`, `n_buy_limit_up`).
- 처리:
  1. `step_returns`(18~23): 스텝 순수익 `net`, 벤치 `bench`(비용 없음), 초과 `a = net − bench`.
  2. `oos`(26~28): `date` 를 파싱해 `[window[0], window[1]]` 양끝 포함으로 거른다.
  3. `ir`(31~36): 비유한 값을 빼고 `mean/sd(ddof=1)·ann`.
  4. `holding_intervals`(45~64): 종목별로 비중 > 0 이 이어진 스텝을 한 구간으로 묶어 `Σ(w·g − m·c)` 를 쌓는다. 다 판 스텝의 매도 비용까지 넣고 닫는다(59~60).
  5. `book_summary`(75~118): 배수 1·2 각각에 대해 창 안 스텝으로 IR·EV·sd·손익비, 창 안 기록으로 보유 구간 손익비·상위 5 제거 EV·왜도, 연도별 IR, 절대 순수익 평균을 낸다(78~91). 이어서 창 안 기록 `o` 로 λ·솔버 진단(92~104), 전체 기록으로 팩터 몫 분위·경보(99~103)를 낸다.
- 출력: DataFrame·숫자·사전. 부수효과는 `mask_ic_zero_folds` 가 받은 사전을 제자리에서 바꾸는 것뿐이다.

```
[StepRec] ─> step_returns(m) ─> net=(1−m·cost1)(1+gross)−1, a=net−bench
                 │
                 └─> oos(window: 결정일 기준) ─> ir / mean / std / payoff_ratio / 연도별 ir
[StepRec in window] ─> holding_intervals(m) ─> 구간 순기여 ─> payoff / 상위5 제거 EV / skew
[StepRec in window] ─> optimal_share, lam_*_share, lam_causes, exante, turnover, cost1 …
[StepRec 전체]     ─> factor_share 분위, factor_alarm, n_* 합, u_excl_mean, max_w_frozen_max
                 v
            summary dict  ─(선택)─> mask_ic_zero_folds
```

## 4. 의존 관계

- import: `math`, `numpy`, `pandas`, `scipy.stats`, `swing_it.book.context.StepRec`, `swing_it.book.optimized.FACTOR_ALARM`.
  - `optimized` 를 import 하지만 그 모듈은 core 최적화기를 부를 때만 import 하므로 기본 핀에서도 로드된다.
- 쓰는 곳(grep, 실제 import 10곳):
  - `src/swing_it/book/nulls.py:15` — `ANN_20`, `ir`, `oos`, `step_returns`.
  - `examples/pipeline_rank_book.py:22`.
  - `research/experiments/pead_optimizer_b.py:40,45`.
  - `tests/test_book_units.py:20,435`, `tests/test_pead_optimizer_accounting_hand.py:18`, `tests/test_pead_optimizer_book_golden.py:27`, `tests/golden/make_pead_o_replay.py:41`.
  - 간접: `research/experiments/ml_forecast_book.py`(`pead_optimizer_b` 경유).

## 5. 함수별 심층 리뷰

### `step_returns(recs, mult)` (18~23행)

- 식: 비용을 체결 직후 NAV 에서 비례로 빼고 그 뒤 보유 수익을 곱한다. `simulate` 가 비중 경로를 비용과 무관하게 두는 설계(NAV 비례 차감)와 맞다. 실제로는 비용이 현금에서 빠지므로 비중이 조금 달라진다. 2차 효과다.
- 벤치는 비용이 없다. `a` 는 "비용 낸 북 − 비용 없는 동일가중 벤치"다. 북의 비용 부담이 초과수익에 그대로 들어간다.
- `bench` 가 NaN 이면(그 스텝 적격 종목에 체결일 가격이 하나도 없음, `accounting.py:203-205`) `a` 도 NaN 이다. `ir` 은 그 스텝을 조용히 뺀다.

### `oos(df, window)` (26~28행)

- 창은 **결정일**(`date` = t)로 자른다. 그 스텝의 실현 구간은 `f..f_next`(t+1 … 다음 체결일)이다. 창 끝 직전 스텝의 수익은 창 뒤 최대 `step+lag` 거래일까지 들어간다. 봉인 구간 경계(2024-01~)에서는 로더 `END`(예: B 의 2023-12-28)가 데이터를 자르므로 넘지 않는다. 이 함수 자체에는 그 방어가 없다.
- 창 문자열과 날짜 비교는 `pd.to_datetime` 뒤 Timestamp 비교다. `holding_intervals`·`book_summary` 의 `o` 는 문자열 비교(`window[0] <= r.date <= window[1]`, 85·92행)다. 창이 `"YYYY-MM-DD"` 꼴이면 둘이 같다. `"2023-12"` 처럼 줄인 꼴을 주면 `oos` 는 2023-12-01 로, 문자열 비교는 `"2023-12-15" > "2023-12"` 로 해석해 결과가 갈린다.

### `ir(a, ann)` (31~36행)

- 비유한 값을 뺀 뒤 표본이 2 개 미만이거나 sd 가 0 이면 NaN. 그 밖에는 `mean/sd·ann`.
- `ann` 기본값은 20일 스텝 가정이다. `book_summary`·`permutation_nulls` 는 `ann` 을 받는다.

### `payoff_ratio(x)` (39~42행)

- 0 은 양쪽 모두에서 빠진다. 손익비 정의(평균 이익/평균 손실 크기)와 맞다.

### `holding_intervals(recs, mult)` (45~64행)

- 상태: `cur`(열린 구간 누계), `last`(그 종목이 마지막으로 비중 > 0 이던 k).
- 스텝마다:
  - `w > 0`: 직전 스텝(k−1)에 이어지지 않으면 옛 구간을 닫는다(54~55). 실제로는 61~62행이 매 스텝 끝에 안 보인 종목을 닫으므로 이 분기는 거의 타지 않는 방어 코드다. 누계에 `w·g − m·c` 를 더한다(56).
  - `w == 0` 이고 열린 구간이면(이번 체결에서 다 판 종목, `contrib` 에 비용 > 0 으로만 남음) 매도 비용을 빼고 닫는다(59~60).
  - 이번 스텝 `contrib` 에 아예 없는 열린 종목(비용 끈 회계에서 다 판 종목)은 비용 없이 닫는다(61~62).
- 끝에 열린 구간을 모두 넣는다(63). 창으로 자른 기록을 넘기면 창 시작 전에 열린 구간은 잘린 채로 시작하고, 창 끝에 열린 구간은 미실현으로 들어간다.
- 단위: 구간 누계는 스텝마다 그 스텝 시작 NAV=1 대비 기여를 더한 것이다. 복리가 아니다. 구간 사이 비교(손익비·순위)에는 충분하다. 원화 손익으로 읽으면 안 된다.
- 폐지: 폐지 종목은 `w_f[g] = 0` 이고 `cost_vec[g] > 0` 이라 `contrib` 에 `(g, 0, 0, c)` 로 남는다(`accounting.py:141-143,200-201`). 59~60행으로 닫힌다. 폐지 손실은 직전 스텝의 `g`(마지막 종가까지)에 이미 들어 있다.

### `mask_ic_zero_folds(summary, years, label)` (67~72행)

- `folds_IR_*` 키에서 IC 0 폴드의 값을 라벨 문자열로 바꾼다. 통합 항목은 그대로 둔다. 받은 사전을 바꾸고 같은 객체를 돌려준다.

### `book_summary(recs, window, fold_years, *, ann)` (75~118행)

- 배수 루프(78~91): 레포 CLAUDE.md 가 요구하는 1·2배 열을 모두 낸다. `interval_EV_drop_top5`(87~88)는 구간 순기여 상위 5 **구간**을 뺀 평균이다. 레포 보고 열 "상위 5 종목 제거"와 같지 않다. 한 종목이 여러 구간을 가지면 그 종목의 다른 구간은 남는다.
- 범위가 섞인다:
  - 창 안 기록 `o`: `oos_steps`, `optimal_share`, `lam_*`, `lam_causes`, `exante_20_mean`, `turnover_mean`, `cost1_mean`, `est_cost_mean`, `names_mean`.
  - 전체 기록 `recs`: `factor_share_q10_50_90`, `factor_alarm_*`(99~103), `n_buy_limit_up`, `n_dust`, `n_forced`·`n_delist`·`n_frozen`·`n_untradeable`, `u_excl_mean`, `max_w_frozen_max`.
  전체 기록 쪽 숫자에는 창 밖(예: 설계 구간 앞 예열) 스텝이 섞인다. B.json 재현 때문에 바꾸지 않았을 가능성이 크다(확인 필요).
- `lam_causes`(104)는 `up·down·gap·solver` 네 라벨만 센다. `optimized.match_lambda(strict=True)`(새 연구 모드)가 내는 `partial`·`infeasible`(`optimized.py:148-152`)는 세지 않는다. 새 연구의 λ 실패 원인 분포가 요약에서 빠진다. `lam_fail_share` 에는 들어가므로 합이 맞지 않게 보인다.
- `realized_over_exante`(109) = `sd(a_1x)/mean(exante_20)`. R 북을 `models_from_mask` 로 돌리면 `exante_20` 이 모두 NaN 이다. `np.nanmean` 이 빈 슬라이스 경고를 내고 NaN 이 된다.
- `u_excl_mean`(116): 주입 `universe` 로 돌린 기록은 `u_excl` 이 모두 NaN 이다(`accounting.py:118-121` 에서 채우지 않음). `np.nanmean` 이 경고를 내고 NaN 을 돌려준다.
- `optimal_share`: R 북 기록은 `status` 기본값이 `"optimal"` 이라 1.0 이다(`context.py:88`).
- 창 안 스텝이 없으면(`o` 빈 리스트) 대부분 NaN 이나 `{}` 다. `IR_*` 등은 빈 DataFrame 에서 NaN 이 된다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/metrics.py:104` | `lam_causes` 가 `strict` 모드 라벨 `partial`·`infeasible` 을 세지 않는다. 새 연구(`strict_lam_cause=True`)에서 λ 실패 원인 일부가 요약에서 사라진다. | 라벨 목록을 기록에서 모은다(`{r.lam_cause for r in o if r.lam_cause}`). B 재현은 키 집합을 비교하지 않는지 확인한다. |
| 2 | Low | `src/swing_it/book/metrics.py:99-103,105-117` | 같은 요약 안에서 일부 항목은 평가 창, 일부는 전체 기록으로 계산된다(팩터 몫 분위·경보, `n_*` 합, `u_excl_mean`). 창 밖 스텝이 섞인 숫자가 창 결과처럼 읽힌다. | 키 이름에 `_all` 을 붙이거나 창 버전을 함께 낸다. |
| 3 | Info | `src/swing_it/book/metrics.py:87-88` | "상위 5 제거"가 종목이 아니라 보유 구간 기준이다. 레포 보고 열 "상위 5 종목 제거"와 정의가 다르다. | 종목별로 구간을 합친 뒤 상위 5 종목을 빼는 열을 더한다. |
| 4 | Info | `src/swing_it/book/metrics.py:26-28,85,92` | 창을 결정일로 자른다. 마지막 스텝 수익은 창 끝 뒤 최대 `step+lag` 거래일까지 들어간다. `oos` 는 Timestamp, 나머지는 문자열로 비교해 줄인 날짜 꼴에서는 결과가 갈린다. | 창 끝 검사를 `f_next` 날짜로 하거나 docstring 에 명시한다. 창 문자열 꼴을 `YYYY-MM-DD` 로 검증한다. |
| 5 | Info | `src/swing_it/book/metrics.py:116` | 주입 `universe` 기록은 `u_excl` 이 모두 NaN 이라 `np.nanmean` 이 `RuntimeWarning` 을 낸다. | 유한 값이 없으면 NaN 을 직접 넣는다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:272` `test_payoff_ir_and_intervals` — `ir` n<2, 손계산 IR, 손익비 한쪽 부재.
- `tests/test_book_units.py:294` `test_rank_book_accounting_identities_hold` — `a = net − bench`, `oos` 가 스텝을 줄이는지, `holding_intervals` 가 비지 않는지.
- `tests/test_pead_optimizer_b.py:249` `test_ir_and_intervals`, `:432` `test_ic_zero_fold_label_and_mask`, `:441` `test_book_summary_splits_lambda_causes`(B 라벨 4종만).
- `tests/test_pead_optimizer_book_golden.py` — `book_summary` 전체를 골든 값으로.
- 덮지 않는 것: `strict` 라벨 집계, `holding_intervals` 의 비용 끈 닫기(61~62행), 창 경계 문자열 꼴 차이, 전체/창 범위 혼합.
