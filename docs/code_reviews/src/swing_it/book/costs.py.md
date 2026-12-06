# `src/swing_it/book/costs.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 78줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 8단계(거래비용)의 구현이다. 모듈 docstring(1행): "정가 수수료·일자별 매도세·반스프레드·제곱근 충격. 할인·면제 인자는 두지 않는다." 레포 CLAUDE.md 의 "비용은 정가로" 원칙을 코드에서 지키는 자리다. 세율과 수수료 숫자는 여기서 다시 정의하지 않고 krx-quant-core 에서 가져온다(13~15행).

- 비용 성분과 출처:
  - 수수료 `COMMISSION_BP` = core `DEFAULT_COMMISSION_RATE`(0.00015) × 1e4 = **1.5bp**, 매수·매도 양쪽(22행).
  - 매도세 = core `sell_tax_rate(day, market)`, 체결일 기준 일자별 스케줄(35행). core `costs/tax.py:60-68` 의 표에 따르면 KOSPI 는 증권거래세 + 농특세 0.15%, KOSDAQ 은 증권거래세만이다. 2026-01-01 부터는 두 시장 모두 합계 0.20% 다.
  - 반스프레드 `HALF_SPREAD_BP` = core `DEFAULT_KOSPI_SLIPPAGE_PCT`(0.0005) → **KOSPI 5bp**, `DEFAULT_KOSDAQ_SLIPPAGE_PCT`(0.0015) → **KOSDAQ 15bp**(21행).
  - 충격 = core `trade_cost_bp` 안의 제곱근 법칙 `y·σ_daily·√(Q/ADV)`, `y=1.0`(51행).
- 한계(docstring 3~4행): KOSPI 반스프레드 5bp 는 2017~22 호가 틱 하한보다 낮아 1배 비용은 그 구간에서 낙관적이다. 2배가 이를 덮는다. 2배는 세금까지 두 배로 치므로 시장 비용만 두 배로 하는 것보다 보수적이다.
- 41.5bp 기준과의 관계: 레포 CLAUDE.md 의 "왕복 41.5bp"는 `research/experiments/catalyst_flow_swing_gate.py:41` 이 밝히듯 "세금 20 + 수수료 3 + 스프레드 18.5"의 평탄값이다. 이 모듈은 평탄값 대신 시장·날짜별 선형 성분에 충격을 더한다. 충격을 뺀 선형 왕복은 2026년 기준 KOSPI 3 + 20 + 10 = 33bp, KOSDAQ 3 + 20 + 30 = 53bp 다(2020년 세율 0.25% 면 각각 38·58bp). KOSPI 비중이 큰 북은 1배에서 41.5bp 보다 싸게 매겨진다. 판정 바는 2배다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `VOL_WIN`, `VOL_MIN_OBS` | 상수 | `63`, `20` | — | 19 |
| `ADV_WIN`, `ADV_MIN_OBS` | 상수 | `20`, `10` | — | 20 |
| `HALF_SPREAD_BP` | 상수 dict | `{"KOSPI": 5.0, "KOSDAQ": 15.0}` (bp) | — | 21 |
| `COMMISSION_BP` | 상수 | `1.5` (bp) | — | 22 |
| `linear_bp` | 함수 | `(side: ndarray[str], market: Sequence[str], day: date, hs_bp: ndarray[float])` → `ndarray[float64]` bp | `ValueError`: side 가 BUY·SELL 밖, 길이 불일치, 반스프레드 음수·비유한. core `Market.parse` 가 모르는 시장이면 그쪽 예외 | 25 |
| `trade_costs` | 함수 | `(dw, adv_won, vol, market, day: date, hs_bp, aum: float)` → `ndarray[float64]`(NAV 대비 분수) | core `trade_cost_bp` 의 `ValueError`(ADV < 1e6 원, vol > 1 또는 음수), 레이어 없으면 `CoreLayerMissing` | 39 |
| `trailing_adv` | 함수 | `(tv_m: ndarray, like: ndarray, *, window: int = 20, min_obs: int \| None = None)` → `ndarray` 백만원 | — | 56 |
| `trailing_vol` | 함수 | `(ret: ndarray, t: int, *, window: int = 63, min_obs: int = 20)` → `ndarray` (일수익 표준편차 분수) | — | 71 |

비공개 헬퍼: 없음. core 의 비공개 함수 `krx_quant_core.backtest.crosssectional._trailing_adv` 를 import 한다(13행).

## 3. 데이터 흐름

- 입력
  - `dw`: 종목별 비중 변화(NAV 분수, 부호 = 매수 +, 매도 −). `accounting.simulate` 가 `np.where(tradeable, new - w_f, 0)` 로 만든다(`accounting.py:175`).
  - `adv_won`: **원** 단위 ADV. 호출자가 `ctx.adv`(백만원)에 1e6 을 곱해 넘긴다(`accounting.py:152`, `optimized.py:190`). core 가드는 1e6 원 미만을 단위 실수로 보고 `ValueError` 를 던진다.
  - `vol`: 일수익 표준편차 분수(`trailing_vol`). core 가드는 1 초과를 퍼센트 실수로 본다.
  - `tv_m`: 일 거래대금 패널(**백만원**, `daily_bars.trade_value` 단위). 예: `examples/pipeline_rank_book.py:79` 의 `tv_won / 1e6`.
  - `ret`: 일수익 패널, `ret[:, d] = C[d]/C[d-1] − 1`(core `load_risk_inputs`, 이음매 가드 뒤).
  - `day`: 체결일(`ctx.dates[f].date()`, `accounting.py:112`). 세율은 체결일로 고른다.
  - `market`: `"KOSPI"`·`"KOSDAQ"`(한글·소문자도 core `Market.parse` 가 푼다).
- 처리
  1. `linear_bp`(25~36): 입력 검증(29~34) → 시장별 매도세 bp 배열(35) → `COMMISSION + (SELL 이면 세금) + hs`(36).
  2. `trade_costs`(39~53): `dw != 0` 칸만 골라 side 를 부호로 정하고(48) core `trade_cost_bp(side, |dw|·aum, adv, vol, market, day, half_spread_bp, y=1)` 을 부른다(50~51). bp → 분수로 바꿔 `|dw|` 를 곱한다(52). 결과는 NAV 대비 비용이다.
  3. `trailing_adv`(56~68): core `_trailing_adv` 가 `adv[:, t] = nanmean(tv_m[:, t-window : t])`(t 제외)를 낸다. `min_obs` 를 주면 같은 창의 유한 관측 수를 세어 모자란 칸을 NaN 으로 만든다(65~67).
  4. `trailing_vol`(71~78): `ret[:, t-window+1 : t+1]`(t 포함)의 `nanstd(ddof=1)`. 유한 관측이 `min_obs` 보다 적으면 NaN(77).
- 출력: 순수 함수다. 부수효과가 없다(경고 필터는 `catch_warnings` 블록 안에서만 바뀐다).

```
daily_bars.trade_value(백만원) ─> trailing_adv ─> ctx.adv(백만원) ──×1e6──> adv_won(원) ─┐
ret(가드 뒤) ─> trailing_vol(t 포함) ─> vol(분수) ───────────────────────────────────────┤
w_f, new ─> dw = new − w_f ──────────────────────────────────────────────────────────────┤
                                                                                         v
                     trade_costs ─> core trade_cost_bp(수수료+매도세(체결일)+hs+√충격) ─> bp/1e4·|dw|
폐지 청산 ─> linear_bp(SELL, 충격 없음) ─> bp/1e4·w_f[g]
                                                                                         v
                                                                    cost_vec → rec.cost1(1배)
```

## 4. 의존 관계

- import: `warnings`, `datetime.date`, `numpy`, `krx_quant_core.backtest.crosssectional._trailing_adv`(비공개), `krx_quant_core.costs.model`(상수 3개), `krx_quant_core.costs.tax.sell_tax_rate`, `swing_it.core_layers.core_layer`(`krx_quant_core.costs.impact` 지연 import, 49행).
- 쓰는 곳(grep, 8곳):
  - `src/swing_it/book/accounting.py:10` — `linear_bp`(141행), `trade_costs`(178행).
  - `src/swing_it/book/context.py:11` — `HALF_SPREAD_BP`, `trailing_vol`.
  - `examples/pipeline_rank_book.py:20` — `ADV_MIN_OBS`, `trailing_adv`.
  - `research/experiments/pead_optimizer_b.py:44` — 재수출.
  - `tests/test_book_units.py:19,357`, `tests/test_pipeline_checks.py:261`.
  - 간접: `pead_optimizer_b` 를 `B` 로 부르는 `research/experiments/ml_forecast_book.py`, `tests/test_pead_optimizer_b.py` 등.

## 5. 함수별 심층 리뷰

### `linear_bp(side, market, day, hs_bp)` (25~36행)

- 하는 일: 충격 없는 선형 비용(bp). 폐지 청산 대금에만 쓴다(`accounting.py:141`). 폐지 종목은 ADV·변동성이 없어 충격을 낼 수 없다.
- 검증:
  - side 가 BUY·SELL 밖이면 거부한다(29~30). `np.where(side == "SELL", …)` 는 오타(`"sell"`)를 세금 없는 매수로 값을 매길 수 있어서다. 메시지가 그 이유를 적는다.
  - 길이 검사(31~32). `len(market)` 을 쓴다. `market` 이 문자열 스칼라면 문자 수가 길이가 되어 엉뚱한 일치/불일치가 난다. 지금 호출자는 배열만 넘긴다.
  - 반스프레드 0 이상 유한(33~34).
- 세율 계산(35): 종목마다 파이썬 루프로 `sell_tax_rate(day, m)` 을 부른다. 폐지 종목 수가 작아 비용은 무시할 만하다.
- 결과: `COMMISSION_BP + tax(SELL) + hs`. 매수에도 반스프레드가 붙는다(맞다).
- 경계값: 빈 배열이면 길이 검사를 통과하고 빈 배열을 낸다. `np.isin([], …).all()` 은 True 다.

### `trade_costs(dw, adv_won, vol, market, day, hs_bp, aum)` (39~53행)

- 하는 일: 종목별 1배 비용을 NAV 분수로 낸다.
- 핵심 로직:
  ```python
  tr = dw != 0
  side = np.where(dw[tr] > 0, "BUY", "SELL")
  bp = trade_cost_bp(side, np.abs(dw[tr]) * aum, adv_won[tr], vol[tr], market[tr], day, half_spread_bp=hs_bp[tr], y=1.0)
  out[tr] = bp / 1e4 * np.abs(dw[tr])
  ```
  core 함수에 거래가 있는 칸만 넘긴다. 그래서 core 의 단위 가드(ADV ≥ 1e6 원, vol ≤ 1)는 거래 칸에만 걸린다. `accounting.simulate` 는 비용을 켜면 `tradeable &= costable`(153~155행)로 가드를 통과할 칸만 거래시킨다. 나머지 칸에는 `np.where(costable, adv_won, 1e12)`·`np.where(costable, vol, 0)`(178행)으로 무해한 값을 채운다.
- 2배 선형성(docstring 42행): 수수료·매도세·반스프레드·y 가 모두 배수에 선형이라 2배 비용 = 1배 × 2 다. 그래서 1·2배가 같은 거래열을 쓴다. 다만 "y 를 두 배로 한 충격"과 "√ 안의 Q 를 두 배로 한 충격"은 다르다. 2배는 전자다.
- 전제: `dw`·`adv_won`·`vol`·`market`·`hs_bp` 길이가 같다. 검사하지 않는다(`linear_bp` 와 다르다). 길이가 다르면 boolean 인덱싱에서 `IndexError` 가 나므로 조용히 틀리지는 않는다.
- NaN: `dw` 에 NaN 이 있으면 `NaN != 0` 이 True 라 거래로 잡힌다. `NaN > 0` 이 False 라 side 는 SELL 이 되고, 결과 비용은 NaN 이다. 호출자 `simulate` 는 `dw` 를 유한하게 만든다. `rec.cost1` 이 NaN 이면 `check_invariants` 가 "비용 음수·NaN"으로 잡는다(`accounting.py:236`).
- 비용 레이어가 없을 때: `core_layer` 가 `CoreLayerMissing` 을 던진다. 0 비용으로 조용히 돌지 않는다(`tests/test_pipeline_checks.py:259` 가 확인). `dw` 가 모두 0 이면 import 하지 않는다(47행 `if tr.any()`).

### `trailing_adv(tv_m, like, *, window=20, min_obs=None)` (56~68행)

- 하는 일: t 를 뺀 직전 `window` 거래일의 평균 거래대금(백만원).
- core 정렬 확인: core `_trailing_adv` 는 `sliding_window_view(V[:, :nD-1], window)` 의 k 번째 창(열 k…k+window−1)을 `adv[:, window + k]` 에 넣는다. 따라서 `adv[:, t]` 는 열 `t−window … t−1` 의 평균이다. 첫 `window` 열은 NaN 이다. 66~67행의 관측 수 `n` 도 같은 `tv_m[:, :nD-1]` 창으로 세고 같은 슬라이스 `adv[:, window:nD]` 에 덮으므로 칸이 정확히 맞는다. `adv[:, window:nD]` 는 기본 슬라이싱 뷰라 불리언 대입이 원본에 반영된다.
- 왜 `min_obs` 인가(docstring 59행): core 는 관측 1개로도 평균을 낸다. 거래 재개 첫날 거래대금 하나가 20일 평균으로 읽혀 유동성 문턱을 넘을 수 있다. `None` 은 B 재현, 새 연구는 `ADV_MIN_OBS=10` 을 넘긴다.
- 경계값:
  - `nD <= window` 면 전부 NaN 이고 `min_obs` 블록도 건너뛴다(65행).
  - 거래정지일 거래대금이 NaN 이 아니라 0 으로 들어 있으면 관측으로 센다. 평균은 낮아져 문턱에서 빠지는 쪽이니 보수적이다.
  - `like` 가 정수 dtype 이면 core `np.full_like(like, np.nan)` 에서 NaN 을 넣을 수 없다. 지금 호출자는 종가(float)를 넘긴다.
- `RuntimeWarning` 억제(62~63): 관측 0 인 창의 "Mean of empty slice"만 막는다. `catch_warnings` 로 범위를 한정했다.

### `trailing_vol(ret, t, *, window=63, min_obs=20)` (71~78행)

- 하는 일: t 를 포함한 직전 `window` 일 일수익 표준편차(ddof=1).
- 시점: `ret[:, t]` 는 t 종가까지의 정보다. 결정은 t 종가 뒤, 체결은 t+lag 종가라 미래 정보가 아니다.
- 경계값:
  - `t < window−1` 이면 창이 짧아진다(`max(0, …)`). 관측 수 검사가 그대로 걸린다.
  - 유한 관측이 0~1 개인 행은 `np.nanstd(ddof=1)` 이 `warnings.warn` 으로 "Degrees of freedom <= 0"·빈 슬라이스 경고를 낸다. 75행의 `np.errstate(invalid="ignore")` 는 부동소수 오류 플래그만 막고 이 경고는 막지 않는다. 값은 77행에서 NaN 으로 덮이니 결과는 맞다. 다만 신규 상장·장기 정지 종목이 많은 패널에서는 경고가 쏟아진다(`trailing_adv` 는 `catch_warnings` 로 막는 것과 대조된다).
  - 이음매 셀은 `ret` 에서 NaN 이라(`seam.py:72`) 관측에서 빠진다.
- 반환 배열은 새 배열이다. `Ctx.vol` 이 캐시하면서 읽기 전용으로 만든다(`context.py:55`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/book/costs.py:21-22` | 선형 왕복은 2026년 기준 KOSPI 33bp·KOSDAQ 53bp(충격 제외)다. 레포 보고 기준 "왕복 41.5bp"(평탄값)와 시장별로 다르다. KOSPI 중심 북은 1배에서 기준보다 싸게, KOSDAQ 중심 북은 비싸게 매겨진다. 정가 원칙은 지킨다. 할인·면제 인자는 없다. | 결과 보고에 시장 구성별 실현 비용/회전(`cost1/turnover`)을 41.5bp 와 나란히 적는다. |
| 2 | Info | `src/swing_it/book/costs.py:3-4` | KOSPI 반스프레드 5bp 가 2017~22 틱 하한보다 낮다는 한계를 docstring 이 스스로 밝힌다. 1배는 그 구간에서 낙관적이다. | 판정은 2배로 한다는 레포 규율(CLAUDE.md)을 따른다. 현행대로 둔다. |
| 3 | Low | `src/swing_it/book/costs.py:75-76` | `np.errstate` 는 `nanstd` 의 "Degrees of freedom <= 0"·빈 슬라이스 `RuntimeWarning`(warnings 모듈 경고)을 막지 못한다. 관측 ≤1 인 행마다 경고가 난다. 값은 77행이 NaN 으로 덮어 맞다. | `trailing_adv` 처럼 `warnings.catch_warnings()` + `simplefilter("ignore", RuntimeWarning)` 로 감싼다. |
| 4 | Low | `src/swing_it/book/costs.py:13` | core 의 비공개 함수 `_trailing_adv` 를 import 한다. core 가 이름이나 동작을 바꾸면 경고 없이 깨지거나 값이 바뀐다. `parity.py:10` 도 같다. | core 에 공개 이름을 요청하거나, 핀 올릴 때 `full_parity` 의 ADV 바이트 비교를 필수 검사로 둔다. |
| 5 | Info | `src/swing_it/book/costs.py:31` | 길이 검사에 `len(market)` 을 쓴다. 문자열 스칼라가 들어오면 문자 수가 길이가 된다. | `np.asarray(market).size` 로 센다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:259` `test_linear_cost_taxes_only_the_sell_side` — 매수 = 수수료 + hs, 매도 > 매수.
- `tests/test_book_units.py:633` `test_linear_bp_by_hand`, `:649` `test_linear_bp_refuses_inputs_it_would_price_as_a_buy` — 손계산과 검증 분기.
- `tests/test_book_units.py:265` `test_trailing_vol_needs_enough_observations`.
- `tests/test_book_units.py:674` `test_trailing_adv_min_obs_masks_a_window_with_one_trade` — 관측 1개 창이 core 에서는 평균이 되고 `min_obs` 로는 NaN 이 되는지.
- `tests/test_book_units.py:355` `test_costs_cannot_be_silently_absent`, `tests/test_pipeline_checks.py:259` `test_trade_costs_on_a_missing_layer_is_a_clear_error_not_a_zero`.
- `tests/test_pead_optimizer_b.py:147` `test_trade_costs_match_manual_formula`, `:167` `test_engine_costs_first_build_and_2x`, `tests/test_pead_optimizer_accounting_hand.py:24` `test_costs_match_the_hand_calculation`.
- 덮지 않는 것: 세율 경계일(예 2026-01-01 전후) 비용 변화, `trade_costs` 의 NaN `dw`, `trailing_vol` 경고 소음, KONEX 시장.
