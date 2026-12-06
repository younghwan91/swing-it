# `src/swing_it/strategies/hedge.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 183줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

인버스 ETF 시장 헤지다. 개인 숏 다리를 대신하는 "배포 가능한" 형태를 만든다. docstring(1–27행)의 논지는 다음과 같다.

- 검증된 PEAD(및 저변동) 엣지는 달러중립 롱숏이고, 견고성 시험에서 PEAD 엣지 대부분이 **숏 다리**에 있었다. 유동성 하한을 올리면 롱온리 초과는 사라진다(50억에서 t≈0.48, 4–7행).
- 한국 개인 계좌는 개별 종목 공매도가 어렵고 인버스 지수 ETF(KODEX 인버스 −1×, 252670 −2×)만 살 수 있다(7–8행). 그래서 개별주 롱북 + 인버스 ETF 로 **시장 베타**만 중립화한다(8–10행).
- 인버스 ETF 는 시장 성분만 지우므로 종목 고유의 숏 알파는 포기한다. 헤지형은 정직한 배포 사양이고 개별 숏 롱숏은 이론적 상한이다(12–16행).
- `daily_bars_adjusted` 에 ETF 봉이 없어 인버스 다리를 시장 대용치로 **합성**한다: `r_inv = −leverage × r_market − fee`. 실제 ETF 는 선물 롤·추적 오차가 더해지므로 합성 헤지는 헤지 북의 "약한 상한"이라고 적는다(18–22행).

`INVERSE_ANNUAL_FEE = 0.0064`(36행)는 KODEX 인버스 총보수 약 0.64%/년이다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `INVERSE_ANNUAL_FEE` | 상수 `float` | `0.0064` | — | 36 |
| `universe_market_return` | 함수 | `(prices: DataFrame, *, adv_floor: float=0.0, adv_window: int=20, close_col: str="close")` → `Series`(날짜 문자열 인덱스, 등가중 일간 수익) | 열 누락 시 `KeyError` | 39 |
| `synth_inverse_return` | 함수 | `(market_ret: Series, *, leverage: float=1.0, fee_per_period: float=0.0)` → `Series` | 없음 | 82 |
| `rolling_beta` | 함수 | `(long_ret: Series, market_ret: Series, *, window: int\|None=None, min_obs: int=24)` → `Series`(1기 지연 베타, 워밍업 NaN) | 없음 | 102 |
| `inverse_hedged_return` | 함수 | `(long_ret: Series, market_ret: Series, *, leverage: float=1.0, beta: float\|Series\|None=None, beta_window: int\|None=None, fee_per_period: float=0.0, min_obs: int=24)` → `(hedged_ret: Series, beta_used: Series)` | 없음 | 136 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

### 입력

- `prices`(`universe_market_return`): 긴 `code`/`date`/`close`(+ `adv_floor>0` 이면 `trade_value`, 백만원). 종가는 부호가 있을 수 있어 abs 한다(64행).
- `long_ret`, `market_ret`: 같은 인덱스(일 또는 월)의 수익 Series. 실호출(`research/experiments/regime_switch.py:79-86`)은 **월** 수익을 넘긴다.

### 처리

1. `universe_market_return`(39–79행)
   - `code`·`date` 를 문자열로, 종가를 abs, `(code, date)` 정렬(61–65행).
   - 종목별 `pct_change()`(66행). pandas 3.0.5(설치본) 기본 `fill_method=None` 이라 NaN 종가를 앞 값으로 채우지 않는다. 행이 없는 날(거래정지로 행 자체가 빠진 경우)은 다음 행의 수익이 여러 날 치를 한 번에 담는다.
   - `adv_floor>0` 이고 `trade_value` 열이 있으면 종목별 `rolling(adv_window, min_periods=adv_window).mean()`(74–75행)을 붙이고 `adv ≥ adv_floor` 행만 남긴다(76–77행). **창이 당일을 포함한다.** 엔진의 `_trailing_adv` 는 당일을 뺀다(`krx_quant_core/backtest/crosssectional.py:27`). 발견 #1.
   - 날짜별 `ret` 평균(79행).
2. `synth_inverse_return`(82–99행): `−leverage × r − fee_per_period`. 일간 재조정을 하는 실제 인버스 ETF 의 경로 의존(복리) 효과는 들어가지 않는다. 발견 #3.
3. `rolling_beta`(102–133행): `a.expanding|rolling(min_periods).cov(b) / b.…var()` 를 구하고 `shift(1)`(133행). t 의 베타는 t−1 까지의 데이터로 추정한 값이다.
4. `inverse_hedged_return`(136–183행): 베타(추정·고정·Series)를 정하고 `hedged = a + (β/L) × inv`(178–180행). 베타가 NaN 인 기간은 **헤지하지 않은 원 수익**으로 채운다(182행).

### 출력

- `universe_market_return`: 날짜(문자열) 인덱스, 정렬된 등가중 일간 수익.
- `inverse_hedged_return`: `long_ret` 인덱스의 `(hedged, beta_used)`. 워밍업 구간의 `beta_used` 는 NaN.
- 부수효과 없음.

### 흐름도

```
prices(code,date,close,trade_value) ─abs·정렬─▶ 종목별 pct_change
      └─(adv_floor>0) rolling(20) 평균(당일 포함) ≥ floor 필터─▶ 날짜별 평균 = 시장 대용 r_m
long_ret ─┐
r_m ──────┼─ rolling_beta: cov/var(≤t) → shift(1) → β_t
          ├─ synth_inverse_return: inv = −L·r_m − fee
          └─ hedged = long + (β/L)·inv   (β NaN → long 그대로)
```

## 4. 의존 관계

- import: `numpy`, `pandas`. 내부 의존 없음.
- 사용처(grep):
  - `research/experiments/regime_switch.py:30-31`(import), `:83-85`(`inverse_hedged_return(book_abs, mkt, leverage=1.0, beta=None, fee_per_period=INVERSE_ANNUAL_FEE/12, min_obs=12)`), `:141`(`universe_market_return(prices, adv_floor=LIQ_FLOOR)`)
  - `tests/test_hedge.py:8-12` 와 각 테스트(28, 36, 38, 46, 56, 69행)
  - 다른 `src/` 모듈은 쓰지 않는다. `lowvol.py:85` 가 docstring 에서 참조한다.

## 5. 함수별 심층 리뷰

### `universe_market_return` (39–79행)

- **ADV 창이 당일을 포함한다**(74–75행). t 일 수익의 평균에 들어갈지가 t 일 거래대금에 달려 있다. 거래대금은 그날 가격 변동 크기와 함께 움직이므로, 문턱 근처 종목은 크게 움직인 날에만 유니버스에 들어온다. docstring 은 "trailing-ADV floor"라 적는데(49–50행), 저장소 엔진의 trailing 정의(당일 제외)와 다르다. 결과는 헤지 대상 "시장"과 국면 판단 수준열(`regime.py`)에 함께 쓰인다.
- 롤링이 **행 개수** 기준이다. 거래정지로 행이 빠지면 20행 창이 20 거래일보다 긴 기간을 덮는다. 같은 관례가 `krx_quant_core/backtest/panels.py:51-52` 의 `adv_panel` 에도 있다.
- 첫 `adv_window−1` 행은 `adv` 가 NaN 이라 `>=` 비교에서 탈락한다(77행). `adv_floor=0` 이면 필터 자체를 건너뛰므로 상장 첫날 다음 날부터 모든 종목이 들어간다.
- 등가중이다. 실제 헤지 수단(KOSPI200 인버스)은 시총가중 대형주 지수다. 등가중 대용치와 KOSPI200 사이의 괴리(특히 2025–26 대형주 장세)는 합성 헤지의 오차에 들어가지 않는다. docstring 은 롤·추적 비용만 언급한다(20–22행).
- 상장폐지 직전 정리매매 기간의 폭락도 그대로 평균에 들어간다(ADV 문턱을 넘으면).

### `synth_inverse_return` (82–99행)

산술은 docstring 그대로다. 실호출은 월 수익에 −1× 를 곱한다. 실제 −1× ETF 는 매일 재조정하므로 월 수익은 `−r_m` 이 아니고 일간 `(1 − r_d)` 의 곱이다. 변동성이 크면 이 차이(변동성 감쇠)가 커지고, 합성 헤지가 헤지 비용을 과소평가할 수 있다. 크기는 측정하지 않았다(확인 필요). 일간 시장 수익으로 합성한 뒤 월로 복리 누적하면 해결된다.

### `rolling_beta` (102–133행)

- `cov` 와 `var` 모두 t 를 포함해 추정하고, `shift(1)` 로 t 에는 t−1 까지의 추정치를 쓴다. 룩어헤드가 없다. docstring 의 "estimated from data strictly before t … then shifted one period"는 이중 지연처럼 읽히지만 실제 지연은 한 번이다. 동작은 맞다.
- `a.cov(b)` 는 둘 다 유효한 쌍만 쓰고 `b.var()` 는 b 가 유효한 모든 관측을 쓴다(127–131행). `long_ret` 에 NaN 이 있고 그 자리 `market_ret` 이 유효하면 분자·분모 표본이 달라 베타가 치우친다.
- `var == 0` 은 NaN 으로 바꾼다(132행).
- `min_obs` 미만이면 NaN.

### `inverse_hedged_return` (136–183행)

- 헤지 수량 `units = β/L`(179행)이라 −2× 는 명목을 절반만 쓴다. 보수 `fee_per_period` 는 `inv` 안에 있어 `units` 에 비례한다. 레버리지가 높으면 보수 부담이 줄어든다는 docstring(157–158행)과 맞다.
- **워밍업 대체.** 베타가 NaN 인 기간은 헤지 없이 원 롱 수익을 넣는다(182행). docstring 은 "never silently dropped"를 이유로 든다(165–167행). 결과 Series 를 "헤지된 수익"으로 평가하면 처음 `min_obs` 기간은 시장 노출을 고스란히 가진 수익이 섞인다. 실호출(`regime_switch.py:85`, `min_obs=12`)은 결과를 `dropna()` 만 하므로(86행) 첫 12개월의 비헤지 수익이 헤지 북의 Sharpe·MDD 에 들어간다. 발견 #2.
- 헤지 리밸런싱 비용(인버스 ETF 매매 비용, 베타 변화에 따른 조정)은 물리지 않는다.
- `beta` 가 Series 면 `long_ret` 인덱스로 재인덱스한다(174행). 호출자가 미래 데이터로 만든 베타 Series 를 넘겨도 막지 않는다(호출자 책임).
- 베타가 음수면 `units` 가 음수가 되어 인버스를 "공매도"하는 셈이 된다. 개인 계좌에서는 불가능한 포지션이다.

### 호출자 관점의 정렬 문제(참고)

`research/experiments/regime_switch.py:79-86` 의 `hedged_monthly` 는 `longonly_excess + mkt` 로 절대 수익을 복원한다(82행). `longonly_excess` 는 `to_monthly`(66–69행)가 리밸런스 **신호일**의 달로 묶은 값이고, 그 수익 구간은 `t+1 … t+1+21` 이라 다음 달로 넘어간다. `mkt` 는 달력 월 복리다. 같은 라벨의 달이 서로 다른 기간을 덮으므로 복원된 절대 수익과 추정 베타 모두 어긋난다. 이 모듈의 결함은 아니고 호출자 설계 문제다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/strategies/hedge.py:74-77` | 시장 대용치의 ADV 필터가 당일 거래대금을 포함한다. t 일 수익 평균의 구성원이 t 일 거래대금(그날 변동과 상관)에 따라 정해진다. docstring 은 "trailing"이라 적지만 엔진의 trailing(당일 제외, `krx_quant_core/backtest/crosssectional.py:27`)과 정의가 다르다. 이 대용치가 헤지 대상과 국면 상태(`regime.py`) 모두에 쓰인다. | `rolling(...).mean().shift(1)` 로 당일을 빼고, 엔진과 같은 정의임을 테스트로 고정한다. |
| 2 | Medium | `src/swing_it/strategies/hedge.py:181-182` | 베타 워밍업 기간에 헤지 없는 원 수익을 "헤지된 수익" Series 에 넣는다. 실호출(`research/experiments/regime_switch.py:85-86`, `min_obs=12`)은 이를 걸러내지 않아 첫 12개월 비헤지 수익이 헤지 북 지표에 섞인다. | 워밍업 구간을 NaN 으로 두거나 `beta_used.notna()` 마스크를 반환값과 함께 쓰도록 호출자를 고친다. 최소한 docstring 에 "평가 시 워밍업 제외"를 적는다. |
| 3 | Medium | `src/swing_it/strategies/hedge.py:82-99`, `research/experiments/regime_switch.py:83-85` | 합성 인버스가 기간 수익에 −L 을 곱할 뿐이라, 실호출처럼 월 빈도에 쓰면 일간 재조정 ETF 의 변동성 감쇠가 빠진다. 시장 대용치도 등가중이라 실제 헤지 수단(KOSPI200)과 다르다. docstring 의 "약한 상한" 주장은 롤·추적 비용만 근거로 든다. 크기는 측정하지 않았다(확인 필요). | 일간 시장 수익으로 `−L·r_d` 를 만든 뒤 월로 복리 누적한다. 대용치를 공식 지수(`sector_index`, 2024-01-26~)와 대조한다. |
| 4 | Low | `src/swing_it/strategies/hedge.py:127-131` | `cov` 는 쌍별 유효 관측, `var` 는 시장 유효 관측 전체를 써서 `long_ret` 에 NaN 이 있으면 분자·분모 표본이 다르다. | 먼저 `a`, `b` 를 공통 유효 인덱스로 자른다. |
| 5 | Info | `src/swing_it/strategies/hedge.py:178-183` | 인버스 다리의 매매 비용(베타 변화에 따른 조정, 최초 진입)을 물리지 않는다. | 필요하면 `abs(Δunits) × cost` 를 뺀다. |

## 7. 테스트 커버리지

`tests/test_hedge.py`(72줄, 5개):
- `test_universe_market_return_is_cross_sectional_mean`(26): `adv_floor=0` 에서 Series·정렬·결측 없음만 본다. ADV 필터 경로와 당일 포함 여부는 시험하지 않는다.
- `test_synth_inverse_is_negative_leverage_minus_fee`(34): 산술.
- `test_rolling_beta_is_lagged_no_lookahead`(42): 처음 24개 NaN(시프트가 없으면 23번째가 값이 되어 실패하므로 지연을 실제로 검사한다), 끝값이 참 베타 1.5 근처.
- `test_beta_one_hedge_removes_market_and_cuts_variance`(52): β=1 헤지가 `long − m` 이 됨.
- `test_estimated_beta_hedge_falls_back_unhedged_during_warmup`(65): 워밍업 대체 동작을 **의도된 동작으로** 고정한다(#2 의 반대 방향).

덮지 않는 경로: `adv_floor>0` 필터(#1), 레버리지 2 의 수량 축소, 베타 Series 입력, `long_ret` 에 NaN 이 섞인 경우(#4), 월 빈도 합성의 복리 오차(#3).
