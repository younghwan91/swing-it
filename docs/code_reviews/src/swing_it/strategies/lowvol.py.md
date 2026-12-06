# `src/swing_it/strategies/lowvol.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 218줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> 시뮬레이션 루프 인용 `krx_quant_core/…:N` 은 설치본 0.7.0(`/home/young/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/`) 기준이다.

## 1. 역할

저변동성 이상현상 어댑터다. 두 번째 횡단면 팩터 **후보**다. docstring(1–24행)에 따르면:

- 직전 수익 변동성으로 종목을 순위화해, 가장 조용한 종목을 사고 가장 요란한 "복권" 종목을 파는 순위 가중 달러중립 북을 월마다 리밸런스한다(3–5행).
- 신호는 `features.volatility.lowvol_signal_panel`(`−vol`)이고 회계는 PEAD 와 같은 엔진의 `rank_tilt_backtest` 다(5–8행).
- 출처는 scalp-it(`scalp_it.lowvol` + factor-batch note #31). scalp-it 에서는 50억 유니버스 순 +2.34%/월(t=3.66), 500억 순 +3.07%(t=2.77)였다(10–14행).
- **지위:** 이 저장소의 사전등록 배터리(`research/experiments/*_gate.py` + `prop_gate`)로는 재심사되지 않았다. "게이트를 통과한 알파는 PEAD 하나"라는 주장은 그대로다(16–21행).

배포 사양 상수(35–43행): `DEPLOY_ADV_FLOOR=5000`(백만원 = 50억), `HOLD_DAYS=21`, `N_DECILES=10`, `MIN_NAMES=30`, `COST_ONE_WAY=0.0034`(왕복 68bp), `BORROW_ANNUAL=0.03`. `docs/lowvol-strategy.md:23` 은 유니버스를 "직전 20거래일 평균 거래대금 ≥ 50억, 스팩·리츠 제외, 폐지 포함"으로 정의한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `DEPLOY_ADV_FLOOR` | 상수 `float` | `5000.0` | — | 36 |
| `HOLD_DAYS` | 상수 `int` | `21` | — | 37 |
| `N_DECILES` | 상수 `int` | `10` | — | 38 |
| `MIN_NAMES` | 상수 `int` | `30` | — | 39 |
| `COST_ONE_WAY` | 상수 `float` | `0.0034` | — | 40 |
| `BORROW_ANNUAL` | 상수 `float` | `0.03` | — | 43 |
| `lowvol_backtest` | 함수 | `(prices: DataFrame, *, vol_window: int=60, horizon: int=21, adv_floor: float=5000.0, adv_window: int=20, cost_one_way: float=0.0034, min_names: int=30, start_index: int=85, long_only: bool=False, borrow_cost_annual: float=0.03, top_n: int=0, signal_panel: DataFrame\|None=None)` → `(periods: DataFrame, summary: dict)` | 열 누락 시 `KeyError` | 54 |
| `lowvol_rank_ic` | 함수 | `(prices, *, vol_window=60, horizon=21, adv_floor=5000.0, adv_window=20, start_index=85, n_regimes=4)` → `dict{ic_mean, ic_nw_t, n_days, frac_positive, regimes}` | 동일 | 109 |
| `select_lowvol_portfolio` | 함수 | `(prices: DataFrame, meta: DataFrame\|None=None, *, asof: str\|None=None, vol_window: int=60, adv_floor: float=5000.0, adv_window: int=20, n_deciles: int=10, min_names: int=10)` → `DataFrame[side, code, name, market, vol_ann, close, weight]` | `asof` 가 날짜 축에 없으면 `ValueError` | 134 |

비공개 헬퍼:
- `_eligible_meta_exclusions(meta)`(46–51행): `meta.name` 에 "스팩·기업인수목적·리츠"가 들어간 코드 집합.
- `_empty_book()`(217–218행): 열만 있는 빈 북.

## 3. 데이터 흐름

### 입력

- `prices`: 긴 `code`/`date`/`close`/`trade_value`(백만원). 종가 부호는 abs 처리된다.
- `signal_panel`(선택): 긴 `code`/`date`/`signal`.
- `meta`(선택): `code`/`name`/`market`/`sector`.

### 처리

1. `price_arrays(prices)`(95, 124, 167행): code×date 패널 `C`, `V` 와 축 `codes`, `dates`(원래 라벨 타입 그대로).
2. 신호(97–102, 126–128행): `realized_vol_panel(prices, window)` 가 종목별 행 순서로 `pct_change` 뒤 `rolling(window, min_periods=window).std(ddof=1)` 를 붙이고(`src/swing_it/features/volatility.py:50-58`), 그 창은 t 를 포함하는 마지막 날에 달린다. `signal = −vol`. `lookup_panel` 로 `(codes, dates)` 에 재인덱스한다. **`realized_vol_panel` 은 `code`·`date` 를 문자열로 바꾼다**(`volatility.py:51-52`). `prices` 의 날짜·코드가 문자열이 아니면 재인덱스가 하나도 맞지 않아 신호가 전부 NaN 이 된다.
3. 시뮬레이션: `rank_tilt_backtest`(103–106행) 또는 `rank_ic`(129–131행). 진입 `t+1` 종가, 청산 `t+1+horizon`, ADV 는 당일 제외 `nanmean`(`krx_quant_core/backtest/crosssectional.py:24-28`, `:90`). 적격에 청산일 종가 존재 조건이 있다(`:91`).
4. `select_lowvol_portfolio`(134–214행): `asof` 의 t 에서 `C[:, t−vol_window … t]` 로 일간 수익과 `nanstd(ddof=1)`, ADV `nanmean(V[:, t−adv_window:t])`, 스팩·리츠 제외, 유효성 필터, `−vol` 순위 10분위, 양 끝 분위를 등가중.

### 출력

- `lowvol_backtest`: `pead_backtest` 와 같은 `(periods, summary)` 스키마.
- `lowvol_rank_ic`: IC 요약 dict.
- `select_lowvol_portfolio`: 북 프레임. `weight` 는 다리 안에서 `1/n`(반올림 4자리), `vol_ann = vol × √252`. 유니버스가 얇으면 빈 프레임.
- 부수효과 없음.

### 흐름도

```
prices ──price_arrays──▶ C,V,codes,dates
prices ──realized_vol_panel(60, 행 기준, 문자열 키)──▶ vol ──(−vol)──lookup_panel──▶ sig (code×date)
   (또는 signal_panel ──lookup_panel──▶ sig)
sig ──rank_tilt_backtest: sig[t] → C[t+1] 진입 → C[t+1+21] 청산, cost=Δw×34bp, 대차 3%/년──▶ (periods, summary)
sig ──rank_ic(h=21)──▶ IC·NW-t
prices,meta ──select_lowvol_portfolio(asof): 날짜 열 기준 nanstd·nanmean ADV·스팩/리츠 제외·10분위──▶ 롱 Q10 / 숏 Q1
```

## 4. 의존 관계

- import: `numpy`, `pandas`; 내부 `..engine.panels`(`lookup_panel`, `price_arrays`), `..engine.sim_crosssectional`(`rank_ic`, `rank_tilt_backtest`), `..features.volatility`(`VOL_WINDOW`, `realized_vol_panel`).
- 사용처(grep):
  - `research/experiments/regime_switch.py:32`, `:149` — `lowvol_backtest(prices, horizon=21, adv_floor=5000, cost_one_way=0.0034, long_only=True, start_index=130)`
  - `tests/test_lowvol.py:8-12`, `:39`, `:49`, `:52`, `:60`, `:72`, `:90`
  - `src/swing_it/features/volatility.py:5`, `:72` — docstring 참조

## 5. 함수별 심층 리뷰

### `_eligible_meta_exclusions` (46–51행)

`meta` 가 None·빈 프레임이거나 `name` 열이 없으면 빈 집합이다. 정규식 `스팩|기업인수목적|리츠` 로 이름을 거른다. 이름에 "리츠"가 들어간 비리츠 종목이 있으면 함께 빠진다(드묾). 이 함수는 `select_lowvol_portfolio` 에서만 쓰인다. 발견 #1.

### `lowvol_backtest` (54–106행)

- `start_index` 기본값 `VOL_WINDOW + 25 = 85` 는 정의 시점에 고정된다(63행). `vol_window` 를 늘리면 초기 리밸런스는 신호가 NaN 이라 `min_names` 미달로 건너뛰어진다. 결과가 틀리지는 않는다.
- `signal_panel` 을 주면 `vol_window` 는 무시된다.
- **스팩·리츠 제외가 없다.** 문서(`docs/lowvol-strategy.md:23`)와 배포 선택 함수는 제외하는데 백테스트 유니버스는 포함한다. 스팩은 변동성이 거의 0 이라 롱(저변동) 다리 상단에 들어가기 쉽다. ADV ≥ 50억 문턱이 대부분의 스팩을 걸러내겠지만 리츠는 남을 수 있다. 백테스트와 배포 사양이 다르다. 발견 #1.
- 청산일 종가 존재 조건(`krx_quant_core/backtest/crosssectional.py:91`)을 그대로 물려받는다. 보유 중 폐지되는 고변동 종목(숏 다리 후보)이 결성 시점에 빠지므로 숏 다리 수익을 낮추는 쪽, 롱 다리에서는 낙관 쪽으로 작용한다. 근원 분석은 `engine/sim_crosssectional.py.md` #1.
- 변동성 신호는 t 일 종가까지 포함하고 진입은 t+1 종가다. 신호와 진입 사이 룩어헤드는 없다.

### `lowvol_rank_ic` (109–131행)

`pead_rank_ic` 와 같은 구조다. 적격 20 미만인 날을 건너뛰는 하드코딩(`crosssectional.py:276`)과 청산일 생존 조건(`:274-275`)을 물려받는다. `signal_panel` 인자가 없어 혼합 신호의 IC 는 이 함수로 낼 수 없다.

### `select_lowvol_portfolio` (134–214행)

- `t = dates.index(asof)`(171행): 비거래일·타입 불일치면 `ValueError`.
- 변동성(173–175행): `rets = C[:, lo+1:t+1] / C[:, lo:t] − 1` 은 **날짜 열** 기준 창이다. 그 종목이 거래하지 않은 날은 NaN 이고 `nanstd` 가 건너뛴다. 최소 관측 수 조건이 없어서, 60일 중 유효 수익이 2개뿐인 종목(신규 상장, 장기 정지 뒤 재개)도 변동성을 얻는다. 백테스트 신호(`realized_vol_panel`)는 종목 **행** 기준 60개 관측을 요구한다(`volatility.py:57`). 두 경로의 신호 정의가 다르다. 짧은 표본의 변동성은 작게 나오기 쉬워 롱 다리로 갈 수 있다. 발견 #2.
- `rets.shape[1] > 1` 이 아니면 전부 NaN(175행). `t = 0` 이면 빈 창이다.
- ADV(176행)는 `nanmean(V[:, t−adv_window:t])` 로 당일 제외, 엔진과 같다. 창 전체가 NaN 이면 RuntimeWarning 과 함께 NaN 이 되고 탈락한다.
- 필터(181–187행): 제외 목록, `vol>0`, ADV 문턱, 당일 종가 유효. 거래정지일(`C[i, t]` NaN)인 종목은 빠진다.
- `len(rows) < max(min_names, n_deciles)` 면 빈 북(188–189행). **`min_names` 기본값이 `N_DECILES=10`**(143행)이라 10종목만 있어도 북을 만들고, 그러면 다리마다 1종목이다. 백테스트의 `MIN_NAMES=30` 과 다르다. 발견 #3.
- 분위(192–193행): `(−vol).rank(method="first")` 를 `qcut` 으로 10등분. 최상위 분위 = 저변동 = 롱. 동률은 행 순서(코드 순)로 갈린다.
- 롱 다리는 변동성 오름차순, 숏 다리는 내림차순으로 정렬한다(203–204행).
- 출력 `close` 는 abs 종가 반올림 1자리(212행).

### `_empty_book` (217–218행)

열 이름만 있는 빈 프레임. dtype 은 object 다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/strategies/lowvol.py:95-106`, `:177` | 스팩·리츠 제외가 배포 선택(`select_lowvol_portfolio`)에만 있고 백테스트(`lowvol_backtest`)·IC 에는 없다. `docs/lowvol-strategy.md:23` 의 유니버스 정의와 백테스트가 다르다. 저변동 종목인 리츠·스팩이 롱 다리에 섞일 수 있다. | `meta` 를 받아 같은 제외를 신호 패널에 적용하거나(제외 종목의 신호를 NaN 으로), 문서를 백테스트 정의에 맞춘다. |
| 2 | Low | `src/swing_it/strategies/lowvol.py:173-175` | 배포 선택의 변동성은 날짜 열 기준 `nanstd` 에 최소 관측 조건이 없다. 백테스트 신호는 종목 행 기준 60개 관측을 요구한다(`src/swing_it/features/volatility.py:57`). 관측이 적은 종목이 배포 북에만 들어갈 수 있다. | `np.isfinite(rets).sum(axis=1) >= vol_window` 같은 최소 관측 조건을 둔다. |
| 3 | Low | `src/swing_it/strategies/lowvol.py:143`, `:188` | `select_lowvol_portfolio` 의 `min_names` 기본값이 10(`N_DECILES`)이라 다리당 1종목 북을 허용한다. 백테스트 하한 `MIN_NAMES=30`(39행)과 다르다. | 기본값을 `MIN_NAMES` 로 맞춘다. |
| 4 | Low | `src/swing_it/strategies/lowvol.py:97-100`, `src/swing_it/features/volatility.py:51-52` | `realized_vol_panel` 은 키를 문자열로 바꾸고 `price_arrays` 는 원래 라벨을 쓴다. `prices` 의 `date`/`code` 가 문자열이 아니면 신호가 전부 NaN 이 되어 빈 결과가 예외 없이 돌아온다. 현 호출자는 `astype(str)` 을 해서 안전하다(`research/experiments/regime_switch.py:55`). | 진입부에서 `prices` 키를 문자열로 정규화하거나, 신호가 전부 NaN 이면 오류를 낸다. |
| 5 | Info | `krx_quant_core/backtest/crosssectional.py:91` (상속) | 청산일 종가 존재 조건이 결성 시점 적격에 들어간다(미래 정보). 근원과 심각도는 `engine/sim_crosssectional.py.md` #1 에서 다룬다. | 그 문서의 제안을 따른다. |

## 7. 테스트 커버리지

`tests/test_lowvol.py`(92줄, 5개):
- `test_lowvol_long_short_is_net_positive`(37): 합성 데이터(저변동 = 상승 표류)에서 롱숏 순수익 양수.
- `test_cost_and_borrow_reduce_net`(47): 비용·대차가 순수익을 줄임.
- `test_rank_ic_confirms_lowvol_predicts_forward_return`(58): IC 양수.
- `test_select_portfolio_returns_long_low_vol_short_high_vol`(67): 롱 다리 변동성 < 숏 다리.
- `test_select_portfolio_excludes_spac_reit_by_name`(84): 이름 기반 제외.

덮지 않는 경로: 백테스트에서의 스팩·리츠 처리(#1), 관측이 적은 종목의 배포 선택(#2), 얇은 유니버스 하한(#3), 키 타입 불일치(#4), `signal_panel` 경로, `long_only`·`top_n` 경로, `adv_floor>0` 경로(테스트는 모두 `adv_floor=0`).
