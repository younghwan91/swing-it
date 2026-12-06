# `src/swing_it/engine/sim_crosssectional.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 24줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> 이 파일은 재수출이다. 실제 루프는 `krx-quant-core==0.7.0`(`pyproject.toml:21`)의
> `/home/young/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/backtest/crosssectional.py`(299줄)에 있고,
> 아래 `krx_quant_core/backtest/crosssectional.py:N` 은 그 설치본의 줄 번호다. 게이트를 통과한 PEAD 의 회계가 전부 여기를 지나므로
> 재수출 대상까지 심층 리뷰한다.

## 1. 역할

docstring(1–14행): 횡단면 순위 틸트 시뮬레이션(t+1 진입, ADV 하한, 회전율 비용, 대차 비용, 롱온리 초과수익, `delisting_exit` 를 가진 스태거드 트랜치)이 krx-quant-core 로 옮겨갔고 이전 사본과 수치가 같다. 전략 래퍼(`strategies.pead`)는 `engine.panels` 로 DataFrame→배열 변환만 한다.

- `delisting_exit` 기본값은 `False` 다. 발표 수치와 `tests/test_parity_*.py` 가 그 경로에 고정돼 있다(GUARDRAILS §8, 8–9행).
- `cost_one_way` 기본값 0.0023 은 발표 수치에 묶여 바꾸지 않는다. 일자별 매도세 일정은 `krx_quant_core.costs.round_trip_cost` 를 보라고 적는다(11–13행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정본 줄 |
|---|---|---|---|---|
| `rank_tilt_backtest` | 함수 | `(close: ndarray, trade_value: ndarray, signal: ndarray, dates: list, *, horizon: int=40, adv_floor: float=5000.0, adv_window: int=20, cost_one_way: float=0.0023, min_names: int=30, start_index: int=130, fresh_days: int=0, long_only: bool=False, borrow_cost_annual: float=0.0, top_n: int=0, age: ndarray\|None=None)` → `(periods: DataFrame[date, gross, turnover, net], summary: dict)` | 모양 불일치 시 numpy `IndexError` | `:31` |
| `staggered_tranche_backtest` | 함수 | `(close, trade_value, signal, dates, *, horizon: int=60, step: int=20, top_n: int=40, adv_floor: float=20000.0, adv_window: int=20, start_index: int=130, min_names: int=20, cap_array: ndarray\|None=None, cap_rank: tuple[int,int]\|None=None, delisting_exit: bool=False)` → `(periods: DataFrame[date, gross, turnover, net, book, bench, n_universe], summary)` | 동일 | `:126` |
| `rank_ic` | 함수 | `(close, trade_value, signal, dates, *, horizon=40, adv_floor=5000.0, adv_window=20, start_index=130, fresh_days=0, n_regimes=4, age=None)` → `dict{ic_mean, ic_nw_t, n_days, frac_positive, regimes}` | 동일 | `:235` |

이 파일의 import 는 18–22행, `__all__` 은 24행이다.

정본의 비공개 헬퍼: `_trailing_adv(V, nD, adv_window, like)`(`:24-28`) — 열 j 에 `nanmean(V[:, j−adv_window : j])`(당일 j 제외). `j < adv_window` 는 NaN. `src/swing_it/book/parity.py:10` 이 이 비공개 함수를 직접 import 한다.

## 3. 데이터 흐름

### 입력

- `close`, `trade_value`, `signal`, (`age`, `cap_array`): 모두 `codes × dates` float 패널, 같은 모양. 종가는 상류(`panel_pivot`)에서 abs 됐다고 전제한다. 거래대금 단위는 `adv_floor` 와 같아야 한다(백만원).
- `signal[:, t]` 의 의미는 상류가 정한다. PEAD 경로에서는 `avail_date ≤ t` 인 최신 YoY 다(`src/swing_it/features/fundamentals.py:50-53`, 등호 포함).
- `dates`: 열 라벨 리스트. 결과 `periods.date` 에 그대로 실린다. `rank_ic` 는 라벨 앞 7자를 국면 start/end 로 쓰므로 `YYYY-MM…` 문자열을 전제한다(`:293`).

### 처리

**`rank_tilt_backtest`** (`:70-123`)
1. `adv = _trailing_adv(...)`(`:77`).
2. `t = start_index` 부터 `t < nD − horizon − 1` 동안(`:84-85`):
   - `sig = signal[:, t]`, `fresh_days>0` 이면 `age[:, t] ≤ fresh_days` 만(`:86-88`).
   - `ret = C[:, t+1+h]/C[:, t+1] − 1`(`:90`) — t+1 종가 진입, t+1+h 종가 청산.
   - `ok = isfinite(sig) & isfinite(ret) & adv[:, t] ≥ adv_floor`(`:89-93`).
   - `ok.sum() < min_names` 면 건너뜀(`:94-96`).
   - 순위 백분위 `pct`(`:98`). 롱온리: `top_n` 등가중 또는 `clip(pct−0.5, 0)` 정규화, `gross = Σw·ret − mean(ret[idx])`(`:100-110`). 달러중립: `w = (pct−0.5)/Σ|pct−0.5|`, `gross = Σw·ret`, `short_gross = Σ|w<0|`(`:111-114`).
   - `turnover = Σ|w − prev_w|`, `borrow = borrow_annual·h/252·short_gross`, `net = gross − turnover·cost − borrow`(`:115-118`).
   - `t += horizon`(`:120`).
3. `summarize_periods(periods, horizon)`(`:123`).

**`staggered_tranche_backtest`** (`:165-232`)
1. `adv`, `n_tranches = max(1, horizon//step)`, `delisting_exit` 면 `C_ff = ffill(C, axis=1)`(`:169-174`).
2. `eligible(t)`: `isfinite(sig[:, t]) & adv[:, t] ≥ adv_floor`, 시총 띠가 있으면 유동·시총유효 종목을 시총 내림차순 정렬해 `[lo:hi]` 슬라이스(`:181-194`). 메모이즈.
3. `book(t)`: 적격 < `min_names` 면 None, 아니면 신호 상위 `top_n`(`:196-206`). 메모이즈.
4. `t ∈ range(start_index, nD − step − 1, step)`(`:209`):
   - `uni = eligible(t)`, 크기 < `min_names` 면 건너뜀(`:210-212`).
   - `ret = C[:, t+step]/C[:, t] − 1`(`:213`) — **t 종가 진입.**
   - `delisting_exit` 면 t 에 가격이 있고 t+step 에 없는 종목을 마지막 관측가로 청산(`:214-217`).
   - `bench = nanmean(ret[uni])`; k = 0…n_tranches−1 마다 `book(t − k·step)` 의 `nanmean(ret[b]) − bench`(`:218-225`).
   - `gross = net = mean(tranche_excess)`, `turnover = 1/n_tranches`(`:226-230`).
5. `summarize_periods(periods, step)`(`:232`).

**`rank_ic`** (`:257-299`)
- 매일 t: 신호(신선도 필터), ADV, `ret = C[t+1+h]/C[t+1] − 1`, `ok &= isfinite(ret)`, 적격 < 20 이면 건너뜀, 순위 Pearson(`:267-282`).
- `newey_west_t(ic, horizon)` 와 `n_regimes` 등분(`:284-294`).

### 출력

- `periods` 와 `summary`(키 목록은 `metrics.py.md`). staggered 는 `book`·`bench`·`n_universe` 를 함께 남겨, 초과수익 변화가 전략 개선인지 벤치 악화인지 가를 수 있게 한다(`:161-163`).
- 부수효과 없음.

### 흐름도

```
sig[:,t] (avail ≤ t)          adv[:,t] = nanmean(V[:, t−20 : t])   (당일 제외)
   │
   ├─ rank_tilt: ok = sig유효 ∧ adv≥floor ∧ isfinite(C[t+1+h]/C[t+1])   ← 청산일 가격 존재(미래)
   │     w(pct) ─▶ gross = Σw·ret(t+1→t+1+h) [− bench] ─▶ net = gross − |Δw|·c − borrow ─▶ t += h
   │
   ├─ staggered: eligible(t)=sig유효 ∧ adv≥floor [∧ 시총띠] ─▶ book(t)=top_n
   │     ret = C[t+step]/C[t] − 1                                         ← 신호일 종가 진입
   │     excess = mean_k( nanmean(ret[book(t−k·step)]) − nanmean(ret[uni]) ) ─▶ net = gross (무비용)
   │
   └─ rank_ic: corr(rank sig[t], rank C[t+1+h]/C[t+1]) (ok에 청산일 가격 존재) ─▶ NW-t(lag=h)
```

## 4. 의존 관계

- 이 파일의 import: `krx_quant_core.backtest.crosssectional`(18–22행). 정본은 `numpy`, `pandas`, `krx_quant_core.stats.metrics` 를 쓴다.
- 사용처(grep):
  - `rank_tilt_backtest`(35줄): `src/swing_it/strategies/pead.py:105`, `src/swing_it/strategies/lowvol.py:103`, `src/swing_it/engine/recipe.py:65`, `tests/test_engine_sim_cross.py`, `tests/test_parity_pead.py`, `tests/test_engine_recipe.py:19`
  - `staggered_tranche_backtest`(21줄): `src/swing_it/strategies/pead.py:155`, `src/swing_it/book/parity.py:10,69`, `src/swing_it/book/rank.py:14`(docstring), `tests/test_delisting_exit.py:13`, `tests/test_engine_sim_cross.py`, `tests/test_parity_pead.py`
  - `rank_ic`(18줄): `src/swing_it/strategies/pead.py:194`, `src/swing_it/strategies/lowvol.py:129`, `src/swing_it/validation/ic.py:56`(정의 인용), `tests/test_engine_sim_cross.py`, `tests/test_parity_pead.py`
  - 간접 사용(래퍼 경유): `research/experiments/regime_switch.py:145,149`, `research/experiments/pead_refinement.py:115,151,203,359`, `research/experiments/survivorship_bias_gate.py:111`, `research/signals/contrarian_retail.py:170`, `pyproject.toml:44`(`sw-pead`)

## 5. 함수별 심층 리뷰

### `_trailing_adv` (정본 `:24-28`)

열 j 의 ADV 는 j 이전 `adv_window` 개 **패널 열**의 `nanmean` 이다. 당일을 제외하므로 리밸런스일 거래대금에 따른 선택 편향이 없다. 창 안이 전부 NaN 이면 NaN(경고 발생)이고 비교가 거짓이라 탈락한다. 거래정지일은 NaN 이라 평균에서 빠진다. 즉 정지가 길었던 종목은 남은 며칠의 거래대금만으로 문턱을 넘을 수 있다. 열 루프라 `nD` 번 반복한다(수천 열이면 수 초).

### `rank_tilt_backtest` (정본 `:31-123`)

**진입 규약.** t 신호, t+1 종가 진입(`:90` 주석 "같은 종가 look-ahead 방지"). 저장소의 실적 as-of 규칙("다음 거래일부터 사용", `src/swing_it/features/earnings_asof.py:3`)과 맞다.

**청산일 가격 존재 조건(발견 #1).** `ok &= isfinite(ret)`(`:91`)는 t+1 과 t+1+h 두 날의 종가가 모두 있어야 적격으로 본다. t+1+h 의 종가 존재는 결성 시점에 알 수 없는 정보다. 그 결과:
- 보유 기간 중 상장폐지되는 종목은 처음부터 북과 벤치에 들어가지 않는다. 폐지 직전 정리매매 손실이 빠진다.
- 청산일 하루만 거래정지인 종목도 빠진다.
- 롱온리(`top_n` 포함)에서는 망할 종목을 미리 피하는 낙관 편향이다. 달러중립에서는 숏 후보(나쁜 실적·고변동)에 폐지가 몰리면 숏 수익을 놓치는 쪽이라 방향이 섞인다.
- `staggered_tranche_backtest` 는 같은 문제를 `delisting_exit` 로 다루는데(`:154-158`), `rank_tilt_backtest` 에는 그런 선택지가 없다.
- 크기는 측정하지 않았다(확인 필요). PEAD 기본(`horizon=40`, ADV ≥ 50억)에서 폐지 빈도는 낮겠지만, 사전 필터라는 성질 자체가 GUARDRAILS 의 생존편향 금지에 걸린다.

**가중.** 순위 백분위 `rank(pct=True)` 는 평균 순위로 동률을 처리한다. 모든 신호가 동률이면 `pct − 0.5 = 0` 이 되어 0 나누기로 `w` 가 NaN, `gross` 가 NaN 이 된다(`:112`). 롱온리 `clip` 경로는 `lw.sum() > 0` 을 검사한다(`:107`). `top_n` 경로는 `argsort(−sig)`(비안정 정렬)로 동률을 가른다.

**롱온리 초과수익.** `gross = Σw·ret − bench` 에서 벤치는 적격 유니버스의 단순 평균이다(`:108-109`). 벤치를 "공매도"한 셈이지만 그 다리의 회전·비용은 물리지 않는다. 비용은 롱 북의 회전에만 붙는다. 초과수익 해석으로는 맞는 처리다.

**회전율.** 목표 비중 간 차이다. 보유 중 가격 변동으로 비중이 흐르는 효과는 무시한다(1차 근사). 리밸런스를 건너뛰면 `prev_w` 가 그대로 남아(`:94-96`), 실제로는 그 구간에 북을 들고 있지 않았는데(수익 행 없음) 다음 회전율은 옛 북과 비교된다. 북을 비웠다 다시 사는 비용(최대 2배 회전)이 덜 잡힌다.

**대차 비용.** `horizon/252` 로 비례 배분한다. 달러중립 숏 총액은 약 0.5 다.

**경계.** `nD ≤ start_index + horizon + 1` 이면 루프가 돌지 않고 빈 periods. `age=None` 이면 신선도 게이트가 꺼진다(`:73-74`). `fresh_days>0` 에 `age` 가 전부 NaN 이면 모든 신호가 사라진다.

### `staggered_tranche_backtest` (정본 `:126-232`)

**진입 규약(발견 #2).** 구간 수익이 `C[t] → C[t+step]`(`:213`)이고, 새 트랜치 `book(t)` 는 `sig[:, t]` 로 고른다. 신호일 종가에 바로 진입한다. PEAD 신호 t 열은 `avail_date == t` 공시를 포함하므로, 그날 장 마감 뒤에 나온 공시를 그날 종가에 산 것으로 계산한다. `rank_tilt_backtest`(t+1)·`rank_ic`(t+1)와 규약이 다르다. `src/swing_it/book/parity.py:29-32` 는 이 함수가 "지연 0" 경로와 같다고 적어, 저장소도 이를 지연 0 으로 인식하고 있음을 보여 준다. `research/signals/contrarian_retail.py:165` 도 "진입가 close[t]"를 명시하고, 같은 파일 23행은 "close[t]에 진입하므로, t일 수급(장마감 후 확정)으로 t일 진입하면 동시성 = 룩어헤드"라고 적어 그 연구에서는 신호를 지연시켜 넘긴다. 즉 저장소는 이 함수의 진입 규약이 당일 정보에 대해 룩어헤드라는 것을 알고 있다. 그러나 이 함수를 "권장 실전형"으로 부르는 `strategies/pead.py` docstring 과 `docs/pead-strategy.md:47`("`t+1` 진입")은 이를 밝히지 않는다. 시총 띠도 t 종가 기반 시총(`cap_array[:, t]`)으로 정하므로, 같은 종가에서 순위를 보고 사는 셈이다(마감 동시호가 주문이면 엄밀히는 불가능).

**음수 인덱스(발견 #3).** `book(t − k·step)`(`:221`)에서 `t − k·step < 0` 이면 `sig_m[:, 음수]`, `adv[:, 음수]`, `capm[:, 음수]` 가 numpy 규칙대로 **배열 끝(미래)** 을 읽는다. 조건은 `start_index < (n_tranches − 1)·step` 이다. 기본값(130, 60/20 → 최대 40)과 현 호출자(모두 130, `research/signals/contrarian_retail.py:55` 는 20/5 → 최대 15)는 안전하다. `tests/test_pead.py:147`(start 40, 최대 오프셋 40 → `book(0)`)도 경계에서 안전하다. 그러나 함수가 막지 않는다.

**무비용(발견 #4).** `net == gross`, `turnover = 1/n_tranches` 상수(`:227-228`). docstring 은 이를 밝힌다(`:146-147`). 이 함수를 감싸는 `strategies/pead.py:staggered_backtest` 와 CLI 는 밝히지 않는다(`strategies/pead.py.md` #4). 실제 회전은 새 트랜치가 가장 오래된 트랜치를 대체하는 몫이라 `1/n_tranches` 의 왕복(사고팔기 각각)이고, 겹치는 종목이 있으면 그보다 작다.

**폐지 처리.** 기본 `delisting_exit=False` 면 청산 시점 NaN 이 `nanmean` 에서 빠진다(`:154-156` docstring). 트랜치 북 전체가 NaN 이면 그 트랜치는 `nanmean` 이 NaN 을 내고 `tranche_excess` 에 NaN 이 들어가 그 구간 `net` 이 NaN 이 된다(`tests/test_delisting_exit.py:54-67` 이 이를 확인한다. 테스트 docstring 은 "집계에서 뺀다"고 적는다). 그런데 `summarize_periods` 는 NaN 을 거르지 않고 numpy `mean`·`std` 를 쓰므로(`krx_quant_core/stats/metrics.py:102-105`), NaN 구간이 하나라도 있으면 `sharpe`·`t_stat`·`mean_net`·`cum_net` 이 전부 NaN 이 되고 `hit_rate` 는 NaN 을 패배로 센다. "그 구간만 빠진다"가 아니라 요약 전체가 무너진다. `True` 면 마지막 관측가 청산이고, 중간 결측 뒤 재개는 폐지로 보지 않는다(`tests/test_delisting_exit.py:96-106`). 정리매매도 못 판 경우는 반영되지 않으므로 여전히 낙관 쪽 하한이다(`:157-158`).

**벤치.** 벤치 유니버스는 t 의 적격 집합(`uni`)이고 트랜치 북은 과거 적격 집합에서 뽑혔다. 과거 트랜치 종목이 지금 유니버스 밖이어도 북 수익에는 들어간다.

### `rank_ic` (정본 `:235-299`)

- 진입 t+1(`:274`)로 `rank_tilt` 와 같다. 청산일 가격 존재 조건(`:275`)도 같아 #1 이 적용된다.
- 적격 20 미만인 날을 건너뛴다(`:276`). 이 하한은 하드코딩이고 `min_names` 인자가 없다.
- 매일 IC 이므로 h 일씩 겹친다. `newey_west_t(ic, horizon)` 이 이를 보정한다(`:285`). 건너뛴 날이 있으면 IC 열은 날짜상 연속이 아니지만 HAC 는 위치 기준 lag 를 쓴다.
- 국면 분할은 IC 개수 기준 등분이다(`:288-294`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | High | `krx_quant_core/backtest/crosssectional.py:90-91`, `:274-275` (재수출 `src/swing_it/engine/sim_crosssectional.py:18-22`) | `rank_tilt_backtest`·`rank_ic` 가 청산일(t+1+h) 종가의 존재를 결성 시점 적격 조건으로 쓴다. 보유 중 폐지·청산일 정지 종목을 미리 제외하는 미래 정보 필터다. 롱온리에서는 낙관 편향이 된다. 크기는 측정하지 않았다(확인 필요). | 적격을 t(와 t+1 진입 가능성)로만 정하고, 청산 NaN 은 마지막 관측가(정리매매 종가)로 청산한다. `staggered` 의 `delisting_exit` 와 같은 플래그를 추가하고 발표 수치 경로는 기본값으로 보존한다. |
| 2 | High | `krx_quant_core/backtest/crosssectional.py:213` | `staggered_tranche_backtest` 는 신호일 t 종가에 진입한다. PEAD 신호는 `avail_date ≤ t`(등호 포함)라 t 당일 공시를 같은 종가에 사는 것으로 잰다. 같은 모듈의 `rank_tilt`·`rank_ic`(t+1)와 규약이 다르고, 저장소 실적 as-of 규칙(다음 거래일)과 어긋난다. 이 함수가 PEAD "권장 실전형"과 여러 게이트(`survivorship_bias_gate`, `pead_refinement`)의 엔진이다. 영향 크기는 측정하지 않았다(확인 필요). | core 에 진입 지연 인자(`entry_lag=0` 기본, 발표 수치 보존)를 추가하고 새 연구는 1 을 쓰게 한다. 또는 래퍼가 신호를 1열 밀어 넘긴다. 지연 1 결과를 함께 보고한다. |
| 3 | Medium | `krx_quant_core/backtest/crosssectional.py:221`, `:185` | `start_index < (n_tranches−1)·step` 이면 `book(t − k·step)` 의 음수 인덱스가 배열 끝(미래)의 신호·ADV·시총을 읽는다. 현 호출자는 모두 안전하지만 함수가 막지 않는다. | `t − k·step < start_index`(또는 < 0)인 트랜치는 건너뛰거나 시작 시 `start_index ≥ (n_tranches−1)·step` 을 검사한다. |
| 4 | Medium | `krx_quant_core/backtest/crosssectional.py:226-228` | 스태거드 경로는 비용을 떼지 않고(`net == gross`) 회전율을 상수 `1/n_tranches` 로 보고한다. docstring 은 밝히지만, 이 엔진을 감싸는 swing-it 래퍼·CLI 는 밝히지 않아 무비용 숫자가 순수익처럼 쓰인다. | `cost_one_way` 인자를 추가하고, 새 트랜치와 빠지는 트랜치의 실제 종목 차이로 회전율을 잰다. |
| 5 | Medium | `krx_quant_core/backtest/crosssectional.py:141`, `:154-158` | `delisting_exit=False` 기본에서 보유 중 폐지 종목이 `nanmean` 으로 조용히 빠져 북·벤치가 낙관 쪽으로 기운다. docstring 이 밝히고 발표 수치 보존을 위한 기본값이지만, CLI(`sw-pead`)와 `pead_refinement` 기본 경로는 이 낙관 경로를 쓴다. | 새 연구 기본은 `True` 로 쓰고, 발표 수치 재현에만 `False` 를 명시한다. |
| 6 | Low | `krx_quant_core/backtest/crosssectional.py:94-96`, `:119` | 리밸런스를 건너뛰면 `prev_w` 가 남아 다음 회전율이 옛 북 기준으로 계산되고(재진입 비용 과소), 빠진 구간은 수익 행이 없는데 연환산은 연속 구간을 가정한다. | 건너뛴 리밸런스에서 `prev_w = 0` 으로 두고 0 수익 행을 남기거나, 건너뛴 횟수를 요약에 넣는다. |
| 7 | Low | `krx_quant_core/backtest/crosssectional.py:112` | 달러중립에서 모든 신호가 동률이면 분모 `Σ abs(pct−0.5)` 가 0 이 되어 0 나누기, `gross` 가 NaN 이 된다. | 분모가 0 이면 그 리밸런스를 건너뛴다. |
| 8 | Low | `krx_quant_core/backtest/crosssectional.py:223-228`, `krx_quant_core/stats/metrics.py:102-105` | `delisting_exit=False` 에서 트랜치 북 전체가 폐지되면 그 구간 `net` 이 NaN 이 되고, `summarize_periods` 가 NaN 을 거르지 않아 요약 지표 전체(`sharpe`·`t_stat`·`cum_net`)가 NaN 이 된다. `top_n` 이 작을수록 일어나기 쉽다. | NaN 구간을 명시적으로 처리(제외 수 보고 또는 `delisting_exit=True`)하고, `summarize_periods` 가 NaN 을 만나면 경고한다. |
| 9 | Info | `krx_quant_core/backtest/crosssectional.py:276` | `rank_ic` 의 하루 최소 종목 20 이 하드코딩이라 `min_names` 를 따르지 않는다. | 인자로 노출한다. |

## 7. 테스트 커버리지

- `tests/test_engine_sim_cross.py`(179줄, 16개): 엔진 함수를 직접 시험한다. 순 Sharpe 양수(38), 요약 스키마(48), 비용 < gross(56), 중립 열(64), 롱온리 무대차(73), 대차(84), `top_n`(93), 신선도 게이트 비움·유지·기본(103–119), ADV 하한(127), `min_names` 건너뛰기(136), staggered 회전율·시총 띠(144–155), IC 양수·얇은 유니버스(164–174).
- `tests/test_parity_pead.py`(227줄, 12개): 래퍼와 엔진의 정확한 부동소수 일치. 위임 뒤에는 같은 코드를 두 번 부르는 셈이라 수치 회귀(엔진 자체의 변경)는 잡지 못한다. 엔진이 core 로 옮겨간 뒤 core 변경을 잡는 것은 `pyproject.toml:21` 의 버전 고정이다.
- `tests/test_delisting_exit.py`(106줄, 5개): `delisting_exit` 꺼짐 시 폐지 종목 소멸(33), 북 전체 소멸 시 구간 소멸(54), 마지막 관측가 청산(70), 폐지 없으면 무효과(84), 중간 결측은 폐지 아님(96).
- `src/swing_it/book/parity.py` 는 새 회계 엔진의 지연 0 모드가 이 함수와 같음을 런타임 패리티로 확인한다(테스트 파일은 별도).

덮지 않는 경로: 청산일 가격 부재 종목의 결성 시점 제외(#1)를 드러내는 테스트, staggered 의 진입 가격이 `C[t]` 라는 사실(#2)을 고정하거나 막는 테스트, 음수 인덱스(#3), 동률 신호 0 나누기(#7).
