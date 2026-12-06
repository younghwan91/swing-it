# `src/swing_it/strategies/pead.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 339줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> 시뮬레이션 루프는 `krx-quant-core==0.7.0`(`pyproject.toml:21`)에 있다. 이 문서의 `krx_quant_core/…:N` 인용은
> 설치본 `/home/young/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/` 0.7.0 의 줄 번호다.

## 1. 역할

저장소에서 게이트를 통과한 유일한 알파인 PEAD(실적 발표 후 표류)의 DataFrame 어댑터이자 재현 CLI `sw-pead`(`pyproject.toml:44`)다. 모듈 docstring(1–23행)이 밝히는 책임은 다음과 같다.

- 분기 순이익 YoY 성장률로 종목을 횡단면 순위화해, 순위 가중 달러중립 롱숏 북을 `horizon` 일마다 리밸런스한다(3–5행).
- 검증 수치: DART 실적, 유동 종목 약 812개, 2018–2026, 현실 비용 뒤 순 Sharpe 0.8–1.0, 전체 t≈2.2(7–9행).
- 필수 성질 두 가지를 내장한다고 적는다. (1) 시점 기준 유동성 하한 `adv_floor`(12–15행). (2) 실측 회전율 비용 `sum|w_t − w_{t−1}|`(16–20행). 매 리밸런스마다 왕복 전액을 물리면 저회전 신호에 약 6배 과다 부과가 된다는 이유다.
- 순수 DataFrame 입출력이라 DB 없이 단위 테스트할 수 있다(22행). 예외는 `main()` 이다. `main()` 은 DB 를 읽는다.

회계 루프는 이 파일에 없다. `price_arrays`·`resolve_signal`(`engine/panels.py`)로 패널을 만들고 `rank_tilt_backtest`·`staggered_tranche_backtest`·`rank_ic`(`engine/sim_crosssectional.py` → krx-quant-core)에 넘긴다. 33–39행의 비공개 별칭은 옛 import 경로 호환용이다.

`docs/pead-strategy.md` 는 이 모듈을 "권장 실전형 = 순수 PEAD·스태거드·롱온리·중대형(21–60위)"으로 설명하고(`docs/pead-strategy.md:11`, `:53-60`), 재현 명령으로 `sw-pead … --staggered --no-value` 를 든다(`docs/pead-strategy.md:145-146`).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `pead_backtest` | 함수 | `(prices: DataFrame, earnings_panel: DataFrame, *, signal_panel: DataFrame\|None=None, horizon: int=40, adv_floor: float=5000.0, adv_window: int=20, cost_one_way: float=0.0023, min_names: int=30, start_index: int=130, fresh_days: int=0, long_only: bool=False, borrow_cost_annual: float=0.0, top_n: int=0)` → `(periods: DataFrame, summary: dict)` | 열 누락 시 `KeyError`(pivot). 명시적 raise 없음 | 42 |
| `staggered_backtest` | 함수 | `(prices, earnings_panel, *, signal_panel=None, horizon: int=60, step: int=20, top_n: int=40, adv_floor: float=20000.0, adv_window: int=20, start_index: int=130, min_names: int=20, cap_panel: DataFrame\|None=None, cap_rank: tuple[int,int]\|None=None, delisting_exit: bool=False)` → `(periods, summary)` | 동일 | 112 |
| `pead_rank_ic` | 함수 | `(prices, earnings_panel, *, signal_panel=None, horizon=40, adv_floor=5000.0, adv_window=20, start_index=130, fresh_days=0, n_regimes=4)` → `dict{ic_mean, ic_nw_t, n_days, frac_positive, regimes}` | 동일 | 161 |
| `market_cap_panel` | 함수 | `(prices: DataFrame, shares: DataFrame)` → `DataFrame[code, date(str), market_cap]` | `merge_asof` 정렬·dtype 불일치 시 `ValueError`/`MergeError` | 199 |
| `recommend_holdings` | 함수 | `(prices, earnings_panel, shares, *, top_n: int=10, adv_floor: float=20000.0, adv_window: int=20, cap_rank: tuple[int,int]=(20,100), asof: str\|None=None)` → `DataFrame[code, yoy, cap_rank, adv]` | `asof` 가 날짜 축에 없으면 `ValueError`(`list.index`) | 218 |
| `main` | 함수(CLI `sw-pead`) | `()` → `int`(항상 0) | argparse `SystemExit`, DB 오류, summary 가 비면 `KeyError` | 266 |

비공개 별칭(옛 경로 호환, 33–39행):

- `_panel = panel_pivot` (36행) — `tests/test_engine_panels.py:21` 이 쓴다.
- `_resolve_signal = resolve_signal` (37행) — `research/experiments/pead_refinement.py:48` 이 쓴다.
- `_summarize = summarize_periods` (38행) — `research/experiments/pead_refinement.py:49` 이 쓴다.
- `_newey_west_t = newey_west_t` (39행) — grep 상 외부 사용처가 없다.

## 3. 데이터 흐름

### 입력

- `prices`: 긴 프레임. 열 `code`, `date`, `close`, `trade_value`. `trade_value` 단위는 **백만원**이고 `adv_floor` 와 같은 단위여야 한다(63–65행). `close` 는 키움 부호 종가일 수 있고 `panel_pivot` 이 `abs()` 한다(`krx_quant_core/backtest/panels.py:23`). `date` 는 `earnings_panel` 의 `date` 와 **같은 타입·형식**이어야 한다(재인덱스가 라벨 일치로 동작한다, `engine/panels.py:57-58`). `main()` 은 `astype(str)` 로 맞춘다(311행).
- `earnings_panel`: `features.fundamentals.earnings_yoy_panel` 출력. 열 `code`, `date`(`YYYY-MM-DD` 문자열), `yoy`, `age_days`. 날짜 t 의 값은 `avail_date ≤ t` 인 최신 공시다 — backward as-of 이고 **등호를 포함**한다(`src/swing_it/features/fundamentals.py:50-53`).
- `signal_panel`(선택): 긴 `code`/`date`/`signal`. 주면 `earnings_panel` 대신 쓰고 `age` 는 전부 NaN 이 된다(`engine/panels.py:76-81`).
- `cap_panel`(선택, staggered): 긴 `code`/`date`/`market_cap`.
- `shares`(`market_cap_panel`·`recommend_holdings`): `code`/`date`/주식수. **마지막 열을 주식수로 간주한다**(208, 252행).
- `main()`: DB 테이블 `daily_bars_adjusted`(`read_prices` 기본, `src/swing_it/storage.py:457`), `shares_outstanding_history`(직접 SELECT, 307–309행), 실적 CSV(`code, period, avail_date, netinc, prior, yoy`).

### 처리

1. `price_arrays(prices)`(`engine/panels.py:158-179`): `close`·`trade_value` 를 code×date 로 피벗하고 abs, 복사본 numpy `C`·`V` 를 돌려준다. 축은 `close` 피벗의 행·열이다.
2. `resolve_signal`(`engine/panels.py:70-82`): `yoy`(또는 `signal`)와 `age_days` 를 같은 축으로 재인덱스한다. 날짜 이동(shift)은 하지 않는다. t 열 = "t 일까지 공개된(avail ≤ t) 최신 값".
3. 시뮬레이션(krx-quant-core):
   - `rank_tilt_backtest`: t 에서 신호를 읽고 `t+1` 종가 진입, `t+1+horizon` 종가 청산(`krx_quant_core/backtest/crosssectional.py:90`). ADV 는 `[t−adv_window, t)` 평균으로 당일 제외(`:24-28`). 적격 조건에 **청산일 종가가 존재함**이 들어간다(`:91`).
   - `staggered_tranche_backtest`: t 에서 신호를 읽고 **t 종가에서** `t+step` 종가까지의 수익을 잰다(`:213`). 비용을 떼지 않는다(`:227-228`, net == gross).
   - `rank_ic`: t 신호 대 `C[t+1+h]/C[t+1]−1` 의 Spearman, 청산일 종가 존재를 적격 조건에 넣는다(`:274-275`).
4. `summarize_periods(periods, horizon|step)`(`krx_quant_core/stats/metrics.py:93-124`)로 요약한다.

### 출력

- `periods`: 리밸런스(또는 스텝)마다 한 행. `date`(신호일 t 의 라벨), `gross`, `turnover`, `net`. staggered 는 `book`, `bench`, `n_universe` 가 더 있다. 수익은 소수(0.01 = 1%)다. 롱온리는 적격 유니버스 등가중 평균 대비 **초과수익**이다.
- `summary`: `n, sharpe, t_stat, mean_net, hit_rate, cum_net, avg_turnover, avg_win, avg_loss, payoff_ratio, best, worst`. periods 가 비면 앞의 7개 키만 있다(`krx_quant_core/stats/metrics.py:98-101`).
- `main()`: 표준출력에 요약을 찍는다. 파일·원장 쓰기는 없다. DB 는 읽기만 한다.

### 흐름도

```
DB daily_bars_adjusted ──read_prices(end 없음)──▶ prices(code,date,close,trade_value[백만원])
DB shares_outstanding_history ──직접 SELECT──▶ shares ──market_cap_panel──▶ market_cap(수정종가×주식수)
CSV(code,period,avail_date,…,yoy) ──earnings_yoy_panel(avail ≤ t, 등호 포함)──▶ yoy panel
                                   └─combined_signal(yoy ⊕ E/P)──▶ signal_panel (선택)
prices ──price_arrays──▶ C,V (code×date, abs)
yoy/signal ──resolve_signal──▶ sig, age (code×date, 이동 없음)
   ├─ pead_backtest ──▶ rank_tilt_backtest: sig[t] → 진입 C[t+1] → 청산 C[t+1+h], 비용 = Δw×cost
   ├─ staggered_backtest ──▶ staggered_tranche_backtest: sig[t] → 수익 C[t]→C[t+step], 무비용
   └─ pead_rank_ic ──▶ rank_ic: rank(sig[t]) vs rank(C[t+1+h]/C[t+1])
         ──▶ summarize_periods ──▶ (periods, summary) ──main──▶ stdout
```

## 4. 의존 관계

- 내부 import: `..engine.metrics`(`newey_west_t`, `summarize_periods`), `..engine.panels`(`panel_pivot`, `price_arrays`, `resolve_signal`), `..engine.sim_crosssectional`(`rank_ic`, `rank_tilt_backtest`, `staggered_tranche_backtest`). `main()` 안 지연 import: `..storage`(`connect`, `read_prices`, `db_default`), `..features.fundamentals`(`combined_signal`, `earnings_yoy_panel`).
- 외부: `pandas`, `argparse`. 간접적으로 `numpy`, `krx_quant_core`.
- 사용처(grep, 테스트·연구·설정 포함 총 28줄, 문서 제외):
  - `pyproject.toml:44` — `sw-pead = "swing_it.strategies.pead:main"`
  - `research/experiments/regime_switch.py:33,145` — `pead_backtest(… long_only=True …)`
  - `research/experiments/pead_refinement.py:47-50,115,151,203,359` — `staggered_backtest`, `_resolve_signal`, `_summarize`
  - `research/experiments/survivorship_bias_gate.py:39,111` — `staggered_backtest(p, y, delisting_exit=dex, …)`
  - `research/signals/contrarian_retail.py:168,170` — `staggered_backtest(… signal_panel=…)`, 무비용을 알고 사후 차감한다(171–176행)
  - `tests/test_pead.py:8,121`, `tests/test_parity_pead.py:25`, `tests/test_engine_panels.py:21`, `tests/test_check_guardrails.py:160`(린트 픽스처 문자열)

## 5. 함수별 심층 리뷰

### `pead_backtest` (42–109행)

**하는 일.** `price_arrays` → `resolve_signal` → `rank_tilt_backtest` 로 위임하는 얇은 래퍼다. 인자는 그대로 전달하고 `age` 를 함께 넘긴다(104–109행).

**핵심 로직(엔진).** `krx_quant_core/backtest/crosssectional.py:85-120`.
- 리밸런스 날 t 는 `start_index` 부터 `horizon` 간격이다. 루프 조건 `t < nD − horizon − 1`(`:85`)이라 `t+1+horizon ≤ nD−1` 이 보장된다.
- 신호 `sig = yoy[:, t]`. `fresh_days>0` 이면 `age[:, t] ≤ fresh_days` 인 종목만 남긴다(`:86-88`).
- 수익 `ret = C[t+1+h]/C[t+1] − 1`(`:90`). 신호일 종가가 아닌 다음 날 종가에 진입하므로, `avail_date == t` 인 공시(장 마감 뒤 공시 포함)를 같은 종가에 사는 일이 없다. 이 부분은 저장소 규칙("다음 거래일부터", `src/swing_it/features/earnings_asof.py:3`)과 맞는다.
- 적격 `ok = isfinite(sig) & isfinite(ret) & adv[:, t] ≥ adv_floor`(`:89-93`). **`isfinite(ret)` 은 t+1+h 의 종가를 본다.** 아래 발견 #2.
- 달러중립: `w = (pct − 0.5)/Σ|pct − 0.5|`, 총노출 1, 숏 총액 약 0.5(`:112-114`). 롱온리: `clip(pct−0.5, 0)` 정규화 또는 `top_n` 등가중, `gross = Σ w·ret − mean(ret[idx])`(`:100-110`).
- 회전율 `Σ|w − prev_w|`, 비용 `turnover × cost_one_way`, 대차 `borrow_cost_annual × horizon/252 × short_gross`(`:115-118`). 첫 리밸런스는 `prev_w = 0` 이라 회전율 1(롱온리) 또는 1(중립, Σ|w|=1)로 진입 비용이 붙는다.

**불변식·전제.** `prices` 와 `earnings_panel` 의 `date` 타입이 같아야 한다. 다르면 신호가 전부 NaN 이 되어 `periods` 가 빈 프레임으로 조용히 돌아온다(예외 없음). `trade_value` 단위와 `adv_floor` 단위가 같아야 한다(백만원).

**경계값.**
- 적격 종목 < `min_names`: 그 리밸런스를 건너뛰되 `prev_w` 는 유지된다(`:94-96`). 다음 리밸런스의 회전율은 건너뛰기 전 북과 비교되므로, 실제로 북을 비웠다가 다시 사는 비용보다 적게 잡힌다. 같은 이유로 그 구간은 수익 행이 없고, `summarize_periods` 의 연환산(`252/horizon`)은 구간이 연속이라고 가정한다.
- 모든 신호가 동률이면 `pct − 0.5` 가 모두 0 이 되어 0 나누기 → `w` 가 NaN → `gross` 가 NaN 이 된다(`:112`). 30개 이상에서 전부 동률은 현실에서 드물다.
- 거래정지(가격 행 없음)·상장폐지: 진입일 `t+1` 이나 청산일 `t+1+h` 종가가 NaN 이면 그 종목은 그 리밸런스에서 아예 빠진다.

**발견.** #2(청산일 생존 조건), #3(avail_date 경로).

### `staggered_backtest` (112–158행)

**하는 일.** 스태거드(분할) 진입 롱온리 초과수익. `cap_panel` 이 있으면 `pivot_table(index=code, columns=date, values=market_cap)` 를 같은 축으로 재인덱스해 `cap_array` 로 넘긴다(150–154행). docstring 은 이것을 "the recommended real-money form"이라 부른다(128행).

**핵심 로직(엔진).** `krx_quant_core/backtest/crosssectional.py:165-232`.
- `n_tranches = max(1, horizon // step)`(`:170`). t 는 `start_index` 부터 `step` 간격, `t ≤ nD − step − 2`(`:209`).
- 적격 `eligible(t) = isfinite(sig[:, t]) & adv[:, t] ≥ adv_floor`, 시총 띠가 있으면 시총 내림차순 `[cap_rank[0]:cap_rank[1]]`(0 기준 슬라이스, 즉 21–60위)로 자른다(`:185-192`).
- 북 `book(t)` = 적격 중 신호 상위 `top_n`(`:199-206`).
- 구간 수익 `ret = C[t+step]/C[t] − 1`(`:213`). **진입 가격이 신호일 t 의 종가다.** 신호 t 열에는 `avail_date == t` 인 공시가 들어 있다(`fundamentals.py:50-53`). 아래 발견 #1.
- 활성 트랜치 `book(t − k·step)`, k = 0…n_tranches−1 마다 `nanmean(ret[b]) − nanmean(ret[uni])` 를 내고 평균한다(`:218-225`).
- `turnover = 1/n_tranches` 고정, `net = gross`(`:227-228`). 비용을 떼지 않는다. 이 래퍼의 docstring(128–146행)은 "same schema as `pead_backtest`"라고만 적고 무비용임을 밝히지 않는다. 발견 #4.

**경계값.**
- `start_index < (n_tranches−1)·step` 이면 `book(t − k·step)` 의 인덱스가 음수가 되고, numpy 음수 인덱스는 배열 끝(미래)을 읽는다. 현재 호출자는 모두 `start_index=130`(기본) 이상이라 안전하다. 상세는 `engine/sim_crosssectional.py.md` #3.
- 보유 중 상장폐지: `delisting_exit=False`(기본)면 청산 시점 NaN 이 `nanmean` 에서 빠진다. 북과 벤치가 모두 낙관 쪽으로 기운다(엔진 docstring `:154-158` 이 스스로 밝힌다). CLI 는 기본값을 쓴다.
- `cap_panel` 의 `date` 형식이 `prices` 와 다르면 `capm` 이 전부 NaN 이 되고, 시총 띠가 빈 집합이 되어 모든 스텝이 `min_names` 미달로 건너뛰어진다(예외 없음).

### `pead_rank_ic` (161–196행)

**하는 일.** 매 거래일 t 에서 적격 종목의 `rank(sig[t])` 와 `rank(C[t+1+h]/C[t+1]−1)` 의 Pearson(= Spearman)을 구하고, `newey_west_t(ic, lag=horizon)` 으로 겹침을 보정한다(`krx_quant_core/backtest/crosssectional.py:267-285`). `n_regimes` 등분 구간별 평균·NW t 도 낸다(`:286-294`).

**전제·경계.** 하루 적격이 20 미만이면 그날을 건너뛴다. 이 20 은 하드코딩이고 `min_names` 를 따르지 않는다(`:276`). 신호나 수익의 순위 분산이 0 이면 그날을 뺀다(`:280`). IC 가 `lag+2` 개 미만이면 NaN(`krx_quant_core/stats/metrics.py:82-83`). 적격 조건에 청산일 종가 존재(`:274-275`)가 들어가므로 발견 #2 가 여기에도 적용된다.

### `market_cap_panel` (199–215행)

**하는 일.** `|close| × 주식수` 를 code·date 마다 만든다. 주식수는 code 별 backward `merge_asof` 로 가장 최근 스냅숏을 붙인다(212행).

**로직 확인.**
- `shares.columns[-1]` 을 `shares` 로 이름을 바꾼다(208행). 주식수가 마지막 열이라는 암묵 계약이다. `main()` 의 SELECT 는 `code,date,shares_outstanding` 순서라 맞는다(308행).
- `merge_asof` 는 `on` 열 기준 전역 정렬이 필요하고 210–211행이 맞춘다. `by="code"` 는 두 프레임의 `code` dtype 이 같아야 한다.
- 같은 (code, date) 의 주식수 행이 여럿이면(정정 이력, `knowledge_date`) 어느 행이 선택되는지는 `sort_values("date")`(기본 quicksort, 비안정)의 순서에 달린다. `main()` 의 SELECT 는 `ORDER BY` 도 `knowledge_date` 도 없다(308행). 저장소의 정문 `price_adjust.read_shares` 는 `ORDER BY code, date, knowledge_date` 와 `shares_outstanding > 0` 필터를 둔다(`src/swing_it/price_adjust.py:566-569`).
- **가격이 수정주가다.** `main()` 의 `prices` 는 `daily_bars_adjusted`(분할조정, `storage.py:457`)이고, 주식수는 그 시점 원 주식수다. 분할 이전 날짜에서는 수정 종가가 분할비율만큼 낮아져 있어 시총이 그만큼 작게 계산된다. 레포 규칙은 "시총 = 원 종가 × 그 시점 주식수(정정 G21-1)"다(CLAUDE.md 데이터 함정). 발견 #5.
- `date` 를 `%Y-%m-%d` 문자열로 되돌린다(214행).

**경계.** 첫 주식수 스냅숏 이전 날짜는 `market_cap` 이 NaN 이다. 주식수가 0 이면 시총 0 이 되어 E/P 가 inf 가 될 수 있다(0 필터 없음).

### `recommend_holdings` (218–263행)

**하는 일.** `asof`(기본: 마지막 가격일) 시점의 운용 북을 낸다. ADV ≥ `adv_floor` 이고 신호가 있는 종목 중 시총 순위 `(cap_rank[0], cap_rank[1]]` 에서 YoY 상위 `top_n` 을 고른다.

**로직 확인.**
- `t = dates.index(asof)`(249행): `asof` 가 거래일이 아니거나 `dates` 타입과 다르면 `ValueError` 가 난다.
- `adv = V[:, t−adv_window:t].mean(axis=1)`(250행): 당일 제외는 엔진과 같다. 그러나 `nanmean` 이 아니라 `mean` 이라 창 안에 NaN(거래정지일)이 하루라도 있으면 ADV 가 NaN 이 되어 탈락한다. 엔진 `_trailing_adv` 는 `nanmean` 이다(`krx_quant_core/backtest/crosssectional.py:27`). 백테스트와 운용 선택의 적격 규칙이 다르다. `t < adv_window` 이면 창이 짧아지고, `t = 0` 이면 빈 슬라이스 평균으로 NaN 이 된다.
- `sh = shares.…sort_values("date").groupby("code")["sh"].last()`(252행): **전체 이력의 마지막 주식수**를 쓴다. `asof` 가 과거면 그 뒤의 주식수(미래 정보)를 쓴다. 발견 #6.
- `cap = price_t × sh`(253행): `price_t` 는 수정 종가다. `asof` 가 마지막 날이면 수정 종가 = 원 종가라 문제가 없고, 과거 `asof` 에서는 #5 와 같은 왜곡이 생긴다.
- `yoy` 는 `earnings_panel` 의 t 열(254–257행)이다. as-of 성질은 패널을 만든 방식에 달렸다(#3).
- `dropna()`(258행) 뒤 ADV 필터, 시총 순위(`rank(ascending=False)`, 동률은 평균 순위), 띠 필터, YoY 내림차순 상위 `top_n`(259–262행). 시총 순위는 "신호와 ADV 를 가진 종목 안의 순위"이고 전 시장 순위가 아니다. staggered 의 `eligible` 도 신호가 있는 종목만 순위화하므로(`:185-189`) 두 경로의 정의는 일치한다.
- 기본 `cap_rank=(20, 100)` 은 문서의 권장 띠 `(20, 60)`(134행, `docs/pead-strategy.md:11`)과 다르다.

### `main` (266–335행)

**하는 일.** CLI. 실적 CSV 와 DB 가격·주식수를 읽어 PEAD(⊕가치) 백테스트 요약을 찍는다.

**단계별.**
1. 인자(279–292행). 기본은 `--horizon 60`, `--adv-floor 20000`(백만원 = 200억), `--top-n 5`, 롱온리.
2. CSV 를 읽는다(294행). `avail_date` 는 CSV 에 적힌 값을 그대로 쓴다. 이 열이 "제출 마감일"이면 정기보고서 18% 가 그보다 늦게 나온다(CLAUDE.md "실적 as-of"). `features/earnings_asof.py:7` 은 "`avail_date` 만 보는 경로(`earnings_yoy_panel` 그대로)는 이 규칙을 어긴다. 2019~ 종목-일의 3.6% 가 달랐다"고 적는다. 발견 #3.
3. `read_prices(con, cols=…)`(305행)는 `end=` 를 주지 않는다. `storage.py:479-483` 에 따르면 `end=None` 은 표 전체이고, 2026-09-14 이후의 고가·저가·종가·거래량에는 애프터마켓 체결이 섞였다. `close`·`trade_value` 가 둘 다 오염 열이다. 발견 #7.
4. CSV 종목으로 좁힌다(306행). 300–304행 주석대로 생존편향 책임은 CSV 를 만든 쪽에 있다.
5. 주식수를 직접 SELECT 한다(307–309행). `knowledge_date` as-of 도, 정렬도, 양수 필터도 없다(#5).
6. `prices["date"]` 를 문자열로 바꾼다(311행). `earnings_yoy_panel` 은 `ea.dropna(subset=["yoy"])` 로 만들고(313행), 가치 결합은 `combined_signal(ea, market_cap_panel(prices, shares), …)`(316–317행)로 만든다.
7. `--staggered` 이고 `--market-neutral` 이 아니면 `staggered_backtest(… top_n=args.top_n or 40, adv_floor=…)`(318–322행). `cap_panel`·`cap_rank` 를 넘기지 않으므로 문서가 말하는 "중대형 21–60위 띠"는 CLI 로 재현되지 않는다(발견 #8). 비용도 떼지 않는다(#4).
8. 그 밖에는 `pead_backtest(… cost_one_way=0.0018, long_only=not market_neutral, top_n=…, borrow_cost_annual=0.02 if market_neutral else 0)`(324–327행). 편도 0.18% 는 `docs/pead-strategy.md:60` 과 같지만, 레포의 판정 기준(왕복 41.5bp, 판정은 2배)보다 낮다(발견 #9).
9. 출력(330–334행)은 `s['payoff_ratio']`, `s['avg_win']`, `s['best']` 등을 읽는다. 리밸런스가 한 번도 성립하지 않으면 `summarize_periods` 가 이 키들을 넣지 않으므로(`krx_quant_core/stats/metrics.py:98-101`) `KeyError` 로 죽는다(발견 #10).

**기타.** `--staggered --market-neutral` 을 함께 주면 스태거드가 조용히 무시되고 롱숏 `pead_backtest` 가 돈다(318행). 회전율 출력은 staggered 경로에서 실측이 아니라 `1/n_tranches` 상수다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | High | `src/swing_it/strategies/pead.py:128-146`, `krx_quant_core/backtest/crosssectional.py:213` | "권장 실전형" `staggered_backtest` 는 신호일 t 의 종가 `C[t]` 에서 수익을 재기 시작한다. 신호 t 열은 `avail_date ≤ t`(등호 포함, `fundamentals.py:50-53`)라, t 당일(장 마감 뒤 포함) 공시를 그날 종가에 산 것으로 계산한다. 저장소 규칙(다음 거래일부터, `features/earnings_asof.py:3`)과 `docs/pead-strategy.md:47` 의 "`t+1` 진입" 서술과 어긋난다. `rank_tilt_backtest` 는 `t+1` 진입(`:90`)이라 두 경로의 진입 규약이 다르다. 공시가 마감일에 몰리고 그날이 리밸런스일과 겹치면 영향이 커진다. 크기는 측정하지 않았다(확인 필요). | 신호 패널을 1거래일 뒤로 밀어 넘기거나(`sig[:, 1:] = sig[:, :-1]`), core 에 진입 지연 인자를 추가한다. `src/swing_it/book/parity.py:29-32` 의 `lag` 개념과 맞춘다. 래퍼 docstring 에 진입 가격을 명시한다. |
| 2 | High | `krx_quant_core/backtest/crosssectional.py:90-91`, `:274-275` (`pead_backtest`·`pead_rank_ic` 경유) | 적격 조건 `isfinite(ret)` 이 청산일 `t+1+h` 종가의 존재를 요구한다. 보유 중 상장폐지되거나 청산일에 거래정지된 종목을 **결성 시점에** 북과 벤치에서 미리 뺀다. 미래 정보 조건이다. 롱온리 `top_n` 에서는 망할 종목을 미리 피하는 낙관 편향이 되고, 롱숏에서는 방향이 섞인다. 크기는 측정하지 않았다(확인 필요). | 적격은 t(와 t+1 진입 가능성)로만 정하고, 청산 NaN 은 staggered 의 `delisting_exit` 처럼 마지막 관측 종가로 청산 처리한다. `pead_backtest` 에 같은 플래그를 추가하고 패리티 테스트를 분리한다. |
| 3 | High | `src/swing_it/strategies/pead.py:3-4`, `:294`, `:313` | docstring 은 신호가 `earnings_yoy_panel` 덕분에 lookahead-safe 라고 적는다. 그러나 저장소의 `features/earnings_asof.py:3-7` 은 `avail_date`(제출 마감일)만 보는 이 경로가 as-of 규칙을 어긴다고 밝힌다(2019~ 종목-일 3.6% 차이). `main()` 은 CSV 의 `avail_date` 를 그대로 쓴다. | `main()` 이 `features.earnings_asof` 의 규칙(max(avail, 정기보고서 접수일)의 다음 거래일)을 쓰게 바꾸고, 모듈 docstring 의 lookahead-safe 주장을 고친다. |
| 4 | High | `src/swing_it/strategies/pead.py:318-322`, `:330-334`, `krx_quant_core/backtest/crosssectional.py:227-228` | `sw-pead --staggered` 경로는 비용을 떼지 않는다(net == gross). CLI 는 비용 언급 없이 "누적수익·Sharpe·기대값"을 찍는다. `docs/pead-strategy.md:145-146` 의 권장 재현 명령이 바로 이 경로다. `research/signals/contrarian_retail.py:171-176` 은 무비용임을 알고 사후 차감하지만 CLI 는 하지 않는다. | staggered 결과에 `turnover × cost_one_way` 사후 차감을 넣거나(신규 트랜치 회전율 실측), 최소한 출력에 "무비용" 표시를 붙인다. 래퍼 docstring 에도 적는다. |
| 5 | Medium | `src/swing_it/strategies/pead.py:205-213`, `:307-309` | `market_cap_panel` 은 수정 종가(`daily_bars_adjusted`) × 그 시점 원 주식수로 시총을 만든다. 분할 이전 날짜의 시총이 분할비율만큼 작아진다(레포 규칙: 원 종가 × 그 시점 주식수, 정정 G21-1). 주식수는 `knowledge_date` 가 아닌 `date` 로 as-of 하고, 정렬·양수 필터가 없다. 가치(E/P) 다리와 시총 띠 선택이 왜곡된다. | 원 종가(`daily_bars_raw` 등 정문)로 시총을 만들고, 주식수는 `price_adjust.read_shares`/`market_cap_asof` 정문으로 읽는다. |
| 6 | Medium | `src/swing_it/strategies/pead.py:252-253` | `recommend_holdings` 는 주식수를 전체 이력의 마지막 값으로 쓴다. 과거 `asof` 로 부르면 미래 주식수로 시총 띠를 정한다. 수정 종가 문제(#5)도 과거 `asof` 에서 함께 생긴다. | `asof` 이하 스냅숏으로 as-of 조인한다(`market_cap_panel` 을 재사용). |
| 7 | High | `src/swing_it/strategies/pead.py:305` | `read_prices` 를 `end=` 없이 불러 2026-09-14 이후 애프터마켓이 섞인 `close`·`trade_value` 를 그대로 쓴다(`storage.py:479-483`). 청산가와 ADV 문턱이 모두 오염된다. | `end=` 에 오염 전 날짜를 주거나 정규장 보정(`krx_session.patch_prices`, fcs)을 거친다. |
| 8 | Medium | `src/swing_it/strategies/pead.py:318-321` | CLI 의 staggered 경로는 `cap_panel`·`cap_rank` 를 넘기지 않는다. 문서의 권장형(중대형 21–60위, `docs/pead-strategy.md:11`, `:154`)은 CLI 로 재현되지 않고, CLI 는 ADV ≥ 200억 전체에서 고른다. | `--cap-rank` 인자를 추가하거나 문서의 재현 명령 설명을 고친다. |
| 9 | Low | `src/swing_it/strategies/pead.py:326` | CLI 편도 비용 0.0018(왕복 36bp)은 레포 판정 기준(왕복 41.5bp, 판정은 2배, CLAUDE.md)보다 낮다. 2배 비용 열도 없다. 52행 주석대로 기본값은 발표 수치에 묶여 있다. | 출력에 1배·2배 비용 결과를 함께 찍는다. |
| 10 | Low | `src/swing_it/strategies/pead.py:333`, `krx_quant_core/stats/metrics.py:98-101` | 리밸런스가 0회면 summary 에 `payoff_ratio` 등이 없어 `KeyError` 가 난다. | `s.get(...)` 을 쓰거나 `n == 0` 이면 안내 후 종료한다. |
| 11 | Low | `src/swing_it/strategies/pead.py:249-250` | `recommend_holdings` 의 ADV 는 `mean`(NaN 전파)이라 엔진의 `nanmean`(`crosssectional.py:27`)과 적격 규칙이 다르다. `asof` 가 비거래일이면 `ValueError` 가 난다. | `np.nanmean` 으로 맞추고, `asof` 는 그 이하 마지막 거래일로 내린다. |
| 12 | Info | `src/swing_it/strategies/pead.py:318` | `--staggered --market-neutral` 조합에서 스태거드가 경고 없이 무시된다. | 인자 충돌이면 오류를 낸다. |
| 13 | Info | `src/swing_it/strategies/pead.py:39` | `_newey_west_t` 별칭은 저장소 안에 사용처가 없다. | 남길 이유가 없으면 정리한다(공개 영향 없음). |

## 7. 테스트 커버리지

- `tests/test_pead.py`(184줄, 12개): 합성 데이터에서 순 Sharpe 양수(32), 비용 > 0 이면 net < gross(45), rank-IC 양수(56), `fresh_days` 가 유니버스를 줄임(68), `signal_panel` 경로(79), 롱온리 초과·무대차(93), staggered 실행·손익비(106), `recommend_holdings` 의 열·순서·띠(119), staggered 시총 띠(136), `top_n` 손익비(152), 대차비용(165), 유동성 하한(176).
- `tests/test_parity_pead.py`(227줄, 12개): `pead.*` 래퍼와 엔진 함수의 정확한 부동소수 일치. 위임 뒤에는 두 쪽이 같은 코드를 부르므로 이 테스트는 "래퍼가 인자를 바꾸지 않는다"만 확인한다.
- `tests/test_engine_panels.py:21`: `_panel` 별칭이 `panel_pivot` 과 같은지.
- `tests/test_delisting_exit.py`(106줄): 엔진 `staggered_tranche_backtest` 의 `delisting_exit` 를 직접 시험한다.

덮지 않는 경로:
- `main()` 전체(CLI, DB 경로, `market_cap_panel`). `market_cap_panel` 은 직접 테스트가 없다.
- 진입 규약: staggered 가 `C[t]` 에서 진입한다는 것, 즉 `avail_date == t` 신호가 같은 종가 수익에 들어간다는 것을 고정하거나 막는 테스트가 없다(#1).
- 청산일에 가격이 없는 종목이 결성 시점에 빠지는 동작(#2)을 드러내는 테스트가 없다.
- `recommend_holdings` 의 과거 `asof`(주식수 as-of, #6). 테스트의 주식수는 한 날짜뿐이다(`tests/test_pead.py:124-127`).
- 날짜 dtype 불일치 시 빈 결과가 조용히 돌아오는 경로.
