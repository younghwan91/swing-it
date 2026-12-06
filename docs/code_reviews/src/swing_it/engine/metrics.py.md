# `src/swing_it/engine/metrics.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 36줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> 재수출 대상은 `krx-quant-core==0.7.0`(`pyproject.toml:21`)이다. `krx_quant_core/stats/metrics.py:N` 인용은 설치본
> `/home/young/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/stats/metrics.py` 0.7.0 의 줄 번호다.

## 1. 역할

백테스트 성과 지표의 얇은 재수출이다. docstring(1–8행): 정본이 공용 패키지 krx-quant-core 로 옮겨갔고(시그니처·기본값 그대로, `PPY=12` 월간), scalp-it·daytrade-it 도 같은 함수를 import 하므로 "한 수익열은 모든 레포에서 같은 Sharpe"가 된다. 이 모듈은 `swing_it.engine.metrics` 경로 호환용이고 "여기서 아무것도 다시 구현하지 않는다".

이 파일 자체에는 로직이 없지만, 저장소의 모든 발표 수치(Sharpe·t·손익비)가 이 함수들을 통과하므로 재수출 대상의 동작을 이 문서에 정리한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처 → 반환 | 예외 | 정본 줄 |
|---|---|---|---|---|
| `PPY` | 상수 | `12` | — | `krx_quant_core/stats/metrics.py:38` |
| `ann_sharpe` | 함수 | `(r: array-like, ppy: int=12)` → `float` | 없음(퇴화면 NaN) | `:41` |
| `cagr` | 함수 | `(r, ppy=12)` → `float` | 없음 | `:50` |
| `max_drawdown` | 함수 | `(r)` → `float`(≤0) | 없음 | `:59` |
| `newey_west_t` | 함수 | `(x, lag: int)` → `(mean, t)` | 없음(n < lag+2 면 NaN) | `:73` |
| `summarize_periods` | 함수 | `(periods: DataFrame[net, turnover], horizon: int)` → `dict` | 열 누락 시 `KeyError` | `:93` |
| `spearman` | 함수 | `(a: Series, b: Series)` → `float` | 없음 | `:127` |
| `quantile_summary` | 함수 | `(merged: DataFrame[score, fwd_ret], quantiles: int)` → `DataFrame[quantile, n, mean_fwd, hit_rate]` | 없음 | `:134` |
| `regime_buckets` | 함수 | `(returns: Series, *, n: int=4)` → `list[dict]` | 없음 | `:153` |
| `paired_bootstrap` | 함수 | `(ret_a: Series, ret_b: Series, *, block=6, n_boot=2000, seed=0, ppy=12)` → `dict` | 없음 | `:167` |

재수출 import 는 12–23행, `__all__` 은 25–36행이다. 정본에 있는 `paired_date_bootstrap`(`:215`)은 재수출하지 **않는다.**

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: 기간 수익 배열·Series(소수). `summarize_periods` 는 `rank_tilt_backtest`·`staggered_tranche_backtest` 의 `periods` 프레임(`net`, `turnover` 열)과 기간 길이(거래일)를 받는다.
- 처리(정본 동작 요약):
  - `ann_sharpe`: 유한값만, `mean/std(ddof=0)·√ppy`, 2개 미만이거나 std < 1e-12 면 NaN(`:43-47`). 무위험 수익률 차감 없음.
  - `cagr`: `∏(1+r)^(ppy/n) − 1`(`:56`).
  - `max_drawdown`: 초기 자본 1.0 을 첫 고점으로 둔 낙폭 최소값(`:68-70`). 첫 기간 손실을 놓치던 옛 결함의 수정판이다(`:65-67` 주석).
  - `newey_west_t`: Bartlett 커널 HAC 분산, `var/n` 의 제곱근으로 t(`:84-90`).
  - `summarize_periods`: `per_year = 252/horizon`, `ann = (1+mean)^per_year − 1`, `sharpe = ann/(std·√per_year)`, `t = mean/(std/√n)`(std 는 ddof=0), `cum = ∏(1+net) − 1`, 승·패 평균과 손익비, best/worst(`:102-124`).
- 출력: float·dict·DataFrame. 부수효과 없음.

```
periods(net, turnover) ──summarize_periods(horizon)──▶ {n, sharpe=((1+μ)^(252/h)−1)/(σ₀√(252/h)), t=μ/(σ₀/√n),
                                                        mean_net, hit_rate, cum_net, avg_turnover,
                                                        avg_win, avg_loss, payoff_ratio, best, worst}
수익열 ──ann_sharpe / cagr / max_drawdown / newey_west_t──▶ 스칼라
```

## 4. 의존 관계

- import: `krx_quant_core.stats.metrics`(12–23행).
- 사용처(grep):
  - `src/swing_it/strategies/pead.py:29`(`newey_west_t`, `summarize_periods`; `_summarize`·`_newey_west_t` 별칭)
  - `src/swing_it/strategies/combo.py:25`(`ann_sharpe`, `max_drawdown`)
  - `src/swing_it/validation/ic.py:14`(`newey_west_t`)
  - `src/swing_it/engine/__init__.py:11-21`
  - `research/experiments/regime_switch.py:26`(`max_drawdown`, `newey_west_t`)
  - `research/experiments/pead_refinement.py:49`(`_summarize` 경유)
  - `tests/test_engine_metrics.py:16`, `tests/test_regime.py:9`
  - 엔진 루프 내부: `krx_quant_core/backtest/crosssectional.py:19`

## 5. 함수별 심층 리뷰

이 파일에는 함수가 없다. 아래는 재수출 대상 중 이 저장소의 판정에 직접 쓰이는 것의 확인 사항이다.

### `summarize_periods`

- **빈 입력의 키 집합이 다르다.** periods 가 비면 7개 키(`n, sharpe, t_stat, mean_net, hit_rate, cum_net, avg_turnover`)만 돌려준다(`:98-101`). 비지 않으면 `avg_win, avg_loss, payoff_ratio, best, worst` 5개가 더 있다. `src/swing_it/strategies/pead.py:333-334` 가 이 키를 무조건 읽으므로 리밸런스 0회일 때 `KeyError` 가 난다.
- Sharpe 의 분자는 산술 평균을 기간 수로 복리한 값이고, 분모는 ddof=0 표준편차를 √기간수로 키운 값이다. 일반적인 `μ/σ·√ppy` 와 다르다. 평균이 크면 분자가 산술 연환산보다 커진다. docstring 에 공식이 적혀 있지 않다.
- `t_stat` 은 i.i.d. t 다. `rank_tilt_backtest` 의 기간은 겹치지 않으므로 맞다. `staggered_tranche_backtest` 의 스텝 수익도 서로 겹치지 않는 창(`C[t]→C[t+step]`)이지만, 트랜치 북이 여러 스텝에 걸쳐 같으므로 약한 자기상관이 남는다.
- `turnover` 열을 요구한다(`:117`). 이 열이 없는 periods 를 넘기면 `KeyError`.

### `ann_sharpe` / `max_drawdown` / `cagr`

비유한값을 조용히 버린다. 결측이 많은 수익열도 남은 값으로 지표를 낸다. 호출자가 결측 달의 의미(0 수익 vs 미보유)를 먼저 정해야 한다.

### `newey_west_t`

`lag` 를 겹침 길이(rank_ic 에서는 `horizon`)로 받는다. 표본이 `lag+2` 미만이면 NaN.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `krx_quant_core/stats/metrics.py:98-101` (재수출 `src/swing_it/engine/metrics.py:21`) | 빈 periods 의 요약 dict 에 손익 키 5개가 없어, 키를 무조건 읽는 호출자(`src/swing_it/strategies/pead.py:333`)가 `KeyError` 로 죽는다. | 빈 경우에도 같은 키를 NaN 으로 채운다(core 수정). 또는 호출자가 `.get` 을 쓴다. |
| 2 | Info | `krx_quant_core/stats/metrics.py:104-113` | `summarize_periods` 의 Sharpe 는 `((1+μ)^p − 1)/(σ₀·√p)`(ddof=0)이고, `ann_sharpe` 는 `μ/σ₀·√ppy` 다. 같은 수익열이라도 두 함수의 Sharpe 가 다르다. 발표 수치가 이 정의에 고정돼 있다. | 두 정의의 차이를 engine docstring 에 한 줄 적는다. |
| 3 | Info | `src/swing_it/engine/metrics.py:12-23` | 정본의 `paired_date_bootstrap` 을 재수출하지 않는다. 의도된 것일 수 있다(swing-it 판은 블록 부트스트랩). | 필요 없으면 그대로 둔다. |

## 7. 테스트 커버리지

`tests/test_engine_metrics.py`(215줄, 27개)가 재수출 경로로 정본 동작을 고정한다: `ann_sharpe` 기지값·0 변동·빈 입력·단일 원소·NaN·ppy(38–56), `cagr`(63–76), `max_drawdown` 기지값·단조 상승·빈 입력(83–92), `newey_west_t` lag 0 = 평범한 t·표본 부족·NaN(98–111), `summarize_periods` 빈 입력·기지 필드·손익비(121–136), `spearman`(147–154), `quantile_summary`(166–173), `paired_bootstrap`(182–197), `regime_buckets`(205–212). `tests/test_regime.py:124` 가 첫 기간 손실 낙폭을 시험한다.

`test_summarize_empty_returns_zero_n`(121)은 빈 입력에서 `n == 0` 만 보고, 키 집합 불일치(#1)는 시험하지 않는다.
