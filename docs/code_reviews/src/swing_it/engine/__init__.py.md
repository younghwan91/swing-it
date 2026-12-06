# `src/swing_it/engine/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 71줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.engine` 패키지의 공개 표면이다. docstring(1–7행)은 이 패키지를 "잎(leaf) 패키지"로 규정한다. numpy/pandas 와 공용 krx-quant-core(정본 지표·범용 패널·횡단면 루프)만 import 하고, 전략이 엔진을 import 할 뿐 그 반대는 없다. 성과 지표와 패널 구성 관례를 한곳에 모아 새 실험이 회계를 다시 유도하지 않게 하는 것이 목적이다.

실행 코드는 하위 모듈 네 개에서 이름을 다시 내보내는 import 와 `__all__` 뿐이다.

## 2. 공개 API

| 이름 | 종류 | 출처 | 정의 줄(import) |
|---|---|---|---|
| `ann_sharpe`, `cagr`, `max_drawdown`, `newey_west_t`, `paired_bootstrap`, `quantile_summary`, `regime_buckets`, `spearman`, `summarize_periods` | 함수 | `.metrics` → `krx_quant_core.stats.metrics` | 11–21 |
| `PANEL_CACHE` | `PanelCache` 인스턴스 | `.panels` | 22–31 |
| `PanelCache` | 클래스 | `.panels` | 22–31 |
| `adv_panel`, `lookup_panel`, `panel_pivot` | 함수 | `.panels` → `krx_quant_core.backtest.panels` | 22–31 |
| `cached_panel_pivot`, `resolve_signal`, `yoy_panels` | 함수 | `.panels`(swing-it 고유) | 22–31 |
| `ArmSpec`, `ExperimentConfig` | dataclass | `.recipe` | 32–36 |
| `run_recipe` | 함수 | `.recipe` | 32–36 |
| `rank_ic`, `rank_tilt_backtest`, `staggered_tranche_backtest` | 함수 | `.sim_crosssectional` → `krx_quant_core.backtest.crosssectional` | 37–41 |

`__all__`(43–71행)은 위 23개 이름과 정확히 같다. 시그니처·예외는 각 하위 모듈 리뷰를 본다.

패키지 수준에서 **내보내지 않는** 하위 모듈 공개 이름: `metrics.PPY`, `panels.PriceArrays`, `panels.price_arrays`, `panels.ffill_axis1`, `panels.forward_returns`. 호출자는 이들을 하위 모듈 경로로 import 한다(`src/swing_it/strategies/pead.py:30`, `src/swing_it/book/context.py:12`, `src/swing_it/validation/ic.py:15`).

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력·처리·출력 없음. import 시점 부수효과는 하위 모듈 로딩뿐이다. `.panels` 를 불러오면 모듈 전역 `PANEL_CACHE = PanelCache()`(`src/swing_it/engine/panels.py:136`)가 생성된다. `.recipe` 를 불러오므로 `import swing_it.engine` 만으로 네 하위 모듈과 krx-quant-core 가 모두 로드된다.

```
krx_quant_core.stats.metrics ──▶ engine.metrics ──┐
krx_quant_core.backtest.panels ──▶ engine.panels ─┤
krx_quant_core.backtest.crosssectional ──▶ engine.sim_crosssectional ─┼──▶ swing_it.engine (__all__ 23개)
engine.panels + engine.sim_crosssectional ──▶ engine.recipe ─┘
```

## 4. 의존 관계

- import: `.metrics`, `.panels`, `.recipe`, `.sim_crosssectional`.
- 패키지 루트(`from swing_it.engine import …` / `import swing_it.engine`)로 import 하는 곳: grep 결과 **없다.** 모든 호출자는 하위 모듈 경로(`swing_it.engine.panels` 등)나 상대 경로(`..engine.panels`)를 쓴다. 하위 모듈 사용처 총 29줄(`swing_it\.engine` grep) + 상대 import 6줄; 대표:
  - `src/swing_it/strategies/pead.py:29-31`, `src/swing_it/strategies/lowvol.py:31-32`, `src/swing_it/strategies/combo.py:25`
  - `src/swing_it/book/context.py:12`, `src/swing_it/validation/ic.py:14-15`
  - `examples/pead_sweep_via_recipe.py:18`
  - `research/experiments/pead_refinement.py:44`, `research/experiments/regime_switch.py:26`, `research/experiments/prop_feasibility.py:45`, `research/experiments/inst_flow_accel_gate.py:31`
  - `tests/test_engine_metrics.py:16`, `tests/test_engine_panels.py:8`, `tests/test_engine_sim_cross.py:15`, `tests/test_engine_recipe.py:13-19`, `tests/test_parity_pead.py:18-19`, `tests/test_delisting_exit.py:13`, `tests/test_book_units.py:25`, `tests/test_regime.py:9`

## 5. 함수별 심층 리뷰

함수 정의가 없다. 주장 확인만 한다.

- "imported by strategies, never the reverse"(4행): 엔진 하위 모듈 네 개는 `swing_it.strategies` 를 import 하지 않는다(확인). `swing_it.book`·`swing_it.validation` 도 엔진을 import 하므로 "strategies 가 import 한다"는 표현은 실제보다 좁다.
- "imports numpy/pandas and the shared krx-quant-core"(3행): `recipe.py` 는 `pandas` 만, `metrics.py`·`sim_crosssectional.py` 는 krx-quant-core 만, `panels.py` 는 `hashlib`·`collections`·`dataclasses`·numpy·pandas·krx-quant-core 를 쓴다. 주장과 맞다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/engine/__init__.py:22-31`, `:43-71` | 가장 많이 쓰이는 진입점 `price_arrays`(전략 래퍼 전부가 쓴다)와 `ffill_axis1`·`PPY` 가 패키지 표면에 없다. 패키지 루트로 import 하는 호출자가 없으니 실해는 없지만, docstring 이 말하는 "한곳에 모은 표면"과 실제 사용 표면이 다르다. | `price_arrays`·`ffill_axis1` 을 `__all__` 에 더하거나, 표면을 축소하고 하위 모듈 경로를 정식으로 삼는다. |

## 7. 테스트 커버리지

패키지 루트 import 를 시험하는 테스트는 없다. 각 하위 모듈은 `tests/test_engine_metrics.py`, `tests/test_engine_panels.py`, `tests/test_engine_sim_cross.py`, `tests/test_engine_recipe.py`, `tests/test_parity_pead.py`, `tests/test_delisting_exit.py` 가 하위 모듈 경로로 시험한다. `__all__` 과 실제 import 의 일치는 시험하지 않는다(현재는 일치한다).
