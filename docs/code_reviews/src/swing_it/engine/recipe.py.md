# `src/swing_it/engine/recipe.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 81줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

선언형 실험 레시피다(백테스트 엔진 이전 Step 5). docstring(1–12행): `ExperimentConfig` 가 시뮬레이션 패러다임, 팔(arm)별 시뮬레이션 인자, 비교 인자를 이름 붙여 담고 `run_recipe` 가 알맞은 시뮬레이션 모듈로 보낸다. 새 실험은 시뮬레이션 루프를 복사하거나 회계 관례를 다시 유도하지 않고 **데이터**(`ExperimentConfig`)로 정의한다는 것이 요점이다.

현재 연결된 패러다임은 횡단면(순위 틸트) 하나다. 이벤트 구동 돌파 경로는 그것이 섬기던 전략과 함께 삭제됐다(9–11행). 패러다임을 다시 넣으려면 여기에 `_run_*` 분기를 더한다.

`scripts/check_guardrails.py:483` 이 `run_recipe` 를 백테스트 진입점 이름 집합(`_BACKTEST_NAMES`)에 넣어 린트 대상으로 삼는다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `ArmSpec` | dataclass | 필드 `name: str`, `backtest_kwargs: dict = {}` | — | 24–36 |
| `ExperimentConfig` | dataclass | 필드 `experiment_type: str`, `arms: list[ArmSpec]`, `adjust: bool = True`, `signal_panel: DataFrame\|None = None` | — | 39–51 |
| `run_recipe` | 함수 | `(config: ExperimentConfig, prices: DataFrame, earnings: DataFrame, shares=None)` → `(table: DataFrame index="arm" cols[n, sharpe, t_stat, cum_net, hit_rate], summaries: dict[str, dict])` | 알 수 없는 `experiment_type` 이면 `ValueError`; 잘못된 kwargs 면 `TypeError` | 73 |

비공개 헬퍼: `_run_cross_sectional(config, prices, earnings, shares=None)`(57–70행) — `price_arrays` → `resolve_signal` → 팔마다 `rank_tilt_backtest` 를 돌리고 요약 표를 만든다.

## 3. 데이터 흐름

### 입력

- `config.arms[i].backtest_kwargs`: `rank_tilt_backtest` 의 키워드 인자(`horizon`, `adv_floor`, `adv_window`, `cost_one_way`, `min_names`, `start_index`, `fresh_days`, `long_only`, `borrow_cost_annual`, `top_n`).
- `config.signal_panel`: 선택. 있으면 `earnings` 대신 쓴다.
- `prices`: 긴 `code`/`date`/`close`/`trade_value`(백만원).
- `earnings`: `earnings_yoy_panel` 모양(`code`/`date`/`yoy`/`age_days`). 예제(`examples/pead_sweep_via_recipe.py:33-34`)는 직접 만든 합성 패널을 넘긴다.

### 처리

1. `run_recipe`(73–81행): `experiment_type == "cross_sectional"` 이면 `_run_cross_sectional`, 아니면 `ValueError`.
2. `_run_cross_sectional`(57–70행): 패널을 한 번 만들고(58–60행) 팔마다 같은 `C, V, sig, dates, age` 로 `rank_tilt_backtest(..., age=age, **spec.backtest_kwargs)`(65행)를 부른다. 요약 dict 를 모으고 다섯 열 표를 만든다(66–70행).

### 출력

- `table`: `arm` 인덱스, 열 `n, sharpe, t_stat, cum_net, hit_rate`.
- `summaries`: `{arm: summarize_periods(...) dict}`. 팔별 `periods` 프레임은 버려진다(65행 `_`).
- 부수효과: `price_arrays` 가 모듈 전역 `PANEL_CACHE` 를 채운다.

### 흐름도

```
ExperimentConfig(type, arms[ArmSpec(name, kwargs)], signal_panel?)
   ──run_recipe──▶ "cross_sectional"?  ──no──▶ ValueError
   ──yes──▶ price_arrays(prices) → C,V,codes,dates
            resolve_signal(earnings, signal_panel) → sig, age
            for arm: rank_tilt_backtest(C,V,sig,dates, age=age, **kwargs) → summary
   ──▶ (table[arm: n, sharpe, t_stat, cum_net, hit_rate], summaries)
```

## 4. 의존 관계

- import: `dataclasses`(`dataclass`, `field`), `pandas`; 내부 `.panels`(`price_arrays`, `resolve_signal`), `.sim_crosssectional`(`rank_tilt_backtest`).
- 사용처(grep):
  - `examples/pead_sweep_via_recipe.py:18`, `:45-50`
  - `tests/test_engine_recipe.py:14-17`, `:55-58`, `:72-75`, 그 밖 각 테스트
  - `src/swing_it/engine/__init__.py:32-36`
  - `scripts/check_guardrails.py:483`(린트 이름 집합)

## 5. 함수별 심층 리뷰

### `ArmSpec` (24–36행)

docstring 은 팔별 `kind` 필드를 지운 이유를 남긴다. 단일 합법값에 읽는 곳도 없는 필드가 아무 문자열이나 받아들이는 죽은 상태였기 때문이다. `backtest_kwargs` 는 검증 없이 `rank_tilt_backtest` 로 전달된다. 잘못된 키는 실행 시 `TypeError` 가 된다. `age` 를 넣으면 65행의 `age=age` 와 겹쳐 `TypeError`(중복 키워드)가 난다.

### `ExperimentConfig` (39–51행)

- `experiment_type` 은 자유 문자열이다. 유일한 합법값은 `"cross_sectional"` 이다.
- **`adjust: bool = True`(50행)는 어디에서도 읽지 않는다.** grep 상 저장소 전체에 `.adjust` 사용처가 없다. `ArmSpec` docstring 이 `kind` 를 지운 이유("읽는 곳 없는 죽은 상태가 아무 값이나 받아들인다")가 이 필드에 그대로 해당한다. 이름이 "분할조정 가격을 쓴다"로 읽히기 쉬워, `False` 를 주면 미조정 가격으로 돌 것이라 기대하는 호출자를 오도한다. 실제 가격 테이블 선택은 호출자가 `prices` 를 어떻게 읽었느냐로만 정해진다.
- `signal_panel` 필드가 DataFrame 이라 dataclass 가 생성한 `__eq__` 로 두 설정을 비교하면 DataFrame 의 진리값 모호성으로 `ValueError` 가 난다. 설정 비교를 하는 곳은 없다.

### `_run_cross_sectional` (57–70행)

- 패널을 팔 밖에서 한 번 만든다. 모든 팔이 같은 신호와 같은 `age` 를 공유하므로 팔 사이에 다른 신호를 쓸 수 없다(설계상 의도).
- `shares` 인자(57행)는 받지만 쓰지 않는다. `run_recipe` 도 그대로 넘기기만 한다(73, 80행).
- 진입 규약은 `rank_tilt_backtest` 의 `t+1` 이다. 청산일 생존 조건(`krx_quant_core/backtest/crosssectional.py:91`)도 그대로 따른다(`sim_crosssectional.py.md` #1).
- 표는 `summary["n"]` 등을 무조건 읽는다. 빈 요약에도 이 다섯 키는 있으므로(`krx_quant_core/stats/metrics.py:99-101`) 안전하다.

### `run_recipe` (73–81행)

docstring 의 반환 설명("verdicts")은 판정이 아니라 요약 dict 다. 이름만의 문제다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/engine/recipe.py:50` | `ExperimentConfig.adjust` 는 읽는 곳이 없는 죽은 필드다. 이름이 분할조정 선택처럼 보여 `adjust=False` 가 미조정 가격으로 돌 것이라는 오해를 부른다. 같은 파일이 `ArmSpec.kind` 를 같은 이유로 지웠다(30–32행). | 필드를 지운다. 남겨야 하면 `False` 일 때 오류를 낸다. |
| 2 | Low | `src/swing_it/engine/recipe.py:57`, `:73` | `shares` 인자가 받기만 하고 쓰이지 않는다. | 지우거나 시총 띠 패러다임이 생길 때 넣는다. |
| 3 | Info | `src/swing_it/engine/recipe.py:65` | `backtest_kwargs` 에 `age` 가 있으면 중복 키워드 `TypeError`. 그 밖의 키 검증도 없다. | `inspect.signature` 로 허용 키를 검사해 설정 단계에서 실패시킨다. |

## 7. 테스트 커버리지

`tests/test_engine_recipe.py`(115줄, 4개):
- `test_cross_sectional_recipe_matches_direct_call`(52): 레시피 요약이 직접 호출과 바이트 동일(`np.testing.assert_equal`).
- `test_cross_sectional_recipe_multi_arm_surprise_filter_sweep`(68): 여러 팔·순서·직접 호출 동일.
- `test_signal_panel_overrides_earnings_yoy`(83): `signal_panel` 경로.
- `test_unknown_experiment_type_raises`(107): `ValueError`.

`examples/pead_sweep_via_recipe.py` 는 합성 데이터로 `fresh_days` 스윕을 보이는 수용 데모다(테스트가 아님).

덮지 않는 경로: `adjust` 의 무효과(#1), 잘못된 kwargs, `signal_panel` + `fresh_days>0`(모든 신호가 사라짐, `panels.py.md` #2).
