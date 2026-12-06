# `src/swing_it/validation/optimization.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 133줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

강건 목적함수를 쓰는 베이지안 최적화(BO)다. 독스트링(1~25줄)은 이 모듈을 "과최적 방지의 핵심"이라 부른다. `research/bo_optimize.py`
(추출과 함께 삭제, git 이력에만 있음)에서 신호 배선을 떼어 냈다. 입력은 `simulate(params) -> (returns, entry_dates)` 콜러블, 탐색 공간
`space`, 진입일 기준 TRAIN 경계다.

설계 원칙(9~15줄):
- 목적함수는 TRAIN 원시 평균이 아니다. 건당 기대값의 **부트스트랩 2.5% 하단**(`_boot_lower`)이다. 운 좋은 우측 꼬리 몇 건이 평균을 부풀리는데,
  하단이 그 운을 깎는다. "This is sacred — never optimize the raw mean."
- TRAIN 만으로 적합한다(진입 < `train_hi`). OOS 는 목적함수에 닿지 않는다.
- 거래 수 하한 페널티는 거래 수에 단조이므로, BO 가 3건짜리 요행에 머물지 않고 유효 구간으로 올라가게 한다.

`optuna` 는 선택 의존성이라 `mini_bo` 안에서 지연 import 한다(17~18줄).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `TRAIN_HI` | 상수 `str` | `"2022-01-01"` — 진입일 < 이 날 = TRAIN, 이상 = OOS | — | 34 |
| `TRADE_FLOOR` | 상수 `int` | `150` — TRAIN 최소 거래 수 | — | 35 |
| `Simulate` | 타입 별칭 | `Callable[[dict], tuple[ndarray, ndarray]]` | — | 38 |
| `Space` | 문자열 별칭 | `"dict[str, tuple]"` — 이름 → (low, high) | — | 40 |
| `split_stats` | 함수 | `(rets, edates, lo=None, hi=None) → ndarray` — `[lo, hi)` 진입일 슬라이스 후 유한 수익 | — | 55 |
| `make_objective` | 함수 | `(simulate: Simulate, space: Space, *, train_lo=None, train_hi=TRAIN_HI, floor: int=TRADE_FLOOR, n_boot: int=1000, boot_seed: int=0) → Callable[[optuna.Trial], float]` | `simulate` 의 예외 | 78 |
| `mini_bo` | 함수 | `(simulate, space, train_lo, train_hi, *, n_trials: int=60, seed: int=0, floor: int=80, n_boot: int=1000) → tuple[dict, float]` | `ImportError`(optuna 없음) | 107 |

비공개(일부 공개 재수출):
- `_boot_lower(rets, *, n_boot=1000, seed=0) → float` (43줄) — 표본 < 5 이면 −1.0, 아니면 복원추출 평균 `n_boot` 개의 2.5 백분위.
  `validation/__init__.py:30` 에서 공개 재수출된다.
- `_suggest(trial, space) → dict` (67줄) — 두 경계가 모두 `int` 면 `suggest_int`, 아니면 `suggest_float`.

## 3. 데이터 흐름

**입력**
- `simulate(params)`: 호출자가 만든 콜러블이다. 반환은 `(returns: ndarray[float], entry_dates: ndarray)` 이고, `entry_dates` 는 ISO 문자열 배열이다
  (사전식 비교 = 시간 비교). 예: `research/experiments/contrarian_bo.py:49-55` `make_sim` → `simulate_fast(...)`(왕복 46bp 비용 포함 수익률).
- `space`: 예 `contrarian_bo.py:39-46` `{"window": (3, 20), "top_mom": (0.70, 0.95), …, "hold": (20, 90)}`.
- `train_lo`, `train_hi`: ISO 날짜 문자열.

**처리**
1. `make_objective` → `objective(trial)`(93~102줄):
   - `_suggest` 로 파라미터를 뽑는다.
   - `simulate(params)` 로 **전 기간** 거래를 만든다.
   - `split_stats(rets, edates, lo=train_lo, hi=train_hi)`: 진입일이 `[train_lo, train_hi)` 인 유한 수익만 남긴다.
   - `n < floor` 이면 `−1.0 + n/floor × 1e−3`(−1.0 ~ −0.999, n 에 단조)을 돌려준다.
   - 아니면 `n_train`·`exp_train` 을 trial 속성에 남기고 `_boot_lower(rt)` 를 돌려준다.
2. `mini_bo`(121~133줄): `optuna` 를 import 하고 로깅을 WARNING 으로 낮춘다. `TPESampler(seed)` 로 `direction="maximize"` 연구를 만들어
   `n_trials` 번 돌린다. `(best_params, best_value)` 를 돌려준다.
3. `_boot_lower`(43~52줄): `rng.choice(rets, size=(n_boot, n))` 평균 → 2.5 백분위.

**출력**
- `make_objective`: optuna 목적함수 콜러블.
- `mini_bo`: 최적 파라미터 dict 와 목적값(부트스트랩 하단 또는 페널티).
- 부수효과: optuna 전역 로깅 수준을 WARNING 으로 바꾼다(123줄, 프로세스 전체에 영향). 파일 쓰기는 없다.

```
trial ─_suggest(space)─> params ─simulate─> (rets, edates) 전 기간
                                    │ split_stats: entry ∈ [train_lo, train_hi), finite
                                    ▼
                         n < floor ? −1 + n/floor·1e−3
                                   : _boot_lower(rt)  (부트스트랩 평균의 2.5%)
                                    ▼
                      TPE(seed) maximize, n_trials → best_params
```

## 4. 의존 관계

- import: `typing.Callable`, `numpy`. 지연 import `optuna`(121줄).
- 이 파일을 쓰는 곳(grep `validation.optimization`, 12건):
  - `research/experiments/contrarian_bo.py:25` — `TRADE_FLOOR`, `TRAIN_HI`, `make_objective`
  - `research/experiments/contrarian_validate.py:23` — `TRAIN_HI`, `mini_bo`(118줄, 폴드마다 BO)
  - `TRAIN_HI` 만: `research/experiments/prop_gate.py:42`, `pead_concentrated_gate.py:63`, `contrarian_distribution.py:31`,
    `contrarian_selective.py:21`, `prop_feasibility.py:48`, `scripts/make_research_figures.py:41`, `scripts/make_hero.py:24`
  - 테스트: `tests/test_bo_optimize.py:14`
  - 패키지 내부: `src/swing_it/validation/sensitivity.py:25`(`TRAIN_HI`, `split_stats`), `src/swing_it/validation/__init__.py:26`

## 5. 함수별 심층 리뷰

### `_boot_lower` (43~52줄)
- 표본 < 5 → −1.0 센티넬이다. `make_objective` 에서는 `floor`(80~150)가 먼저 걸리므로 이 경로에 닿지 않는다(floor < 5 일 때만).
- NaN 을 거르지 않는다. 호출자가 `split_stats` 로 거른 뒤 넘긴다. 직접 호출하면서 NaN 을 넣으면 결과가 NaN 이다.
- 메모리: `n_boot × n` 배열이다. n=10,000 거래면 1,000만 float(80MB)다. 큰 표본에서는 무겁다.
- **같은 시드(0)를 모든 trial 에 쓴다**: 공통 난수라 trial 간 비교의 잡음이 줄어든다(좋은 선택). 다만 n 이 다르면 같은 시드라도 다른 추출이다.
- 2.5 백분위는 평균의 표본분포 하단이다. 거래 간 독립을 가정한다. 같은 날 여러 종목을 진입하는 신호(군집)에서는 실제 분산이 커서 하단이 덜
  보수적이다. 블록 부트스트랩이 아니다(Info).

### `split_stats` (55~64줄)
- 진입일 `[lo, hi)` 반열림이다. `entry_mask`(core)와 같은 의미다.
- 비교는 numpy 배열과 문자열 비교다. `edates` 가 ISO 문자열 배열이어야 한다.

### `make_objective` (78~104줄)
- **TRAIN 격리의 범위(발견 #1)**: 목적함수는 진입일이 TRAIN 안인 거래만 본다. 그러나 **청산일**은 보지 않는다. `train_hi` 직전에 진입해 보유가
  OOS 창 안까지 이어지는 거래의 수익은 OOS 기간의 가격으로 실현되는데 TRAIN 목적함수에 들어간다. AFML §7.4 의 라벨 누출이다. 같은 패키지에
  `purge_embargo`(core, `walkforward` 재수출)가 있지만 `make_objective`·`mini_bo` 에는 `exit_dates`/`max_hold` 인자가 없어 purge 를 걸 방법이
  없다. 실제 호출자 `contrarian_validate.py:118` 은 폴드마다 `mini_bo` 를 돌리고, 탐색 공간의 `hold` 는 20~90 일이다(`contrarian_bo.py:45`).
  TRAIN 3년 중 마지막 최대 90일 진입분의 수익이 OOS 첫 몇 달의 가격에 의존한다. 그 결과 OOS 초반에 잘 맞는 파라미터가 TRAIN 에서 유리해진다.
  누출 비중은 TRAIN 의 수 % 수준이지만, 독스트링이 "OOS never touches the objective"(13줄)라고 단언하는 것과는 다르다.
- **시뮬레이터가 전 기간을 돈다**: `simulate(params)` 는 TRAIN 경계를 모른다. 시뮬레이터 안에 횡단면 정규화·분위 문턱처럼 전 기간 통계를 쓰는 단계가
  있으면 OOS 정보가 TRAIN 신호에 섞인다. 이 모듈은 그것을 막지 못한다. 호출자 책임이다(독스트링에 명시 없음, 발견 #4).
- **페널티 값 범위**: `−1.0 + n/floor × 1e−3` 은 [−1.0, −0.999) 다. 유효 구간의 `_boot_lower` 가 −0.999 보다 낮으면 BO 는 거래 수가 모자란 영역을
  더 좋게 본다. 수익률(분수) 단위면 건당 평균 −99.9% 이하는 불가능하므로 문제가 없다. 그러나 `simulate` 가 R 배수를 돌려주면(손절 갭으로 −1R 미만
  가능) 나쁜 유효 구간이 페널티 영역보다 낮게 평가될 수 있다(발견 #3, 확인 필요: 현재 호출자 `contrarian_bo` 는 분수 수익률).
- `trial.set_user_attr` 는 유효 구간에서만 기록한다. 페널티 trial 의 `n_train` 은 없다.

### `mini_bo` (107~133줄)
- **하한 기본값 불일치(발견 #2)**: `mini_bo` 의 `floor` 기본은 80(115줄)이고, `make_objective`·모듈 상수 `TRADE_FLOOR` 는 150(35, 84줄)이다.
  같은 "TRAIN 최소 거래 수"가 진입점마다 다르다. 폴드 TRAIN(3년)과 전체 TRAIN(2017~2021 등) 길이 차이를 반영한 것일 수 있으나 주석이 없다.
- `seed` 는 TPE 샘플러에만 간다. 부트스트랩 시드는 `make_objective` 기본 0 고정이다(129줄에서 `boot_seed` 를 넘기지 않음).
- `optuna.logging.set_verbosity(WARNING)` 은 전역 부수효과다.
- `study.best_value` 가 페널티 값(< −0.99)이면 유효 구간을 못 찾은 것이다. 반환값을 검사하지 않고 그대로 OOS 평가로 넘어간다
  (`contrarian_validate.py:118-120`). 호출자가 확인해야 한다.

### `_suggest` (67~75줄)
- `isinstance(lo, int)` 는 `bool` 도 참이다. `(False, True)` 경계면 `suggest_int(0, 1)` 이 된다. 실사용 문제는 없다.
- 로그 스케일·범주형 파라미터는 지원하지 않는다.

### 상수 `TRAIN_HI = "2022-01-01"` (34줄)
- 진입일 기준 TRAIN/OOS 경계다. OOS(2022~)에는 2024-01~ 봉인 소모 구간이 들어간다(`CLAUDE.md`: 2024~26 숫자는 "오염, 증거 아님"). 이 상수를
  쓰는 7개 러너의 OOS 숫자를 읽을 때 이 사실을 함께 봐야 한다(Info).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/validation/optimization.py:93-102, 107-133` | BO 목적함수가 진입일로만 TRAIN 을 자르고 청산일을 보지 않는다. `train_hi` 직전 진입·OOS 안 청산 거래가 TRAIN 목적함수에 들어간다(라벨 누출). purge 인자가 없어 호출자가 막을 수도 없다. 실제 호출: `research/experiments/contrarian_validate.py:118`(hold 20~90일). 독스트링 13줄 "OOS never touches the objective"와 다르다. | `make_objective`·`mini_bo` 에 `exit_dates`/`max_hold`/`embargo_days` 를 받아 core `purge_embargo` 로 TRAIN 마스크를 만든다. `simulate` 가 청산일도 돌려주게 `Simulate` 규약을 넓힌다. 기본값은 무개입으로 두고 발표 수치를 보존한다. |
| 2 | Low | `src/swing_it/validation/optimization.py:35, 84, 115` | TRAIN 최소 거래 수 기본이 `make_objective`/`TRADE_FLOOR` 150, `mini_bo` 80 으로 다르다. 이유가 적혀 있지 않다. | 폴드 길이에 맞춘 의도면 상수(`FOLD_TRADE_FLOOR = 80`)로 빼고 주석을 단다. |
| 3 | Low | `src/swing_it/validation/optimization.py:98-99` | 페널티가 [−1.0, −0.999) 다. `simulate` 가 R 배수를 돌려주면 유효 구간 하단이 −1 아래로 갈 수 있어 BO 가 무효 영역을 선호할 수 있다(확인 필요, 현재 호출자는 분수 수익률). | 페널티를 유효 하단의 이론적 최소보다 확실히 낮은 값(예: `−1e6 + n`)으로 두거나, 단위 전제를 독스트링에 적는다. |
| 4 | Info | `src/swing_it/validation/optimization.py:95` | `simulate(params)` 가 전 기간을 돈다. 시뮬레이터 안의 전 기간 통계(정규화·분위)는 OOS 정보를 TRAIN 신호에 섞을 수 있다. 이 모듈은 막지 못한다. | 독스트링에 "`simulate` 는 각 날짜에서 그 날까지의 정보만 써야 한다"를 계약으로 적는다. |
| 5 | Info | `src/swing_it/validation/optimization.py:43-52` | 부트스트랩이 거래 독립을 가정한 단순 복원추출이다. 같은 날 군집 진입이 많으면 하단이 덜 보수적이다. | 필요하면 날짜 블록 부트스트랩 옵션을 둔다. |

## 7. 테스트 커버리지

`tests/test_bo_optimize.py`(85줄):
- `test_split_stats_train_test_isolation`(17줄): `[lo, hi)` 경계, 비유한 제거.
- `test_boot_lower_is_below_mean_and_guards_small`(29줄): 하단 < 평균, 표본 < 5 → −1.0.
- `test_objective_counts_train_only_not_oos`(61줄): OOS 거래가 목적함수 값을 바꾸지 않는다(진입일 기준).
- `test_objective_positive_region_on_train`(74줄).

`tests/test_validation_wf.py:86` `test_boot_lower_below_mean_and_small_guard`.

덮지 않는 경로:
- `mini_bo`(optuna 필요, 테스트에서 직접 호출 없음).
- TRAIN 진입·OOS 청산 거래의 누출(발견 #1). `test_objective_counts_train_only_not_oos` 는 진입일 기준 격리만 본다.
- 페널티 구간의 단조성(n 증가 → 값 증가).
