# `src/swing_it/validation/sensitivity.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 114줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파라미터 민감도 스윕이다. 고원(강건)과 스파이크(과최적)를 구분하려는 것이다. 독스트링(1~17줄)에 따르면 `research/bo_validate.py`
(`run_sensitivity`, `run_explore`, 추출과 함께 삭제)에서 신호 배선을 떼어 냈다.

방법은 한 번에 하나씩 흔드는 것(one-at-a-time)이다. 중심 파라미터 세트를 고정하고, 파라미터 하나만 격자를 따라 움직이며 TRAIN 대 OOS 지표의
모양을 읽는다.
- 중심 주변이 **고원**(이웃 값도 중심과 비슷)이면 엣지가 그 정확한 값에 달려 있지 않다. 강건하다.
- **스파이크**(중심만 높고 이웃이 무너짐)면 칼날 위 과최적이다.

진입점 두 개:
- `sensitivity_table`: 진입일 경계 하나로 TRAIN 대 OOS(분할 기준).
- `oos_sensitivity`: 워크포워드 OOS(흔든 값마다 폴드 평균 지표 하나). `walkforward.oos_fixed` 재사용.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `Simulate` | 타입 별칭 | `Callable[[dict], tuple[ndarray, ndarray]]` | — | 28 |
| `sensitivity_table` | 함수 | `(simulate: Simulate, center: dict, grids: dict[str, list], *, split: str=TRAIN_HI, stat: Callable[[ndarray], dict]=_default_stat) → list[dict]` | `KeyError`(grid 이름이 center 에 없음) | 48 |
| `oos_sensitivity` | 함수 | `(simulate, center, grids, *, folds=FOLDS, stat: Callable[[ndarray], float] \| None=None) → list[dict]` | 같음 | 82 |

비공개:
- `_default_stat(rets) → dict{expectancy, n, payoff}` (31줄) — 유한 수익의 건당 기대값, 표본 수, 손익비(평균 이익 / 평균 손실 절댓값).
- `_is_center(v, cv) → bool` (41줄) — float 이면 `|v−cv| < 1e−6`, 아니면 `==`.

## 3. 데이터 흐름

**입력**
- `simulate(params) → (returns, entry_dates)`: `optimization` 과 같은 규약. 예: `research/experiments/contrarian_validate.py:60`
  `make_sim(prices, flow, cache)`.
- `center`: 중심 파라미터 dict. `grids`: 파라미터 이름 → 시험할 값 목록.
- `split`: ISO 날짜(기본 `TRAIN_HI = "2022-01-01"`). `folds`: 기본 동결 `FOLDS`(6폴드, OOS 2020~2026).

**처리**
1. `sensitivity_table`(63~79줄): 이름마다, 값마다 `p = dict(center); p[name] = v` 로 `simulate(p)` 를 돈다. `split_stats(hi=split)`(TRAIN)과
   `split_stats(lo=split)`(OOS)를 `stat` 에 넣는다.
2. `oos_sensitivity`(97~114줄): 같은 흔들기를 하고, `oos_fixed(folds, simulate, p, stat=…)` 로 폴드별 OOS 지표 배열을 얻는다(시뮬레이션은 한 번,
   폴드별 진입일 슬라이스). 평균(`nanmean`), 양수 폴드 수, 폴드 수, 원 배열을 기록한다.

**출력**
- `sensitivity_table`: 행 리스트 `{"param", "value", "is_center", "train": dict, "oos": dict}`. 길이 = 격자 크기 합.
- `oos_sensitivity`: 행 리스트 `{"param", "value", "is_center", "oos_mean", "n_pos", "n_folds", "folds": ndarray}`.
- 부수효과 없음(시뮬레이터 부수효과 제외).

```
center ─┬─ for (name, vals) in grids:
        │     for v in vals: p = center | {name: v}
        │        simulate(p) → (rets, edates)
        ├─ sensitivity_table: split_stats(<split), split_stats(≥split) → stat → {train, oos}
        └─ oos_sensitivity : oos_fixed(FOLDS) → [fold stat] → mean, n_pos, n_folds
```

## 4. 의존 관계

- import: `typing.Callable`, `numpy`, 내부 `.optimization`(`TRAIN_HI`, `split_stats`), `.walkforward`(`FOLDS`, `oos_fixed`).
- 이 파일을 쓰는 곳(grep `validation.sensitivity` 1건 + 패키지 표면):
  - `research/experiments/contrarian_validate.py:24` — `sensitivity_table`(60줄), `oos_sensitivity`(84, 100줄)
  - `src/swing_it/validation/__init__.py:34` — 재수출
  - `tests/test_validation_wf.py:14` — 패키지 표면으로 `sensitivity_table` import(`test_sensitivity_table_shape`, 182줄)

## 5. 함수별 심층 리뷰

### `_default_stat` (31~38줄)
- 손익비 = 평균 이익 / |평균 손실|. 이익 또는 손실이 하나도 없으면 NaN 이다. 0 수익은 양쪽 어디에도 들어가지 않는다.
- `len(rets) == 0` 이면 `r = rets`(빈 배열)이고 `n=0` 경로로 간다. 정상이다.
- core `rdist`(`krx_quant_core.stats.cv:216`)와 같은 손익비 정의를 중복 구현한다(Info). `CLAUDE.md` 의 보고 원칙("승률이 아니라 손익비·기대값")에 맞는
  지표 구성이다. 승률은 내지 않는다.

### `_is_center` (41~45줄)
- 한쪽이 float 이면 근사 비교다. 문자열·None 같은 비수치 값과 float 이 섞이면 `abs(v − cv)` 에서 `TypeError` 다. 범주형 파라미터를 흔들 때 중심이 float 이면
  터진다(발견 #3).
- 상대 오차가 아니라 절대 오차 1e−6 이다. 아주 작은 스케일(1e−7 단위) 파라미터면 모든 값이 중심으로 판정된다. 실사용 범위에서는 문제없다.

### `sensitivity_table` (48~79줄)
- **분할 누출(발견 #1)**: TRAIN/OOS 를 진입일 하나로 자른다. `split` 직전 진입·직후 청산 거래가 TRAIN 쪽에 들어간다. `optimization.make_objective` 와 같은
  성질이다. 민감도 표는 판정이 아니라 서술이라 영향은 작다. 다만 TRAIN 대 OOS 모양 비교에서 경계 근처 거래가 양쪽 해석을 흐린다.
- **TRAIN 지표로 고원을 읽는 위험**: 중심 `center` 가 TRAIN BO 로 골라졌다면(`contrarian_validate.py:59-60` 의 `best`), TRAIN 열은 정의상 중심에서 높다.
  고원/스파이크 판독은 OOS 열로 해야 한다. 함수는 이를 강제하지 않는다(서술 도구라 정당).
- 격자 값마다 `simulate` 를 한 번씩 돈다. 비용은 격자 크기 합에 비례한다.

### `oos_sensitivity` (82~114줄)
- `oos_fixed` 는 파라미터를 고정한 채 폴드별 TEST 창을 슬라이스한다. 재최적화는 없다. 독스트링 92~93줄의 "서술(최적화 아님)"과 맞다.
- **NaN 폴드 계산(발견 #2)**: `n_pos = nansum(arr > 0)` 는 NaN 폴드를 음수 쪽(False)으로 센다. `n_folds = len(arr)` 는 NaN 폴드를 포함한다.
  거래가 없어 NaN 인 폴드가 있으면 "6 중 3 양수"처럼 보이지만 실제로는 "유효 4 중 3"이다. 반대로 `oos_mean` 은 `nanmean` 이라 유효 폴드만 평균한다.
  세 숫자의 분모가 서로 다르다.
- **봉인 구간**: 기본 `folds=FOLDS` 의 폴드 5·6(2024, 2025~26) OOS 는 봉인 소모·오염 구간이다(`CLAUDE.md`). 폴드 평균에 그대로 들어간다(Info).
- `stat` 기본은 core `_expectancy`(건당 평균)다. `kw` 로 넘겨 기본을 유지한다(97줄).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/validation/sensitivity.py:70-71` | TRAIN/OOS 를 진입일 하나로 나눠 경계를 넘는 보유 거래가 TRAIN 에 남는다(purge 없음). 서술 도구라 영향은 작다. | `optimization` 쪽 purge 인자를 도입할 때 같이 받는다. |
| 2 | Low | `src/swing_it/validation/sensitivity.py:109-111` | `oos_mean` 은 유효 폴드만, `n_pos` 는 NaN 을 비양수로, `n_folds` 는 NaN 포함으로 센다. 분모가 셋 다 다르다. | `n_valid = isfinite(arr).sum()` 을 추가하고 `n_pos/n_valid` 로 보고한다. |
| 3 | Low | `src/swing_it/validation/sensitivity.py:43-44` | `_is_center` 가 float 과 비수치 값을 섞으면 `TypeError`. 범주형 파라미터 스윕에서 터진다. | 수치형일 때만 근사 비교하고, 나머지는 `==`. |
| 4 | Info | `src/swing_it/validation/sensitivity.py:28` | `Simulate` 를 `optimization.py:38`, core `cv.Simulate` 와 세 번 정의한다. | 한 곳(core)에서 import 한다. |

## 7. 테스트 커버리지

- `tests/test_validation_wf.py:182` `test_sensitivity_table_shape`: 행 수 = 격자 크기 합, `is_center` 표시, train/oos dict 구조.

덮지 않는 경로:
- `oos_sensitivity` 전체(테스트에서 호출 없음, grep).
- `_default_stat` 의 손익비 NaN 경로(이익 또는 손실 없음).
- `_is_center` 의 비수치 값.
