# `src/swing_it/validation/walkforward.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 53줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> 재수출 대상 `krx_quant_core.stats.cv` 는 `uv.lock` 에 고정된 `krx-quant-core==0.7.0` 설치본
> (`~/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/stats/cv.py`, 296줄)을 읽고 그 줄 번호로 인용한다(이하 `cv.py:N`).

## 1. 역할

워크포워드 검증 표면이다. 수학(폴드, no-lookahead 슬라이스, purge/embargo, 폴드 일관성)은 krx-quant-core 로 옮겨졌고 이 파일은 그것을 재수출한다
(독스트링 1~4줄, "numerically identical"). swing-it 에 남은 것은 수학이 아니라 연구 규율이다(4~12줄).

1. **폴드는 동결 기본값이지 실험별 손잡이가 아니다.** `FOLDS` 는 `rolling_folds()` 로 한 번 만들어 공유한다. 실험마다 바꿀 수 있는 폴드 설정은
   fold-shopping(OOS 숫자가 좋아 보일 때까지 창을 조용히 넓히거나 옮기는 것)을 부른다.
2. **TRAIN 에서만 적합, OOS 에서만 평가.** `walk_forward` 는 `[train_lo, train_hi)` 에서 적합하고 `[test_lo, test_hi)` 에서 평가한다. `train_hi <= test_lo`.

core 독스트링(`cv.py:7-10`)은 `FOLDS` 를 일부러 옮기지 않았다고 적는다. 동결값은 그 규율을 지키는 레포가 들고 있어야 한다는 이유다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `FOLDS` | 상수 `tuple[Fold, ...]` | `rolling_folds()` — 6폴드(아래 표) | — | 53 |
| `Fold` | NamedTuple | `(train_lo: str, train_hi: str, test_lo: str, test_hi: str)` | — | 재수출(`cv.py:48`) |
| `FoldMask` | NamedTuple | `(train: ndarray[bool], test: ndarray[bool])` | — | 재수출(`cv.py:105`) |
| `Simulate` | 타입 별칭 | `Callable[[dict], tuple[ndarray, ndarray]]` | — | 재수출(`cv.py:45`) |
| `rolling_folds` | 함수 | `(*, first_test_year=2020, last_test_year=2025, train_years=3, test_years=1, final_test_hi="2027-01-01") → tuple[Fold, ...]` | — | 재수출(`cv.py:59`) |
| `entry_mask` | 함수 | `(edates: ndarray, lo=None, hi=None) → ndarray[bool]` — `[lo, hi)` | — | 재수출(`cv.py:90`) |
| `slice_by_entry` | 함수 | `(rets, edates, lo=None, hi=None) → ndarray` | — | 재수출(`cv.py:100`) |
| `resolve_exit_dates` | 함수 | `(entry_dates, *, exit_dates=None, max_hold=None) → ndarray[datetime64[D]]` | `ValueError`(둘 다 지정, 음수 `max_hold`) | 재수출(`cv.py:115`) |
| `purge_embargo` | 함수 | `(entry_dates, fold, *, exit_dates=None, max_hold=None, embargo_days: int=0) → FoldMask` | `ValueError`(음수 embargo) | 재수출(`cv.py:136`) |
| `oos_fixed` | 함수 | `(folds, simulate: Simulate, params: dict, *, stat=_expectancy) → ndarray` | — | 재수출(`cv.py:176`) |
| `walk_forward` | 함수 | `(folds, simulate: Simulate, fit: Callable[[str, str], dict], *, stat=_expectancy) → list[dict]` | — | 재수출(`cv.py:191`) |
| `rdist` | 함수 | `(R: ndarray) → dict{n, expR, tail3, payoff}` | — | 재수출(`cv.py:216`) |
| `fold_slices` | 함수 | `(entry, feature, value, fold, frac: float, *, min_train=40, exit_dates=None, max_hold=None, embargo_days=0) → tuple \| None` | — | 재수출(`cv.py:225`) |
| `fold_consistency` | 함수 | `(entry, feature, value, folds, frac, *, min_train=40, min_sel=15, exit_dates=None, max_hold=None, embargo_days=0) → dict{valid, bent, rows}` | — | 재수출(`cv.py:258`) |
| `_expectancy` | 함수(밑줄) | `(rets) → float` — 유한 수익 평균, 비면 NaN | — | 재수출(`cv.py:84`), `__all__` 에 포함(39줄) |

동결 `FOLDS`(core 기본 인자, `tests/test_validation_wf.py:29-36` `FROZEN` 이 고정):

| # | TRAIN | TEST(OOS) |
|---|---|---|
| 1 | 2017-01-01 ~ 2020-01-01 | 2020-01-01 ~ 2021-01-01 |
| 2 | 2018-01-01 ~ 2021-01-01 | 2021-01-01 ~ 2022-01-01 |
| 3 | 2019-01-01 ~ 2022-01-01 | 2022-01-01 ~ 2023-01-01 |
| 4 | 2020-01-01 ~ 2023-01-01 | 2023-01-01 ~ 2024-01-01 |
| 5 | 2021-01-01 ~ 2024-01-01 | 2024-01-01 ~ 2025-01-01 |
| 6 | 2022-01-01 ~ 2025-01-01 | 2025-01-01 ~ 2027-01-01 (잔여 데이터 흡수) |

## 3. 데이터 흐름

**입력**
- 거래 배열: `rets`(float 수익 또는 R), `edates`(진입일, ISO 문자열 배열. 사전식 비교 = 시간 비교, `cv.py:19`).
- purge 용: `exit_dates`(명시적 청산일) 또는 `max_hold`(**달력일** 보유 상한, `cv.py:120-121`).
- `simulate(params)`, `fit(train_lo, train_hi)` 콜러블.

**처리**
1. 모듈 로드 시 `FOLDS = rolling_folds()`(53줄).
2. `entry_mask`(`cv.py:90-97`): `edates >= lo` ∧ `edates < hi`.
3. `purge_embargo`(`cv.py:136-173`):
   - `train = entry_mask(train_lo, train_hi)`, `test = entry_mask(test_lo, test_hi)`.
   - **PURGE**: `exits >= test_lo` 인 TRAIN 거래 제거(165줄). `exits` 는 `resolve_exit_dates` 결과다. 둘 다 없으면 청산 = 진입이라 purge 가 퇴화한다(`cv.py:123, 133`).
   - **EMBARGO**: `[test_lo − embargo_days, test_lo)` 진입 TRAIN 거래 제거(168~171줄).
   - TEST 마스크는 절대 줄이지 않는다(`cv.py:153`).
4. `oos_fixed`(`cv.py:176-188`): `simulate(params)` 한 번 → 폴드별 TEST 진입 슬라이스 → `stat`.
5. `walk_forward`(`cv.py:191-213`): 폴드마다 `fit(train_lo, train_hi)` → `simulate(params)` → IS(`[train_lo, train_hi)`)·OOS 슬라이스 → `stat`.
   **purge 인자가 없다.**
6. `fold_slices`(`cv.py:225-255`): `purge_embargo` 로 TRAIN/TEST 마스크 → TRAIN 에서 `feature` 의 `(1−frac)` 분위 θ 학습 → TEST 에서 `feature ≥ θ` 선별.
7. `fold_consistency`(`cv.py:258-296`): 폴드마다 `fold_slices` → base 대 선별 `rdist` 기대값R 비교 → `valid`, `bent` 카운트.

**출력**
- 마스크·슬라이스 배열, 폴드별 지표 배열·레코드 리스트, 폴드 일관성 dict.
- 부수효과 없음(모듈 로드 시 `FOLDS` 계산뿐).

```
FOLDS = rolling_folds()  (6폴드, train 3y → test 1y, 마지막 test 는 2027-01-01 까지)
           │
(rets, entry_dates[, exit_dates|max_hold]) ─┬─ entry_mask / slice_by_entry : [lo, hi) 진입 기준
                                            ├─ purge_embargo : TRAIN − {exit ≥ test_lo} − {entry ∈ [test_lo−E, test_lo)}
                                            │                  TEST 불변
                                            ├─ fold_slices → fold_consistency  (purge opt-in 배선됨)
                                            ├─ oos_fixed      : 고정 params, TEST 슬라이스만
                                            └─ walk_forward   : fit(train_lo, train_hi) → IS/OOS 슬라이스  (purge 배선 없음)
```

## 4. 의존 관계

- import: `krx_quant_core.stats.cv`(17~32줄)만. 버전은 `uv.lock` 의 `krx-quant-core==0.7.0`.
- 이 파일을 쓰는 곳(grep `validation.walkforward`, 9건 + 내부):
  - `research/experiments/pead_gate.py:30` — `FOLDS`(78줄)
  - `research/experiments/prop_gate.py:43` — `FOLDS`, `_expectancy`, `entry_mask`(74, 192, 239줄)
  - `research/experiments/contrarian_selective.py:22` — `FOLDS`, `fold_consistency`(44, 75줄, **purge 인자 없음**)
  - `research/experiments/slippage_check.py:25` — `FOLDS`, `fold_slices`(purge opt-in 사용, `PURGE_MAX_HOLD_DAYS = 90`, 71~90줄)
  - `research/experiments/contrarian_validate.py:25` — `FOLDS`
  - `research/experiments/prop_feasibility.py:49` — `FOLDS`
  - `scripts/make_hero.py:25` — `FOLDS`, `entry_mask`
  - 내부: `src/swing_it/validation/sensitivity.py:26`(`FOLDS`, `oos_fixed`), `src/swing_it/validation/__init__.py:42`
  - 테스트: `tests/test_validation_wf.py:14`(패키지 표면)

## 5. 함수별 심층 리뷰

### 재수출 구조
- 이 파일의 동작은 설치된 core 버전에 달려 있다. "numerically identical"은 옮길 당시의 주장이다. `tests/test_validation_wf.py` 의
  `test_rolling_folds_reproduces_frozen_set`(39줄)·`test_purge_embargo_default_reproduces_entry_mask`(170줄)가 회귀를 지킨다. core 를 올릴 때
  이 테스트가 같은 숫자를 보장하는 유일한 장치다.
- `__all__` 에 밑줄 이름 `_expectancy` 가 있다(39줄). `prop_gate.py:43` 이 실제로 쓴다. 공개 이름으로 바꾸는 것이 관례에 맞다(Info).

### `FOLDS` (53줄)
- **fold-shopping 방지**: 모듈 상수이고 튜플(불변)이다. 실험이 다른 폴드를 쓰려면 `rolling_folds(...)` 를 직접 불러야 하므로 눈에 띈다.
- **봉인·오염 구간(발견 #3)**: 폴드 5 의 TEST(2024)와 폴드 6 의 TEST(2025~2026)는 `CLAUDE.md` 의 봉인 소모 구간(2024-01~, "오염, 증거 아님")이다.
  폴드 6 은 2026-09-14 이후 애프터마켓 오염 일봉 구간까지 덮는다(`final_test_hi="2027-01-01"`). 동결 기본값이 이 두 사실을 담고 있지 않다.
  `prop_feasibility.py:30-32`(R2)는 또 다른 겹침을 스스로 적는다. 폴드 1·2 의 TEST(2020·2021)는 전역 `TRAIN_HI = 2022-01-01` 의 TRAIN 안에 있어
  깨끗한 OOS 가 아니다.
- 동결은 폴드 경계만 고정한다. 폴드별 결과를 합치는 방법(평균, 양수 개수, 유효 폴드 정의)은 호출자마다 다르다.

### `purge_embargo` (`cv.py:136-173`)
- **purge 정의**: `exit >= test_lo` 인 TRAIN 거래를 지운다. AFML §7.4 의 "TEST 라벨 구간과 겹치는 TRAIN 라벨 제거"를 전진 폴드 기하(TRAIN 이 TEST 앞)에
  맞춘 형태다. TRAIN 뒤에 또 TRAIN 이 오는 K-fold 기하는 아니므로 이것으로 충분하다.
- **embargo**: `[test_lo − E, test_lo)` 진입 TRAIN 제거다. AFML 원래 embargo 는 TEST **뒤**의 TRAIN 을 지운다(TEST 가 TRAIN 앞에 오는 K-fold 의 경우).
  전진 기하에서는 의미가 다르다. 사실상 "고정 보유 기간 근사 purge"다. 독스트링(`cv.py:150-151`)이 "대칭형"이라고 밝힌다.
- **달력일 근사**: `max_hold` 는 달력일이다. 거래일 보유 상한을 쓰는 호출자는 넉넉히 올려야 한다. `slippage_check.py:71-74` 가 60 거래일을 90 달력일로
  올린 예다(주석 "상향 근사가 보수적인 방향").
- **기본 무개입**: `exit_dates`·`max_hold` 없고 `embargo_days=0` 이면 `entry_mask` 와 정확히 같다. 발표 수치 보존을 위한 opt-in 설계다.
- TEST 는 줄이지 않는다. OOS 지표 정의가 purge 여부와 무관하게 같다.

### `walk_forward` (`cv.py:191-213`) — purge 경로 부재 (발견 #1)
- `fit(train_lo, train_hi)` 에는 날짜 경계만 간다. purge 는 `fit` 이 알아서 해야 한다. 이 패키지의 기본 `fit` 후보인 `optimization.mini_bo` 는 purge 인자가 없다
  (`optimization.py.md` 발견 #1). 같은 패키지 안에서 `fold_slices` 경로만 purge 가 배선돼 있고, BO 워크포워드 경로는 배선이 없다.
- IS 지표(`"is"`)도 `[train_lo, train_hi)` 진입 슬라이스라 경계 넘는 거래를 포함한다. IS≫OOS 과최적 판독(`cv.py:200`)의 IS 쪽이 약간 부풀 수 있다.
- **같은 `simulate` 가 전 기간을 돈다**: `fit` 이 고른 `params` 로 전 기간 시뮬레이션 뒤 슬라이스한다. 시뮬레이터 상태(포지션 한도, 자본 경로)가 TRAIN 구간
  거래에 의존하면 TEST 첫 거래가 TRAIN 상태를 물려받는다. 거래 독립 시뮬레이터 전제다.

### `fold_slices` / `fold_consistency` (`cv.py:225-296`)
- θ 를 TRAIN 에서 학습하므로 purge 가 필요한 자리라고 core 독스트링(`cv.py:239-241`)이 밝힌다. 그러나 기본은 opt-in 이다.
- 실제 호출 중 `contrarian_selective.py:44, 75` 는 purge 인자 없이 부른다. `slippage_check.py:87-90` 만 `purge=True` 분기에서 `max_hold=90` 을 넘긴다.
  `tests/test_validation_wf.py` 의 `_purge_fixture` 위 주석(205~207줄)이 "purge_embargo 는 오래 전부터 있었지만 아무 러너도 호출하지 않았다(GUARDRAILS §4 공백 1)"라고
  적는다. 공백은 일부만 메워졌다(발견 #2).
- `min_sel` 미만 폴드는 `sparse` 로 무효 처리된다. `valid` 분모가 폴드마다 다르다. `bent/valid` 비율을 보고할 때 `valid` 를 함께 적어야 한다.
- `np.quantile(feature[tr], 1−frac)` 의 θ 는 TRAIN 분포에서만 나온다. TEST 에 그대로 적용하므로 look-ahead 는 없다. `feature` 자체가 진입 시점에 알 수 있는
  값인지는 호출자 책임이다.

### `oos_fixed` (`cv.py:176-188`)
- 파라미터 고정, 재최적화 없음. 시뮬레이션 한 번, 폴드별 TEST 슬라이스. purge 는 필요 없다(적합이 없으므로).
- 폴드 6 TEST 상한이 2027-01-01 이라 데이터 끝까지 다 들어간다. `simulate` 가 2026-09-14 이후 오염 일봉을 쓰면 그대로 폴드 6 에 섞인다.

### `resolve_exit_dates` (`cv.py:115-133`)
- `exit_dates` 를 `datetime64[D]` 로 바꾼다. NaN/None 이 섞이면 NaT 가 되고, `NaT >= test_lo` 는 False 라 **purge 되지 않는다**. 미청산(데이터 끝까지 보유) 거래를
  NaN 청산일로 표시하는 시뮬레이터라면 가장 오래 보유한 거래가 purge 를 빠져나간다(발견 #4, 확인 필요: 호출자 청산일 표기 규약).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/validation/walkforward.py:31` (`cv.py:191-213`) | `walk_forward` 에 purge/embargo 배선이 없고, 이 패키지의 BO 적합기(`optimization.mini_bo`)도 purge 인자가 없다. BO 워크포워드(`research/experiments/contrarian_validate.py:116-120`)의 TRAIN 에 OOS 에서 실현되는 거래가 섞인다. | `walk_forward`·`mini_bo` 에 `exit_dates`/`max_hold`/`embargo_days` 를 받아 `purge_embargo` 마스크로 TRAIN 을 정의한다(core 변경 필요). 기본값은 무개입으로 발표 수치를 보존한다. |
| 2 | Medium | `src/swing_it/validation/walkforward.py:22` (`cv.py:225-296`) | `fold_slices`·`fold_consistency` 의 purge 가 opt-in 이다. `research/experiments/contrarian_selective.py:44, 75` 는 purge 없이 θ 를 학습한다. GUARDRAILS §4 공백 1(테스트 주석 `tests/test_validation_wf.py:205-207`)이 일부만 메워졌다. | 새 러너는 purge 인자를 필수로 받게 하는 얇은 래퍼(`fold_consistency_purged`)를 swing-it 에 두거나, 가드레일 린트에 "`fold_consistency`/`fold_slices` 호출은 `max_hold` 또는 `exit_dates` 필수"를 추가한다. |
| 3 | Info | `src/swing_it/validation/walkforward.py:52-53` | 동결 `FOLDS` 의 폴드 5·6 TEST(2024~2026)는 봉인 소모·오염 구간이고, 폴드 6 은 2026-09-14 이후 애프터마켓 오염 일봉까지 덮는다. 폴드 1·2 TEST 는 전역 `TRAIN_HI` 안이다(`research/experiments/prop_feasibility.py:30-32`). | `FOLDS` 옆 주석에 "폴드 5·6 OOS 는 오염(증거 아님), 2026-09-14 이후 일봉은 정규장 재구성 필요"를 적는다. 폴드 정의는 바꾸지 않는다(동결 규율). |
| 4 | Info | `cv.py:126-127, 165` | `exit_dates` 에 NaT(미청산)가 있으면 `NaT >= test_lo` 가 False 라 purge 에서 빠진다. 가장 오래 보유한 거래가 누출을 일으킬 수 있다(확인 필요: 호출자 표기 규약). | NaT 청산일은 `+inf`(데이터 끝)로 취급해 purge 한다. core 수정 사안이다. |
| 5 | Info | `src/swing_it/validation/walkforward.py:21, 39` | 밑줄 이름 `_expectancy` 를 `__all__` 로 공개하고 `research/experiments/prop_gate.py:43` 이 쓴다. | core 에 공개 이름(`expectancy`)을 두고 그것을 재수출한다. |

## 7. 테스트 커버리지

`tests/test_validation_wf.py`(257줄):
- `test_rolling_folds_reproduces_frozen_set`(39줄): `FOLDS == FROZEN` 6폴드 회귀 고정.
- `test_rolling_folds_generalizes`(47줄).
- `test_fold_split_is_no_lookahead`(57줄): TRAIN 진입 < 경계, TEST 진입 ≥ 경계, 겹침 0.
- `test_slice_by_entry_matches_mask`(74줄).
- `test_fold_slices_learns_theta_on_train_only`(95줄).
- `test_oos_fixed_evaluates_each_fold_test_window`(115줄).
- `test_purge_removes_boundary_straddling_train_trade`(130줄), `test_embargo_drops_train_trades_in_pre_test_buffer`(152줄),
  `test_purge_embargo_default_reproduces_entry_mask`(170줄).
- `test_fold_slices_purges_labels_that_spill_into_test`(222줄), `test_fold_slices_purge_never_shrinks_the_test_slice`(233줄),
  `test_fold_slices_without_purge_args_is_unchanged`(242줄), `test_fold_consistency_forwards_purge_args`(253줄).

덮지 않는 경로:
- `walk_forward`(테스트에서 호출 없음, grep).
- `exit_dates` 에 NaT 가 섞인 purge(발견 #4).
- core 버전 변경 시 `fold_consistency`·`rdist` 수치 회귀(폴드 집합과 purge 기본값만 고정돼 있다).
