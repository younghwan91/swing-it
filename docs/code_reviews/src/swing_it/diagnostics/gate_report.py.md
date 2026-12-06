# `src/swing_it/diagnostics/gate_report.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 135줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

배포 준비도를 **숫자와 분포로만** 보고하는 REPORTER 다(docstring 1–14행). 보고하는 것은 다음과 같다.
- OOS 기대값 R 의 부트스트랩 신뢰구간
- 워크포워드 폴드 일관성 COUNT
- 괴물 의존도
- 최장 연패
- (비용 스윕이 있으면) 엣지가 죽는 비용
- (시행 수가 있으면) Deflated Sharpe·t-haircut

PASS/FAIL 이나 "monster<50%" 같은 하드코딩 임계값은 의도적으로 넣지 않는다. 확률적 데이터에 결정론적 판정을 박는 것 자체가 과최적
규칙이라는 이유다(7–10행, GUARDRAILS §8 "리포터-not-판정기 원칙", `docs/GUARDRAILS.md:305`).

다중검정 보정(DSR·PSR·t-haircut)과 부트스트랩 CI 의 정본은 krx-quant-core `stats.sharpe` 다. 세 레포가 같은 N 에서 같은 SR0 를
내야 비교가 성립하므로 여기서 다시 계산하지 않는다(22–25행 주석).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `gate_report` | 함수 | `(oos_R: np.ndarray, *, n_trials: int\|None=None, fold_expectancies: Sequence\|None=None, entry: np.ndarray\|None=None, monster_k: int=5, cost_curve: Mapping\|Sequence\|None=None, n_boot: int=2000, seed: int=0, ci: float=0.95) → dict` | 길이가 다르면 `entry` 정렬에서 `IndexError` | 78–135 |
| `deflated_sharpe` | 재수출 함수 | core `deflated_sharpe(sharpe, n_trials, n_obs, skew, kurtosis, *, sr_std=None) → dict` | — | 33 |
| `_bootstrap_ci` | 재수출 별칭(`__all__` 에 있음) | core `bootstrap_mean_ci(R, *, n_boot, seed, ci) → (lo, hi)` | — | 32 |
| `_deflation_block` | 재수출 별칭 | core `deflated_sharpe_from_sample(R, n_trials) → dict` | — | 34 |
| `_expected_max_sharpe_h0` | 재수출 별칭 | core `expected_max_sharpe_h0(n_trials, sr_std) → float` | — | 35 |
| `_prob_sharpe` | 재수출 별칭 | core `probabilistic_sharpe(...) → float` | — | 36 |
| `_t_haircut` | 재수출 별칭 | core `t_haircut(n_trials, *, alpha=0.05) → dict` | — | 37 |
| `NAN` | 상수 | `nan` | — | 52 |

비공개 헬퍼:
- `_cost_edge_dies(cost_curve)` (55–75) — 비용 오름차순으로 기대값이 처음 ≤ 0 이 되는 비용을 찾는다. 모두 생존이면 `None`, 유효 관측이
  하나도 없으면 `nan`.

## 3. 데이터 흐름

- 입력(대표 호출자 `research/experiments/prop_gate.py:249-258`):
  - `oos_R` — 기준 비용을 뺀 OOS 트레이드 R. 이미 `r_multiples` 로 비유한 값이 빠졌다.
  - `entry` — 그와 1:1 로 맞춘 진입일(`entry[oos_mask & fin_all]`).
  - `fold_expectancies` — 폴드별 기대값. 빈 폴드는 core `_expectancy` 가 NaN 으로 준다.
  - `cost_curve` — `{비용: OOS 기대값}`.
  - `n_trials` — 원장에서 센 시행 수.
- 처리(114–135):
  1. `R = oos_R[isfinite]`, `n` 을 센다.
  2. `expectancy_R` = 평균(빈 표본이면 NaN).
  3. `expectancy_ci` = core i.i.d. 부트스트랩(`seed` 고정, 표본 < 2 면 NaN 쌍).
  4. `monster_share(R, k)` = 상위 k 합 / 총합(총합 0 이면 NaN).
  5. `max_loss_streak(oos_R, entry=entry)` — **필터하지 않은** `oos_R` 를 넘긴다. core 가 `entry` 로 먼저 정렬한 뒤 비유한 값을 빼므로
     진입일과의 정렬이 유지된다.
  6. `n_trials ≥ 1` 이면 `deflation` 블록(core `deflated_sharpe_from_sample`: Sharpe = mean/std(ddof=1), 왜도·첨도는 모집단, std<1e-12 면 NaN).
  7. 폴드가 있으면 `{n_folds, n_positive=(fe>0).sum(), fold_expectancies}`.
  8. 비용 곡선이 있으면 `cost_edge_dies`.
- 출력: dict(파이썬 스칼라와 튜플·목록). bool 판정 키는 없다(`tests/test_diagnostics_rdist.py:189`, `tests/test_gate_deflation.py:106`).
  부수효과는 없다.

```
oos_R ─isfinite─▶ R ─┬▶ mean ─▶ expectancy_R
                     ├▶ core bootstrap_mean_ci(seed) ─▶ expectancy_ci
                     ├▶ core monster_share(k) ─▶ monster_share
oos_R + entry ───────┼▶ core max_loss_streak(정렬→필터) ─▶ max_loss_streak
n_trials ────────────┼▶ core deflated_sharpe_from_sample ─▶ deflation{SR, SR0, DSR, PSR, t_haircut}
fold_expectancies ───┼▶ count(>0) ─▶ fold_consistency
cost_curve ──────────┘▶ _cost_edge_dies ─▶ cost_edge_dies (비용 | None | nan)
```

## 4. 의존 관계

- import: `numpy`, `collections.abc`, core `krx_quant_core.stats.sharpe`(32–37), 내부 `.fragility`(39, 다시 core 재수출).
- 쓰는 곳(grep):
  - `src/swing_it/diagnostics/__init__.py:24`.
  - `research/experiments/prop_gate.py:40,249`.
  - 시험: `tests/test_gate_deflation.py:14`, `tests/test_diagnostics_rdist.py:13`, `tests/test_regime.py:144`(`_cost_edge_dies`).
- 하위호환 별칭 `_bootstrap_ci`·`_deflation_block`·`_expected_max_sharpe_h0`·`_prob_sharpe`·`_t_haircut` 를 import 하는 곳은 레포 전체
  grep 에서 **없다.** `research/experiments/prop_swing_common.py:103` 의 docstring 에 이름이 한 번 언급될 뿐이다.

## 5. 함수별 심층 리뷰

### 모듈 상단 재수출 (22–50)
- 30–31행 주석은 이식하며 퇴화 판정을 `std == 0` 에서 `std < 1e-12` 로 바꿨다고 기록한다. core 코드
  (`krx_quant_core/stats/sharpe.py` 의 `deflated_sharpe_from_sample`)에서 확인했다.
- **(Info)** 25행은 옛 이름을 "research/·tests 가 import 하므로" 남긴다고 하지만 지금은 아무도 import 하지 않는다. `__all__` 에 밑줄
  이름 5개가 들어 있어 `from … import *` 로도 새어 나간다. 지워도 되는지 검토할 만하다.

### `_cost_edge_dies` (55–75)
- Mapping 이면 `sorted(items())`, 시퀀스면 `sorted(cost_curve)` 다. 튜플을 (비용, 기대값) 순으로 정렬한다.
- NaN 기대값은 "잴 수 없음"으로 건너뛴다(70–71). 61–69행 주석은 빈 폴드가 "전 구간 생존"으로 보고되던 버그를 기록한다.
  `tests/test_regime.py:138` 이 생존(`None`), 사망(비용), 측정 불가(`nan`)를 구분하는지 본다.
- 첫 비용에서 이미 ≤ 0 이면 그 최저 비용을 돌려준다. "처음부터 죽음"과 "그 비용에서 죽음"이 같은 모양이다(Info. 곡선을 함께 보면
  구분된다. `prop_gate` 는 `cost_sweep` 을 같이 보고한다).
- 곡선이 비단조(죽었다가 다시 양수)여도 처음 죽는 비용만 보고한다. docstring 그대로의 동작이다.
- 기대값이 `None` 이면 `None != None` 이 False 라 NaN 처리를 지나친다. 그다음 `None <= 0` 에서 `TypeError` 다(Info. 호출자는 늘 float 를
  넘긴다).

### `gate_report` (78–135)
- `n_trials` 가 0 이거나 음수면 deflation 블록을 **조용히 생략**한다(124). `None` 과 구별되지 않는다(Info).
- **(Low)** 폴드 일관성(126–132)은 NaN 폴드를 `n_folds` 에 넣고, `NaN > 0` = False 라 비양수로 센다. 빈 폴드(core `_expectancy` 가
  NaN)가 "음의 폴드"처럼 읽힌다. 같은 모듈의 `_cost_edge_dies` 는 NaN 을 "잴 수 없음"으로 구분한다. 일관되지 않다. `prop_gate` 는
  raw·clean 일관성을 따로 보고하므로 이 숫자만 읽는 사람이 오해할 수 있다. `n_valid` 를 함께 내면 된다.
- 부트스트랩 CI 는 i.i.d. 재표집이다(core `bootstrap_mean_ci`). 같은 날 여러 종목에 들어간 트레이드가 같은 시장 충격을 공유하면 CI 가
  좁게 나온다(Info. 이 레포 다른 곳에는 `cluster_bootstrap_ci` 가 있다. `research/experiments/catalyst_flow_swing_gate.py:86`).
- Sharpe 는 트레이드당(연환산 아님)이다. DSR 의 `n_obs` 는 트레이드 수다. 트레이드가 겹치는 보유기간이면 유효 표본은 더 작다(Info.
  core docstring 그대로).
- `max_loss_streak` 는 손실을 `R ≤ 0` 으로 센다(core `loss_thr=0.0`). 0R 트레이드도 연패에 들어간다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/diagnostics/gate_report.py:126-132` | NaN(빈) 폴드를 `n_folds` 에 넣고 비양수로 센다. `_cost_edge_dies` 의 NaN 처리와 어긋난다 | `n_valid` 를 추가하고 NaN 을 제외해 센다 |
| 2 | Info | `src/swing_it/diagnostics/gate_report.py:22-25,41-50` | 하위호환 별칭 5개를 import 하는 곳이 없다. 주석의 이유가 낡았다 | 별칭 정리 또는 주석 갱신 |
| 3 | Info | `src/swing_it/diagnostics/gate_report.py:124` | `n_trials ≤ 0` 이면 deflation 을 말없이 생략한다 | 0 이하는 거부하거나 표시 |
| 4 | Info | `src/swing_it/diagnostics/gate_report.py:120` | i.i.d. 부트스트랩이라 같은 날 트레이드 군집을 무시한다 | 군집 부트스트랩을 선택지로 |

## 7. 테스트 커버리지

- `tests/test_gate_deflation.py`:
  - `test_deflated_sharpe_below_raw_and_decreasing_in_trials`(43), `test_prob_sharpe_gt0_is_probability`(72).
  - `test_helper_matches_report_block`(81), `test_no_trials_omits_deflation_block`(95).
  - `test_deflation_present_still_no_verdict_key`(106), `test_degenerate_sample_is_nan_safe`(120).
- `tests/test_diagnostics_rdist.py`: `test_gate_report_returns_dict_without_pass_fail`(189), `test_gate_report_optional_blocks_absent`(209),
  `test_gate_report_fragility_report_shape`(217).
- `tests/test_regime.py:138` — `_cost_edge_dies` 의 세 반환을 구분한다.
- `tests/test_prop_gate.py` — `prop_gate` 경유 통합(n_trials 배선 162–200행).
- 덮지 않는 경로: NaN 폴드가 있는 `fold_consistency`, `n_trials=0`, 첫 비용에서 이미 죽은 곡선.
