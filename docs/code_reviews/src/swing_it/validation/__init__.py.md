# `src/swing_it/validation/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 88줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.validation` 패키지의 재수출(re-export) 표면이다. 독스트링(1~21줄)은 이 패키지를 "신호 무관(signal-agnostic) 표본 외 검증
기본기"로 정의한다. 워크포워드 폴드, 한 번에 하나씩 흔드는 민감도, 강건 베이지안 최적화를 일회성 연구 스크립트에서 뽑아내, 모든 알파가
같은 과최적 방지 장치를 재사용하게 하려는 것이다.

`engine` 처럼 말단(leaf) 패키지다. 수익·진입일 배열과 `simulate(params) -> (returns, entry_dates)` 콜러블 같은 **일반 입력**만 받고
`research/` 에서는 아무것도 import 하지 않는다(7~9줄).

독스트링이 "타협 불가"라 부르는 두 원칙(11~15줄):
- **No-lookahead**: `FOLDS` 는 동결 기본값(`rolling_folds()`)이다. TRAIN 에서 적합하고 OOS 에서 평가한다. 실험별 손잡이가 아니므로 fold-shopping 을 막는다.
- **강건 목적함수**: `make_objective` 는 원시 평균이 아니라 부트스트랩 2.5% 하단(`_boot_lower`)을 최대화한다. "This is sacred."

## 2. 공개 API

`__all__`(58~88줄)이 재수출하는 이름이다. 정의는 하위 모듈에 있다.

| 이름 | 종류 | 출처 | 정의 줄(이 파일의 import) |
|---|---|---|---|
| `Fold`, `FOLDS`, `rolling_folds`, `entry_mask`, `slice_by_entry`, `oos_fixed`, `walk_forward` | 클래스·상수·함수 | `.walkforward`(실체는 `krx_quant_core.stats.cv`, `FOLDS` 만 swing-it) | 42~56 |
| `FoldMask`, `resolve_exit_dates`, `purge_embargo` | 클래스·함수 | 같음 | 42~56 |
| `rdist`, `fold_slices`, `fold_consistency` | 함수 | 같음 | 42~56 |
| `sensitivity_table`, `oos_sensitivity` | 함수 | `.sensitivity` | 34~37 |
| `survivorship_report`, `assert_point_in_time` | 함수 | `.universe_hygiene` | 38~41 |
| `TRAIN_HI`, `TRADE_FLOOR`, `_boot_lower`, `split_stats`, `make_objective`, `mini_bo` | 상수·함수 | `.optimization` | 26~33 |

재수출하지 않는 하위 모듈: `.ic`(4단계 IC 검증), `.keys`(`keyed_rng`). 둘은 전체 경로(`swing_it.validation.ic`, `swing_it.validation.keys`)로만 쓰인다.
`walkforward.__all__` 에 있는 `Simulate`·`_expectancy` 는 패키지 `__all__` 에 없다.

## 3. 데이터 흐름

- 입력·처리·출력 없음. import 시 네 하위 모듈을 로드한다.
- 부수효과: `.walkforward` import 가 `krx_quant_core.stats.cv` 를 로드하고, 모듈 수준에서 `FOLDS = rolling_folds()` 를 계산한다
  (`walkforward.py:53`). `.optimization` 은 `optuna` 를 import 하지 않는다(지연 import, `optimization.py:121`). 그래서 optuna 없이도 패키지 import 가 된다.

```
import swing_it.validation
   ├─ .optimization   (numpy)
   ├─ .sensitivity    (→ .optimization, .walkforward)
   ├─ .universe_hygiene (numpy, pandas)
   └─ .walkforward    (→ krx_quant_core.stats.cv; FOLDS = rolling_folds())
```

## 4. 의존 관계

- import: `.optimization`, `.sensitivity`, `.universe_hygiene`, `.walkforward`.
- 이 패키지 표면(`from swing_it.validation import …`)을 쓰는 곳: grep 결과 `tests/test_validation_wf.py:14` 1건이다. 나머지 호출자는 모두 하위 모듈 전체 경로를 쓴다
  (예: `research/experiments/contrarian_validate.py:23-25`, `research/experiments/prop_gate.py:42-43`, `scripts/make_hero.py:24-25`).

## 5. 함수별 심층 리뷰

함수는 없다. 표면 설계를 검토한다.

### 비공개 이름의 공개 재수출
- `_boot_lower` 가 `__all__` 에 있다(84줄). `optimization.py` 독스트링이 "sacred"라 부르는 함수를 밑줄 이름으로 공개한 것이다. 이름 관례와 공개 여부가 어긋난다.
  기능상 문제는 없다.

### 출처 표기(17~21줄)
- "walkforward <- bo_validate.{FOLDS, _wf_oos, run_walkforward} + selective_walkforward.{…}"는 추출 당시의 이력이다. 지금 `walkforward.py` 는
  `krx_quant_core.stats.cv` 재수출이고 swing-it 에는 `FOLDS` 한 줄만 남았다(`walkforward.py:1-13`). 독자가 이 파일만 보면 수학이 swing-it 안에
  있다고 오해한다(발견 #1).

### purge/embargo 기본값
- `__all__` 주석(67줄)은 "purge + embargo (AFML §7.4 — 인접-누출 차단, opt-in)"이다. 이 패키지의 최적화 경로(`make_objective`·`mini_bo`)와
  `walk_forward`·`oos_fixed`·`sensitivity_table` 에는 purge 인자가 없다. opt-in 경로는 `fold_slices`·`fold_consistency`·`purge_embargo` 뿐이다.
  세부는 `walkforward.py.md`·`optimization.py.md` 에 적는다.

### 봉인 구간과 기본 폴드
- 동결 `FOLDS` 의 OOS 는 2020~2026 이다(core `rolling_folds` 기본, `final_test_hi="2027-01-01"`). 레포 `CLAUDE.md` 는 2024-01~ 봉인 구간이 20세대에서
  소모됐다고 적는다. 기본 폴드 5·6(2024, 2025~26)의 OOS 는 오염 증거다. 이 파일에서 고칠 일은 아니지만, "No-lookahead" 원칙 서술(12~13줄)과
  함께 읽을 때 이 사실이 빠져 있다(발견 #2).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/validation/__init__.py:17-21` | 출처 표기가 옛 이력(`bo_validate`, `selective_walkforward`)이다. 실제로는 `krx_quant_core.stats.cv` 재수출이다. | "walkforward = krx_quant_core.stats.cv 재수출 + 동결 FOLDS"로 고친다. |
| 2 | Info | `src/swing_it/validation/__init__.py:11-13` | 동결 `FOLDS` 의 OOS 2024~26 은 봉인 소모·오염 구간이다(`CLAUDE.md`). 원칙 서술에 이 한계가 없다. | 독스트링에 "폴드 5·6 OOS 는 2024~ 오염, 증거 아님"을 한 줄 적는다. |
| 3 | Info | `src/swing_it/validation/__init__.py:30, 84` | 밑줄 이름 `_boot_lower` 를 공개 재수출한다. `ic`·`keys` 는 재수출하지 않아 표면 기준이 일관되지 않다. | 공개 이름 `boot_lower` 별칭을 두거나, 재수출 범위를 독스트링에 적는다. |

## 7. 테스트 커버리지

- `tests/test_validation_wf.py:14` 가 패키지 표면으로 `rolling_folds`·`FOLDS`·`entry_mask`·`slice_by_entry`·`oos_fixed`·`purge_embargo`·
  `fold_slices`·`fold_consistency`·`sensitivity_table`·`_boot_lower` 등을 import 해 검사한다(`test_rolling_folds_reproduces_frozen_set` 39줄 등 15개 테스트).
- `tests/test_universe_hygiene.py`, `tests/test_bo_optimize.py` 는 하위 모듈 경로로 import 한다.
- 패키지 import 자체(optuna 미설치 환경에서의 import 성공)를 직접 고정하는 테스트는 없다.
