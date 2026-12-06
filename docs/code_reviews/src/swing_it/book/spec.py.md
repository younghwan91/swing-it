# `src/swing_it/book/spec.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 65줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

북의 규칙을 불변 데이터클래스 세 개로 묶는다. 모듈 docstring(1행)은 "필드 기본값은 PEAD 단계 B 사전등록 값이다(``research/logs/pead_optimizer/PREREG.md`` §2·PO-1.6)"라고 적는다.

- `BookSpec`: 리밸런스 간격·지평·트랜치 크기·유니버스 문턱·최적화 제약.
- `Cell`: 최적화 북 한 칸(α 지평 × 업종 밴드 × AUM).
- `Flags`: 실제 규칙 스위치 ①~⑥(지연·표류·강제 매도·폐지 현금·거래 불가·비용).

설계상 핵심은 `BookSpec` 의 마지막 두 필드(`min_names_after_nan`, `strict_lam_cause`)에 기본값이 없다는 점이다(26~27행, `field(kw_only=True)`). docstring(14행) 설명: "끔이 조용한 기본이면 새 연구가 B 의 결함을 물려받는다. 빠뜨리면 ``TypeError`` 다." B 재현용 값은 `DEFAULT_SPEC`(34행)에 따로 고정했다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `BookSpec` | frozen dataclass | `BookSpec(step: int = 20, horizon: int = 60, top_n: int = 10, min_names: int = 20, adv_floor: float = RANK_BAND_ADV_FLOOR, cap_rank: tuple[int,int] = RANK_BAND, max_weight: float = 0.10, max_turnover: float = 2/3, max_participation: float = 0.05, *, min_names_after_nan: bool, strict_lam_cause: bool)` | 두 kw_only 필드 누락 시 `TypeError` | 11 |
| `BookSpec.n_tranches` | property | `→ int` = `horizon // step` | `step == 0` 이면 `ZeroDivisionError` | 29~31 |
| `DEFAULT_SPEC` | 상수 | `BookSpec(min_names_after_nan=False, strict_lam_cause=False)` — B 재현 전용 | — | 34 |
| `Cell` | frozen dataclass | `Cell(h_alpha: int = 60, band: float = 0.10, aum: float = 3e8)` | — | 38 |
| `Cell.name` | property | `→ str`, 예 `"H60_band0.10_aum3e+08"` | — | 45~47 |
| `PRIMARY` | 상수 | `Cell()` — B 1차 칸 | — | 50 |
| `Flags` | frozen dataclass | `Flags(lag: int = 1, drift: bool = True, forced_sale: bool = True, delist_cash: bool = True, no_trade: bool = True, costs: bool = True)` | — | 54 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: `swing_it.features.universe` 의 `RANK_BAND`·`RANK_BAND_ADV_FLOOR`(7행). 단위는 백만원(ADV 하한)이고 시총 순위 띠는 `(시작, 끝)` 슬라이스다(`universe.py:111` 의 `order[cap_rank[0]:cap_rank[1]]`).
- 처리: 없음. 값 객체다.
- 출력: 모든 북 함수가 이 객체를 인자로 받는다. `accounting.simulate`·`check_invariants`·`r_sigma_series`, `rank.tranche_names`·`r_target`, `optimized.o_target`·`clean_dust`, `parity.*`, `nulls.permutation_nulls`.

```
universe.RANK_BAND / RANK_BAND_ADV_FLOOR
          │
          v
BookSpec ──> simulate / r_target / o_target / parity_book / permutation_nulls
Cell     ──> o_target(h_alpha, band, aum) / trade_costs(aum) / check_invariants(band, 태그)
Flags    ──> simulate 의 ①~⑥ 분기
```

## 4. 의존 관계

- import: `dataclasses`, `swing_it.features.universe`(`RANK_BAND`, `RANK_BAND_ADV_FLOOR`).
- 쓰는 곳(grep, 실제 import 13곳):
  - `src/swing_it/book/accounting.py:14`, `nulls.py:17`, `optimized.py:19`, `rank.py:8`, `parity.py:14`
  - `examples/pipeline_rank_book.py:24`
  - `research/experiments/pead_optimizer_b.py:60`
  - `tests/book_fixtures.py:12`, `tests/test_book_units.py:24`, `tests/test_book_accounting_hand.py:18`, `tests/test_pead_optimizer_book_golden.py:30`, `tests/test_pead_optimizer_b.py:26`, `tests/golden/make_pead_o_replay.py:43`

## 5. 함수별 심층 리뷰

### `BookSpec` (10~31행)

- 필드 의미:
  - `step=20`: 리밸런스 간격(거래일). `simulate` 는 이 값을 직접 쓰지 않고 `ctx.grid` 를 따른다. 마지막 스텝의 끝(`accounting.py:109`)과 R 의 위험 지평(`accounting.py:37`)에만 쓴다. 따라서 `grid` 간격과 `step` 이 다르면 R 의 사전 위험과 트랜치 수 해석이 어긋난다. 이 일치를 확인하는 코드가 없다.
  - `horizon=60`: 트랜치 보유 지평. `n_tranches = horizon // step`(31행).
  - `max_turnover=2/3`: 주석이 "매수 + 매도 합"이라고 못 박는다(24행). `accounting.py:180` 의 `turnover = Σ|dw|` 와 정의가 같다.
  - `min_names_after_nan`·`strict_lam_cause`: `kw_only` 이고 기본값이 없다.
- 불변식·전제: `step > 0`, `horizon >= step`, `horizon % step == 0` 이라야 트랜치 수가 의도대로 나온다. 셋 다 검사하지 않는다(`__post_init__` 없음).
- 경계값:
  - `horizon < step` 이면 `n_tranches == 0` 이다. `r_target` 의 루프 `range(k, max(-1, k - 0), -1)`(`rank.py:39`)가 비어 R 북은 현금만 든다. `check_invariants` 의 트랜치 검사(`accounting.py:256`)는 `r.n_tranches != spec.n_tranches` 꼴이라 0 == 0 으로 통과한다. Σw+현금 = 1, 비용 0 도 통과한다. 설정 실수 하나로 "불변식 통과한 빈 북"이 나온다.
  - `horizon=50, step=20` 이면 2 트랜치로 내려가는데 경고가 없다.
  - `step == 0` 이면 `n_tranches` 에서 `ZeroDivisionError`.
- 발견 사항: 위 입력 검사 부재.

### `DEFAULT_SPEC` (34행)

- B 재현 전용이라고 주석이 밝힌다. 그런데 북 함수 대부분이 이 값을 기본 인자로 받는다: `simulate(spec=DEFAULT_SPEC)`(`accounting.py:81`), `check_invariants`(212행), `r_sigma_series`(261행), `permutation_nulls`(`nulls.py:97`), `tranche_names(min_after_nan=False)`(`rank.py:13`), `parity_book`. 새 연구가 `spec` 을 빠뜨리면 `BookSpec` 에서 일부러 없앤 "조용한 끔 기본값"이 함수 기본 인자로 되살아난다. 14행 docstring 이 막으려던 상황이다. `examples/pipeline_rank_book.py:102` 처럼 `spec=SPEC` 을 넘기면 문제가 없다.

### `Cell` (37~47행)

- `aum` 단위는 원(3e8 = 3억). `trade_costs` 에 그대로 들어가 주문 대금 `|Δw|·aum`(원)이 된다(`costs.py:50`).
- `name` 은 `f"{aum:.0e}"` 라 3e8 과 3.4e8 이 둘 다 `3e+08` 로 찍힌다. 칸 이름이 결과 키로 쓰이면(`check_invariants` 태그 230행) 서로 다른 AUM 칸이 같은 이름을 얻는다. 지금 칸 메뉴(B)는 자릿수가 다른 값만 쓰는지 확인 필요.

### `Flags` (53~65행)

- `lag=1`: t+1 종가 체결. `simulate` 는 `lag` 를 검사하지 않는다. `lag=0` 이면 결정일 종가에 체결하는데, 신호가 t 종가 정보를 쓰면 같은 봉 체결(미래 정보)이 된다. `lag=0` 은 패리티 축소 시험(`tests/test_pead_optimizer_b.py:90`)에서 쓰는 모드다. 연구 경로에서 막는 장치는 없다.
- `drift=False` 는 `simulate` 가 거부한다(`accounting.py:94-95`).
- `costs=True` 일 때 비용은 1배로 기록하고 2배는 `metrics.step_returns(mult=2)` 가 배수로 낸다(65행 주석).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/book/spec.py:34` (기본 인자로 쓰이는 곳 `accounting.py:81`, `nulls.py:97`) | `BookSpec` 은 재현 스위치에 기본값을 두지 않아 새 연구가 직접 고르게 했다. 그런데 `simulate`·`permutation_nulls` 등이 `DEFAULT_SPEC`(둘 다 끔)을 기본 인자로 받는다. `spec` 을 빠뜨린 새 연구는 B 의 결함을 경고 없이 물려받는다. | 공개 함수의 `spec` 기본값을 없애 필수 인자로 바꾼다. B 재현 러너만 `DEFAULT_SPEC` 을 명시해 넘긴다. |
| 2 | Low | `src/swing_it/book/spec.py:17-18,29-31` | `step`·`horizon` 을 검사하지 않는다. `horizon < step` 이면 트랜치 0 개인 현금 북이 되고, `check_invariants` 의 트랜치 검사(0 == 0)를 그대로 통과한다. | `__post_init__` 에서 `step > 0`, `horizon >= step`, `horizon % step == 0` 을 확인한다. |
| 3 | Low | `src/swing_it/book/spec.py:60` | `Flags.lag` 에 하한이 없다. `lag=0` 은 결정일 종가 체결이다. 패리티 시험 밖에서는 미래 정보가 된다. | `simulate` 에서 `lag < 1` 이면 패리티 전용 인자 없이는 거부한다. |
| 4 | Info | `src/swing_it/book/spec.py:47` | `Cell.name` 이 AUM 을 유효숫자 1자리로 찍는다. 3e8 과 3.4e8 이 같은 이름을 얻는다. | `aum` 을 정수 원 또는 `:.2e` 로 찍는다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:336` `test_a_new_study_must_state_the_reproduction_switches` — kw_only 필드 누락 시 `TypeError`.
- `tests/test_book_units.py:324` `test_spec_changes_reach_the_book` — `top_n`·`horizon` 변경이 `simulate` 결과에 닿는지 본다.
- `tests/test_pead_optimizer_b.py:24` `test_prereg_constants_are_the_book_defaults` — 기본값이 사전등록 값과 같은지 본다.
- `tests/test_book_accounting_hand.py:99` `test_invariant_cap_comes_from_the_spec`.
- 덮지 않는 것: `horizon < step`·`step=0`·`lag=0` 같은 잘못된 설정, `Cell.name` 충돌.
