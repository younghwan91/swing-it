# `src/swing_it/book/parity.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 117줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

회계 엔진의 마스크·트랜치 선택·폐지 산술이 krx-quant-core 의 `staggered_tranche_backtest` 와 같은지 대조한다. 모듈 docstring(1~4행): "차이·개수만 낸다. 패리티 모드(지연 0·무비용·강제 매도 끔·현금 없음)는 core 함수의 이식이다."

- 이 모듈은 성과 숫자를 내지 않는다(76~77행 "반환은 차이·개수뿐"). 엔진의 나머지(비용·표류·얼림·O 북·널)는 여기서 검증하지 않고 `check_invariants` 와 손계산 시험이 맡는다(`full_parity` docstring 103~104행).
- `spec.Flags` 의 스위치 조합으로 패리티를 흉내 내지 않고 따로 구현했다(`spec.py:57`). `simulate` 는 표류를 끈 규칙을 거부한다(`accounting.py:94-95`).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `PARITY_TOL` | 상수 | `1e-10` | — | 17 |
| `parity_signal` | 함수 | `(sig: ndarray, adv: ndarray, grid: list[int], in_u_of: Callable[[int], ndarray], *, adv_floor: float)` → `ndarray` N×T (격자일 M0 안에서만 유한) | — | 20 |
| `parity_book` | 함수 | `(ctx: Ctx, lag: int = 0, spec: BookSpec = DEFAULT_SPEC)` → `DataFrame[t, date, book, bench, n_universe]` | — | 29 |
| `core_parity` | 함수 | `(ctx: Ctx, spec: BookSpec = DEFAULT_SPEC)` → `DataFrame[t, book, bench, n_universe]` | core 예외 | 65 |
| `parity_check` | 함수 | `(ctx: Ctx, core_adv_matches: bool \| None = None, spec: BookSpec = DEFAULT_SPEC)` → `dict` | — | 76 |
| `full_parity` | 함수 | `(ctx: Ctx, spec: BookSpec = DEFAULT_SPEC)` → `dict` | — | 100 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: `Ctx`(`C`, `Cff`, `sig`, `adv`, `cap`, `tv_won`, `grid`, `in_u`).
- 처리:
  1. `parity_signal`(20~26): 격자일마다 `m0_mask(t, sig, adv, in_u(t), adv_floor)`(`universe.py:100-102`) 칸에만 신호를 남긴다. core 는 U_t 를 모르므로 신호 자체에 U_t·ADV 문턱을 구워 넘긴다.
  2. `parity_book`(29~62): `t0 = grid[0]` 부터 `step` 간격으로(39) 적격 띠 `uni` 를 구하고(40), `min_names` 미만이면 건너뛴다(41~42). 체결 `f = t+lag`, 끝 `e = f+step`(43). 수익 `C[e]/C[f] − 1`(44), f 에 가격이 있고 e 에 없는 종목은 `Cff[e]/C[f] − 1`(마지막 종가 청산, 45~46). 벤치는 `uni` 의 `nanmean`(47). 트랜치 `tj = t − k·step`(k < n_tranches, `tj ≥ t0`)마다 `tranche_names` 를 결성일 기준으로 캐시하고(53~56), 트랜치 수익 `nanmean(ret[b])` 의 평균을 북 수익으로 둔다(58~60).
  3. `core_parity`(65~73): `parity_signal` 결과와 거래대금(백만원, `tv_won/1e6`)을 core `staggered_tranche_backtest(..., start_index=grid[0], cap_array=cap, delisting_exit=True)` 에 넘긴다. 날짜 자리에 열 번호를 넘겨(70행 `list(range(T))`) `date` 열이 곧 `t` 가 된다.
  4. `parity_check`(76~97): 두 표의 `t` 목록이 같으면 북·벤치 최대 절대차, NaN 위치 불일치 수, `n_universe` 일치, 첫·끝 날짜를 낸다. 통과 = 차이 ≤ 1e-10 ∧ NaN 불일치 0 ∧ `n_universe` 일치(90~91). ADV 바이트 일치를 받으면 통과 조건에 더한다(94~96).
  5. `full_parity`(100~117): core `_trailing_adv(tv_m, T, 20, C)` 와 `ctx.adv` 를 20열 뒤부터 바이트 비교(106~108) → `parity_check` → 격자일 전부에서 "U_t 로 거른 적격"과 "`parity_signal` 로 거른 적격(U_t 없이)"이 같은지(110~116).
- 출력: DataFrame 과 사전. 부수효과 없음.

```
ctx ─> parity_signal(격자일 M0만 유한) ─> core staggered_tranche_backtest ─> per(t, book, bench, n_universe)
 │                                                                                │
 └─> parity_book(lag=0): uni=rank_band_eligible, ret=C[e]/C[f]−1 (폐지=Cff[e]/C[f]−1),
                         book=mean_k nanmean(ret[tranche_k]) ─────────────────────┤
                                                                                  v
                                parity_check: same t? |Δbook|,|Δbench| ≤ 1e-10, NaN 위치, n_universe
                                                                                  │
 full_parity: + adv 바이트(core _trailing_adv, 창 20) + 격자 적격 집합 동일 ───────┘
```

## 4. 의존 관계

- import: `numpy`, `pandas`, `krx_quant_core.backtest.crosssectional`(`_trailing_adv` 비공개, `staggered_tranche_backtest`), `swing_it.book.context.Ctx`, `swing_it.book.rank.tranche_names`, `swing_it.book.spec`, `swing_it.features.universe`(`m0_mask`, `rank_band_eligible`).
- 쓰는 곳(grep, 실제 import 3곳 + monkeypatch 1곳):
  - `research/experiments/pead_optimizer_b.py:57` — 재수출. B 러너가 결과 기록 전 `full_parity` 를 돈다.
  - `tests/test_pead_optimizer_book_golden.py:29`.
  - `tests/test_pead_optimizer_b.py:82` — `swing_it.book.parity.tranche_names` 를 바꿔 오류 주입.

## 5. 함수별 심층 리뷰

### `parity_signal(sig, adv, grid, in_u_of, *, adv_floor)` (20~26행)

- 격자일 밖 열은 전부 NaN 이다. core 가 격자일에서만 신호를 읽는다는 전제를 따른다.

### `parity_book(ctx, lag=0, spec)` (29~62행)

- 루프 범위 `range(t0, T − step − 1 − lag, step)`(39)는 core 의 끝 조건을 옮긴 것이다. `simulate` 의 격자(`ctx.grid`)가 아니라 `t0` 부터 등간격이다. `grid` 가 등간격이 아니면 패리티와 엔진의 스텝이 달라진다. `test_real_engine_reduces_to_parity_without_gaps`(`tests/test_pead_optimizer_b.py:86`)가 등간격 합성 데이터에서 축소를 확인한다.
- 폐지 산술(45~46): `gone = C[f] 유한 ∧ C[e] NaN`. 진짜 폐지뿐 아니라 e 에 거래정지인 종목도 `Cff[e]`(정지 직전 종가)로 수익을 잡는다. core 규칙 그대로다. `simulate` 는 정지 종목을 얼린 보유로 다루므로, 두 엔진은 정지 처리에서 다르다. 패리티가 검증하지 않는 부분이다(docstring 103행이 범위를 밝힌다).
- 비용·현금·강제 매도·표류가 없다. 트랜치마다 `nanmean`(동일가중, 매 스텝 재조정)이다.
- `lag` 인자는 0 이 core 와 같아야 하는 값이고, 1 은 진단용이다.

### `core_parity(ctx, spec)` (65~73행)

- `tv_won / 1e6` 로 백만원을 넘긴다. core `adv_floor` 단위(백만원)와 맞다.
- core 는 시총 띠를 `np.argsort(-capm[liq, t])`(기본 정렬)로, swing-it 은 `kind="stable"`(`universe.py:110`)로 고른다. 시총 동률이 있으면 띠 경계에서 다를 수 있다. 실데이터 시총 동률은 드물다. `n_universe`·북 비교가 이를 잡는다.

### `parity_check(ctx, core_adv_matches, spec)` (76~97행)

- `t` 목록이 다르면 차이를 계산하지 않고 `pass=False`(92~93). 길이 0 이면 `same_t` 는 True 지만 `len(h)` 이 0 이라 역시 `pass=False` 다. 빈 비교가 통과하지 않는다.
- `np.nanmax(db)` 는 양쪽 모두 NaN 인 스텝을 건너뛴다. NaN 위치 불일치는 `nan_mismatch` 로 따로 센다. 모든 스텝이 NaN 이면 `nanmax` 가 경고와 함께 NaN 을 내고 `NaN <= TOL` 이 False 라 실패한다.

### `full_parity(ctx, spec)` (100~117행)

- ADV 바이트 비교는 창 20 을 하드코딩한다(107). `costs.ADV_WIN` 과 값은 같지만 이름으로 묶여 있지 않다.
- **새 연구와의 충돌**: 비교 대상 `ctx.adv` 가 `trailing_adv(..., min_obs=None)`(core 그대로)일 때만 같다. 새 연구는 `min_obs=ADV_MIN_OBS` 를 쓰라는 권고를 따르는데(`costs.py:59`, `examples/pipeline_rank_book.py:79`), 그러면 관측이 모자란 칸이 NaN 이 되어 `adv_bytes_same=False`, 곧 `full_parity` 전체가 실패한다. 지금 `full_parity` 를 부르는 곳은 B 러너와 골든 시험뿐이다. 새 연구가 이 함수를 그대로 쓰면 이유를 모른 채 실패를 보게 된다.
- 적격 동일성(110~116): `rank_band_eligible(t, sig, …, in_u(t))` 와 `rank_band_eligible(t, sp, …, 전부 True)` 를 비교한다. `parity_signal` 이 U_t·ADV 문턱을 신호에 제대로 구웠는지 본다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/parity.py:106-108` | ADV 바이트 비교가 core 그대로의 ADV(`min_obs=None`)를 전제한다. 새 연구 권고(`min_obs=ADV_MIN_OBS`)를 따른 `Ctx` 로 `full_parity` 를 돌리면 ADV 가 달라 패리티 전체가 실패한다. 창 20 도 하드코딩이다. | ADV 비교를 `min_obs` 를 받는 `costs.trailing_adv` 로 같은 설정에서 다시 계산해 대조하거나, docstring 에 "B 재현 ADV 전용"을 적는다. 창은 `ADV_WIN` 을 쓴다. |
| 2 | Info | `src/swing_it/book/parity.py:45-46` | 패리티 폐지 규칙은 e 에 가격이 없는 모든 종목(거래정지 포함)을 마지막 종가로 청산한다. 엔진(`simulate`)은 정지를 얼린 보유로 다룬다. 패리티가 정지 처리를 검증하지 않는다는 점은 docstring 범위 선언(103행)과 맞다. | 현행 유지. 검증 문서에 정지 처리는 `tests/test_book_accounting_hand.py:33` 이 맡는다고 적는다. |
| 3 | Info | `src/swing_it/book/parity.py:10` | core 비공개 `_trailing_adv` 를 import 한다(`costs.py` 와 같음). | `costs.py` 리뷰 #4 와 같이 처리한다. |

## 7. 테스트 커버리지

- `tests/test_pead_optimizer_b.py:52` `test_parity_signal_finite_only_on_grid_m0`, `:65` `test_parity_harness_equals_core_1e10`, `:73` `test_parity_catches_injected_error`, `:86` `test_real_engine_reduces_to_parity_without_gaps`.
- `tests/test_pead_optimizer_book_golden.py:113` `test_parity_books_match_golden`, `:121` `test_core_parity_matches_golden`.
- `tests/real_db/test_b_json_reproduction.py:168` — 실DB 에서 B.json 재현(패리티 항목 포함).
- 덮지 않는 것: `min_obs` 를 쓴 `Ctx` 의 `full_parity`, 시총 동률이 띠 경계에 걸리는 경우, `lag=1` 패리티.
