# `src/swing_it/book/optimized.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 218줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 7단계의 최적화 북(O)이다. 모듈 docstring(1행): "α 지도, 먼지 처리, 위험 맞춤, 목표 비중. core ``portfolio.optimize`` 는 부를 때 import 한다."

- 신호 순위 → 정규 점수 z → Grinold α(`IC·√(H·D)·z`) → core 최적화기(롱온리, 종목 상한, 업종 밴드, 회전율·참여율 상한, 매수 금지·거래 불가 제약)를 λ(위험 회피)만 바꿔 여러 번 풀어, 사전 능동위험이 같은 날 R 북의 사전 위험에 맞는 해를 고른다(`match_lambda`).
- docstring 이 두 가지를 스스로 밝힌다.
  - **알려진 결함**(3~5행): 거래 불가 보유가 표류로 종목 상한·업종 밴드를 넘으면 문제가 infeasible 이 되어 그 스텝 전체가 거래를 멈춘다(B 2022-04-06 k=33 `solver_fail`). B 재현 때문에 고치지 않았고, 새 연구는 수정과 사전등록 정정을 먼저 하라고 적는다.
  - **재현 조건**(7행): O 는 솔버 판에 달린다. `uv.lock` 에 cvxpy·clarabel 이 없어 새 환경에서 O 값이 5e-6 안팎 움직였다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `DUST_EPS` | 상수 | `1e-6` | — | 22 |
| `FACTOR_ALARM` | 상수 | `0.20` | — | 23 |
| `LAM_LO, LAM_HI, LAM_ITERS, LAM_TOL` | 상수 | `1e-2, 1e5, 40, 0.02` | — | 24 |
| `BUY_EPS` | 상수 | `1e-6` | — | 25 |
| `rank_z` | 함수 | `(vals: ndarray)` → `ndarray` (NaN → 0) | — | 28 |
| `alpha_vec` | 함수 | `(ic: float, d_daily: ndarray, z: ndarray, h: int)` → `ndarray` | — | 40 |
| `capped_rescale` | 함수 | `(x: ndarray ≥ 0, total: float, cap: float \| None)` → `ndarray` | `ValueError`: NaN 입력 | 45 |
| `clean_dust` | 함수 | `(w: ndarray, price: ndarray, aum: float, fixed: ndarray[bool], cap: float \| None = 0.10)` → `(ndarray, int)` | — | 80 |
| `match_lambda` | 함수 | `(solve: Callable[[float], Res], risk_of: Callable[[ndarray], float], target: float, *, lo, hi, iters, tol, strict: bool = False, statuses: dict \| None = None)` → `(res \| None, lam, hit: bool, n_solves: int, cause: str)` | `ValueError`: 목표가 양의 유한수 아님 | 99 |
| `o_target` | 함수 | `(ctx, cell, t, f, el, w_t, held, in_u, tradeable, costable, frozen, vol_all, rank_sig, ic_by_year, sigma_r, built, solver_opts, spec: BookSpec = DEFAULT_SPEC)` → `(want: ndarray N, info: dict)` | `KeyError`(`ic_by_year`·`sigma_r` 에 키 없음), `ValueError`(`sigma_r[t]` 비유한·≤0), `CoreLayerMissing` | 156 |

비공개: `o_target` 안의 클로저 `solve(lam)`(195~197행).

## 3. 데이터 흐름

- 입력(`o_target`, 호출자 `accounting.simulate:169-170`)
  - `el`: 적격(t) 행 번호, 벤치 = el 동일가중.
  - `w_t`·`held`: 결정일 t 의 표류 비중·보유 마스크.
  - `tradeable`·`costable`·`frozen`: 체결일 f 기준 마스크(`accounting.py:147-156`).
  - `vol_all`: `ctx.vol(t)`(일수익 sd 분수), `ctx.adv[:, t]`(백만원).
  - `rank_sig`: 진짜 신호 또는 `_RowPermuted`.
  - `ic_by_year[year]`: 그 해 IC(러너가 학습 폴드로 계산). `sigma_r[t]`: 같은 날 R 의 20일 사전 위험(`accounting.r_sigma_series`).
  - `ctx.models[t]`: 일 단위 위험모델.
- 처리(`o_target`)
  1. 문제 종목 `P = el ∪ (보유 ∩ U_t ∩ f 에 생존)`(164~165). 비면 `no_universe`(167~169).
  2. `sub = sub_model(models[t], P, h_alpha)`, `D_daily = sub.D / h_alpha`(171~172).
  3. z: `rank_z(rank_sig[el, t])` 를 P 좌표로 옮긴다. el 밖 보유 종목은 z=0(173~178). `perm_nan_share` 기록(175).
  4. `alpha = IC_year · √(h·D_daily) · z`(179~180). 벤치 `b = 1/|el|` (el 안)(181). `Sb = (XFXᵀ + D)·b`(182) — 목적함수 선형항 `α + λ·Σb` 로 능동위험을 벌한다.
  5. 제약(184~189): `no_trade = ~(tradeable ∧ costable) ∨ frozen`, `budget = 1 − (P 밖 얼린 보유 비중)`, 종목 상한, 업종 밴드(벤치 대비), 구축 뒤 회전율 상한, 참여율 상한, `no_buy = el 밖`.
  6. 비용 입력(190~192): `adv_won`(원, 비용 불가 칸 1e12), `vol`(비용 불가 칸 0), `CostParams(trade_date=f 날짜, market, half_spread_bp, y=1)`.
  7. 목표 위험 `σ_R[t]·√(h_alpha/step)`(193) — 20일 단위를 h_alpha 지평으로 늘린다.
  8. `match_lambda` 로 λ 를 찾는다(200). 성공 풀이가 없으면 `solver_fail`(202~204).
  9. 해 점검 재료: `n_buy_outside`(el 밖을 BUY_EPS 넘게 샀나), `max_part`(max |Δw|·AUM/ADV)(206~208).
  10. `clean_dust`(209) → `want[P] = w_clean`(210). 먼지 수·질량(211), `est_cost`(212), 보고용 20일 사전 위험·팩터 몫·경보(213~217).
- 출력: `want`(N, P 밖 0), `info`(status·lam·lam_hit·lam_cause·lam_statuses·perm_nan_share·n_buy_outside·max_part·n_dust·dust_mass·est_cost·exante_20·factor_share·alarm_top3). `simulate` 가 `info` 를 `StepRec` 필드로 옮긴다(`accounting.py:171-172`). 부수효과 없음.

```
rank_sig[el,t] ─> rank_z ─> z(P) ──┐
ic_by_year[year(t)], D_daily ──────┼─> alpha = IC·√(h·D)·z
models[t] ─> sub_model(P, h_alpha) ┘           │
b = 1/|el| ─> Sb = (XFXᵀ+D)b ──────────────────┤
w_t[P], no_trade, budget, 제약, 비용 입력 ─────┤
                                               v
   match_lambda( solve(λ)=optimize(α+λSb, …, risk_aversion=λ),  target=σ_R[t]·√(h/step) )
                                               │ res | None
                                               v
          n_buy_outside, max_part ─> clean_dust ─> want[P], info
```

## 4. 의존 관계

- import: `math`, `numpy`, `scipy.stats`, `swing_it.book.context`(`delisted`, `index_mask`), `swing_it.book.risk`(`active_risk`, `factor_share`, `sub_model`, `top_exposures`), `swing_it.book.spec`, `swing_it.core_layers.core_layer`(→ `krx_quant_core.portfolio.optimize` 의 `Constraints`, `CostParams`, `optimize`).
- 쓰는 곳(grep, 실제 import 4곳):
  - `src/swing_it/book/accounting.py:11` — `FACTOR_ALARM`, `capped_rescale`, `o_target`.
  - `src/swing_it/book/metrics.py:12` — `FACTOR_ALARM`.
  - `research/experiments/pead_optimizer_b.py:47-56` — 재수출(`DUST_EPS`, `alpha_vec`, `clean_dust`, `match_lambda`, `rank_z` 등).
  - `tests/test_book_units.py:21`.
  - 간접: `research/experiments/ml_forecast_book.py:193,280`(`B.simulate(ctx, "O", …)`).

## 5. 함수별 심층 리뷰

### `rank_z(vals)` (28~37행)

- `Φ⁻¹((rank − 0.5)/n)`, 평균 순위. n 은 유한 값 수다. NaN 은 z=0(중립)이다. 널의 순열 NaN 종목은 알파 0 으로 벤치 근처에 남는다(PO-6).
- 경계: n=1 이면 `Φ⁻¹(0.5)=0`. 모두 동률이면 모두 0.

### `alpha_vec(ic, d_daily, z, h)` (40~42행)

- Grinold 식 `α = IC·σ_resid·z`. σ 는 특이 위험 `√(h·D)`(h 지평)다. `D` 가 음수면 NaN 이 된다. core 는 D 를 유한·양수로 낸다고 적는다.

### `capped_rescale(x, total, cap)` (45~77행)

- 물 채우기: 먼저 `x` 를 cap 으로 자른 뒤(61), 고정되지 않은 칸을 `rem/sf` 배로 늘리고, cap 을 넘는 칸은 cap 에 고정해 반복한다(63~76). 최대 `x.size+1` 회.
- 정확성: 고정되는 칸은 `cap < y_i ≤ rem` 이므로 고정 합은 늘 `total` 미만이고 `rem > 0` 이 유지된다. 그래서 루프가 `rem <= 0` 으로 빠져 "자르지 않은 큰 칸"이 남는 경우는 없다. 모든 칸이 cap 이면 합 < total 로 끝나고, 남는 몫은 호출자가 현금으로 둔다.
- 줄이는 방향(total < Σx): 61행이 먼저 cap 으로 자르므로 docstring 49행 "줄이는 방향은 cap 을 건드리지 않는다"는 입력이 이미 cap 이하일 때만 정확하다. 호출자(`_rebalance`, `clean_dust`)의 입력은 솔버 해(상한 준수) 또는 R 목표(상한 없음, cap=None)라 실제로는 차이가 없다.
- 경계: `total ≤ 0` → 0 벡터(55~56, 얼린 칸과 합쳐 1 을 넘지 않게). `s ≤ 0` → 입력 그대로(57~58). NaN → `ValueError`(53~54). 음수 입력은 검사하지 않는다(전제: 음 아님).

### `clean_dust(w, price, aum, fixed, cap)` (80~96행)

- 고정 아닌 칸에서 `w < max(1e-6, 1주 가격/AUM)` 이고 0 이 아닌 값(음수 포함)을 0 으로 만든다(88~91). 1주도 못 사는 비중을 없앤다.
- 지운 몫은 남은 양수 칸에 `capped_rescale` 로 되돌린다(92~95). 목표 합은 `total − w[fixed].sum()`, 즉 원래 합(음수 먼지 포함)이다. 음수 먼지를 지우면 비고정 합이 조금 줄어드는 방향이다.
- `price` 는 `ctx.Cff[P, t]`(결정일 종가)다. NaN 가격은 0 으로 보아 문턱이 `DUST_EPS` 가 된다.
- `dust_mass`(211행)는 `|w_clean − w_sol|` 합의 절반이다. 지운 질량과 재분배 질량이 같다는 근사다. `check_invariants` 의 업종·회전 허용폭에 들어간다(`accounting.py:72,76`).

### `match_lambda(solve, risk_of, target, …)` (99~153행)

- 로그 공간 이분법 `[1e-2, 1e5]`, 최대 40회, 허용 ±2%. 위험은 λ 에 감소한다고 가정한다. 위험 > 목표면 λ 를 키운다(141~143).
- 실패 풀이 처리(125~134): 멈추지 않고 상태별로 센다. 아직 성공이 없으면 작은 λ 쪽(`hi = mid`)으로 간다. 성공이 있으면 가장 가까운 성공 λ 쪽으로 좁힌다.
- 반환: 맞추면 `(res, λ, True, n, "")`. 못 맞추면 |log(위험/목표)| 최소 성공 풀이와 원인 라벨이다(147). `strict` 면 `infeasible`·`partial` 로 세분한다(148~152).
- 경계·전제: `target` 이 NaN·0·음수면 즉시 `ValueError`(114~115). `o_target` 은 `sigma_r[t]` 를 검사 없이 넘기므로, 그 날 R 의 사전 위험이 NaN 이면(R 목표 합 0 — 첫 스텝에 적격 < `min_names` 등, `accounting.py:32`) O 실행 전체가 이 예외로 멈춘다. 조용히 틀리지는 않는다.
- 위험의 λ 단조성은 제약이 걸리면 깨질 수 있다. 그 경우가 `gap` 라벨이다.

### `o_target(...)` (156~218행)

- 문제 종목 P(164~165): el ∪ (보유 ∩ U_t ∩ f 에 생존). U_t 밖 보유는 P 에 없다. `simulate` 의 강제 매도가 처리한다. 그 보유가 거래 불가(얼림)면 P 밖 얼린 몫으로 `budget` 에서 빠진다(185~186).
- **t/f 혼합**: 최적화는 결정일 비중 `w_prev = w_t[P]`(183) 기준으로 회전율·참여율을 잰다. 실제 체결은 체결일 비중 `w_f` 에서 출발한다(`accounting._rebalance`). 그 사이 표류(t→f, 하루)가 실제 회전에 더해진다. `check_invariants` 는 이를 `turn_bound` 의 `drift` 항으로 허용한다(`accounting.py:74-76`).
- `no_trade` 고정: 얼린 칸은 솔버 안에서 `w_t` 값에 고정되고, `_rebalance` 는 그 칸을 `w_f` 값으로 바꿔 넣는다. 둘의 차이는 `renorm` 으로 흡수된다.
- `max_part`(208)는 솔버 해의 `Δw` 로 잰다. 실제 체결 `Δw`(`_rebalance` 의 재비례·먼지 재분배 뒤, `w_f` 출발)로 잰 참여율이 아니다. 불변식(`check_invariants` 254~255행)은 솔버가 제약을 지켰는지만 본다. 실현 참여율이 상한을 넘는지는 검사하지 않는다.
- IC 미래 정보: `ic_by_year[year(t)]`(179)는 러너가 넘긴 값이다. 그 해 IC 가 그 해 이전 자료로만 추정됐는지는 이 함수가 보장하지 않는다. B 러너는 폴드 IC 를 정화 구간과 함께 계산한다(`tests/test_pead_optimizer_b.py:109` `test_fold_ic_purge_and_clip`).
- 결함(모듈 docstring 3~5행): 얼린 칸이 상한·밴드를 넘은 상태로 고정되면 제약이 infeasible 이 된다. `match_lambda` 가 성공 풀이를 못 찾아 `solver_fail` → `simulate` 가 그 스텝 거래를 멈춘다(강제 매도만). 수정은 얼린 칸의 상한·밴드를 분리하는 것이다.
- 보고 위험(213~215): `exante_20 = active_risk(sub, d)·√(step/h_alpha)` 로 20일 단위로 되돌린다. R 의 `_r_exante`(지평 `step`)와 같은 단위다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/book/optimized.py:3-5` | (자체 기록) 얼린 보유가 표류로 상한·밴드를 넘으면 문제가 infeasible 이 되어 그 스텝 전체가 거래를 멈춘다. B 재현 때문에 고치지 않았다. 새 연구가 이 함수를 그대로 쓰면 결함을 물려받는다. | 얼린 칸의 상한·밴드를 제약에서 분리하는 수정과 사전등록 정정을 새 연구 전에 한다(`docs/PIPELINE.md` 7단계). `BookSpec` 스위치로 켜고 끄게 한다. |
| 2 | Low | `src/swing_it/book/optimized.py:193,200` | `sigma_r[t]` 를 검사 없이 목표로 쓴다. 그 날 R 사전 위험이 NaN 이면 `match_lambda` 의 `ValueError` 로 O 실행 전체가 멈춘다(널 작업자도 같다). 조용한 오류는 아니지만 원인이 멀리서 보인다. | `o_target` 에서 비유한 목표면 `status="no_target"` 으로 그 스텝만 거래 없이 넘기거나, 예외 메시지에 t 와 원인을 적는다. |
| 3 | Low | `src/swing_it/book/optimized.py:206-208` | 참여율 불변식 재료 `max_part` 가 솔버 해 기준이다. `_rebalance` 의 재비례·먼지 재분배·`w_f` 출발로 바뀐 실제 체결 `Δw` 의 참여율은 검사하지 않는다. 레포 원칙 "시가 주문이 ADV 용량 안"을 실현 체결로 확인하는 장치가 없다. | `simulate` 에서 실현 `dw` 로 `max(|dw|·aum/adv_won)` 를 따로 기록한다(보고). |
| 4 | Info | `src/swing_it/book/optimized.py:7` | (자체 기록) 솔버 판이 잠겨 있지 않아 O 값이 환경마다 5e-6 안팎 움직인다. | `uv.lock` 에 cvxpy·clarabel 을 넣는다(core 쪽 extra). |
| 5 | Info | `src/swing_it/book/optimized.py:49,61` | docstring "줄이는 방향은 cap 을 건드리지 않는다"와 달리 61행이 늘 먼저 cap 으로 자른다. 지금 호출자의 입력은 cap 이하라 결과 차이는 없다. | docstring 을 "입력은 cap 이하라는 전제"로 고친다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:251` `test_rank_z_and_rescale_and_dust`, `:579` `test_capped_rescale_to_nothing_is_nothing`, `:585` `test_capped_rescale_refuses_nan`.
- `tests/test_pead_optimizer_b.py:101` `test_rank_z_and_alpha`, `:120` `test_lambda_monotone_and_match`, `:280` `test_match_lambda_causes`, `:303` `test_clean_dust_zeroes_tiny_keeps_sum_and_fixed`, `:313` `test_capped_rescale_respects_cap_and_leaves_cash_when_full`, `:324` `test_clean_dust_redistribution_never_breaks_cap`, `:207` `test_optimized_book_constraints_and_lambda_match`.
- `tests/test_book_units.py:539` `test_match_lambda_refuses_a_target_it_cannot_aim_at`, `:546` `test_match_lambda_keeps_the_status_of_each_failed_solve`, `:559` `test_strict_causes_separate_infeasible_and_do_not_call_a_failed_search_up`, `:623` `test_invariants_catch_a_buy_outside_the_universe_and_a_participation_breach`.
- `tests/test_pead_optimizer_book_golden.py:162` `test_optimized_book_matches_golden`(솔버 재생), `:214` `test_real_solver_keeps_the_invariants`.
- `tests/test_pead_optimizer_accounting_hand.py:46` `test_after_a_solver_failure_only_forced_sales_trade_and_drift_stays_consistent`.
- 덮지 않는 것: 비유한 `sigma_r[t]`, 실현 참여율, 얼린 칸 infeasible 결함을 재현하는 단위 시험.
