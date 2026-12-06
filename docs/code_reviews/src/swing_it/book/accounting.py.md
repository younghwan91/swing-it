# `src/swing_it/book/accounting.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 264줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 9단계 회계 엔진이다. 모듈 docstring(1행): "두 북이 같은 회계를 탄다. 비용 1배로 기록하고 2배는 배수로 낸다."

- `simulate` 는 순위 북(R)과 최적화 북(O)을 같은 루프로 돌린다. 결정일 t → 체결일 f = t+lag → 다음 체결일 f_next 의 창마다 표류·폐지 청산·거래 가능 판정·목표 비중·체결·비용·보유 수익·벤치를 기록한다.
- 단위 규약(`simulate` docstring 87~88행): 체결 직후 NAV 를 1 로 둔다(총액 경로). 스텝 순수익은 `r_k(m) = (1 − m·cost1_k)·(1 + gross_k) − 1` 이다. 비용은 NAV 에 비례해 빠지므로 비중 경로는 비용 배수와 무관하다. 그래서 1·2배가 같은 거래열을 쓴다.
- `check_invariants` 는 성과와 무관한 불변식(Σw+현금=1, 음수 비중, 비용 범위, O 상한·업종·회전·매수 금지·참여율, R 트랜치 수)을 스텝마다 검사한다. 러너는 위반이 하나라도 있으면 결과를 쓰지 않는다(213행).
- `r_sigma_series` 는 O 의 λ 맞춤 목표(같은 날 R 의 사전 위험)를 만든다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `INV_EPS` | 상수 | `1e-6` 불변식 허용오차 | — | 17 |
| `COST_BP_PER_TURN` | 상수 | `(1.5, 300.0)` 1배 비용/회전 bp 범위 | — | 18 |
| `LIMIT_UP_RET` | 상수 | `0.29` 체결일 수익 ≥ 29% 면 상한가 체결로 셈 | — | 19 |
| `simulate` | 함수 | `(ctx: Ctx, kind: str, cell: Cell = PRIMARY, flags: Flags = Flags(), rank_sig=None, ic_by_year: dict \| None = None, sigma_r: dict \| None = None, solver_opts=None, universe: Callable[[int], array] \| None = None, max_weight: float \| None = None, spec: BookSpec = DEFAULT_SPEC)` → `list[StepRec]` | `AssertionError`(kind, O 의 flags·IC·σ 누락), `ValueError`(`flags.drift=False`), 하위 함수 예외 | 79 |
| `check_invariants` | 함수 | `(recs: list[StepRec], kind: str, cell: Cell = PRIMARY, max_weight: float \| None = None, spec: BookSpec = DEFAULT_SPEC, costs: bool = True)` → `list[str]` (위반 문장, 비면 통과) | — | 211 |
| `r_sigma_series` | 함수 | `(ctx: Ctx, spec: BookSpec = DEFAULT_SPEC)` → `dict[int, float]` (t → R 의 20일 사전 능동위험) | — | 261 |

비공개 헬퍼:
- `_equal_weight(n, idx)`(22~26행): 길이 n, `idx` 동일가중 벡터(벤치).
- `_r_exante(ctx, rec, t, want, in_u, el, spec)`(29~42행): R 의 사전 위험·팩터 몫·경보를 `rec` 에 채운다.
- `_rebalance(want, w_f, frozen, tradeable, forced, *, trade, cap)`(45~60행): 체결 뒤 비중·현금·재비례 몫.
- `_o_invariant_inputs(...)`(63~76행): O 업종 편차·허용폭·회전 한도 재료.

## 3. 데이터 흐름

### 입력

- `ctx: Ctx`(`context.py` 리뷰의 필드 계약). 핵심: `C`(가드 뒤 수정 종가, NaN = 거래 없음), `Cff`(앞 채움), `tv_won`(원), `adv`(백만원), `ret`, `lab`, `market`, `hs_bp`, `grid`, `models`, `delist_after`.
- `rank_sig`: 진짜 신호 또는 순열 보기(`nulls._RowPermuted`). 적격 판정은 늘 `ctx.sig` 로 한다.
- O 전용: `ic_by_year`(연도 → IC), `sigma_r`(t → R 의 20일 사전 위험), `solver_opts`.
- 주입점: `universe(t)`(적격·벤치 행 번호), `max_weight`(종목 상한).

### 처리 — `simulate` 한 스텝(107~207행)

1. **창**(108~111): `f = t + lag`, `f_next = 다음 격자일 + lag`(마지막은 `t + step + lag`). `f_next > T−1` 이면 루프를 끝낸다. 남은 격자일은 버린다.
2. **적격**(113~121): `in_u = ctx.in_u(t)`. `el = rank_band_eligible(...)` 또는 `universe(t)`. 주입이 없으면 U 탈락률과 원인을 기록한다.
3. **R 트랜치**(122~124): `tranches[k] = tranche_names(t, rank_sig, ctx.sig, …)`.
4. **표류 비중**(125~133): 보유 단위 `u`(단위 NAV 당 주식 수)와 현금으로 t·f 의 가치를 `Cff` 로 잰다. `w_t = u·Cff[t] / NAV_t`, `w_f = u·Cff[f] / NAV_f`. 거래정지 종목도 `Cff`(마지막 종가)로 값이 매겨진다.
5. **④ 폐지 청산**(135~144): `gone = 보유(t) ∧ delisted(ctx, f)`. 비용 켜면 `linear_bp(SELL)·w_f[g]` 를 비용에 더하고(141), `delist_mass` 기록, `w_f[g] = 0`. 대금은 아래 `_rebalance` 에서 현금으로 잡힌다(`new_cash = 1 − Σnew`).
6. **⑤ 거래 가능**(146~153): `no_trade` 면 `C[:, f]` 유한 ∧ `tv_won[:, f] > 0`, 아니면 `Cff[:, f]` 유한. 비용 계산 가능(`costable`) = vol·ADV 유한 ∧ ADV ≥ 1e6 원 ∧ vol ≤ 1. 비용 켜면 `tradeable &= costable`(154~155). `vol` 과 `adv` 는 결정일 t 값이다.
7. **얼림·강제 매도**(156~159): `frozen = 보유(f) ∧ ~tradeable`, `forced = 보유(f) ∧ ~U_t`.
8. **목표 비중**(161~173): R 은 `r_target` → 거래 불가 칸 0(167). O 는 `o_target` → `info` 를 `rec` 로 옮기고, `trade = (status == "optimal")`.
9. **체결**(174~176): `_rebalance` → `dw = tradeable ? new − w_f : 0` → `new = tradeable ? new : w_f`.
10. **⑥ 비용**(177~181): `trade_costs(dw, adv_won, vol, market, day=f, hs_bp, aum)` 을 더한다. `turnover = Σ|dw|`, `cost1 = Σcost_vec`.
11. **불변식 재료**(182~190): 현금, min/max 비중(통제 칸·얼린 칸 따로), O 업종·회전 재료.
12. **상한가 체결 수**(191~193): `lag ≠ 0` 이면 `dw > 0 ∧ ret[f] ≥ 29%` 를 센다(보고만).
13. **보유**(194~201): `u = new / Cff[f]`, `cash = max(new_cash, 0)`, `g_i = Cff[f_next]/Cff[f] − 1`, `gross = Σ new·g_i`(현금 수익 0). `contrib` 기록.
14. **벤치**(202~205): `bel = el ∩ C[f] 유한`, `bench = mean(Cff[bel, f_next] / C[bel, f] − 1)`(비용 없음).

### 출력

`list[StepRec]`. 파일·DB·네트워크 부수효과 없음. `ctx` 의 캐시(`_u`, `_vol`)만 채운다.

```
            t ─────────────── f=t+lag ─────────────────── f_next
            │                  │                            │
 u,cash ─> w_t=u·Cff[t]/NAV   w_f=u·Cff[f]/NAV_f            │
            │                  │ ④ delisted(f): cost += linear_bp(SELL)·w_f, w_f[g]=0
 el(t), in_u(t), vol(t), adv(t)│ ⑤ tradeable(f)=C[f] 유한 ∧ tv>0 (∧ costable)
            │                  │    frozen = held_f ∧ ~tradeable, forced = held_f ∧ ~U_t
 R: r_target / O: o_target ─> want
                               │ _rebalance → new, cash, renorm;  dw = new − w_f (tradeable)
                               │ ⑥ cost += trade_costs(dw, adv·1e6, vol, market, day=f, hs, aum)
                               │ u = new/Cff[f];  g_i = Cff[f_next]/Cff[f] − 1
                               └──────────────> gross = Σ new·g_i,  bench = mean(Cff[el,f_next]/C[el,f] − 1)
                                                      │
                                      StepRec(gross, cost1, bench, turnover, cash, contrib, …)
                                                      v
                       metrics.step_returns: net = (1 − m·cost1)(1 + gross) − 1
```

### 회계 항등식 점검

- 체결 뒤: `Σnew + new_cash = 1`(`_rebalance` 60행 정의상). 이 값이 `rec.cash`(184)이고 `check_invariants` 가 `cash + Σ contrib w>0` 으로 다시 확인한다(231~233).
- 스텝 연결: 직전 스텝 체결 뒤 `u = new/Cff[f]` 이므로, 이번 스텝의 `NAV_f = Σ new_prev·(1+g_prev) + cash_prev = 1 + gross_prev` 다. `gross` 의 정의와 다음 스텝의 출발점이 맞물린다. 비용은 NAV 에 비례해 빠진다는 규약이라 비중 비율은 그대로이고, 순수익 연쇄는 `metrics.step_returns` 의 곱으로 맞다.
- 폐지 대금: `w_f[g] = 0` 으로 지운 질량은 `Σw_f < 1 − cash` 가 되고, `_rebalance` 의 `room = 1 − Σw_f[frozen]` 과 `new_cash = 1 − Σnew` 가 그 질량을 현금이나 재투자로 흡수한다. 폐지 손익은 직전 스텝 `g_i`(마지막 종가까지 `Cff`)에 이미 들어 있다.

## 4. 의존 관계

- import: `dataclasses.replace`, `numpy`, `swing_it.book.context`(`Ctx`, `StepRec`, `delisted`, `index_mask`), `swing_it.book.costs`(`linear_bp`, `trade_costs`), `swing_it.book.optimized`(`FACTOR_ALARM`, `capped_rescale`, `o_target`), `swing_it.book.rank`(`r_target`, `tranche_names`), `swing_it.book.risk`(`active_risk`, `factor_share`, `sub_model`, `top_exposures`), `swing_it.book.spec`, `swing_it.features.universe`(`rank_band_eligible`, `u_exclusion`, `u_exclusion_causes`).
- 쓰는 곳(grep, 실제 import 8곳 + 간접):
  - `src/swing_it/book/nulls.py:13` — 순열 작업자(90·92행).
  - `examples/pipeline_rank_book.py:19` — `simulate(ctx, "R", flags=flags, spec=SPEC)`(102행).
  - `research/experiments/pead_optimizer_b.py:42` — B 러너(192·395·402·407행).
  - 간접(`pead_optimizer_b as B`): `research/experiments/ml_forecast_book.py:193,280-281`(O 에 `universe=` 주입), `research/experiments/pead_optimizer_b_feasibility.py`.
  - 시험: `tests/test_book_units.py:17`, `tests/test_book_accounting_hand.py:16`, `tests/test_pead_optimizer_accounting_hand.py:17`, `tests/test_pead_optimizer_book_golden.py:26`, `tests/golden/make_pead_o_replay.py:40`, `tests/test_pead_optimizer_b_inject.py:34,59`, `tests/test_ml_forecast_book.py:114`.

## 5. 함수별 심층 리뷰

### `_equal_weight(n, idx)` (22~26행)

- `idx` 가 비면 0 나누기다. 주석대로 호출자가 막는다(`_r_exante` 32행 `el.size`, `_o_invariant_inputs` 는 189행 `el.size` 조건 뒤에서만 불린다).

### `_r_exante(ctx, rec, t, want, in_u, el, spec)` (29~42행)

- 결정 목표 비중(거래 가능 마스크 전)을 U_t 안으로 자르고 합 1 로 맞춘다(31~35). 실제 체결 비중이 아니라 "의도한" 비중의 위험이다.
- `rows = U_t ∧ (w>0 ∨ el)`(36). el 중 U_t 밖 종목(주입 universe 에서만 가능)은 벤치에서 조용히 빠진다. 그러면 `d = (w_r − b)[rows]` 의 벤치 합이 1 보다 작아진다.
- 지평 `spec.step`(37). 결과는 20일 단위다. O 의 `exante_20` 과 같은 단위다.
- 모델 행렬이 없거나(`models_from_mask`) 목표 합이 0 이면 NaN 으로 둔다(32~33). 이 NaN 이 `r_sigma_series` 를 거쳐 O 의 목표가 되면 `match_lambda` 가 `ValueError` 를 던진다(`optimized.py` 리뷰 #2).

### `_rebalance(want, w_f, frozen, tradeable, forced, *, trade, cap)` (45~60행)

- `trade=True`:
  - `free = tradeable ∧ ~frozen`. `frozen ⊆ ~tradeable` 이므로 `free = tradeable` 이다.
  - `room = 1 − Σw_f[frozen]`. 얼린 보유는 그대로 두고 나머지 방을 목표로 채운다.
  - `new[free] = capped_rescale(want[free], room, cap)`. **R 은 `cap=None` 이라 거래 가능 목표를 방 전체로 비례 확대한다.** 거래 불가로 빠진 목표 몫(예: 트랜치 종목 하나가 정지)은 같은 스텝의 다른 종목에 비례 배분된다. 그래서 R 은 늘 완전 투자다(얼린 몫 제외). `renorm = |room − Σwant[free]|` 로 기록된다.
  - O 는 `cap=spec.max_weight` 물 채우기. 모두 상한이면 남는 몫은 현금이다.
  - `Σwant[free] = 0` 이면 `new` 는 얼린 보유뿐이고 나머지는 전부 현금이 된다(전량 매도).
- `trade=False`(O 솔버 실패, `no_universe`): 표류 비중 그대로 두고 거래 가능한 강제 매도만 판다. 대금은 현금이다.
- 반환 현금 `1 − Σnew` 는 음수가 될 수 있다(얼린 몫 > 1 은 불가능하므로 부동소수 오차 수준). `simulate` 197행이 `max(·, 0)` 으로 자른다.

### `_o_invariant_inputs(...)` (63~76행)

- 업종 편차: `max_g |Σnew_g − Σb_g|`, g 는 보유 또는 벤치에 나타난 라벨(69~70). `g is not None` 으로 거르지만 NaN 라벨은 남는다. `labs == NaN` 은 늘 False 라 그 그룹 편차는 0 으로 계산된다. 라벨이 NaN 인 종목 무리는 업종 불변식에서 보이지 않는다. 섹터 패널에 NaN 이 들어오는지는 `riskmodel.build_panels` 리뷰 참고(확인 필요).
- 허용폭: `band + ε + (P 밖 얼린 몫) + renorm + dust_mass`(71~72).
- 회전 한도(구축 뒤): `max_turnover + Σ|w_f − w_t|(표류·폐지) + 강제 매도 몫 + renorm + 2·dust_mass + ε`(73~76). 표류 항은 t→f 하루 사이 가격 변화와 폐지 현금화를 모두 포함한다.

### `simulate(...)` (79~208행)

- 사전 조건(90~95): `kind` 와 O 전용 조건은 `assert` 로 검사한다. `python -O` 에서는 사라진다. O 는 `Flags()`(모든 실제 규칙 켬)로만 돈다. 표류 끈 규칙은 `ValueError`.
- `max_weight` 주입은 `spec` 을 복사해 바꾼다(97~98). 같은 값을 `check_invariants` 에도 넘겨야 한다. `nulls._perm_task` 는 `spec=spec` 으로 넘겨 맞춘다.
- **주입 `universe` 와 R 의 불일치**(114~115, 122~124): `universe(t)` 는 `el`(벤치·사전 위험·O 문제 종목)만 바꾼다. R 트랜치는 여전히 `tranche_names` 가 `rank_band_eligible`(시총 띠)로 짠다. docstring(84~85행)은 `universe(t)` 를 "적격·벤치 종목"이라 하지만, R 에서는 보유가 주입 유니버스를 따르지 않는다. 북은 시총 띠, 벤치는 주입 유니버스가 되어 초과수익 `a` 의 의미가 바뀐다. 지금 `universe=` 를 쓰는 호출자는 모두 O 다(`ml_forecast_book.py:194`, `tests/test_pead_optimizer_b_inject.py`, `tests/test_ml_forecast_book.py:114`).
- **시점·미래 정보**:
  - 적격·순위·vol·ADV·위험모델은 t 값이다. 체결·세율은 f 날짜다. `lag ≥ 1` 이면 t 종가 정보로 t+1 종가에 산다. 미래 정보가 아니다.
  - `lag` 하한 검사가 없다(`spec.py` 리뷰 #3). `lag=0` 이면 t 종가 정보로 t 종가에 체결한다.
  - `ret[:, f]` 는 상한가 셈(191~193)에만 쓴다. 보고용이라 체결에는 영향이 없다.
- **거래 가능 판정**(147~150): `C[:, f]` 가 유한하고 거래대금이 0 보다 커야 한다. 체결 가격은 그날 **종가**다. 상한가(+29% 이상) 종가 매수는 실제로는 체결되지 않는 경우가 많다. 엔진은 체결된 것으로 보고 수만 센다(`n_buy_limit_up`). 하한가 매도도 같은 문제가 있는데 세지 않는다.
- **NAV 와 NaN**: 보유 종목의 `Cff[:, t]`·`Cff[:, f]` 는 그 종목을 산 날 가격이 있었으므로 늘 유한하다. 그래서 `nav_t`·`nav_f` 가 NaN 이 되는 경로가 없다. `flags.no_trade=False` 일 때 `tradeable = isfinite(Cff[:, f])` 라 정지 종목도 마지막 종가로 거래된다(패리티 전용 의미).
- **비용**:
  - 비용 켜면 비용을 매길 수 없는 종목(신규 상장 ADV NaN, vol 관측 < 20)은 거래 불가가 된다(155). 보유 중이면 얼린다. 예컨대 상장 3주 된 종목은 vol 관측이 모자라 살 수 없다. 의도된 보수성이다.
  - 178행의 `np.where(costable, adv_won, 1e12)`·`np.where(costable, vol, 0)` 은 core 가드를 통과시키는 자리 채움이다. `dw ≠ 0` 칸은 `tradeable ⊆ costable` 이라 실제 값만 core 로 간다.
  - 폐지 청산 비용은 선형(충격 없음)이다. 정리매매 체결 가격 대신 `Cff`(마지막 종가)로 청산한다. `delist_after` 가 정리매매 마지막 날이면 그 하락은 반영된다.
- **현금**: 현금 수익은 0 이다(199행 주석). 장기간 현금 비중이 큰 북(R 의 예열, O 의 상한 포화)은 무위험 수익만큼 불리하게 기록된다. 판정 기준(벤치 대비 초과)에 일관되게 적용되므로 편향은 북 쪽 보수적이다.
- **벤치**(202~205): 체결일 종가가 있는 적격 종목만 쓴다. 정지 종목은 벤치에서 빠지고 북에서는 얼린다. 벤치는 비용이 없다.
- `built`(206): 처음으로 종목을 보유한 스텝 뒤부터 회전율 상한을 건다(O). 첫 구축은 회전 상한 밖이다.
- 반환 기록의 `rec.cash` 는 자르기 전 값이고, 다음 스텝 현금은 자른 값(197)이다. 두 값이 다르면 항등식 검사가 잡는다.

### `check_invariants(recs, kind, cell, max_weight, spec, costs)` (211~258행)

- 비교 꼴: "지켜졌다"를 묻는 꼴(`not abs(tot−1) <= ε`)이라 NaN 이 통과하지 않는다(215행 docstring). `sector_dev`·`turn_bound`·`max_part` 는 `np.isfinite(...) and …` 꼴이라 NaN 이면 검사를 건너뛴다(248·250·254행). NaN 은 "해당 없음"(예: 구축 전 `turn_bound`)을 뜻하도록 설계됐다. 지금 코드에서는 O 최적 스텝이면 `sector_dev`(`_o_invariant_inputs` 70행, 기본 0.0)와 `max_part`(`optimized.py:208`)가 늘 채워진다. 다만 이후 수정으로 이 값이 NaN 이 되면 검사가 조용히 꺼진다. `tests/test_book_accounting_hand.py:90` `test_nan_in_the_optimized_book_bounds_does_not_pass` 는 `max_w=NaN` 만 주입한다. 이 세 필드의 NaN 은 시험하지 않는다.
- 비용 범위(240~244): `cost1 / (turnover + delist_mass)` 가 1.5~300bp 안이어야 한다. 하한은 수수료(1.5bp/편도)다. 상한 300bp 는 충격이 큰 소형주·큰 AUM 에서 넘을 수 있다. 넘으면 결과를 못 쓴다. 정상 결과가 막히는 쪽이라 안전 방향이다.
- R 트랜치 수(256~257): 예열 뒤 활성 트랜치가 `n_tranches` 와 다르면 위반이다. `n_tranches = 0`(잘못된 spec)이면 통과한다(`spec.py` 리뷰 #2).
- 빈 장부는 위반이다(225~226). 그러나 스텝은 있는데 종목이 하나도 없는 장부(전부 현금)는 R 트랜치 검사 말고는 막는 것이 없다. O 에서 모든 스텝이 `no_universe`·`solver_fail` 이면 불변식은 통과한다. `book_summary` 의 `optimal_share` 로만 드러난다.
- 검사하지 않는 것: `gross`·`bench` 의 크기 범위, 현금 상한, 실현 참여율(`optimized.py` 리뷰 #3), 벤치 NaN.

### `r_sigma_series(ctx, spec)` (261~264행)

- 기본 `Flags()` 로 진짜 신호 R 을 돌려 `{t: exante_20}` 을 낸다. 널 O 도 이 값(진짜 R 의 위험)에 맞춘다(262행 docstring). 널 O 가 자기 R 이 아니라 진짜 R 의 위험을 목표로 하므로, 널과 진짜 O 의 위험 수준이 같아진다. 의도된 설계다.
- `spec` 을 받지만 `flags` 는 받지 않는다. O 는 늘 `Flags()` 라 일관된다.
- NaN 값(R 목표 합 0 인 스텝)은 그대로 사전에 들어간다. O 에서 그 t 를 만나면 예외로 멈춘다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/book/accounting.py:114-115,122-124` | 주입 `universe(t)` 가 R 에서는 벤치·사전 위험만 바꾸고 트랜치(보유)는 여전히 `rank_band_eligible` 로 짠다. docstring(84~85행)은 "적격·벤치 종목"이라 한다. R 에 `universe=` 를 주면 북은 시총 띠, 벤치는 주입 유니버스가 되어 초과수익 의미가 경고 없이 바뀐다. 지금 호출자는 모두 O 다(잠재 결함). | R 에서 `universe` 가 주어지면 `tranche_names` 에 그 집합을 넘기거나, `kind == "R" and universe is not None` 을 거부한다. |
| 2 | Medium | `src/swing_it/book/accounting.py:81` (`spec.py:34`) | `spec` 기본값이 `DEFAULT_SPEC`(재현 스위치 끔)이다. `BookSpec` 이 일부러 없앤 조용한 기본값이 여기서 되살아난다(`spec.py` 리뷰 #1). | `spec` 을 필수 인자로 바꾼다. |
| 3 | Low | `src/swing_it/book/accounting.py:147-150,191-193` | 체결은 그날 종가다. 상한가 종가 매수(대부분 미체결)와 하한가 종가 매도를 체결된 것으로 본다. 상한가 매수는 세기만 하고(`n_buy_limit_up`) 하한가 매도는 세지 않는다. | 하한가 매도 수(`dw < 0 ∧ ret[f] ≤ −29%`)도 센다. 판정 보고에 두 수와 그 거래의 기여를 적는다. |
| 4 | Low | `src/swing_it/book/accounting.py:69-70` | 업종 편차 그룹에서 `None` 만 빼고 NaN 라벨은 남긴다. `labs == NaN` 이 늘 False 라 NaN 라벨 종목 무리의 편차가 0 으로 계산되어 업종 불변식에서 보이지 않는다(확인 필요: `ctx.lab` 에 NaN 이 실제로 들어오는지). | `pd.isna(g)` 로 거르고 NaN 라벨 비중을 별도로 기록한다. |
| 5 | Low | `src/swing_it/book/accounting.py:90-93` | 사전 조건을 `assert` 로 검사한다. `python -O` 에서는 O 가 `Flags` 를 바꾸거나 IC·σ 없이 돌 수 있다. | `ValueError` 로 바꾼다. |
| 6 | Low | `src/swing_it/book/accounting.py:225-257` | 스텝은 있으나 종목이 전혀 없는 장부(O 전 스텝 `solver_fail`·`no_universe`)가 불변식을 통과한다. 빈 장부 위반(225~226)의 취지가 여기까지 닿지 않는다. | `optimal` 비율 또는 보유 스텝 비율의 하한을 위반으로 둔다(러너 사전등록 값). |
| 7 | Info | `src/swing_it/book/accounting.py:197-199` | 현금 수익을 0 으로 둔다. 현금 비중이 큰 기간의 북 수익이 무위험 수익만큼 낮게 기록된다(보수 방향). | 보고에 평균 현금 비중을 함께 적는다. |
| 8 | Info | `src/swing_it/book/accounting.py:153-155` | 비용을 매길 수 없는 종목(ADV·vol 관측 부족)은 거래 불가다. 신규 상장 후 약 20거래일은 살 수 없다. 의도된 보수성이지만 신규 상장 신호 연구에는 큰 제약이다. | 연구 문서에 이 제약을 적는다. |

## 7. 테스트 커버리지

- `tests/test_book_accounting_hand.py:24` `test_book_matches_the_hand_calculation` — 손계산 장부와 필드별 대조. `:33` 체결일 거래량 0 → 얼림. `:62` 현금 수익 0·재진입. `:84` NaN 불변식. `:90` O 경계 NaN. `:95` 빈 장부 위반. `:99` 상한이 spec 에서 오는지.
- `tests/test_pead_optimizer_accounting_hand.py:24` 비용 손계산, `:46` 솔버 실패 뒤 강제 매도만·표류 일관성.
- `tests/test_book_units.py:294` R 항등식(Σw·g = gross, f = t+1), `:307` 폐지 현금화, `:63` U 탈락 원인 기록, `:602` min_names 옵션 전달, `:623` 매수 금지·참여율 위반 검출.
- `tests/test_pead_optimizer_b.py:86` 패리티 축소, `:167` 첫 구축·2배 비용, `:189` 폐지 매도 비용, `:339` 합성 장부 불변식과 주입 검출.
- `tests/test_pead_optimizer_book_golden.py:107,151,162,214` — R(비용 유무)·O(솔버 재생)·실제 솔버 불변식 골든.
- `tests/test_pead_optimizer_b_inject.py:34,59`, `tests/test_ml_forecast_book.py:114` — O 의 `universe=` 주입.
- `tests/real_db/test_b_json_reproduction.py:168` — 실DB 에서 B.json 1e-10 재현.
- 덮지 않는 것: R 에 `universe=` 주입, `lag=0` 연구 경로 차단, 하한가 매도, NaN 섹터 라벨, 전 스텝 비보유 O 장부.
