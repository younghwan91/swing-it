# `src/swing_it/book/nulls.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 117줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 9단계의 널이다. 모듈 docstring(1~5행): "신호를 종목끼리 섞은 같은 메뉴의 무작위 신호. 합격 바는 러너가 사전등록한다."

- 레포 규율(CLAUDE.md "널 = 같은 메뉴의 무작위 설정")에 맞춰, 같은 적격 집합·같은 회계·같은 규칙에서 순위 신호만 종목 사이로 섞은 북 N 개(기본 300)를 돌린다. 평가 창의 **2배 비용** IR 분포를 낸다(93행).
- 한계를 docstring 이 직접 적는다(3~4행). π 는 신호의 베타·변동성·사이즈 상관을 지운다. 알파 0 이어도 기울기가 있는 신호는 이 널을 넘는다(95 백분위 기각률 23~28%). 그래서 팩터 회귀(`swing_it.diagnostics.hac.ols_hac`)와 함께 쓴다.
- ΔIR(O − R)의 정상 블록 부트스트랩도 여기 있다. 보고 전용이다(47~69행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `N_PERM` | 상수 | `300` | — | 20 |
| `N_BOOT`, `BOOT_MEAN_BLOCK` | 상수 | `10_000`, `3` | — | 21 |
| `stationary_boot_dir` | 함수 | `(aO, aR, n=10_000, mean_block=3, seed_key="boot-dIR", ann: float = ANN_20)` → `ndarray` 길이 n | `ValueError`: 길이 불일치, 빈 열, NaN·inf | 47 |
| `permutation_nulls` | 함수 | `(ctx, cell, ic_by_year, sigma_r, workers: int, n: int = 300, *, window: tuple[str,str], spec: BookSpec = DEFAULT_SPEC, kinds: tuple[str,...] = ("R","O"), flags: Flags = Flags(), ann: float = ANN_20)` → `{"R": ndarray n, "O": ndarray n, "O_perm_nan_share": ndarray n, "violations": list[str]}` | `ValueError`: 창 안 격자일 없음. 작업자 예외는 풀을 거쳐 다시 던져진다 | 96 |

비공개:
- `_PermJob`(24~35행): 작업자가 공유하는 입력(frozen dataclass).
- `_JOB`(38행): 작업자 전역. 부모에서는 `None` 으로 남는다.
- `_set_job(job)`(41~44행): 풀 `initializer`.
- `_RowPermuted`(72~82행): `sig[pi]` 의 지연 보기. `view[rows, t]` 만 지원한다.
- `_perm_task(a)`(85~93행): 순열 r 하나 × 북 종류 하나를 돌려 `(r, kind, IR_2x, nan_share, 위반)` 을 낸다.

## 3. 데이터 흐름

- 입력: 진짜 북과 같은 `Ctx`, `Cell`, `ic_by_year`, `sigma_r`(진짜 R 의 사전 위험, `accounting.r_sigma_series`), `window`, `spec`, `flags`, `ann`.
- 처리:
  1. 창 안 격자일 존재 확인(102~104). 없으면 모든 널이 NaN 이 되는 것을 막는다.
  2. `_PermJob` 을 만들고(105), 포크 전에 모든 격자일의 `ctx.vol(t)` 캐시를 채운다(106~107). 작업자가 같은 값을 copy-on-write 로 공유한다.
  3. 작업 목록 `[(r, kind) for r in range(n) for kind in kinds]`(108)를 `fork_pool` 의 `imap_unordered(chunksize=1)` 로 돌린다(109~110).
  4. 작업자(`_perm_task`): `pi = keyed_rng("perm", r).permutation(N)`(89) — 같은 r 이면 R·O 가 같은 π 를 쓴다. `simulate(ctx, kind, …, rank_sig=_RowPermuted(sig, pi))`(90) → O 면 `perm_nan_share` 평균(91) → `check_invariants`(92) → `ir(oos(step_returns(recs, 2.0), window)["a"], ann)`(93).
  5. 부모가 결과를 r 위치에 모으고 위반 문장에 `perm{r}` 접두를 붙인다(111~117).
- 출력: 사전. 파일 쓰기 없음. 부수효과는 `ctx._vol` 캐시 채우기(부모 `Ctx` 를 바꾼다)뿐이다.

```
ctx, cell, ic, σ_R, window ─> permutation_nulls
         │ 창 확인, ctx.vol(t) 미리 채움
         v
 fork_pool(_set_job(job)) ── tasks (r, kind)
         │
         v  (작업자)
 π_r = keyed_rng("perm", r).permutation(N)
 rank_sig = _RowPermuted(sig, π_r)        # 적격은 진짜 sig
 recs = simulate(ctx, kind, rank_sig=…)
 viol = check_invariants(recs, …)
 IR_2x = ir(oos(step_returns(recs, 2.0), window).a, ann)
         │
         v  (부모)
 {"R": [IR…], "O": [IR…], "O_perm_nan_share": […], "violations": [...]}
```

## 4. 의존 관계

- import: `dataclasses`, `numpy`, `swing_it.book.accounting`(`check_invariants`, `simulate`), `swing_it.book.context.Ctx`, `swing_it.book.metrics`(`ANN_20`, `ir`, `oos`, `step_returns`), `swing_it.book.pool.fork_pool`, `swing_it.book.spec`, `swing_it.validation.keys.keyed_rng`.
- 쓰는 곳(grep, 실제 import 12곳):
  - `examples/pipeline_rank_book.py:23`.
  - `research/experiments/pead_optimizer_b.py:41,46` — 래퍼 `permutation_nulls(..., window=EVAL)`(116~118행)와 부트스트랩.
  - `tests/test_book_units.py:369,377,397,418,436,446,458`, `tests/test_pead_optimizer_book_golden.py:28`, `tests/golden/make_pead_o_replay.py:42`.
  - `src/swing_it/validation/ic.py:125` 는 docstring 참조다.

## 5. 함수별 심층 리뷰

### `stationary_boot_dir(aO, aR, n, mean_block, seed_key, ann)` (47~69행)

- 알고리즘: Politis–Romano 정상 부트스트랩이다. 블록 길이는 기하분포(평균 `mean_block`)이고 끝에서 원형으로 감는다(`(i+1) % T`, 67). 두 열에 같은 인덱스를 써서 짝을 유지한다(68). 보고만 한다는 주석대로 판정에 쓰이지 않는다.
- 입력 검증(50~55): 길이가 다르거나 비었거나 NaN·inf 가 있으면 거부한다. `ir` 이 NaN 을 조용히 빼면 두 열의 표본이 달라진다는 이유가 메시지에 있다.
- 시드: `keyed_rng(seed_key)` 로 사전등록 시드를 쓴다(PO-1.7).
- 경계값: T=1 이면 모든 재표본이 같은 값이라 sd=0 → `ir` 이 NaN → 결과 전부 NaN.
- 성능: n=10,000 × T 파이썬 이중 루프다. T≈80(월 스텝 7년)이면 80만 번 반복이라 수 초 걸린다. 정확성 문제는 아니다.

### `_RowPermuted` (72~82행)

- `view[rows, t]` → `sig[pi[rows], t]`. 행 순열 패널 `sig[pi]` 와 같은 값을 그 칸만 읽어 낸다. 작업마다 N×T 패널을 복사하지 않으려는 설계다.
- 계약: 튜플 키 `(rows, t)` 만 받는다. 북 코드가 `rank_sig[idx, t]`(`rank.py:24`), `rank_sig[el, t]`(`optimized.py:174-175`) 꼴로만 읽어 맞다. `rank_sig[:, t]` 처럼 슬라이스를 주면 `pi[slice]` 로 동작은 하지만, 다른 꼴(`.shape`, 1차원 인덱싱)은 지원하지 않는다.
- 섞는 범위: π 는 전체 N 행(상장 전·폐지 뒤·유니버스 밖 종목 포함)을 섞는다. 적격 종목이 받는 순열 값 상당수가 NaN 일 수 있다. R 은 그 종목을 고르지 않고(`rank.py:24-26`), O 는 z=0 으로 둔다(`optimized.py:28-37`). 그 비율이 `O_perm_nan_share` 로 보고된다. NaN 비율이 높으면 널 북의 실제 종목 수·알파 분산이 진짜 북보다 작아진다. 그만큼 널 분포가 좁아져 진짜 북이 널을 넘기 쉬워진다. `min_names_after_nan=True` 가 이 문제의 일부(R 트랜치 크기)를 다룬다.

### `_perm_task(a)` (85~93행)

- 같은 r 에서 R·O 가 같은 π 를 쓴다(98행 docstring). ΔIR 널을 짝지어 볼 수 있다.
- `nan_share` 는 O 기록의 `perm_nan_share` 평균이다. `no_universe` 스텝은 그 값이 NaN 이라 `nanmean` 이 건너뛴다. 모든 스텝이 NaN 이면 `RuntimeWarning` 과 함께 NaN 이 된다.
- 불변식 위반은 버리지 않고 목록으로 돌려준다. 러너가 위반이 하나라도 있으면 결과를 쓰지 않는다(`accounting.check_invariants` docstring).
- IR 은 2배 비용, 창 안, `ann` 연환산이다. 진짜 북 판정과 같은 배수여야 비교가 맞다.

### `permutation_nulls(...)` (96~117행)

- 창 확인은 문자열 비교다(102). `metrics.oos` 는 Timestamp 비교라 창 문자열이 `YYYY-MM-DD` 꼴이 아니면 둘이 어긋날 수 있다(`metrics.py` 리뷰 #4).
- `ctx.vol(t)` 를 미리 채운다(106~107). `ctx.in_u(t)` 캐시는 채우지 않는다. 작업자마다 다시 계산한다(값은 같고 비용만 든다).
- 결과 배열: `kinds` 에 없는 종류는 NaN 배열로 남는다.
- `imap_unordered` 라 결과 순서는 섞이지만 `out[kind][r] = v` 로 제자리에 넣어 순서 문제는 없다.
- 작업자에서 예외가 나면(예: O 에서 `sigma_r[t]` NaN → `match_lambda` 의 `ValueError`) 풀이 부모로 다시 던진다. 널 전체가 멈춘다. 조용히 NaN 이 되지는 않는다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/book/nulls.py:89` | π 가 전체 N 행을 섞는다. 적격 종목의 순열 값 상당수가 NaN 이 되어 널 북의 실효 종목 수가 진짜 북보다 작아질 수 있다. 널 분포가 좁아지면 진짜 북이 널을 넘기 쉬워진다. `O_perm_nan_share` 로 보고는 된다. | 적격 집합(`el`) 안에서만 섞는 널을 대안으로 사전등록하거나, `perm_nan_share` 상한을 합격 바 옆에 적는다. |
| 2 | Info | `src/swing_it/book/nulls.py:3-4` | docstring 이 밝히듯 이 널은 기울기 신호를 23~28% 통과시킨다. 이 널 단독으로 알파를 주장하면 안 된다. | 러너가 팩터 회귀 알파 t>2 를 함께 요구하는지 사전등록에서 확인한다(레포 CLAUDE.md 규율). |
| 3 | Low | `src/swing_it/book/nulls.py:91` | O 기록의 `perm_nan_share` 가 모두 NaN 이면 `np.nanmean` 이 `RuntimeWarning` 을 낸다. 작업자 경고는 로그를 어지럽힌다. | 유한 값이 없으면 NaN 을 직접 넣는다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:367` `test_permutation_null_checks_invariants_with_the_books_own_rules`, `:376` `test_permutation_null_passes_spec_max_weight_to_the_invariant`.
- `tests/test_book_units.py:396` `test_permutation_null_leaves_no_state_in_the_parent`.
- `tests/test_book_units.py:417` `test_row_permuted_view_reads_like_the_permuted_panel`.
- `tests/test_book_units.py:434` `test_permutation_null_uses_the_annualisation_it_is_given`, `:445` `test_permutation_null_on_an_empty_window_is_an_error_not_nans`.
- `tests/test_book_units.py:457` `test_boot_refuses_inputs_it_would_silently_misread`.
- `tests/test_pead_optimizer_book_golden.py:172` `test_nulls_and_boot_match_golden` — 솔버 재생으로 널·부트스트랩 값 골든.
- 덮지 않는 것: 작업자 예외 전파, `kinds` 일부만 줄 때의 결과 모양, NaN 비율이 큰 순열의 분포 영향.
