# `src/swing_it/book/rank.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 53줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 7단계의 순위 북(R)이다. 모듈 docstring(1행): "트랜치를 신호 순위로 짜고, 활성 트랜치를 동일가중한다. 최적화기를 쓰지 않는다."

- 겹치는 트랜치 구조(staggered tranche): 격자일마다 적격 종목 중 신호 상위 `top_n` 을 새 트랜치로 짠다. 최근 `n_tranches = horizon // step` 개 트랜치를 각각 1/n 씩, 트랜치 안은 동일가중으로 든다.
- 정렬 규칙은 core `staggered_tranche_backtest.book` 과 같게 맞췄다(14행 docstring). 패리티 모듈(`parity.py`)이 이 함수를 core 와 1e-10 안에서 대조한다.
- 널(순열)에서는 순위에 쓰는 신호(`rank_sig`)만 섞고 적격 판정은 진짜 신호(`sig`)로 한다(16행). 널 북이 진짜 북과 같은 종목 메뉴에서 고르게 하려는 설계다(레포 CLAUDE.md "널 = 같은 메뉴의 무작위 설정").

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `tranche_names` | 함수 | `(t: int, rank_sig: ndarray \| _RowPermuted, sig: ndarray, adv: ndarray, cap: ndarray, in_u: ndarray[bool], top_n: int = 10, min_names: int = 20, *, adv_floor: float, cap_rank: tuple[int,int], min_after_nan: bool = False)` → `ndarray[int] \| None` | — | 12 |
| `r_target` | 함수 | `(ctx: Ctx, k: int, t: int, tranches: dict[int, ndarray \| None], flags: Flags, f: int, spec: BookSpec = DEFAULT_SPEC)` → `(ndarray[float] 길이 N, int)` | — | 32 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력
  - `sig`, `rank_sig`: N×T 신호 패널. `rank_sig` 는 `[rows, t]` 인덱싱만 지원하면 된다(`nulls._RowPermuted`).
  - `adv`(백만원), `cap`(시총), `in_u`(U_t 마스크): `rank_band_eligible` 로 적격을 정한다.
  - `tranches`: `simulate` 가 스텝마다 `tranches[k] = tranche_names(...)` 로 쌓는 사전(`accounting.py:122-124`).
  - `f`: 체결일 열(t + lag).
- 처리
  1. `tranche_names`(12~29): `rank_band_eligible`(`features/universe.py:105-111`)로 M0(t)(신호 유한 ∧ ADV ≥ 하한 ∧ U_t ∧ 시총 유한) 안에서 시총 내림차순 띠 `[cap_rank[0]:cap_rank[1]]` 를 고른다(20). 적격이 `min_names` 미만이면 `None`(21~22). 행 번호 오름차순으로 정렬한 뒤(23) `rank_sig[idx, t]` 가 NaN 인 종목을 빼고(24~26), `min_after_nan` 이면 남은 수를 다시 본다(27~28). 신호 내림차순 상위 `top_n` 행 번호를 돌려준다(29).
  2. `r_target`(32~53): 활성 트랜치 `k, k−1, …, k−n+1`(39) 각각에서 `forced_sale` 이면 U_t 밖 종목, `delist_cash` 면 f 에 폐지된 종목, `Cff[:, f]` 가 NaN 인 종목을 뺀다(44~48). 남은 트랜치 수를 `len(parts)` 로 세어 트랜치마다 `1/(len(parts)·size)` 를 더한다(51~52).
- 출력: 목표 비중(합 1, 남은 트랜치가 없으면 0)과 활성 트랜치 수. 거래 가능 여부(`no_trade`)는 여기서 보지 않는다. `simulate` 가 `np.where(tradeable, want, 0)` 로 지운 뒤(`accounting.py:167`) `_rebalance` 가 남은 방에 맞춰 다시 늘린다(`accounting.py:55`).

```
sig, adv, cap, in_u ─> rank_band_eligible(t) ─> el (시총 띠)
                                     │ |el| < min_names → None
                                     v
rank_sig[el, t] ─NaN 제거─> argsort(−값)[:top_n] ─> tranches[k]
                                     │
tranches[k..k−n+1] ─(U_t 밖·폐지·Cff NaN 제거)─> parts ─> w[b] += 1/(|parts|·|b|) ─> want(합 1)
```

## 4. 의존 관계

- import: `numpy`, `swing_it.book.context`(`Ctx`, `delisted`), `swing_it.book.spec`(`DEFAULT_SPEC`, `BookSpec`, `Flags`), `swing_it.features.universe.rank_band_eligible`.
- 쓰는 곳(grep, 실제 import 4곳):
  - `src/swing_it/book/accounting.py:12` — `r_target`(164행), `tranche_names`(123행).
  - `src/swing_it/book/parity.py:13` — `parity_book` 의 트랜치(54행).
  - `research/experiments/pead_optimizer_b.py:58` — 재수출.
  - `tests/test_book_units.py:22`. `tests/test_pead_optimizer_b.py:82` 는 `swing_it.book.parity.tranche_names` 를 monkeypatch 한다.

## 5. 함수별 심층 리뷰

### `tranche_names(...)` (12~29행)

- 정렬 일치: `idx = np.sort(el)`(23)은 core 의 `np.where(ok)[0]`(행 순서)과 같은 순서를 만든다. 그 위에서 `np.argsort(-vals)` 를 쓴다(29). 기본 `quicksort` 는 동률 순서를 보장하지 않는다. core 도 같은 호출(`crosssectional.py` 의 `idx[np.argsort(-sig_m[idx, t])[:top_n]]`)이라 같은 입력에서 같은 결과가 나온다. 순열 널처럼 동률이 많은 입력에서는 동률 처리가 numpy 판에 달린다(결정적이긴 하다).
- 적격은 진짜 `sig` 로, 순위는 `rank_sig` 로 정한다. 널에서 `rank_sig` 가 다른 행의 값을 가져오므로 적격 종목 중 일부는 순열 값이 NaN 이다. 그 종목은 고르지 않는다(24~26).
- `min_after_nan=False`(B 재현)이면 NaN 을 뺀 뒤 남은 종목이 `min_names` 보다 적어도 트랜치를 짠다. 남은 종목이 `top_n` 보다 적으면 트랜치 크기도 줄어든다. 진짜 신호 북과 널 북의 트랜치 크기 분포가 달라진다. docstring(18행)이 이 결함을 밝히고 새 연구는 켜라고 한다.
- 경계값:
  - `top_n > 남은 종목` 이면 남은 것 전부.
  - 시총 동률은 `rank_band_eligible` 이 `kind="stable"` 로 행 순서를 따른다.
  - `cap` NaN 종목은 띠에서 빠진다. 그 비율은 `u_exclusion_causes` 의 `cap_missing_in_u` 로 기록된다(`accounting.py:121`).
- 미래 정보: t 열만 읽는다. `adv[:, t]` 는 t 제외 평균이다(`costs.trailing_adv`).

### `r_target(ctx, k, t, tranches, flags, f, spec)` (32~53행)

- 트랜치 창: `range(k, max(-1, k − n), −1)`(39). 예열 중(k < n−1)에는 있는 트랜치만 쓴다. `None` 트랜치(적격 부족)는 건너뛰므로 활성 트랜치 수가 n 보다 적어진다. `check_invariants` 는 예열 뒤 트랜치 수가 n 이 아니면 위반으로 적는다(`accounting.py:256`).
- 비중: 트랜치마다 `1/len(parts)`. 한 트랜치의 종목이 모두 걸러지면 그 트랜치는 `parts` 에서 빠지고 남은 트랜치가 1/(n−1) 씩 갖는다. 같은 종목이 여러 트랜치에 있으면 비중이 더해진다(52, `+=`).
- 필터 순서와 의미:
  - `forced_sale`: 오래된 트랜치의 종목이 오늘 U_t(위험모델 종목) 밖이면 뺀다. U_t 밖으로 나간 이유가 시총 공백(주식수 원천 공백)일 수도 있다. 그런 종목도 강제 매도된다.
  - `delist_cash`: `delisted(ctx, f)` 로 f 에 폐지된 종목을 뺀다.
  - `Cff[b, f]` 유한: 첫 가격 전(상장 전)인 종목을 뺀다. 거래정지 종목은 `Cff` 가 앞 채우기로 유한하니 여기서 빠지지 않는다. `simulate` 의 `tradeable` 마스크에서 빠진다.
- 전제: `spec.n_tranches ≥ 1`. 0 이면 루프가 비어 늘 0 비중이다(`spec.py` 리뷰 #2).
- 반환 합: `parts` 가 있으면 정확히 1(부동소수 오차 안), 없으면 0.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/book/rank.py:27-28` | `min_after_nan` 기본 끔(B 재현)에서는 널 트랜치가 NaN 을 뺀 뒤 `min_names` 미만이어도 짜인다. 진짜 북과 널 북의 트랜치 크기 분포가 달라진다. docstring 이 결함과 새 연구의 처방을 밝힌다. | 새 연구는 `BookSpec(min_names_after_nan=True)` 를 넘긴다(`spec.py` 리뷰 #1 의 기본 인자 문제와 같은 축). |
| 2 | Info | `src/swing_it/book/rank.py:29` | `np.argsort(-vals)` 는 동률 순서를 보장하지 않는다. core 와 같은 호출이라 패리티는 유지된다. 동률 처리는 numpy 판에 달린다. | 재현성 문서에 numpy 판을 핀으로 적거나 core 와 함께 `kind="stable"` 로 바꾼다(패리티 재확인 필요). |

Medium 이상 발견은 없다.

## 7. 테스트 커버리지

- `tests/test_book_units.py:281` `test_tranche_is_top_n_by_rank_signal_with_eligibility_from_the_true_signal` — 상위 `top_n`, 내림차순, 적격 부족 시 `None`, 순위 신호만 바꾸면 반대쪽을 고르는지.
- `tests/test_book_units.py:590` `test_tranche_min_names_after_nan_is_opt_in_with_the_reproduction_default`, `:602` `test_simulate_passes_the_min_names_option_to_the_rank_book`.
- `tests/test_pead_optimizer_b.py:65` `test_parity_harness_equals_core_1e10`, `:73` `test_parity_catches_injected_error` — 트랜치 선택이 core 와 같고, 틀리면 패리티가 잡는지.
- `tests/test_pead_optimizer_book_golden.py:107,151` — R 북 골든 값.
- 덮지 않는 것: `r_target` 를 직접 부르는 단위 시험(겹친 종목 가중 합산, 트랜치 전체가 걸러지는 경우)은 없고 `simulate` 를 거쳐서만 덮인다.
